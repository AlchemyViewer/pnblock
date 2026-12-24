//! The lean path with blocks in lanes: what [`super::encode_image`] runs.
//!
//! The per-block path (`block_in`) has a block's pixels in a
//! vector's lanes, and so spends most of its time on sums across those
//! lanes and on long chains of scalar arithmetic, each block's waiting on
//! the last. Here a lane is a block instead, sixteen at a time, and the
//! same steps are taken for all of them at once:
//!
//! 1. **The batch.** Up to [`BATCH`] blocks are cut from the image, their
//!    channels laid out as planes. A block of one colour is coded by rule
//!    and goes no further; the rest are put in three bins ([`Bin`]): the
//!    opaque blocks, those whose alpha is held at 0, and the others, since
//!    each is estimated as different choices.
//! 2. **The estimates.** For sixteen blocks of a bin at a time, each
//!    channel's sixteen pixels are turned so that a vector holds one pixel
//!    of every block, and the block's sums, scatter matrix, axes and
//!    estimates are made lane by lane. Blocks that mode 6 does not settle
//!    go into a second bin, and their partition into two is found and
//!    estimated sixteen at a time again.
//! 3. **The fit.** Each choice to fit is cut into its planes, and the
//!    planes are binned by how they are stored: their count of channels,
//!    bits, P-bits and index bits. Each bin's planes are fitted sixteen at
//!    a time, a plane a lane, by the same steps as `one::plane`, and
//!    each is put into its choice's block as it is fitted. At a price on
//!    alpha's extremes ([`Lean::price`]), a pixel at 0 or 255 whose alpha
//!    decodes otherwise is moved to a level that keeps it: each pixel's
//!    level checked in every lane at once, and only the pixels some lane
//!    loses tried, at the levels that keep their alpha.
//! 4. **The blocks.** Of a block's choices the one of least error is
//!    kept, as the per-block path keeps it, and written.
//!
//! Every lane takes the operations the per-block path takes for its block,
//! on the same numbers in the same order, so the blocks are the per-block
//! path's to the byte, at every instruction set: the tests hold them so.
//!
//! The larger functions here are inlined into the instruction set's code,
//! save in builds with debug assertions: unoptimised, one frame would hold
//! every value of every function inlined into it, more than half a main
//! thread's stack.

use core::hint::select_unpredictable;

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

#[cfg(debug_assertions)]
use crate::bc7::block::Block;
use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
use crate::bc7::encode::solid;
use crate::bc7::encode::told;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

use super::super::bins::{self, Bin, Bins, Estimates};
use super::super::cut;
use super::super::kernel;
use super::super::kernel::assign::{Outline, nearest, outline, part, scatter, sums, weighed};
use super::super::kernel::layout::{KIND_LIST, KINDS, LAYOUTS, PLACES, Shape};
use super::super::kernel::load::{gather_in, lanes_in, turn, vector};
use super::super::kernel::place::fields;
use super::super::kernel::settle::lean::Extremes;
use super::super::kernel::{BATCH, F, LANES, M, Room, U, bit, channels, pick};
use super::super::model::lanes::{CURVES, Reading, costs};
use super::super::stats::{SECOND, Stats};
use super::super::{UNLIMITED, grey_kept, offers_within};
use super::{Best, FASTER_LEAN, FASTEST_LEAN, Lean, choice, floats, threes};

/// The choices a block is fitted as at once, at most: its best, the next
/// where the effort asks, mode 6 where its colours tie, and under exact
/// extremes those that keep them ([`offers_within`]). Where those are one
/// more, the last is fitted after the rest, against the best of them.
pub(super) const SLOTS: usize = 4;

const _: () = assert!(
    FASTEST_LEAN.exact_room() <= SLOTS + 1 && FASTER_LEAN.exact_room() <= SLOTS + 1,
    "one choice past the slots at most"
);

/// Planes a batch's choices can have at once: eight a block, which a place
/// is held within by a mask.
const PLANES: usize = 8 * BATCH;

const _: () = assert!(
    PLANES >= 2 * SLOTS * BATCH && PLANES.is_power_of_two(),
    "four choices of two planes a block"
);

/// A block's estimates as kept between passes: the best choice and the
/// next two, as their bits, and their estimates; and a fourth choice to
/// fit where exact extremes offer one ([`offers_within`]).
#[derive(Clone, Copy, Debug, Default)]
struct Kept {
    choice: [u16; SLOTS],
    cost: [f32; 3],
}

/// One plane to fit: of which block, from which of its channels, over
/// which of its pixels, and which plane of which choice it is.
#[derive(Clone, Copy, Debug, Default)]
struct Job {
    block: u8,
    /// The choice's place among the block's choices.
    slot: u8,
    /// The plane among its choice's.
    at: u8,
    /// The choice's bits, and whether its alpha is held, as
    /// [`PLANS`](super::super::kernel::layout::PLANS) is laid out: twice the
    /// bits, and one more where held.
    plan: u16,
    /// The block's channel each of the plane's channels is, two bits
    /// each, the first lowest.
    channels: u8,
    /// The pixels of the plane's subset that the image has.
    present: u16,
}

impl Job {
    /// The block's channel the plane's `k`th channel is.
    #[cfg_attr(not(debug_assertions), inline(always))]
    const fn channel(&self, k: usize) -> usize {
        (self.channels >> (2 * (k & 3)) & 3) as usize
    }
}

/// What an encode keeps from batch to batch.
pub(crate) struct Work {
    /// Each block's channels as planes, the pixels the image lacks at
    /// nothing.
    x: [[[u8; 16]; 4]; BATCH],
    /// Each block's pixels that the image has.
    mask: [u16; BATCH],
    /// Whether a rule settled each block before any estimate, its bytes
    /// written and counted: a block of one colour, and one of one channel
    /// coded exactly as one.
    ruled: [bool; BATCH],
    /// Each block of one channel's error coded as one where that is not
    /// exact, those bytes written, and infinity where it is not of one
    /// channel: kept unless its own block is better and of another mode
    /// ([`grey_kept`]).
    grey: [u64; BATCH],
    /// Whether each block is opaque, every pixel's alpha 255: estimated in
    /// the modes that store no alpha too, whether alpha counts or not.
    opaque: [bool; BATCH],
    /// Whether each block's alpha is held, and whether at 0 (every pixel's
    /// alpha 0) in place of 255 (opaque). It is where it counts alone: an
    /// opaque block's of no weight is free, and need not decode to 255.
    held: [bool; BATCH],
    clear: [bool; BATCH],
    /// Each block's pixels whose alpha is 255, and those whose alpha is 0,
    /// a bit each, as its planes hold them.
    alpha_high: [u16; BATCH],
    alpha_low: [u16; BATCH],
    /// Each block's colours equal to another on every pixel
    /// ([`Moments::tied`](super::super::stats::Moments::tied)).
    tied: [u8; BATCH],
    /// Each block's estimates.
    kept: [Kept; BATCH],
    /// Each block's axis in mode 6's channels.
    axis: [[f32; 4]; BATCH],
    /// Each block's choices as fitted, a slot each in the order it is
    /// fitted as them: the block's bits, its choice's header and each
    /// plane's fields put in as the plane is fitted, and its error, each
    /// plane's added; a slot of no choice at an error never the least.
    bits: [[u128; SLOTS]; BATCH],
    error: [[u64; SLOTS]; BATCH],
    /// The planes of every block's choices, in the order of the blocks.
    jobs: [Job; PLANES],
    /// The kind of each plane.
    kinds: [u8; PLANES],
    /// The planes by kind.
    order: [u16; PLANES],
}

impl Work {
    pub(crate) const fn new() -> Self {
        Self {
            x: [[[0; 16]; 4]; BATCH],
            mask: [0; BATCH],
            ruled: [false; BATCH],
            grey: [u64::MAX; BATCH],
            opaque: [false; BATCH],
            held: [false; BATCH],
            clear: [false; BATCH],
            alpha_high: [0; BATCH],
            alpha_low: [0; BATCH],
            tied: [0; BATCH],
            kept: [Kept {
                choice: [0; 4],
                cost: [0.0; 3],
            }; BATCH],
            axis: [[0.0; 4]; BATCH],
            bits: [[0; 4]; BATCH],
            error: [[u64::MAX; 4]; BATCH],
            jobs: [Job {
                block: 0,
                slot: 0,
                at: 0,
                plan: 0,
                channels: 0,
                present: 0,
            }; PLANES],
            kinds: [0; PLANES],
            order: [0; PLANES],
        }
    }
}

/// [`encode_in`] made for `simd`'s instruction set as a function of its
/// own, which an encode in a scratch's room and one with its room on the
/// stack ([`stacked`]) share: inlined into each, every level's batches
/// would be built twice.
#[inline(never)]
pub(super) fn encode_at<S: Simd>(
    simd: S,
    room: (&mut Work, &mut Room<S>),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    simd.vectorize(
        #[inline(always)]
        || encode_in(simd, room, pixels, blocks, across, weigh, lean),
    )
}

/// [`encode_at`] with the room on the stack: for an encode without a
/// scratch, and one in a scratch that keeps no room at `simd`'s
/// instruction set. Out of line, so that a room made here is no part of
/// the frame of an encode that keeps its room elsewhere.
#[inline(never)]
pub(super) fn stacked<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut room = Room::new(simd);
    encode_at(simd, (work, &mut room), pixels, blocks, across, weigh, lean)
}

/// Encodes the image `pixels` into `blocks`, `across` a row, as the
/// per-block path does, with blocks in the lanes of `simd`'s vectors, the
/// groups' arrays of lanes in `room`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn encode_in<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut report = Report::default();
    let mut start = 0;
    for chunk in blocks.chunks_mut(BATCH) {
        let place = Place { start, across };
        batch(
            simd,
            (work, room),
            pixels,
            chunk,
            place,
            weigh,
            lean,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// [`encode_in`] for blocks told their choices, `told` a block: each
/// block coded as its choice says, as an encode told its choices codes it a
/// block at a time (`fit_chosen`). Where the choice is a rule's,
/// the rule's block: one colour as the solid block's choice, one channel as
/// mode 6, and two greys as mode 3's first partition. Otherwise the
/// choice's lean fit, its planes fitted in the lanes with the rest.
///
/// Inlined, as [`encode_in`] is, into the instruction set's code: a frame of
/// its own is built without the level's instructions, and each vector
/// operation becomes a call whose operands take the stack.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn told_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    (told, blocks): (&[Choice], &mut [[u8; 16]]),
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut report = Report::default();
    // The groups' arrays of lanes, set up once.
    let mut room = Room::new(simd);
    let mut start = 0;
    for (chunk, told) in blocks.chunks_mut(BATCH).zip(told.chunks(BATCH)) {
        let place = Place { start, across };
        told_batch(
            simd,
            (work, &mut room),
            pixels,
            (chunk, told),
            place,
            (weigh, lean),
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// [`told_in`]'s batch: the blocks `out` of the image at `place`, told the
/// choices `told`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn told_batch<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    pixels: &Pixels<'_>,
    (out, told): (&mut [[u8; 16]], &[Choice]),
    place: Place,
    (weigh, lean): (&Weigh, &Lean),
    report: &mut Report,
) {
    let weights = &weigh.weights;
    let mut jobs = 0;
    let mut kinds = [0usize; KINDS + 1];
    for (at, (bytes, &choice)) in out.iter_mut().zip(told).enumerate() {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        let block = cut::block(simd, pixels, left, top, weights[3] != 0, &mut work.x[at]);
        let (mask, solid) = (block.mask, block.solid);
        work.mask[at] = mask;
        work.ruled[at] = true;
        // A block of one colour leaves its planes unwritten: they are
        // written here, for the rules and for its told choice to be fitted.
        if let Some(color) = solid {
            cut::of_one_color(&mut work.x[at], mask, color);
        }
        let texels = texels_at(work, at);
        // The rules, where the choice is theirs.
        if let Some(fitted) = told::ruled(simd.level(), &texels, choice, weigh, true) {
            *bytes = fitted.block.bytes();
            report.count(fitted.block.mode, mask.count_ones(), fitted.error);
            continue;
        }
        // Alpha held where it counts, at 255 on an opaque block and at 0
        // where every pixel's is, as the batch holds it.
        let alpha = u8x16::from_slice(simd, &work.x[at][3]);
        let high = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16;
        let low = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16;
        work.alpha_high[at] = high;
        work.alpha_low[at] = low;
        let (opaque, nothing) = (high | !mask == u16::MAX, low | !mask == u16::MAX);
        let is_clear = !opaque && nothing && weights[3] != 0;
        work.opaque[at] = opaque;
        work.held[at] = opaque && weights[3] != 0 || is_clear;
        work.clear[at] = is_clear;
        work.grey[at] = u64::MAX;
        work.ruled[at] = false;
        work.kept[at].choice[0] = choice.bits();
        add_planes(work, at, 0, &mut jobs, &mut kinds);
    }
    debug_assert!(jobs <= PLANES, "at most six planes a block");
    // The planes in order of kind, each kind's fitted sixteen at a time.
    for kind in 0..KINDS {
        kinds[kind + 1] += kinds[kind];
    }
    let starts = kinds;
    for job in 0..jobs {
        let kind = usize::from(work.kinds[job]) % KINDS;
        work.order[kinds[kind] & (PLANES - 1)] = job as u16;
        kinds[kind] += 1;
    }
    for (index, kind) in KIND_LIST.iter().enumerate() {
        let (from, to) = (starts[index], starts[index + 1]);
        let mut at = from;
        while at < to {
            let end = (at + LANES).min(to);
            let mut group = [0u16; LANES];
            group[..end - at].copy_from_slice(&work.order[at..end]);
            let shape = kind.shape;
            match kind.n {
                1 => fit::<S, 1>(simd, (work, room), &group, end - at, shape, weigh, lean),
                2 => fit::<S, 2>(simd, (work, room), &group, end - at, shape, weigh, lean),
                3 => fit::<S, 3>(simd, (work, room), &group, end - at, shape, weigh, lean),
                _ => fit::<S, 4>(simd, (work, room), &group, end - at, shape, weigh, lean),
            }
            at = end;
        }
    }
    // The blocks, each of its one choice's planes. A mode that stores no
    // alpha decodes it to 255, its error counted by alpha's weight.
    for (at, bytes) in out.iter_mut().enumerate() {
        if work.ruled[at] {
            continue;
        }
        let mask = work.mask[at];
        let bits = work.kept[at].choice[0];
        let mut error = work.error[at][0];
        if choice_of(bits).mode().info().alpha_bits == 0 {
            let opaque_weights = &weigh.at(texels_at(work, at).opaque()).weights;
            let mut below = 0u64;
            for (pixel, &value) in work.x[at][3].iter().enumerate() {
                if mask >> pixel & 1 != 0 {
                    let off = u64::from(255 - value);
                    below += off * off;
                }
            }
            error += u64::from(opaque_weights[3]) * below;
        }
        let packed = work.bits[at][0].to_le_bytes();
        #[cfg(debug_assertions)]
        check_told(work, at, (simd.level(), weigh, lean), (bits, packed, error));
        *bytes = packed;
        report.count(Mode::ALL[usize::from(bits & 7)], mask.count_ones(), error);
    }
}

/// Holds the block made of the `at`th block told its choice `bits`, its
/// bytes and error, to the lean fit of that choice a block at a time.
#[cfg(debug_assertions)]
fn check_told(
    work: &Work,
    at: usize,
    (level, weigh, lean): (fearless_simd::Level, &Weigh, &Lean),
    (bits, packed, error): (u16, [u8; 16], u64),
) {
    let texels = texels_at(work, at);
    let stats = Stats::of(&texels);
    let weigh = &weigh.at(texels.opaque());
    let fitted = super::fit_chosen(&stats, choice_of(bits), weigh, lean, level);
    assert_eq!(
        (packed, error),
        (fitted.block.bytes(), fitted.error),
        "the block a block at a time, told its choice"
    );
}

/// The choice of the bits `bits`, which a choice made.
#[cfg_attr(not(debug_assertions), inline(always))]
fn choice_of(bits: u16) -> Choice {
    let Some(choice) = Choice::from_bits(bits) else {
        unreachable!("bits a choice made");
    };
    choice
}

/// Where a batch is in its image: the number of its first block, and how
/// many blocks a row has.
#[derive(Clone, Copy)]
struct Place {
    start: usize,
    across: usize,
}

/// Encodes the blocks `out` of the image at `place` in `work`.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn batch<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    pixels: &Pixels<'_>,
    out: &mut [[u8; 16]],
    place: Place,
    weigh: &Weigh,
    lean: &Lean,
    report: &mut Report,
) {
    let weights = &weigh.weights;
    let count = out.len();
    let mut bins = Bins::NONE;
    for (at, bytes) in out.iter_mut().enumerate() {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        let block = cut::block(simd, pixels, left, top, weights[3] != 0, &mut work.x[at]);
        let (mask, planes) = (block.mask, block.planes);
        work.mask[at] = mask;
        work.ruled[at] = true;
        work.grey[at] = u64::MAX;
        if let Some(color) = block.solid {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let Some(open) = cut::rules(simd, (&planes, mask), (weigh, lean.near), bytes, report)
        else {
            continue;
        };
        work.grey[at] = open.grey;
        work.ruled[at] = false;
        let alpha = planes[3];
        work.alpha_high[at] = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16;
        work.alpha_low[at] = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16;
        // Opaque, or every pixel's alpha 0, as the pixels the image has
        // say; where alpha counts, it is held. An opaque block is estimated
        // as one either way: the modes that store no alpha decode it to 255.
        let is_clear = !open.opaque && open.nothing && weights[3] != 0;
        work.opaque[at] = open.opaque;
        work.held[at] = open.opaque && weights[3] != 0 || is_clear;
        work.clear[at] = is_clear;
        work.tied[at] = cut::tied_of(&planes, mask);
        let bin = if open.opaque {
            Bin::Held
        } else if is_clear {
            Bin::Clear
        } else {
            Bin::Free
        };
        bins.add(bin, at);
    }
    // In the uniform metric's units, which the estimates' thresholds are
    // in: of the opaque blocks, and of the others.
    let (held_wf, wf) = (weigh.at(true).floats(), weigh.at(false).floats());

    // The estimates, then the partitions of the blocks they leave open.
    bins::estimate(simd, lean, (work, room), &bins, (&held_wf, &wf));

    // The planes of each choice to fit, counted by kind.
    let mut jobs = 0;
    let mut kinds = [0usize; KINDS + 1];
    // The choice past the slots of each block that has one, fitted after
    // the rest: its bits, and the blocks in order.
    let mut late = [(0u8, 0u16); BATCH];
    let mut lates = 0;
    for at in 0..count {
        if work.ruled[at] {
            continue;
        }
        let kept = &work.kept[at];
        let block_held = work.held[at];
        let mut choices = 1;
        // A block whose alpha is held at 0 is checked as one with alpha.
        if !work.opaque[at] {
            for (next, &cost) in kept.cost.iter().enumerate().skip(1) {
                if usize::from(lean.checks_alpha) > next && cost < f32::INFINITY {
                    choices = next + 1;
                }
            }
        } else if lean.margin > 0.0 && kept.cost[1] <= lean.margin * kept.cost[0] {
            // The second as well where it is estimated near the first.
            choices = 2;
        }
        // Mode 6 as well on an opaque block with colours tied, not of one
        // channel, estimated best in modes 5 or 4, where there is room: the
        // rotations that would have put one of them alone are not offered
        // ([`tied`]).
        let six = choice(6, 0, 0, false).bits();
        let rotated = matches!(work.kept[at].choice[0] & 7, 4 | 5);
        if work.tied[at] != 0
            && rotated
            && work.opaque[at]
            && work.grey[at] == u64::MAX
            && choices < 3
            && !work.kept[at].choice[..choices].contains(&six)
        {
            work.kept[at].choice[choices] = six;
            choices += 1;
        }
        // Under exact extremes, a block with alpha at 0 or 255 offered modes
        // 4 and 5 with alpha alone, as many as there is room for, as the
        // block a time is.
        if lean.price == UNLIMITED && !block_held && weights[3] != 0 {
            let alpha = u8x16::from_slice(simd, &work.x[at][3]);
            let extreme =
                alpha.simd_eq(u8x16::splat(simd, 0)) | alpha.simd_eq(u8x16::splat(simd, 255));
            if extreme.to_bitmask() as u16 & work.mask[at] != 0 {
                let listed = &work.kept[at].choice[..choices];
                let (offers, offered) = offers_within(lean.exact_room(), listed);
                for &offer in &offers[..offered] {
                    if let Some(slot) = work.kept[at].choice.get_mut(choices) {
                        *slot = offer.bits();
                        choices += 1;
                    } else {
                        late[lates & (BATCH - 1)] = (at as u8, offer.bits());
                        lates += 1;
                    }
                }
            }
        }
        work.error[at] = [u64::MAX; SLOTS];
        for slot in 0..choices {
            add_planes(work, at, slot, &mut jobs, &mut kinds);
        }
    }
    loop {
        debug_assert!(jobs <= PLANES, "at most eight planes a block");
        // The planes in order of kind: counted, then placed, and each kind's
        // fitted sixteen at a time.
        for kind in 0..KINDS {
            kinds[kind + 1] += kinds[kind];
        }
        let starts = kinds;
        for job in 0..jobs {
            let kind = usize::from(work.kinds[job]) % KINDS;
            work.order[kinds[kind] & (PLANES - 1)] = job as u16;
            kinds[kind] += 1;
        }
        for (index, kind) in KIND_LIST.iter().enumerate() {
            let (from, to) = (starts[index], starts[index + 1]);
            let mut at = from;
            while at < to {
                let end = (at + LANES).min(to);
                let mut group = [0u16; LANES];
                group[..end - at].copy_from_slice(&work.order[at..end]);
                let shape = kind.shape;
                match kind.n {
                    1 => fit::<S, 1>(simd, (work, room), &group, end - at, shape, weigh, lean),
                    2 => fit::<S, 2>(simd, (work, room), &group, end - at, shape, weigh, lean),
                    3 => fit::<S, 3>(simd, (work, room), &group, end - at, shape, weigh, lean),
                    _ => fit::<S, 4>(simd, (work, room), &group, end - at, shape, weigh, lean),
                }
                at = end;
            }
        }
        if lates == 0 {
            break;
        }
        // The choices past the slots, each in its block's second slot after
        // the best of the rest in its first, which is kept of two alike.
        (jobs, kinds) = (0, [0; KINDS + 1]);
        for &(at, bits) in &late[..lates] {
            let at = usize::from(at);
            let (best, error) = least(&work.error[at]);
            work.bits[at][0] = work.bits[at][best];
            work.error[at] = [u64::MAX; SLOTS];
            work.error[at][0] = error;
            work.kept[at].choice[0] = work.kept[at].choice[best];
            work.kept[at].choice[1] = bits;
            add_planes(work, at, 1, &mut jobs, &mut kinds);
        }
        lates = 0;
    }

    // The blocks: of each one's choices, the first of the least error, its
    // bits as its planes left them. A slot of no choice is never the least.
    for (at, bytes) in out.iter_mut().enumerate() {
        let mask = work.mask[at];
        if work.ruled[at] {
            continue;
        }
        let (best, best_error) = least(&work.error[at]);
        let bits = work.kept[at].choice[best];
        let packed = work.bits[at][best].to_le_bytes();
        #[cfg(debug_assertions)]
        check(
            work,
            at,
            &packed,
            best_error,
            &weigh.at(work.opaque[at]).weights,
        );
        // A block of one channel's bytes as one are written already.
        let grey = work.grey[at];
        let (mode, error) = if grey_kept((bits & 7) as u8, best_error, grey) {
            (6, grey)
        } else {
            *bytes = packed;
            (usize::from(bits & 7), best_error)
        };
        report.count(Mode::ALL[mode], mask.count_ones(), error);
    }
}

/// Adds the planes of the choice in the `slot`th slot of the `at`th block to
/// the first `jobs` of `work`, each counted among its kind in `kinds`, one
/// place on; and the slot's bits are the choice's header, its error none.
#[cfg_attr(not(debug_assertions), inline(always))]
fn add_planes(
    work: &mut Work,
    at: usize,
    slot: usize,
    jobs: &mut usize,
    kinds: &mut [usize; KINDS + 1],
) {
    let slot = slot & (SLOTS - 1);
    let bits = work.kept[at].choice[slot];
    let plan = (bits & 511) << 1 | u16::from(work.held[at]);
    let layout = &LAYOUTS[usize::from(plan)];
    // Alpha held at 0 sets none of the block's bits: the header of the
    // choice with alpha free, the same fields but alpha's.
    work.bits[at][slot] = if work.clear[at] {
        LAYOUTS[usize::from((bits & 511) << 1)].header
    } else {
        layout.header
    };
    work.error[at][slot] = 0;
    for index in 0..usize::from(layout.count) % 4 {
        work.jobs[*jobs & (PLANES - 1)] = Job {
            block: at as u8,
            slot: slot as u8,
            at: index as u8,
            plan,
            channels: layout.channels[index],
            present: layout.masks[index] & work.mask[at],
        };
        let kind = layout.kinds[index];
        work.kinds[*jobs & (PLANES - 1)] = kind;
        kinds[usize::from(kind) % KINDS + 1] += 1;
        *jobs += 1;
    }
}

/// The first of the least of a block's `errors`, and its place.
#[cfg_attr(not(debug_assertions), inline(always))]
fn least(errors: &[u64; SLOTS]) -> (usize, u64) {
    let (mut best, mut best_error) = (0, errors[0]);
    for (slot, &error) in errors.iter().enumerate().skip(1) {
        let less = error < best_error;
        best = select_unpredictable(less, slot, best);
        best_error = select_unpredictable(less, error, best_error);
    }
    (best, best_error)
}

/// Holds the block `packed` made of the `at`th block to its own rules and
/// to the decoder: it parses, and its error as the fit accounts for it is
/// `error`.
#[cfg(debug_assertions)]
fn check(work: &Work, at: usize, packed: &[u8; 16], error: u64, weights: &[u32; 4]) {
    let texels = texels_at(work, at);
    let Some(block) = Block::parse(packed) else {
        unreachable!("a block the format allows");
    };
    assert_eq!(
        crate::bc7::encode::fit::pack(&texels, &block, weights),
        (*packed, error),
        "the fit's account against the decoder's"
    );
}

/// The pixels of the `at`th block.
fn texels_at(work: &Work, at: usize) -> Texels {
    cut::texels_of(&work.x[at], work.mask[at])
}

/// A count of pixels and the reciprocals of it and of its square, a lane a
/// plane: [`super::Count`].
#[derive(Clone, Copy)]
struct Count<S: Simd> {
    n: F<S>,
    each: F<S>,
    square: F<S>,
}

impl<S: Simd> Count<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(n: F<S>) -> Self {
        let each = F::splat(n.simd, 1.0) / n;
        Self {
            n,
            each,
            square: each * each,
        }
    }
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn reading<S: Simd>(outline: &Outline<S>, count: &Count<S>, mean: f32) -> Reading<S> {
    let simd = count.n.simd;
    let line = (outline.trace - outline.l1) * count.each;
    let spread = outline.l1 * count.square;
    let spread = if mean.to_bits() == 1f32.to_bits() {
        spread
    } else {
        spread / F::splat(simd, mean)
    };
    // Where the spread is read: as `Place::of` finds it.
    let small = spread.simd_lt(F::splat(simd, 0.125));
    let bits: U<S> = spread.bitcast();
    let knot = ((bits >> 23) - U::splat(simd, 127 - 3 - 1)).min(U::splat(simd, 18));
    let fraction: F<S> =
        ((bits & U::splat(simd, 0x007F_FFFF)) | U::splat(simd, 0x3F80_0000)).bitcast();
    Reading {
        line,
        knot: small.select(U::splat(simd, 0), knot),
        along: pick(
            small,
            spread * F::splat(simd, 8.0),
            fraction - F::splat(simd, 1.0),
        ),
    }
}

/// The choice estimated best so far and the next two, a lane a block:
/// [`Best`].
#[derive(Clone, Copy)]
struct Ranked<S: Simd> {
    choice: U<S>,
    cost: F<S>,
    next: [(U<S>, F<S>); 2],
}

impl<S: Simd> Ranked<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(cost: F<S>) -> Self {
        let simd = cost.simd;
        let six = U::splat(simd, u32::from(choice(6, 0, 0, false).bits()));
        let none = (six, F::splat(simd, f32::INFINITY));
        Self {
            choice: six,
            cost,
            next: [none; 2],
        }
    }

    /// [`Best::offer`] in every lane.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        let [second, third] = self.next;
        let best = cost.simd_lt(self.cost);
        let over_second = cost.simd_lt(second.1);
        let over_third = cost.simd_lt(third.1);
        self.next[1] = (
            over_second.select(second.0, over_third.select(choice, third.0)),
            pick(over_second, second.1, pick(over_third, cost, third.1)),
        );
        self.next[0] = (
            best.select(self.choice, over_second.select(choice, second.0)),
            pick(best, self.cost, pick(over_second, cost, second.1)),
        );
        self.choice = best.select(choice, self.choice);
        self.cost = pick(best, cost, self.cost);
    }

    /// The choice `bits` in every lane.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn one(simd: S, bits: Choice) -> U<S> {
        U::splat(simd, u32::from(bits.bits()))
    }

    /// The estimates of the blocks of `group` as kept.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: S, work: &Work, group: &[u8]) -> Self {
        let mut choices = [[0u32; LANES]; 3];
        let mut costs = [[f32::INFINITY; LANES]; 3];
        for (lane, &at) in group.iter().enumerate() {
            let kept = &work.kept[usize::from(at)];
            for k in 0..3 {
                choices[k][lane] = u32::from(kept.choice[k]);
                costs[k][lane] = kept.cost[k];
            }
        }
        Self {
            choice: U::from_slice(simd, &choices[0]),
            cost: vector(simd, &costs[0]),
            next: [
                (U::from_slice(simd, &choices[1]), vector(simd, &costs[1])),
                (U::from_slice(simd, &choices[2]), vector(simd, &costs[2])),
            ],
        }
    }

    /// Keeps the estimates of the blocks of `group`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(&self, work: &mut Work, group: &[u8]) {
        let choices: [[u32; LANES]; 3] = [
            self.choice.into(),
            self.next[0].0.into(),
            self.next[1].0.into(),
        ];
        let costs: [[f32; LANES]; 3] = [
            self.cost.into(),
            self.next[0].1.into(),
            self.next[1].1.into(),
        ];
        for (lane, &at) in group.iter().enumerate() {
            let kept = &mut work.kept[usize::from(at)];
            for k in 0..3 {
                kept.choice[k] = choices[k][lane] as u16;
                kept.cost[k] = costs[k][lane];
            }
        }
    }
}

/// The estimates of mode 6 and of modes 5 and 4 for the blocks of
/// `group`, opaque or of alpha held at 0 where `HELD` and others otherwise,
/// kept in `work`: `decide_held` and `decide_alpha` up to their
/// partitions. Whether mode 6 settles each block, a bit a lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn estimate<S: Simd, const HELD: bool, const CLEAR: bool>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
    lean: &Lean,
) -> u64 {
    if HELD {
        let x = channels::<_, 3>(&mut room.x);
        let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 3>(x);
        let s = scatter::<S, 3>(n, &sum, &products);
        held_estimate(simd, work, group, (wf, lean, CLEAR), n, &s)
    } else {
        let x = channels::<_, 4>(&mut room.x);
        let (_, n) = gather_in::<S, 4>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 4>(x);
        let s = scatter::<S, 4>(n, &sum, &products);
        free_estimate(simd, work, group, wf, lean, n, &s)
    }
}

/// The lean efforts' estimates, as [`estimate`] and [`partition`] make
/// them for each bin, as the effort asks.
impl Estimates for Lean {
    type Work = Work;
    type Room<S: Simd> = Room<S>;
    const CLEARS: bool = true;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn whole<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, room): (&mut Work, &mut Room<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) -> u64 {
        estimate::<S, HELD, CLEAR>(simd, (work, room), group, wf, self)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn partitions<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, room): (&mut Work, &mut Room<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) {
        partition::<S, HELD, CLEAR>(simd, (work, room), group, wf, self);
    }
}

/// [`estimate`] for opaque blocks, and where `clear` for those whose alpha
/// is held at 0, of the scatter matrix `s` of their colours and their counts
/// of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_estimate<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, lean, clear): (&[f32; 4], &Lean, bool),
    n: F<S>,
    s: &[[F<S>; 3]; 3],
) -> u64 {
    let count = Count::of(n);
    let colors = [0, 1, 2];
    let mean = (wf[0] + wf[1] + wf[2]) / 3.0;
    let six = outline::<S, 3>(s, &weighed(simd, wf, colors), lean.turns);
    let read = reading(&six, &count, mean);
    // With alpha held, or free where it has no weight.
    let six_cost = if wf[3].to_bits() == 0 {
        let free = [false, true, false, false];
        costs(&CURVES.six, count.n, &read, mean, free)[1]
    } else {
        let held = [true, false, false, false];
        costs(&CURVES.six, count.n, &read, mean, held)[0]
    };
    let mut ranked = Ranked::of(six_cost);
    let settled = six_cost.simd_lt(F::splat(simd, lean.settle));
    let parts = parting(simd, work, group);
    let infinity = F::splat(simd, f32::INFINITY);
    // Rotation 0's colours are mode 6's, and its lone channel alpha, the
    // same in every pixel. Mode 4 as on a block with alpha where alpha is
    // held at 0.
    let four = if clear { lean.four_alpha } else { lean.four };
    let kinds = [true, four, four, false];
    let color = costs(&CURVES.color, count.n, &read, mean, kinds);
    ranked.offer(Ranked::one(simd, choice(5, 0, 0, false)), color[0]);
    if four {
        ranked.offer(Ranked::one(simd, choice(4, 0, 0, false)), color[1]);
        ranked.offer(Ranked::one(simd, choice(4, 0, 0, true)), color[2]);
    }
    for rotation in 1..4u8 {
        let alone = usize::from(rotation - 1);
        let pair = [[1, 2], [0, 2], [0, 1]][alone];
        let two = outline::<S, 2>(&part(s, pair), &weighed(simd, wf, pair), lean.turns);
        let one = outline::<S, 1>(&part(s, [alone]), &weighed(simd, wf, [alone]), lean.turns);
        let mean_two = f32::midpoint(wf[pair[0]], wf[pair[1]]);
        let paired = costs(
            &CURVES.paired,
            count.n,
            &reading(&two, &count, mean_two),
            mean_two,
            kinds,
        );
        let lone = costs(
            &CURVES.lone,
            count.n,
            &reading(&one, &count, wf[alone]),
            wf[alone],
            kinds,
        );
        // Infinity where the rotation would part tied colours; no closure
        // over vectors, which would be built without the caller's
        // instruction set.
        let parts = parts[usize::from(rotation)];
        let five = pick(parts, infinity, paired[0] + lone[0]);
        ranked.offer(Ranked::one(simd, choice(5, 0, rotation, false)), five);
        if four {
            let two = pick(parts, infinity, paired[1] + lone[1]);
            let three = pick(parts, infinity, paired[2] + lone[2]);
            ranked.offer(Ranked::one(simd, choice(4, 0, rotation, false)), two);
            ranked.offer(Ranked::one(simd, choice(4, 0, rotation, true)), three);
        }
    }
    keep_estimates(work, group, &ranked, &six.axis);
    settled.to_bitmask()
}

/// [`estimate`] for blocks whose alpha is free, of the scatter matrix `s`
/// of their four channels and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn free_estimate<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    lean: &Lean,
    n: F<S>,
    s: &[[F<S>; 4]; 4],
) -> u64 {
    let count = Count::of(n);
    let every = [0, 1, 2, 3];
    let mean = (wf[0] + wf[1] + wf[2] + wf[3]) / 4.0;
    let six = outline::<S, 4>(s, &weighed(simd, wf, every), lean.turns);
    let read = reading(&six, &count, mean);
    let six_cost = costs(
        &CURVES.six,
        count.n,
        &read,
        mean,
        [false, true, false, false],
    )[1];
    let mut ranked = Ranked::of(six_cost);
    let settled = six_cost.simd_lt(F::splat(simd, lean.settle));
    let rotations = if lean.rotations { 4 } else { 1 };
    let four = lean.four_alpha;
    let kinds = [true, four, four, false];
    let parts = parting(simd, work, group);
    let infinity = F::splat(simd, f32::INFINITY);
    for rotation in 0..rotations {
        let alone = (rotation + 3) % 4;
        let mut source = [0usize, 1, 2, 3];
        source.swap(3, alone);
        let colors = [source[0], source[1], source[2]];
        let three = outline::<S, 3>(&part(s, colors), &weighed(simd, wf, colors), lean.turns);
        let one = outline::<S, 1>(&part(s, [alone]), &weighed(simd, wf, [alone]), lean.turns);
        let mean_three = (wf[colors[0]] + wf[colors[1]] + wf[colors[2]]) / 3.0;
        let color = costs(
            &CURVES.color,
            count.n,
            &reading(&three, &count, mean_three),
            mean_three,
            kinds,
        );
        let lone = costs(
            &CURVES.lone,
            count.n,
            &reading(&one, &count, wf[alone]),
            wf[alone],
            kinds,
        );
        // Infinity where the rotation would part tied colours; no closure
        // over vectors, which would be built without the caller's
        // instruction set.
        let parts = parts[rotation];
        let rotation = rotation as u8;
        let five = pick(parts, infinity, color[0] + lone[0]);
        ranked.offer(Ranked::one(simd, choice(5, 0, rotation, false)), five);
        if four {
            let two = pick(parts, infinity, color[1] + lone[1]);
            let three = pick(parts, infinity, color[2] + lone[2]);
            ranked.offer(Ranked::one(simd, choice(4, 0, rotation, false)), two);
            ranked.offer(Ranked::one(simd, choice(4, 0, rotation, true)), three);
        }
    }
    keep_estimates(work, group, &ranked, &six.axis);
    settled.to_bitmask()
}

/// For each rotation of modes 5 and 4, whether it would part colours that
/// the block of each lane of `group` has tied: never rotation 0. An offer
/// at infinity where it would is never taken.
#[cfg_attr(not(debug_assertions), inline(always))]
fn parting<S: Simd>(simd: S, work: &Work, group: &[u8]) -> [M<S>; 4] {
    let mut tied = [0u32; LANES];
    for (tied, &at) in tied.iter_mut().zip(group) {
        *tied = u32::from(work.tied[usize::from(at)]);
    }
    let tied = U::from_slice(simd, &tied);
    let no = M::from_bitmask(simd, 0);
    let mut parts = [no; 4];
    for (rotation, parts) in parts.iter_mut().enumerate().skip(1) {
        let bit = U::splat(simd, 1 << (rotation - 1));
        *parts = (tied & bit).simd_eq(bit);
    }
    parts
}

/// Keeps the estimates `ranked` of the blocks of `group`, and mode 6's
/// `axis` of each.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_estimates<S: Simd>(work: &mut Work, group: &[u8], ranked: &Ranked<S>, axis: &[F<S>; 4]) {
    ranked.store(work, group);
    let axes: [[f32; LANES]; 4] = [
        axis[0].into(),
        axis[1].into(),
        axis[2].into(),
        axis[3].into(),
    ];
    for (lane, &at) in group.iter().enumerate() {
        for (k, axes) in axes.iter().enumerate() {
            work.axis[usize::from(at)][k] = axes[lane];
        }
    }
}

/// The partitions into two of the blocks of `group`, which mode 6 did not
/// settle, estimated and offered: the rest of `decide_held`
/// (with modes 0 and 2 where the effort asks) or `decide_alpha`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition<S: Simd, const HELD: bool, const CLEAR: bool>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
    lean: &Lean,
) {
    let (x, kept) = (&mut room.x, &mut room.fit.kept);
    if HELD {
        let x = channels::<_, 3>(x);
        let (masks, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let kept = channels::<_, 3>(kept);
        partition_of::<S, 3>(simd, work, group, (wf, lean, CLEAR), x, kept, (masks, n));
    } else {
        let x = channels::<_, 4>(x);
        let (masks, n) = gather_in::<S, 4>(simd, (&work.x, &work.mask), group, x);
        let kept = channels::<_, 4>(kept);
        partition_of::<S, 4>(simd, work, group, (wf, lean, false), x, kept, (masks, n));
    }
}

/// [`partition`] of the blocks of `group` in `C` channels, three where they
/// are opaque, or their alpha is held at 0 as `clear` says: their pixels `x`,
/// which of them the image has, `masks`, and how many, `n`; those of a
/// partition's second subset written in `kept`. Where alpha is held at 0,
/// mode 7 in place of modes 1 and 3, its subsets read as mode 2's, three
/// channels of five bits and two of index.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_of<S: Simd, const C: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, lean, clear): (&[f32; 4], &Lean, bool),
    x: &[[F<S>; 16]; C],
    kept: &mut [[F<S>; 16]; C],
    (masks, n): (U<S>, F<S>),
) {
    let held = C == 3;
    let (sum, products) = sums::<S, C>(x);
    let mut ranked = Ranked::load(simd, work, group);
    // Each pixel by the side of the block's mean it lies on along mode 6's
    // axis: `super::sign`.
    let mut axis = [[0f32; LANES]; 4];
    for (lane, &at) in group.iter().enumerate() {
        for k in 0..4 {
            axis[k][lane] = work.axis[usize::from(at)][k];
        }
    }
    let zero = F::splat(simd, 0.0);
    let mut scale = [zero; C];
    for k in 0..C {
        scale[k] = F::splat(simd, wf[k]) * vector(simd, &axis[k]);
    }
    let mut total = zero;
    for k in 0..C {
        total += scale[k] * sum[k];
    }
    let mut upper = U::splat(simd, 0);
    for p in 0..16 {
        let mut at = zero;
        for (x, &scale) in x.iter().zip(&scale) {
            at += x[p] * scale;
        }
        let over = (at * n).simd_gt(total);
        upper |= over.select(U::splat(simd, 1 << p), U::splat(simd, 0));
    }
    upper &= masks;
    let partition = nearest(simd, upper, masks);
    // The partition's second subset, and its sums under its mask.
    let parts: [u32; LANES] = partition.into();
    let mut seconds = [0u32; LANES];
    for lane in 0..LANES {
        seconds[lane] = u32::from(SECOND[(parts[lane] & 63) as usize]);
    }
    let second_mask = U::from_slice(simd, &seconds) & masks;
    for p in 0..16 {
        let has = bit(simd, second_mask, p);
        for (kept, x) in kept.iter_mut().zip(x) {
            kept[p] = pick(has, x[p], zero);
        }
    }
    let (second_sum, second_products) = sums::<S, C>(kept);
    let second_n = second_mask.count_ones().to_float::<F<S>>();
    let mut first_sum = sum;
    let mut first_products = products;
    for c in 0..C {
        first_sum[c] = sum[c] - second_sum[c];
        for d in 0..C {
            first_products[c][d] = products[c][d] - second_products[c][d];
        }
    }
    let first_n = n - second_n;
    let mut w = [zero; C];
    for (w, &weight) in w.iter_mut().zip(wf) {
        *w = F::splat(simd, weight);
    }
    let mean = if held {
        (wf[0] + wf[1] + wf[2]) / 3.0
    } else {
        (wf[0] + wf[1] + wf[2] + wf[3]) / 4.0
    };
    let (curves, kinds) = if clear {
        (&CURVES.three, [false, true, false, false])
    } else if held {
        (&CURVES.two, [true, true, false, false])
    } else {
        (&CURVES.two, [false, false, true, false])
    };
    let mut cost = [zero; 4];
    for (count, sum, products) in [
        (first_n, &first_sum, &first_products),
        (second_n, &second_sum, &second_products),
    ] {
        let s = scatter::<S, C>(count, sum, products);
        let outline = outline::<S, C>(&s, &w, lean.turns);
        let counted = Count::of(count);
        let parts = costs(
            curves,
            counted.n,
            &reading(&outline, &counted, mean),
            mean,
            kinds,
        );
        let some = count.simd_ne(zero);
        for (cost, part) in cost.iter_mut().zip(parts) {
            *cost += pick(some, part, zero);
        }
    }
    let partition_bits = partition << 3;
    if clear {
        ranked.offer(partition_bits | U::splat(simd, 7), cost[1]);
    } else if held {
        ranked.offer(partition_bits | U::splat(simd, 1), cost[0]);
        ranked.offer(partition_bits | U::splat(simd, 3), cost[1]);
    } else {
        ranked.offer(partition_bits | U::splat(simd, 7), cost[2]);
    }
    ranked.store(work, group);
    // Modes 0 and 2, where the effort asks and nothing before them is
    // estimated low: few blocks, each by the per-block path. Not where
    // alpha is held at 0, which they would decode to 255.
    if held && !clear && lean.three {
        for &at in group {
            let at = usize::from(at);
            let kept = work.kept[at];
            if kept.cost[0] < lean.settle_three {
                continue;
            }
            let stats = Stats::of(&texels_at(work, at));
            let xf = [
                floats(simd, &stats.x[0]),
                floats(simd, &stats.x[1]),
                floats(simd, &stats.x[2]),
                floats(simd, &stats.x[3]),
            ];
            let mut best = Best::kept(&kept);
            threes(&stats, &xf, wf, lean, &work.axis[at], &mut best);
            work.kept[at] = best.to_kept();
        }
    }
}

impl Best {
    /// The estimates `kept` as a [`Best`].
    fn kept(kept: &Kept) -> Self {
        let of = |bits: u16| match Choice::from_bits(bits) {
            Some(choice) => choice,
            None => unreachable!("the estimates offer only choices"),
        };
        Self {
            choice: of(kept.choice[0]),
            cost: kept.cost[0],
            next: [
                (of(kept.choice[1]), kept.cost[1]),
                (of(kept.choice[2]), kept.cost[2]),
            ],
        }
    }

    /// These estimates as kept.
    fn to_kept(self) -> Kept {
        Kept {
            choice: [
                self.choice.bits(),
                self.next[0].0.bits(),
                self.next[1].0.bits(),
                0,
            ],
            cost: [self.cost, self.next[0].1, self.next[1].1],
        }
    }
}

/// Fits the planes `group` of `work`, the first `count` of them, all of
/// `N` channels stored as `shape`, a lane a plane: `one::plane` in
/// every lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fit<S: Simd, const N: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u16; LANES],
    count: usize,
    shape: Shape,
    weigh: &Weigh,
    lean: &Lean,
) {
    // Alpha's weight, the same in a block of either kind.
    let alpha_weight = weigh.weights[3];
    let mut jobs = [work.jobs[usize::from(group[0])]; LANES];
    for (lane, job) in jobs.iter_mut().enumerate().take(count) {
        *job = work.jobs[usize::from(group[lane])];
    }
    let Room {
        x,
        keep,
        fit: spare,
    } = room;
    // Each channel's pixels, a lane a plane.
    let x = channels::<_, N>(x);
    for (k, x) in x.iter_mut().enumerate() {
        let mut rows = [&work.x[0][0]; LANES];
        for (row, job) in rows.iter_mut().zip(&jobs) {
            *row = &work.x[usize::from(job.block)][job.channel(k)];
        }
        lanes_in(simd, rows, x);
    }
    let mut present = [0u32; LANES];
    let mut alpha = [0u32; LANES];
    // Each plane's pixels whose alpha is 255 and those whose alpha is 0,
    // where it has alpha and alpha counts, and every plane's.
    let (mut highs, mut lows, mut any) = ([0u32; LANES], [0u32; LANES], 0u16);
    // The P-bits where the shape holds them: 1 under an opaque block's
    // alpha, 0 where every pixel's alpha is 0.
    let mut held_p = [0u32; LANES];
    for (lane, job) in jobs.iter().enumerate() {
        let block = usize::from(job.block);
        held_p[lane] = u32::from(!work.clear[block]);
        present[lane] = u32::from(job.present);
        for k in 0..N {
            alpha[lane] |= u32::from(job.channel(k) == 3) << k;
        }
        let counts = if alpha[lane] != 0 && alpha_weight != 0 {
            job.present
        } else {
            0
        };
        let (high, low) = (
            work.alpha_high[block] & counts,
            work.alpha_low[block] & counts,
        );
        highs[lane] = u32::from(high);
        lows[lane] = u32::from(low);
        any |= high | low;
    }
    let present = U::from_slice(simd, &present);
    let alpha = U::from_slice(simd, &alpha);
    let held_p = U::from_slice(simd, &held_p);
    let (high, low) = (U::from_slice(simd, &highs), U::from_slice(simd, &lows));
    let extremes = Extremes {
        high,
        low,
        other: (present & !(high | low)).simd_ne(U::splat(simd, 0)),
        any,
    };
    let n = present.count_ones().to_float::<F<S>>();
    let unit = weigh.unit();
    let narrow = weigh.sum() <= NARROW_WEIGHT;
    let mut wv = [F::splat(simd, 1.0); N];
    if !unit {
        for (k, wv) in wv.iter_mut().enumerate() {
            let mut w = [0f32; LANES];
            for (w, job) in w.iter_mut().zip(&jobs) {
                let block = usize::from(job.block);
                *w = weigh.at(work.opaque[block]).weights[job.channel(k)] as f32;
            }
            *wv = vector(simd, &w);
        }
    }
    for (p, keep) in keep.iter_mut().enumerate() {
        *keep = bit(simd, present, p);
    }
    // Where every lane's plane fits all sixteen pixels, as a whole block's
    // planes do, selecting the pixels it fits selects every one: those
    // steps are left out, the same numbers. Not where a select is one
    // masked move, as with AVX-512, which a second copy of the steps would
    // cost more than it saves.
    let mut full = selects_cost(simd);
    for job in &jobs {
        full &= job.present == u16::MAX;
    }
    let mut packer = LeanPacker {
        work,
        group: (&jobs, count),
        shape,
        weights: (&wv, unit, narrow),
    };
    kernel::fit_lean::<S, N>(
        simd,
        ((x, keep), full),
        (n, &wv, unit),
        (&extremes, alpha, held_p),
        shape,
        (lean, weigh),
        spare,
        &mut packer,
    );
}

/// Where the lean fit's planes go: each plane's share of its block's bits
/// and its error, put in its choice's in `work` ([`shares`]).
struct LeanPacker<'a, S: Simd, const N: usize> {
    work: &'a mut Work,
    group: (&'a [Job; LANES], usize),
    shape: Shape,
    weights: (&'a [F<S>; N], bool, bool),
}

impl<'f, S: Simd, const N: usize> kernel::Pack<kernel::LeanFits<'f, S, N>>
    for LeanPacker<'_, S, N>
{
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn pack(&mut self, fitted: &kernel::LeanFits<'f, S, N>) {
        let simd = fitted.errors[0].simd;
        shares::<S, N>(
            simd,
            self.work,
            self.group,
            self.shape,
            self.weights,
            fitted.rounded,
            (fitted.indices, fitted.errors),
        );
    }
}

/// Whether a select of sixteen lanes costs more than one masked move at
/// `simd`'s instruction set: everywhere but AVX-512.
#[cfg_attr(not(debug_assertions), inline(always))]
fn selects_cost<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        return false;
    }
    let _ = simd;
    true
}

/// Each plane of `jobs`, its first `count` lanes, put in its block's bits
/// in its choice's slot, its error added to the choice's: its ends as
/// `rounded`, its last `indices` and their `errors` by channel, each
/// channel's weighed by `w` (one total where every weight is 1, `unit`; in
/// 32-bit lanes where the weights allow, `narrow`). The fields go where
/// `one::put` puts them: where the anchor's index has its top bit set,
/// the ends change places and every index turns about, which decodes the
/// same. A plane of no pixel has no ends, its P-bits held as its shape
/// holds them, its indices nothing, and no error.
///
/// Each field is put in its place a lane a plane, as two halves of 64 bits,
/// the places turned from [`PLACES`]; each lane's share and error then go
/// to its block's choice.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn shares<S: Simd, const N: usize>(
    simd: S,
    work: &mut Work,
    (jobs, count): (&[Job; LANES], usize),
    shape: Shape,
    weights: (&[F<S>; N], bool, bool),
    rounded: &kernel::Ends<S, N>,
    (indices, errors): (&[U<S>; 16], &[F<S>; N]),
) {
    let zero = U::splat(simd, 0);
    let mut rows = [u8x16::splat(simd, 0); 16];
    let mut present = [0u32; LANES];
    for ((row, present), job) in rows.iter_mut().zip(&mut present).zip(jobs) {
        let places = &PLACES[usize::from(job.plan) & 1023][usize::from(job.at) % 3];
        *row = u8x16::from_slice(simd, places);
        *present = u32::from(job.present);
    }
    let places = turn(simd, rows);
    let some = U::from_slice(simd, &present).simd_ne(zero);
    let (low, high) = fields(
        simd,
        &places,
        shape,
        (&rounded.stored, &rounded.p),
        indices,
        some,
    );
    let error = by_weight::<S, N>(errors, weights, some);
    let mut lows = [0u64; LANES];
    let mut highs = [0u64; LANES];
    for half in 0..2 {
        low[half].store_slice(&mut lows[8 * half..8 * half + 8]);
        high[half].store_slice(&mut highs[8 * half..8 * half + 8]);
    }
    for (lane, job) in jobs.iter().enumerate().take(count) {
        let (block, slot) = (usize::from(job.block), usize::from(job.slot) & 3);
        work.bits[block][slot] |= u128::from(lows[lane]) | u128::from(highs[lane]) << 64;
        work.error[block][slot] += error[lane];
    }
}

/// The most the weights of a plane's channels may sum to for its error to
/// be weighed in 32-bit lanes ([`by_weight`]): a channel errs by at most
/// `16 * 255^2` over a plane, and 4096 times that is under 2^32. Every
/// preset's weights are within it.
const NARROW_WEIGHT: u32 = 1 << 12;

/// Each lane's error, nothing where not `some`: where every weight is 1
/// (`unit`) its total `errors[0]`, a whole number under 2^23; otherwise its
/// channels' `errors` by their weights `w`: in 32-bit lanes where the
/// weights sum to at most [`NARROW_WEIGHT`] (`narrow`), and a lane at a
/// time in 64 bits past that, which the weights of a metric can take.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn by_weight<S: Simd, const N: usize>(
    errors: &[F<S>; N],
    (w, unit, narrow): (&[F<S>; N], bool, bool),
    some: M<S>,
) -> [u64; LANES] {
    let zero = U::splat(errors[0].simd, 0);
    let mut error = [0u64; LANES];
    if unit {
        let total: [u32; LANES] = some.select(errors[0].to_int::<U<S>>(), zero).into();
        for (error, &total) in error.iter_mut().zip(&total) {
            *error = u64::from(total);
        }
        return error;
    }
    if narrow {
        let mut total = zero;
        for k in 0..N {
            total += some.select(errors[k].to_int::<U<S>>(), zero) * w[k].to_int::<U<S>>();
        }
        let total: [u32; LANES] = total.into();
        for (error, &total) in error.iter_mut().zip(&total) {
            *error = u64::from(total);
        }
        return error;
    }
    for k in 0..N {
        let weight: [u32; LANES] = w[k].to_int::<U<S>>().into();
        let part: [u32; LANES] = some.select(errors[k].to_int::<U<S>>(), zero).into();
        for ((error, &weight), &part) in error.iter_mut().zip(&weight).zip(&part) {
            *error += u64::from(weight) * u64::from(part);
        }
    }
    error
}

#[cfg(test)]
mod tests;
