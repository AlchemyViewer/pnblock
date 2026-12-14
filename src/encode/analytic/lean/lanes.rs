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
//!    and goes no further; the rest are put in two bins, the opaque blocks
//!    whose alpha is held and the others, since the two are estimated as
//!    different choices.
//! 2. **The estimates.** For sixteen blocks of a bin at a time, each
//!    channel's sixteen pixels are turned so that a vector holds one pixel
//!    of every block, and the block's sums, scatter matrix, axes and
//!    estimates are made lane by lane. Blocks that mode 6 does not settle
//!    go into a second bin, and their partition into two is found and
//!    estimated sixteen at a time again.
//! 3. **The fit.** Each choice to fit is cut into its planes, and the
//!    planes are binned by how they are stored: their count of channels,
//!    bits, P-bits and index bits. Each bin's planes are fitted sixteen at
//!    a time, a plane a lane, by the same steps as [`super::plane`], and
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

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, mask32x16, u8x16, u8x64, u32x16, u64x8};

#[cfg(debug_assertions)]
use crate::block::Block;
use crate::block::{Mode, PBits};
use crate::choice::Choice;
use crate::encode::Report;
use crate::encode::solid;
use crate::encode::texels::Texels;
use crate::encode::weigh::Weigh;
use crate::pixels::{Order, Pixels};
use crate::tables;

use super::super::grey_kept;
use super::super::model::Laid;
use super::super::predict::Families;
use super::super::predict::{FITTED, M0, M2, THIRD};
use super::super::quick::WEIGHT_MAGIC;
use super::super::stats::{SECOND, Stats, tied};
use super::{Best, Lean, ROUND, Shape, choice, floats, threes};
use crate::encode::grey::{self, Grey};

/// Blocks a vector's lanes hold.
const LANES: usize = 16;

/// Blocks a batch holds: enough that the bins of a batch fill most of
/// their lanes.
const BATCH: usize = 256;

/// Planes a batch's choices can have: a block whose alpha is held is
/// fitted as one choice, of at most three subsets, and one with alpha as
/// at most three, each of at most two planes; six a block, rounded up to a
/// power of two, which a place is held within by a mask.
const PLANES: usize = (6 * BATCH).next_power_of_two();

type F<S> = f32x16<S>;
type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;
type I<S> = i32x16<S>;

/// A block's estimates as kept between passes: the best choice and the
/// next two, as their bits, and their estimates.
#[derive(Clone, Copy, Debug, Default)]
struct Kept {
    choice: [u16; 3],
    cost: [f32; 3],
}

/// One plane to fit: of which block, from which of its channels, over
/// which of its pixels, and which plane of which choice it is.
#[derive(Clone, Copy, Debug, Default)]
struct Job {
    block: u8,
    /// The plane among its choice's.
    at: u8,
    /// The choice's bits, and whether its alpha is held, as
    /// [`PLANS`] is laid out: twice the bits, and one more where held.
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

/// How a kind of plane is stored, and its count of channels.
#[derive(Clone, Copy, Debug)]
pub(in crate::encode::analytic) struct Kind {
    pub(in crate::encode::analytic) n: u8,
    pub(in crate::encode::analytic) shape: Shape,
}

/// Every kind of plane a choice can have: its count of channels, its bits,
/// its P-bits, whether they are held, and its index bits.
pub(in crate::encode::analytic) static KIND_LIST: [Kind; KINDS] = {
    const fn kind(n: u8, bits: u8, p: PBits, held: bool, index_bits: u8) -> Kind {
        Kind {
            n,
            shape: Shape {
                bits,
                p,
                held,
                index_bits,
            },
        }
    }
    [
        kind(3, 4, PBits::Endpoint, false, 3),
        kind(3, 6, PBits::Subset, false, 3),
        kind(3, 5, PBits::None, false, 2),
        kind(3, 7, PBits::Endpoint, false, 2),
        kind(3, 5, PBits::None, false, 3),
        kind(2, 5, PBits::None, false, 2),
        kind(2, 5, PBits::None, false, 3),
        kind(1, 6, PBits::None, false, 3),
        kind(1, 6, PBits::None, false, 2),
        kind(3, 7, PBits::None, false, 2),
        kind(2, 7, PBits::None, false, 2),
        kind(1, 8, PBits::None, false, 2),
        kind(3, 7, PBits::Endpoint, true, 4),
        kind(4, 7, PBits::Endpoint, false, 4),
        kind(3, 5, PBits::Endpoint, true, 2),
        kind(4, 5, PBits::Endpoint, false, 2),
    ]
};

/// How many kinds of plane there are.
pub(in crate::encode::analytic) const KINDS: usize = 16;

/// The kind of a plane of `n` channels stored as `shape`.
const fn kind_of(n: usize, shape: &Shape) -> u8 {
    let mut kind = 0;
    while kind < KINDS {
        let k = &KIND_LIST[kind];
        let s = &k.shape;
        if k.n as usize == n
            && s.bits == shape.bits
            && s.p as u8 == shape.p as u8
            && s.held == shape.held
            && s.index_bits == shape.index_bits
        {
            return kind as u8;
        }
        kind += 1;
    }
    panic!("every plane is of a kind listed");
}

/// One plane of a choice: which subset and slots of the block it fills,
/// from which of the block's channels, over which pixels, of which kind.
#[derive(Clone, Copy, Debug)]
pub(in crate::encode::analytic) struct Spec {
    subset: u8,
    /// The plane's channels: the block's channel each is, and the slot of
    /// the endpoints each goes in, `count` of them.
    pub(in crate::encode::analytic) channels: [u8; 4],
    slots: [usize; 4],
    pub(in crate::encode::analytic) count: u8,
    pub(in crate::encode::analytic) kind: u8,
    pub(in crate::encode::analytic) mask: u16,
    pub(in crate::encode::analytic) anchor: u8,
    secondary: bool,
    /// Where the plane's fields go in the block's 128 bits: each channel's
    /// two ends, the two ends' P-bits, and its first index; each pixel's
    /// index follows those before it, an anchor's a bit short.
    pub(in crate::encode::analytic) ends: [[u8; 2]; 4],
    pub(in crate::encode::analytic) p_at: [u8; 2],
    pub(in crate::encode::analytic) index_at: u8,
    /// The pixels that are their subset's anchor, in the choice's
    /// partition.
    pub(in crate::encode::analytic) anchors: u16,
}

/// The planes of a choice, as [`super::subsets`] and [`super::dual`] fit
/// them, in their order, and the block's bits that are no plane's: its
/// mode, partition, rotation and index selection, and alpha held at 255.
#[derive(Clone, Copy, Debug)]
pub(in crate::encode::analytic) struct Plan {
    pub(in crate::encode::analytic) specs: [Spec; 3],
    pub(in crate::encode::analytic) count: u8,
    pub(in crate::encode::analytic) header: u128,
}

/// The planes of every choice, by its bits, with its alpha free and held.
pub(in crate::encode::analytic) static PLANS: [[Plan; 2]; 512] = {
    let none = Plan {
        specs: [SPEC; 3],
        count: 0,
        header: 0,
    };
    let mut plans = [[none; 2]; 512];
    let mut bits = 0;
    while bits < 512 {
        if let Some(choice) = Choice::from_bits(bits as u16) {
            plans[bits][0] = plan(choice, false);
            plans[bits][1] = plan(choice, true);
        }
        bits += 1;
    }
    plans
};

/// A plane of nothing, to fill a plan's places past its last.
const SPEC: Spec = Spec {
    subset: 0,
    channels: [0; 4],
    slots: [0; 4],
    count: 0,
    kind: 0,
    mask: 0,
    anchor: 0,
    secondary: false,
    ends: [[0; 2]; 4],
    p_at: [0; 2],
    index_at: 0,
    anchors: 0,
};

/// The planes of `choice`, `held` where its alpha is held at 255 (only a
/// mode that stores alpha has it held), in the order the per-block fit
/// takes them, each with the places of its fields, and the block's other
/// bits.
const fn plan(choice: Choice, held: bool) -> Plan {
    let mut plan = planes(choice, held);
    let mode = choice.mode();
    let m = mode.info();
    let at = mode.layout();
    let held = held && m.alpha_bits != 0;
    // The pixels that are their own subset's anchors.
    let partition = choice.partition();
    let anchors = tables::anchors(m.subsets, partition);
    let subsets = tables::partition(m.subsets, partition);
    let mut anchor_mask = 0u16;
    let mut subset = 0;
    while subset < 3 {
        let pixel = anchors[subset] as usize;
        if subsets[pixel] as usize == subset {
            anchor_mask |= 1 << pixel;
        }
        subset += 1;
    }
    let mut index = 0;
    while index < plan.count as usize {
        let spec = &mut plan.specs[index];
        let subset = spec.subset as usize;
        let mut k = 0;
        while k < spec.count as usize {
            let channel = spec.slots[k];
            spec.ends[k] = [
                at.endpoint(m, channel, 2 * subset),
                at.endpoint(m, channel, 2 * subset + 1),
            ];
            k += 1;
        }
        if m.endpoint_p_bits + m.shared_p_bits != 0 {
            spec.p_at = [
                at.p_bits + m.p_bit_of(2 * subset) as u8,
                at.p_bits + m.p_bit_of(2 * subset + 1) as u8,
            ];
        }
        spec.index_at = if spec.secondary {
            at.indices + 16 * m.index_bits - m.subsets
        } else {
            at.indices
        };
        spec.anchors = anchor_mask;
        index += 1;
    }
    // The block's own fields, and alpha held at 255 where no plane holds
    // it: the greatest value stored, which widens to 255.
    let mut header = 1u128 << mode.number();
    if m.partition_bits != 0 {
        header |= (partition as u128) << at.partition;
    }
    if m.rotation_bits != 0 {
        header |= (choice.rotation() as u128) << at.rotation;
    }
    if m.index_selection_bits != 0 && choice.index_selector() {
        header |= 1 << at.index_selection;
    }
    if held {
        if m.index_bits2 == 0 {
            let most = (1u128 << m.alpha_bits) - 1;
            let mut end = 0;
            while end < 2 * m.subsets as usize {
                header |= most << at.endpoint(m, 3, end);
                end += 1;
            }
        } else {
            let rotation = choice.rotation() as usize;
            let (channel, bits) = if rotation == 0 {
                (3, m.alpha_bits)
            } else {
                (rotation - 1, m.color_bits)
            };
            let most = (1u128 << bits) - 1;
            header |= most << at.endpoint(m, channel, 0);
            header |= most << at.endpoint(m, channel, 1);
        }
    }
    plan.header = header;
    plan
}

/// The planes of `choice`, `held` where its alpha is held at 255, in the
/// order the per-block fit takes them: which subset and slots each fills,
/// from which channels, over which pixels.
const fn planes(choice: Choice, held: bool) -> Plan {
    let mode = choice.mode();
    let m = mode.info();
    let held = held && m.alpha_bits != 0;
    let mut plan = Plan {
        specs: [SPEC; 3],
        count: 0,
        header: 0,
    };
    if m.index_bits2 == 0 {
        let partition = choice.partition();
        let shape = Shape {
            bits: m.color_bits,
            p: mode.p_bits(),
            held,
            index_bits: m.index_bits,
        };
        let masks = match m.subsets {
            1 => [u16::MAX, 0, 0],
            2 => {
                let second = SECOND[(partition & 63) as usize];
                [!second, second, 0]
            }
            _ => {
                let [one, two] = THIRD[(partition & 63) as usize];
                [!(one | two), one, two]
            }
        };
        let anchors = tables::anchors(m.subsets, partition);
        let colours = m.alpha_bits == 0 || held;
        let count = if colours { 3 } else { 4 };
        let kind = kind_of(count, &shape);
        let mut subset = 0;
        while subset < m.subsets as usize {
            plan.specs[subset] = Spec {
                subset: (subset % 3) as u8,
                channels: [0, 1, 2, 3],
                slots: [0, 1, 2, 3],
                count: count as u8,
                kind,
                mask: masks[subset],
                anchor: anchors[subset % 3] & 15,
                ..SPEC
            };
            subset += 1;
        }
        plan.count = m.subsets;
        return plan;
    }
    let rotation = choice.rotation() as usize;
    let mut source = [0u8, 1, 2, 3];
    if rotation != 0 {
        source[3] = (rotation - 1) as u8;
        source[rotation - 1] = 3;
    }
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let (narrow, wide) = (m.index_bits, m.index_bits2);
    let swapped = choice.index_selector();
    let colour_shape = Shape {
        bits: m.color_bits,
        p: PBits::None,
        held: false,
        index_bits: if swapped { wide } else { narrow },
    };
    let lone_shape = Shape {
        bits: m.alpha_bits,
        p: PBits::None,
        held: false,
        index_bits: if swapped { narrow } else { wide },
    };
    let mut colour = Spec {
        subset: 0,
        channels: [source[0], source[1], source[2], 0],
        slots: [0, 1, 2, 0],
        count: 3,
        kind: kind_of(3, &colour_shape),
        mask: u16::MAX,
        anchor: 0,
        secondary: swapped,
        ..SPEC
    };
    if held && alpha != 3 {
        let slots: [usize; 2] = match alpha {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        colour.channels = [source[slots[0]], source[slots[1]], 0, 0];
        colour.slots = [slots[0], slots[1], 0, 0];
        colour.count = 2;
        colour.kind = kind_of(2, &colour_shape);
    }
    plan.specs[0] = colour;
    plan.count = 1;
    if !(held && alpha == 3) {
        plan.specs[1] = Spec {
            subset: 0,
            channels: [source[3], 0, 0, 0],
            slots: [3, 0, 0, 0],
            count: 1,
            kind: kind_of(1, &lone_shape),
            mask: u16::MAX,
            anchor: 0,
            secondary: !swapped,
            ..SPEC
        };
        plan.count = 2;
    }
    plan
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
    /// Whether each block's alpha is held, and whether at 0 (every pixel's
    /// alpha 0) in place of 255 (opaque).
    held: [bool; BATCH],
    clear: [bool; BATCH],
    /// Each block's colours equal to another on every pixel
    /// ([`Moments::tied`](super::super::stats::Moments::tied)).
    tied: [u8; BATCH],
    /// Each block's estimates.
    kept: [Kept; BATCH],
    /// Each block's axis in mode 6's channels.
    axis: [[f32; 4]; BATCH],
    /// How many choices each block is fitted as.
    choices: [u8; BATCH],
    /// The planes of every block's choices, in the order of the blocks.
    jobs: [Job; PLANES],
    /// The kind of each plane.
    kinds: [u8; PLANES],
    /// Each plane's fields as fitted, in their places in the block's bits:
    /// the low 64 and the high 64.
    low: [u64; PLANES],
    high: [u64; PLANES],
    /// Each plane's error.
    errors: [u64; PLANES],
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
            held: [false; BATCH],
            clear: [false; BATCH],
            tied: [0; BATCH],
            kept: [Kept {
                choice: [0; 3],
                cost: [0.0; 3],
            }; BATCH],
            axis: [[0.0; 4]; BATCH],
            choices: [0; BATCH],
            jobs: [Job {
                block: 0,
                at: 0,
                plan: 0,
                channels: 0,
                present: 0,
            }; PLANES],
            kinds: [0; PLANES],
            low: [0; PLANES],
            high: [0; PLANES],
            errors: [0; PLANES],
            order: [0; PLANES],
        }
    }
}

/// Encodes the image `pixels` into `blocks`, `across` a row, as the
/// per-block path does, with blocks in the lanes of `simd`'s vectors.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn encode_in<S: Simd>(
    simd: S,
    work: &mut Work,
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
        batch(simd, work, pixels, chunk, place, weigh, lean, &mut report);
        start += chunk.len();
    }
    report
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
    work: &mut Work,
    pixels: &Pixels<'_>,
    out: &mut [[u8; 16]],
    place: Place,
    weigh: &Weigh,
    lean: &Lean,
    report: &mut Report,
) {
    let weights = &weigh.weights;
    let count = out.len();
    let mut held = [0u8; BATCH];
    let mut free = [0u8; BATCH];
    let mut clear = [0u8; BATCH];
    let (mut held_count, mut clear_count, mut free_count) = (0, 0, 0);
    for (at, bytes) in out.iter_mut().enumerate() {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        let (mask, solid) = load(simd, pixels, left, top, &mut work.x[at]);
        work.mask[at] = mask;
        work.ruled[at] = true;
        work.grey[at] = u64::MAX;
        if let Some(color) = solid {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let planes = [
            u8x16::from_slice(simd, &work.x[at][0]),
            u8x16::from_slice(simd, &work.x[at][1]),
            u8x16::from_slice(simd, &work.x[at][2]),
            u8x16::from_slice(simd, &work.x[at][3]),
        ];
        // Opaque, or every pixel's alpha 0, as the pixels the image has
        // say; where alpha counts, it is held.
        let alpha = planes[3];
        let opaque = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 | !mask == u16::MAX;
        let nothing = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16 | !mask == u16::MAX;
        if let Some(grey) = Grey::of_planes(simd, &planes, mask) {
            let coded = grey::code(simd, &grey, &weigh.at(opaque).weights);
            *bytes = coded.bytes;
            if coded.error == 0 {
                report.count(Mode::ALL[6], mask.count_ones(), 0);
                continue;
            }
            if let Some(block) = grey::two(&grey) {
                *bytes = block.bytes();
                report.count(Mode::ALL[3], mask.count_ones(), 0);
                continue;
            }
            if coded.near && lean.near {
                report.count(Mode::ALL[6], mask.count_ones(), coded.error);
                continue;
            }
            work.grey[at] = coded.error;
        }
        work.ruled[at] = false;
        let is_held = opaque && weights[3] != 0;
        let is_clear = !is_held && nothing && weights[3] != 0;
        work.held[at] = is_held || is_clear;
        work.clear[at] = is_clear;
        // No closure over vectors: it would be built without the caller's
        // instruction set.
        let lacking = !mask;
        let red_green = planes[0].simd_eq(planes[1]).to_bitmask() as u16 | lacking == u16::MAX;
        let red_blue = planes[0].simd_eq(planes[2]).to_bitmask() as u16 | lacking == u16::MAX;
        let green_blue = planes[1].simd_eq(planes[2]).to_bitmask() as u16 | lacking == u16::MAX;
        work.tied[at] = tied(red_green, red_blue, green_blue);
        if is_held {
            held[held_count] = at as u8;
            held_count += 1;
        } else if is_clear {
            clear[clear_count] = at as u8;
            clear_count += 1;
        } else {
            free[free_count] = at as u8;
            free_count += 1;
        }
    }
    // In the uniform metric's units, which the estimates' thresholds are
    // in: of the opaque blocks, and of the others.
    let (held_wf, wf) = (weigh.at(true).floats(), weigh.at(false).floats());

    // The estimates, then the partitions of the blocks they leave open.
    let mut open = [0u8; BATCH];
    let mut open_count = 0;
    for group in held[..held_count].chunks(LANES) {
        let settled = estimate::<S, true, false>(simd, work, group, &held_wf, lean);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                open[open_count] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        partition::<S, true, false>(simd, work, group, &held_wf, lean);
    }
    open_count = 0;
    for group in clear[..clear_count].chunks(LANES) {
        let settled = estimate::<S, true, true>(simd, work, group, &wf, lean);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                open[open_count] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        partition::<S, true, true>(simd, work, group, &wf, lean);
    }
    open_count = 0;
    for group in free[..free_count].chunks(LANES) {
        let settled = estimate::<S, false, false>(simd, work, group, &wf, lean);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                open[open_count] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        partition::<S, false, false>(simd, work, group, &wf, lean);
    }

    // The planes of each choice to fit, counted by kind.
    let mut jobs = 0;
    let mut kinds = [0usize; KINDS + 1];
    for at in 0..count {
        if work.ruled[at] {
            continue;
        }
        let kept = &work.kept[at];
        let block_held = work.held[at];
        let mut choices = 1;
        // A block whose alpha is held at 0 is checked as one with alpha.
        if !block_held || work.clear[at] {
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
            && block_held
            && !work.clear[at]
            && work.grey[at] == u64::MAX
            && choices < 3
            && !work.kept[at].choice[..choices].contains(&six)
        {
            work.kept[at].choice[choices] = six;
            choices += 1;
        }
        let kept = &work.kept[at];
        work.choices[at] = choices as u8;
        let mask = work.mask[at];
        for &bits in &kept.choice[..choices] {
            let plan = (bits & 511) << 1 | u16::from(block_held);
            let layout = &LAYOUTS[usize::from(plan)];
            for index in 0..usize::from(layout.count) % 4 {
                work.jobs[jobs & (PLANES - 1)] = Job {
                    block: at as u8,
                    at: index as u8,
                    plan,
                    channels: layout.channels[index],
                    present: layout.masks[index] & mask,
                };
                let kind = layout.kinds[index];
                work.kinds[jobs & (PLANES - 1)] = kind;
                kinds[usize::from(kind) % KINDS + 1] += 1;
                jobs += 1;
            }
        }
    }
    debug_assert!(jobs <= PLANES, "at most six planes a block");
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
                1 => fit::<S, 1>(simd, work, &group, end - at, shape, weigh, lean),
                2 => fit::<S, 2>(simd, work, &group, end - at, shape, weigh, lean),
                3 => fit::<S, 3>(simd, work, &group, end - at, shape, weigh, lean),
                _ => fit::<S, 4>(simd, work, &group, end - at, shape, weigh, lean),
            }
            at = end;
        }
    }

    // The blocks: of each one's choices, the first of the least error, its
    // planes' bits and its own.
    let mut job = 0;
    for (at, bytes) in out.iter_mut().enumerate() {
        let mask = work.mask[at];
        if work.ruled[at] {
            continue;
        }
        let kept = &work.kept[at];
        let block_held = u16::from(work.held[at]);
        let (mut best, mut best_error, mut best_job) = (0, u64::MAX, job);
        for (slot, &bits) in kept.choice[..usize::from(work.choices[at])]
            .iter()
            .enumerate()
        {
            let count = usize::from(LAYOUTS[usize::from((bits & 511) << 1 | block_held)].count);
            let mut error = 0;
            for &plane in &work.errors[job..job + count] {
                error += plane;
            }
            if error < best_error {
                (best, best_error, best_job) = (slot, error, job);
            }
            job += count;
        }
        let bits = kept.choice[best];
        let layout = &LAYOUTS[usize::from((bits & 511) << 1 | block_held)];
        // Alpha held at 0 sets none of the block's bits: the header of the
        // choice with alpha free, the same fields but alpha's.
        let mut packed = if work.clear[at] {
            LAYOUTS[usize::from((bits & 511) << 1)].header
        } else {
            layout.header
        };
        for plane in best_job..best_job + usize::from(layout.count) {
            packed |= u128::from(work.low[plane]) | u128::from(work.high[plane]) << 64;
        }
        let packed = packed.to_le_bytes();
        #[cfg(debug_assertions)]
        check(
            work,
            at,
            &packed,
            best_error,
            &weigh.at(opaque_at(work, at)).weights,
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

/// Whether the `at`th block's pixels are all opaque where alpha counts:
/// held, and not at 0. What its weights are an opaque block's by.
#[cfg_attr(not(debug_assertions), inline(always))]
fn opaque_at(work: &Work, at: usize) -> bool {
    work.held[at] && !work.clear[at]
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
        crate::encode::fit::pack(&texels, &block, weights),
        (*packed, error),
        "the fit's account against the decoder's"
    );
}

/// The block whose top left pixel is `left` across and `top` down in
/// `pixels`, its channels as planes in `x`, the pixels the image lacks at
/// nothing: which pixels the image has, and the block's one colour where
/// it has one.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn load<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    left: usize,
    top: usize,
    x: &mut [[u8; 16]; 4],
) -> (u16, Option<[u8; 4]>) {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    // A whole block of RGBA, as most are: four rows of sixteen bytes.
    if pixels.order == Order::Rgba && left + 4 <= width && top + 4 <= height {
        // The rows held in vectors, as read: a block's bytes that went
        // through memory again would be read back across the stores that
        // put them there, which waits.
        let mut rows = [u8x16::splat(simd, 0); 4];
        for (y, row) in rows.iter_mut().enumerate() {
            let from = (top + y) * pixels.stride + 4 * left;
            *row = u8x16::from_slice(simd, &pixels.data[from..from + 16]);
        }
        let at = top * pixels.stride + 4 * left;
        let first = [
            pixels.data[at],
            pixels.data[at + 1],
            pixels.data[at + 2],
            pixels.data[at + 3],
        ];
        let every: u8x16<S> = simd.splat_u32x4(u32::from_le_bytes(first)).bitcast();
        let mut solid = true;
        for row in rows {
            solid &= row.simd_eq(every).all_true();
        }
        if solid {
            return (u16::MAX, Some(first));
        }
        // The channels apart: the even bytes of each two rows and the odd,
        // twice over.
        let red_blue = [
            simd.unzip_low_u8x16(rows[0], rows[1]),
            simd.unzip_low_u8x16(rows[2], rows[3]),
        ];
        let green_alpha = [
            simd.unzip_high_u8x16(rows[0], rows[1]),
            simd.unzip_high_u8x16(rows[2], rows[3]),
        ];
        let planes = [
            simd.unzip_low_u8x16(red_blue[0], red_blue[1]),
            simd.unzip_low_u8x16(green_alpha[0], green_alpha[1]),
            simd.unzip_high_u8x16(red_blue[0], red_blue[1]),
            simd.unzip_high_u8x16(green_alpha[0], green_alpha[1]),
        ];
        for (plane, x) in planes.iter().zip(x.iter_mut()) {
            plane.store_slice(x);
        }
        return (u16::MAX, None);
    }
    // A whole block of RGB: its rows spread to RGBA, and then as RGBA's.
    if pixels.order == Order::Rgb && left + 4 <= width && top + 4 <= height {
        let at = top * pixels.stride + 3 * left;
        let first = [
            pixels.data[at],
            pixels.data[at + 1],
            pixels.data[at + 2],
            255,
        ];
        let rows = crate::encode::texels::rgb_rows(simd, pixels, left, top);
        return whole_rows(simd, &rows, first, x);
    }
    let texels = Texels::cut(pixels, left, top);
    if let Some(color) = texels.solid() {
        return (texels.mask, Some(color));
    }
    let Ok(rgba) = <&[u8; 64]>::try_from(texels.rgba.as_flattened()) else {
        unreachable!("sixteen pixels of four bytes");
    };
    let planes = u8x16::load_four_interleaved(simd, rgba);
    for (plane, x) in planes.iter().zip(x.iter_mut()) {
        plane.store_slice(x);
    }
    (texels.mask, None)
}

/// A whole block's four rows of RGBA `rows`, whose first pixel is
/// `first`, as [`load`] takes a whole block of RGBA: its channels as planes
/// in `x`, and its one colour where it has one.
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole_rows<S: Simd>(
    simd: S,
    rows: &[u8x16<S>; 4],
    first: [u8; 4],
    x: &mut [[u8; 16]; 4],
) -> (u16, Option<[u8; 4]>) {
    let every: u8x16<S> = simd.splat_u32x4(u32::from_le_bytes(first)).bitcast();
    let mut solid = true;
    for &row in rows {
        solid &= row.simd_eq(every).all_true();
    }
    if solid {
        return (u16::MAX, Some(first));
    }
    let red_blue = [
        simd.unzip_low_u8x16(rows[0], rows[1]),
        simd.unzip_low_u8x16(rows[2], rows[3]),
    ];
    let green_alpha = [
        simd.unzip_high_u8x16(rows[0], rows[1]),
        simd.unzip_high_u8x16(rows[2], rows[3]),
    ];
    let planes = [
        simd.unzip_low_u8x16(red_blue[0], red_blue[1]),
        simd.unzip_low_u8x16(green_alpha[0], green_alpha[1]),
        simd.unzip_high_u8x16(red_blue[0], red_blue[1]),
        simd.unzip_high_u8x16(green_alpha[0], green_alpha[1]),
    ];
    for (plane, x) in planes.iter().zip(x.iter_mut()) {
        plane.store_slice(x);
    }
    (u16::MAX, None)
}

/// The pixels of the `at`th block.
fn texels_at(work: &Work, at: usize) -> Texels {
    let mut texels = Texels {
        rgba: [[0; 4]; 16],
        mask: work.mask[at],
    };
    for (pixel, rgba) in texels.rgba.iter_mut().enumerate() {
        for (channel, value) in rgba.iter_mut().enumerate() {
            *value = work.x[at][channel][pixel];
        }
    }
    texels
}

/// Sixteen rows of sixteen bytes turned: the `p`th of the result holds the
/// `p`th byte of each row, in the rows' order. Four rounds, each zipping
/// every row with the one eight on, which turns the place of a byte, as
/// eight bits of row and column, one bit to the left.
#[cfg_attr(not(debug_assertions), inline(always))]
fn turn<S: Simd>(simd: S, rows: [u8x16<S>; 16]) -> [u8x16<S>; 16] {
    let mut a = rows;
    for _ in 0..4 {
        let mut b = a;
        for k in 0..8 {
            b[2 * k] = simd.zip_low_u8x16(a[k], a[k + 8]);
            b[2 * k + 1] = simd.zip_high_u8x16(a[k], a[k + 8]);
        }
        a = b;
    }
    a
}

/// The sixteen bytes of each of `rows`, one row a lane, as a vector a byte.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn lanes<S: Simd>(simd: S, rows: [&[u8; 16]; 16]) -> [F<S>; 16] {
    let mut loaded = [u8x16::splat(simd, 0); 16];
    for (loaded, row) in loaded.iter_mut().zip(rows) {
        *loaded = u8x16::from_slice(simd, row);
    }
    let turned = turn(simd, loaded);
    let mut out = [F::splat(simd, 0.0); 16];
    for (out, bytes) in out.iter_mut().zip(turned) {
        *out = super::floats_of(bytes);
    }
    out
}

/// A lane for each of `values`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn vector<S: Simd>(simd: S, values: &[f32; LANES]) -> F<S> {
    F::from_slice(simd, values)
}

/// Each lane's bit `bit` of `bits` set, as a mask.
#[cfg_attr(not(debug_assertions), inline(always))]
fn bit<S: Simd>(simd: S, bits: U<S>, bit: usize) -> M<S> {
    (bits & U::splat(simd, 1 << bit)).simd_ne(U::splat(simd, 0))
}

/// `a` where `take`, `b` otherwise.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pick<S: Simd>(take: M<S>, a: F<S>, b: F<S>) -> F<S> {
    take.select(a, b)
}

/// The sixteen blocks of `group` (the first repeated past its end), as a
/// vector a pixel of each of the first `C` channels, and each block's
/// pixels as a mask and as their count.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn gather<S: Simd, const C: usize>(
    simd: S,
    work: &Work,
    group: &[u8],
) -> ([[F<S>; 16]; C], U<S>, F<S>) {
    let mut ids = [group[0]; LANES];
    ids[..group.len()].copy_from_slice(group);
    let mut x = [[F::splat(simd, 0.0); 16]; C];
    for (channel, x) in x.iter_mut().enumerate() {
        let mut rows = [&work.x[0][0]; LANES];
        for (row, &at) in rows.iter_mut().zip(&ids) {
            *row = &work.x[usize::from(at)][channel];
        }
        *x = lanes(simd, rows);
    }
    let mut masks = [0u32; LANES];
    let mut counts = [0f32; LANES];
    for lane in 0..LANES {
        let mask = work.mask[usize::from(ids[lane])];
        masks[lane] = u32::from(mask);
        counts[lane] = mask.count_ones() as f32;
    }
    (x, U::from_slice(simd, &masks), vector(simd, &counts))
}

/// The sums of `x`'s channels over its pixels, and of the products of
/// each two: whole numbers, exact in any order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn sums<S: Simd, const C: usize>(x: &[[F<S>; 16]; C]) -> ([F<S>; C], [[F<S>; C]; C]) {
    let simd = x[0][0].simd;
    let mut sum = [F::splat(simd, 0.0); C];
    let mut products = [[F::splat(simd, 0.0); C]; C];
    for c in 0..C {
        let mut total = x[c][0];
        for &x in &x[c][1..] {
            total += x;
        }
        sum[c] = total;
        for d in c..C {
            let mut total = x[c][0] * x[d][0];
            for p in 1..16 {
                total += x[c][p] * x[d][p];
            }
            products[c][d] = total;
            products[d][c] = total;
        }
    }
    (sum, products)
}

/// The scatter matrix times the count `n` of pixels whose sums are `sum`
/// and `products`: whole numbers under 2^24, exact.
#[cfg_attr(not(debug_assertions), inline(always))]
fn scatter<S: Simd, const C: usize>(
    n: F<S>,
    sum: &[F<S>; C],
    products: &[[F<S>; C]; C],
) -> [[F<S>; C]; C] {
    let mut s = *products;
    for c in 0..C {
        for d in 0..C {
            s[c][d] = n * products[c][d] - sum[c] * sum[d];
        }
    }
    s
}

/// The part of the matrix `s` in `channels`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn part<S: Simd, const C: usize, const N: usize>(
    s: &[[F<S>; C]; C],
    channels: [usize; N],
) -> [[F<S>; N]; N] {
    let mut out = [[s[0][0]; N]; N];
    for i in 0..N {
        for j in 0..N {
            out[i][j] = s[channels[i] % C][channels[j] % C];
        }
    }
    out
}

/// The weights `wf` of `channels`, a lane each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn weighed<S: Simd, const N: usize>(simd: S, wf: &[f32; 4], channels: [usize; N]) -> [F<S>; N] {
    let mut w = [F::splat(simd, 0.0); N];
    for (w, &channel) in w.iter_mut().zip(&channels) {
        *w = F::splat(simd, wf[channel & 3]);
    }
    w
}

/// A plane's scatter matrix in outline, a lane a plane: [`super::Outline`].
#[derive(Clone, Copy)]
struct Outline<S: Simd> {
    trace: F<S>,
    l1: F<S>,
    axis: [F<S>; 4],
}

/// The matrix `m` times the vector `v`, each of its entries first by its
/// weight `w`, in the order [`super::outline_in`] takes them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn times<S: Simd, const N: usize>(m: &[[F<S>; N]; N], w: &[F<S>; N], v: &[F<S>; N]) -> [F<S>; N] {
    let mut scaled = *v;
    for k in 0..N {
        scaled[k] = w[k] * v[k];
    }
    let mut out = *v;
    for i in 0..N {
        let mut total = m[i][0] * scaled[0];
        for k in 1..N {
            total += m[i][k] * scaled[k];
        }
        out[i] = total;
    }
    out
}

/// [`super::outline_in`] of the matrix `s` of `N` channels, weighed by
/// `w`, a lane a plane: the same operations on each lane's numbers.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn outline<S: Simd, const N: usize>(s: &[[F<S>; N]; N], w: &[F<S>; N], turns: u8) -> Outline<S> {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    let one = F::splat(simd, 1.0);
    if N == 1 {
        let trace = w[0] * s[0][0];
        let some = trace.simd_gt(zero);
        let trace = pick(some, trace, zero);
        return Outline {
            trace,
            l1: trace,
            axis: [one, zero, zero, zero],
        };
    }
    if N == 2 {
        let (a, e) = (w[0] * s[0][0], w[1] * s[1][1]);
        let trace = a + e;
        let some = trace.simd_gt(zero);
        let half = F::splat(simd, 0.5) * (a - e);
        let root = (half * half + w[0] * w[1] * s[0][1] * s[0][1]).sqrt();
        let sum = F::splat(simd, 0.5) * trace + root;
        let l1 = pick(sum.simd_lt(trace), sum, trace);
        let (x, y) = (s[0][1] * w[1], l1 - a);
        let alone = x.simd_eq(zero) & y.simd_le(zero);
        return Outline {
            trace: pick(some, trace, zero),
            l1: pick(some, l1, zero),
            axis: [pick(alone, one, x), pick(alone, zero, y), zero, zero],
        };
    }
    let mut trace = zero;
    // The channel to begin from, as a mask a channel.
    let mut first = [M::from_bitmask(simd, 0); N];
    first[0] = M::from_bitmask(simd, 0xFFFF);
    let mut most = F::splat(simd, -1.0);
    for i in 0..N {
        trace += w[i] * s[i][i];
        let mut total = w[0] * s[i][0].abs();
        for k in 1..N {
            total += w[k] * s[i][k].abs();
        }
        let total = w[i] * total;
        let more = total.simd_gt(most);
        most = pick(more, total, most);
        for (k, first) in first.iter_mut().enumerate() {
            *first = if k == i {
                *first | more
            } else {
                *first & !more
            };
        }
    }
    let none = trace.simd_le(zero);
    let scale = one / trace;
    let mut m = *s;
    for row in &mut m {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut vector = [zero; N];
    for i in 0..N {
        let mut entry = m[i][0];
        for k in 1..N {
            entry = pick(first[k], m[i][k], entry);
        }
        vector[i] = entry;
    }
    let mut next = times(&m, w, &vector);
    for _ in 1..turns {
        vector = next;
        next = times(&m, w, &vector);
    }
    let (mut over, mut under) = (zero, zero);
    for k in 0..N {
        over += w[k] * vector[k] * next[k];
        under += w[k] * vector[k] * vector[k];
    }
    let estimate = trace * (over / under);
    let l1 = pick(
        under.simd_gt(zero),
        pick(estimate.simd_lt(trace), estimate, trace),
        zero,
    );
    let mut axis = [zero; 4];
    for k in 0..N {
        axis[k] = pick(none, zero, next[k]);
    }
    Outline {
        trace: pick(none, zero, trace),
        l1: pick(none, zero, l1),
        axis,
    }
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

/// What the model reads of a plane, a lane a plane: what no line reaches
/// over the count, and the entry of the curves its spread is at and how
/// far along: [`super::reading`].
#[derive(Clone, Copy)]
struct Reading<S: Simd> {
    line: F<S>,
    knot: U<S>,
    along: F<S>,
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

/// Four kinds' curves laid out a kind at a time, for a vector of planes to
/// read: each kind's cost at every entry and the step from it to the next,
/// padded to 32 entries, and its line's factor, the numbers [`Laid`] holds.
struct Columns {
    at: [[f32; 32]; 4],
    step: [[f32; 32]; 4],
    line: [f32; 4],
}

/// The curves of `laid` laid out a kind at a time.
const fn columns(laid: &Laid) -> Columns {
    let mut columns = Columns {
        at: [[0.0; 32]; 4],
        step: [[0.0; 32]; 4],
        line: *laid.lines(),
    };
    let mut kind = 0;
    while kind < 4 {
        let mut knot = 0;
        while knot < 32 {
            let [at, step] = laid.entry(knot, kind);
            columns.at[kind][knot] = at;
            columns.step[kind][knot] = step;
            knot += 1;
        }
        kind += 1;
    }
    columns
}

/// The families of curves the estimates read, a kind at a time: those
/// [`Families`] lays out of the model's curves.
struct Curves {
    six: Columns,
    colour: Columns,
    paired: Columns,
    lone: Columns,
    two: Columns,
    three: Columns,
}

/// The model's curves the estimates read, laid out once, a kind at a time.
static CURVES: Curves = {
    let families = Families::of(&FITTED);
    Curves {
        six: columns(&families.six),
        colour: columns(&families.colour),
        paired: columns(&families.paired),
        lone: columns(&families.lone),
        two: columns(&families.two),
        three: columns(&Laid::of(&FITTED, [M0, M2, M0, M2])),
    }
};

/// The entries of `column` the bytes `indices` pick out, a lane each.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn entries<S: Simd>(simd: S, column: &[f32; 32], indices: u8x64<S>) -> F<S> {
    let low = F::from_slice(simd, &column[..16]).bitcast::<u8x64<S>>();
    let high = F::from_slice(simd, &column[16..]).bitcast::<u8x64<S>>();
    simd.concat_swizzle_dyn_u8x64(low, high, indices).bitcast()
}

/// Each kind's cost of the planes `reading` read, of `count` pixels and
/// their channels' mean weight `mean`, for the kinds `kinds` asks for and
/// nothing for the rest: [`Laid::costs`] a lane a plane, each lane's entry
/// picked out of `curves` by its bytes, the same operations in the same
/// order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn costs<S: Simd>(
    curves: &Columns,
    count: &Count<S>,
    reading: &Reading<S>,
    mean: f32,
    kinds: [bool; 4],
) -> [F<S>; 4] {
    let simd = count.n.simd;
    // The bytes of each lane's entry: four from four times its place.
    let first = (reading.knot & U::splat(simd, 31)) << 2;
    let bytes = first | (first << 8) | (first << 16) | (first << 24);
    let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
    let mut costs = [F::splat(simd, 0.0); 4];
    for kind in 0..4 {
        if kinds[kind] {
            let at = entries(simd, &curves.at[kind], indices);
            let step = entries(simd, &curves.step[kind], indices);
            let read = at + reading.along * step;
            let per = F::splat(simd, mean) * read;
            costs[kind] = F::splat(simd, curves.line[kind]) * reading.line + count.n * per;
        }
    }
    costs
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
/// `group`, whose alpha is held where `HELD` and free otherwise, kept in
/// `work`: `decide_held` and `decide_alpha` up to their
/// partitions. Whether mode 6 settles each block, a bit a lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn estimate<S: Simd, const HELD: bool, const CLEAR: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    lean: &Lean,
) -> u64 {
    if HELD {
        let (x, _, n) = gather::<S, 3>(simd, work, group);
        let (sum, products) = sums::<S, 3>(&x);
        let s = scatter::<S, 3>(n, &sum, &products);
        held_estimate(simd, work, group, (wf, lean, CLEAR), n, &s)
    } else {
        let (x, _, n) = gather::<S, 4>(simd, work, group);
        let (sum, products) = sums::<S, 4>(&x);
        let s = scatter::<S, 4>(n, &sum, &products);
        free_estimate(simd, work, group, wf, lean, n, &s)
    }
}

/// [`estimate`] for blocks whose alpha is held, at 0 where `clear`, of the
/// scatter matrix `s` of their colours and their counts of pixels `n`.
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
    let colours = [0, 1, 2];
    let mean = (wf[0] + wf[1] + wf[2]) / 3.0;
    let six = outline::<S, 3>(s, &weighed(simd, wf, colours), lean.turns);
    let read = reading(&six, &count, mean);
    let six_cost = costs(
        &CURVES.six,
        &count,
        &read,
        mean,
        [true, false, false, false],
    )[0];
    let mut ranked = Ranked::of(six_cost);
    let settled = six_cost.simd_lt(F::splat(simd, lean.settle));
    let parts = parting(simd, work, group);
    let infinity = F::splat(simd, f32::INFINITY);
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held. Mode 4 as on a block with alpha where alpha is held at 0.
    let four = if clear { lean.four_alpha } else { lean.four };
    let kinds = [true, four, four, false];
    let colour = costs(&CURVES.colour, &count, &read, mean, kinds);
    ranked.offer(Ranked::one(simd, choice(5, 0, 0, false)), colour[0]);
    if four {
        ranked.offer(Ranked::one(simd, choice(4, 0, 0, false)), colour[1]);
        ranked.offer(Ranked::one(simd, choice(4, 0, 0, true)), colour[2]);
    }
    for rotation in 1..4u8 {
        let alone = usize::from(rotation - 1);
        let pair = [[1, 2], [0, 2], [0, 1]][alone];
        let two = outline::<S, 2>(&part(s, pair), &weighed(simd, wf, pair), lean.turns);
        let one = outline::<S, 1>(&part(s, [alone]), &weighed(simd, wf, [alone]), lean.turns);
        let mean_two = f32::midpoint(wf[pair[0]], wf[pair[1]]);
        let paired = costs(
            &CURVES.paired,
            &count,
            &reading(&two, &count, mean_two),
            mean_two,
            kinds,
        );
        let lone = costs(
            &CURVES.lone,
            &count,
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
        &count,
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
        let colours = [source[0], source[1], source[2]];
        let three = outline::<S, 3>(&part(s, colours), &weighed(simd, wf, colours), lean.turns);
        let one = outline::<S, 1>(&part(s, [alone]), &weighed(simd, wf, [alone]), lean.turns);
        let mean_three = (wf[colours[0]] + wf[colours[1]] + wf[colours[2]]) / 3.0;
        let colour = costs(
            &CURVES.colour,
            &count,
            &reading(&three, &count, mean_three),
            mean_three,
            kinds,
        );
        let lone = costs(
            &CURVES.lone,
            &count,
            &reading(&one, &count, wf[alone]),
            wf[alone],
            kinds,
        );
        // Infinity where the rotation would part tied colours; no closure
        // over vectors, which would be built without the caller's
        // instruction set.
        let parts = parts[rotation];
        let rotation = rotation as u8;
        let five = pick(parts, infinity, colour[0] + lone[0]);
        ranked.offer(Ranked::one(simd, choice(5, 0, rotation, false)), five);
        if four {
            let two = pick(parts, infinity, colour[1] + lone[1]);
            let three = pick(parts, infinity, colour[2] + lone[2]);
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
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    lean: &Lean,
) {
    if HELD {
        let (x, masks, n) = gather::<S, 3>(simd, work, group);
        partition_of::<S, 3>(simd, work, group, (wf, lean, CLEAR), &x, masks, n);
    } else {
        let (x, masks, n) = gather::<S, 4>(simd, work, group);
        partition_of::<S, 4>(simd, work, group, (wf, lean, false), &x, masks, n);
    }
}

/// [`partition`] of the blocks of `group` in `C` channels, three where
/// their alpha is held, at 0 where `clear`: their pixels `x`, which of them
/// the image has, `masks`, and how many, `n`. Where alpha is held at 0, mode
/// 7 in place of modes 1 and 3, its subsets read as mode 2's, three
/// channels of five bits and two of index.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_of<S: Simd, const C: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, lean, clear): (&[f32; 4], &Lean, bool),
    x: &[[F<S>; 16]; C],
    masks: U<S>,
    n: F<S>,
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
    let mut kept = *x;
    for p in 0..16 {
        let has = bit(simd, second_mask, p);
        for x in &mut kept {
            x[p] = pick(has, x[p], zero);
        }
    }
    let (second_sum, second_products) = sums::<S, C>(&kept);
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
            &counted,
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
            ],
            cost: [self.cost, self.next[0].1, self.next[1].1],
        }
    }
}

/// The first partition into two nearest the split of each lane's pixels
/// `present` into `upper` and the rest, either way round:
/// [`super::super::predict::nearest`] a lane a block.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn nearest<S: Simd>(simd: S, upper: U<S>, present: U<S>) -> U<S> {
    let n = present.count_ones();
    let mut least = U::splat(simd, u32::MAX);
    for (partition, &second) in SECOND.iter().enumerate() {
        let apart = ((upper ^ U::splat(simd, u32::from(second))) & present).count_ones();
        let key = (apart.min(n - apart) << 6) | U::splat(simd, partition as u32);
        least = least.min(key);
    }
    least & U::splat(simd, 63)
}

/// Fits the planes `group` of `work`, the first `count` of them, all of
/// `N` channels stored as `shape`, a lane a plane: [`super::plane`] in
/// every lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fit<S: Simd, const N: usize>(
    simd: S,
    work: &mut Work,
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
    let zero = F::splat(simd, 0.0);
    // Each channel's pixels, a lane a plane.
    let mut x = [[zero; 16]; N];
    for (k, x) in x.iter_mut().enumerate() {
        let mut rows = [&work.x[0][0]; LANES];
        for (row, job) in rows.iter_mut().zip(&jobs) {
            *row = &work.x[usize::from(job.block)][job.channel(k)];
        }
        *x = lanes(simd, rows);
    }
    let mut present = [0u32; LANES];
    let mut alpha = [0u32; LANES];
    let mut pins = [Pins::NONE; LANES];
    // The P-bits where the shape holds them: 1 under an opaque block's
    // alpha, 0 where every pixel's alpha is 0.
    let mut held_p = [0u32; LANES];
    for (lane, job) in jobs.iter().enumerate() {
        held_p[lane] = u32::from(!work.clear[usize::from(job.block)]);
        present[lane] = u32::from(job.present);
        for k in 0..N {
            alpha[lane] |= u32::from(job.channel(k) == 3) << k;
        }
        if alpha[lane] != 0 && alpha_weight != 0 {
            let at = alpha[lane].trailing_zeros();
            pins[lane] = Pins::of(simd, &work.x[usize::from(job.block)][3], job.present, at);
        }
    }
    let present = U::from_slice(simd, &present);
    let alpha = U::from_slice(simd, &alpha);
    let held_p = U::from_slice(simd, &held_p);
    let n = present.count_ones().to_float::<F<S>>();
    let unit = weigh.unit();
    let mut wv = [F::splat(simd, 1.0); N];
    if !unit {
        for (k, wv) in wv.iter_mut().enumerate() {
            let mut w = [0f32; LANES];
            for (w, job) in w.iter_mut().zip(&jobs) {
                let block = usize::from(job.block);
                *w = weigh.at(opaque_at(work, block)).weights[job.channel(k)] as f32;
            }
            *wv = vector(simd, &w);
        }
    }
    let mut keep = [M::from_bitmask(simd, 0); 16];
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
    // The plane's sums, over its subset's pixels.
    let mut kept = x;
    if !full {
        for p in 0..16 {
            for x in &mut kept {
                x[p] = pick(keep[p], x[p], zero);
            }
        }
    }
    let (sum, products) = sums::<S, N>(&kept);
    let s = scatter::<S, N>(n, &sum, &products);
    let axis = outline::<S, N>(&s, &wv, lean.turns).axis;
    let top = f32::from((1u16 << shape.index_bits) - 1);
    let pixels = (&x, &keep);
    let (targets, flat) = if full {
        targets::<S, N, true>(simd, pixels, (n, &sum), &wv, &axis, top)
    } else {
        targets::<S, N, false>(simd, pixels, (n, &sum), &wv, &axis, top)
    };
    let rounded = round_ends::<S, N>(simd, &pins, &targets, &wv, alpha, (shape, held_p), flat);
    let (mut indices, mut errors) = match (full, lean.corrects(&shape)) {
        (true, false) => last::<S, N, true, false>(simd, pixels, &rounded.wide, &wv, top, unit),
        (false, false) => last::<S, N, false, false>(simd, pixels, &rounded.wide, &wv, top, unit),
        (true, true) => last::<S, N, true, true>(simd, pixels, &rounded.wide, &wv, top, unit),
        (false, true) => last::<S, N, false, true>(simd, pixels, &rounded.wide, &wv, top, unit),
    };
    // Pixels at 0 or 255 moved to a level that keeps them, at a price, and
    // each lane's error changed by what that changes.
    let (mut extremes, mut highs) = ([0u32; LANES], [0u32; LANES]);
    let mut any = 0;
    for (lane, pins) in pins.iter().enumerate() {
        extremes[lane] = u32::from(pins.extremes);
        highs[lane] = u32::from(pins.at_high);
        any |= pins.extremes;
    }
    if lean.price != 0 && any != 0 {
        let extremes = Extremes {
            lanes: U::from_slice(simd, &extremes),
            high: U::from_slice(simd, &highs),
            any,
        };
        // The lanes' 32 bits hold a pixel's error by weights that sum to
        // at most 2^15; past that, a lane at a time in 64.
        let changes = if weigh.sum() <= 1 << 15 {
            priced::<S, N>(
                simd,
                (&x, &extremes),
                (&rounded.wide, &wv),
                alpha,
                (shape.index_bits, lean.price << weigh.shift),
                &mut indices,
            )
        } else {
            priced_alone::<S, N>(
                simd,
                (&x, &extremes),
                (&rounded.wide, &wv),
                alpha,
                (shape.index_bits, lean.price << weigh.shift),
                &mut indices,
            )
        };
        for (k, &changes) in changes.iter().flatten().enumerate() {
            // Whole numbers under 2^24, exact.
            let errors = &mut errors[if unit { 0 } else { k }];
            *errors += changes.to_float::<F<S>>();
        }
    }
    shares::<S, N>(
        simd,
        work,
        (group, &jobs, count),
        shape,
        (&wv, unit),
        &rounded,
        (&indices, &errors),
    );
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

/// The least-squares endpoints of a plane's first indices, a lane a
/// plane: each pixel placed along `axis`, the `top` levels spread evenly
/// over the span of the places of the pixels `keep` has, and the line
/// through the pixels against their levels' weights. Also where a lane's
/// pixels all take one level, whose ends are the mean. `FULL` where every
/// lane's plane fits all sixteen pixels, which `keep` then marks.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn targets<S: Simd, const N: usize, const FULL: bool>(
    simd: S,
    (x, keep): (&[[F<S>; 16]; N], &[M<S>; 16]),
    (n, sum): (F<S>, &[F<S>; N]),
    wv: &[F<S>; N],
    axis: &[F<S>; 4],
    top: f32,
) -> ([[F<S>; N]; 2], M<S>) {
    let zero = F::splat(simd, 0.0);
    let topv = F::splat(simd, top);
    let round = F::splat(simd, ROUND);
    let sixty_fourths = F::splat(simd, 64.0 / top);
    // Each pixel's place along the axis, and the least and greatest of
    // those the plane fits.
    let mut scale = [zero; N];
    for k in 0..N {
        scale[k] = wv[k] * axis[k];
    }
    let mut at = [zero; 16];
    let mut low = F::splat(simd, f32::INFINITY);
    let mut high = F::splat(simd, f32::NEG_INFINITY);
    for p in 0..16 {
        let mut place = zero;
        for k in 0..N {
            place += x[k][p] * scale[k];
        }
        at[p] = place;
        if FULL {
            low = low.min(place);
            high = high.max(place);
        } else {
            low = low.min(pick(keep[p], place, F::splat(simd, f32::INFINITY)));
            high = high.max(pick(keep[p], place, F::splat(simd, f32::NEG_INFINITY)));
        }
    }
    // The first indices spread evenly over the span, as weights.
    let span = high - low;
    let spread = pick(span.simd_gt(zero), topv / span, zero);
    let (mut w1, mut w2) = (zero, zero);
    let mut wx = [zero; N];
    for p in 0..16 {
        let t = ((at[p] - low) * spread).max(zero).min(topv);
        let level = (t + round) - round;
        let weight = (level * sixty_fourths + round) - round;
        let weight = if FULL {
            weight
        } else {
            pick(keep[p], weight, zero)
        };
        w1 += weight;
        w2 += weight * weight;
        for k in 0..N {
            wx[k] += weight * x[k][p];
        }
    }
    // The least-squares endpoints. Every product and difference of whole
    // numbers here is under 2^24, exact in a float as in an integer.
    let divisor = n * w2 - w1 * w1;
    let flat = divisor.simd_eq(zero);
    let each = F::splat(simd, 1.0) / n;
    let over = pick(flat, zero, F::splat(simd, 1.0) / (n * divisor));
    let below = F::splat(simd, 64.0) * n - w1;
    let mut targets = [[zero; N]; 2];
    for k in 0..N {
        let mean = sum[k] * each;
        let q = n * wx[k] - sum[k] * w1;
        let first = pick(flat, mean, mean - (q * w1) * over);
        let second = pick(flat, mean, mean + (q * below) * over);
        targets[0][k] = clamp(first);
        targets[1][k] = clamp(second);
    }
    (targets, flat)
}

/// What a batch's passes over its blocks read of a choice's plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    /// The block's bits that are no plane's.
    pub(crate) header: u128,
    /// How many planes.
    pub(crate) count: u8,
    /// Whether the mode stores no alpha, which then decodes to 255.
    pub(crate) opaque: bool,
    /// Each plane's kind, its channels as [`Job::channels`] holds them,
    /// alpha's place among its channels (4 for none), and its subset.
    pub(crate) kinds: [u8; 3],
    pub(crate) channels: [u8; 3],
    pub(crate) alpha: [u8; 3],
    pub(crate) masks: [u16; 3],
}

/// The layout of the plan of each choice, by its bits and whether its
/// alpha is held, as [`PLANS`] is laid out: twice the bits, and one more
/// where held.
pub(crate) static LAYOUTS: [Layout; 1024] = {
    let none = Layout {
        header: 0,
        count: 0,
        opaque: false,
        kinds: [0; 3],
        channels: [0; 3],
        alpha: [4; 3],
        masks: [0; 3],
    };
    let mut layouts = [none; 1024];
    let mut at = 0;
    while at < 1024 {
        let plan = &PLANS[at >> 1][at & 1];
        let layout = &mut layouts[at];
        layout.header = plan.header;
        layout.count = plan.count;
        if let Some(mode) = Mode::new((at >> 1 & 7) as u8) {
            layout.opaque = mode.info().alpha_bits == 0;
        }
        let mut index = 0;
        while index < plan.count as usize && index < 3 {
            let spec = &plan.specs[index];
            layout.kinds[index] = spec.kind;
            layout.masks[index] = spec.mask;
            let mut k = 0;
            while k < spec.count as usize && k < 4 {
                layout.channels[index] |= (spec.channels[k] & 3) << (2 * k);
                if spec.channels[k] == 3 {
                    layout.alpha[index] = k as u8;
                }
                k += 1;
            }
            index += 1;
        }
        at += 1;
    }
    layouts
};

/// Where each plane of each choice puts its fields in the block's bits, a
/// row of sixteen bytes a plane, for a group's rows to be turned into
/// lanes: each channel's first end, the first end's P-bit, the first
/// index, the anchor, and the subset's pixels and the anchors' (low byte
/// first), a byte each. A channel's second end follows its first, as an
/// end's P-bit follows the other's where each has its own.
pub(crate) static PLACES: [[[u8; 16]; 3]; 1024] = {
    let mut places = [[[0; 16]; 3]; 1024];
    let mut at = 0;
    while at < 1024 {
        let plan = &PLANS[at >> 1][at & 1];
        let mut index = 0;
        while index < plan.count as usize && index < 3 {
            let spec = &plan.specs[index];
            let row = &mut places[at][index];
            let mut k = 0;
            while k < spec.count as usize && k < 4 {
                row[k] = spec.ends[k][0];
                k += 1;
            }
            row[4] = spec.p_at[0];
            row[5] = spec.index_at;
            row[6] = spec.anchor;
            row[8] = spec.mask as u8;
            row[9] = (spec.mask >> 8) as u8;
            row[10] = spec.anchors as u8;
            row[11] = (spec.anchors >> 8) as u8;
            index += 1;
        }
        at += 1;
    }
    places
};

/// The sixteen bytes of `bytes` as whole numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn words_of<S: Simd>(bytes: u8x16<S>) -> U<S> {
    let (low, high) = bytes.widen();
    let (a, b) = low.widen();
    let (c, d) = high.widen();
    a.combine(b).combine(c.combine(d))
}

/// Puts `value` at the bit `at` of a 128-bit number a lane, eight lanes a
/// vector, its low 64 bits in `low` and its high 64 in `high`: what does
/// not reach the high half shifted out of it, and the shift of each half
/// held under 64, which every instruction set takes alike.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn place<S: Simd>(
    simd: S,
    halves: (&mut u64x8<S>, &mut u64x8<S>),
    value: u64x8<S>,
    at: u64x8<S>,
) {
    let (low, high) = halves;
    let most = u64x8::splat(simd, 63);
    let below = at.simd_lt(u64x8::splat(simd, 64));
    let zero = u64x8::splat(simd, 0);
    *low |= below.select(simd.shlv_u64x8(value, at & most), zero);
    let up = simd.shrv_u64x8(value >> 1, (most - at) & most);
    let over = simd.shlv_u64x8(value, (at - u64x8::splat(simd, 64)) & most);
    *high |= below.select(up, over);
}

/// [`place`] for sixteen lanes, each half of `value` and `at`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn place_wide<S: Simd>(
    simd: S,
    low: &mut [u64x8<S>; 2],
    high: &mut [u64x8<S>; 2],
    value: [u64x8<S>; 2],
    at: [u64x8<S>; 2],
) {
    for half in 0..2 {
        place(
            simd,
            (&mut low[half], &mut high[half]),
            value[half],
            at[half],
        );
    }
}

/// [`place`] for sixteen lanes of values and places within 32 bits.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn place_words<S: Simd>(
    simd: S,
    low: &mut [u64x8<S>; 2],
    high: &mut [u64x8<S>; 2],
    value: U<S>,
    at: U<S>,
) {
    let (value_low, value_high) = value.widen();
    let (at_low, at_high) = at.widen();
    place_wide(simd, low, high, [value_low, value_high], [at_low, at_high]);
}

/// Each plane of `group`, its first `count` lanes, left as its share of
/// its block's bits, with its error: its ends as `rounded`, its last
/// `indices` and their `errors` by channel, each channel's weighed by `w`
/// (one total where every weight is 1, `unit`). The fields go where
/// `super::put` puts them: where the anchor's index has its top bit set,
/// the ends change places and every index turns about, which decodes the
/// same. A plane of no pixel has no ends, its P-bits held as its shape
/// holds them, its indices nothing, and no error.
///
/// Each field is put in its place a lane a plane, as two halves of 64 bits,
/// the places turned from [`PLACES`]; each lane's share and error are then
/// kept at its job.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn shares<S: Simd, const N: usize>(
    simd: S,
    work: &mut Work,
    (group, jobs, count): (&[u16; LANES], &[Job; LANES], usize),
    shape: Shape,
    (w, unit): (&[F<S>; N], bool),
    rounded: &Rounded<S, N>,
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
    let anchor = words_of(places[6]);
    // A plane of no pixel has every index at nothing.
    let subset = some.select(words_of(places[8]) | words_of(places[9]) << 8, zero);
    let anchors = words_of(places[10]) | words_of(places[11]) << 8;
    let turn = turned(simd, indices, (anchor, subset), shape.index_bits);
    let set = index_set(simd, indices, (subset, anchors), shape.index_bits, turn);
    // Each field in its place: each channel's two ends, the first the one
    // the anchor's index leaves first, none for a plane of no pixel; the
    // two P-bits likewise; and the indices.
    let wide_zero = u64x8::splat(simd, 0);
    let (mut low, mut high) = ([wide_zero; 2], [wide_zero; 2]);
    for k in 0..N {
        let (a, b) = (rounded.stored[0][k], rounded.stored[1][k]);
        let pair = turn.select(b, a) | turn.select(a, b) << u32::from(shape.bits);
        place_words(
            simd,
            &mut low,
            &mut high,
            some.select(pair, zero),
            words_of(places[k]),
        );
    }
    if shape.p != PBits::None {
        // An end's P-bit apiece, or one the subset's.
        let next = u32::from(shape.p == PBits::Endpoint);
        // A plane of no pixel's held P-bits are those the shape holds,
        // as every lane's of a held shape are rounded; none otherwise.
        let held = if shape.held { rounded.p[0] } else { zero };
        let (a, b) = (
            some.select(rounded.p[0], held),
            some.select(rounded.p[1], held),
        );
        let pair = turn.select(b, a) | turn.select(a, b) << next;
        place_words(simd, &mut low, &mut high, pair, words_of(places[4]));
    }
    let (index_low, index_high) = words_of(places[5]).widen();
    place_wide(simd, &mut low, &mut high, set, [index_low, index_high]);
    let error = by_weight::<S, N>(errors, (w, unit), some);
    let mut lows = [0u64; LANES];
    let mut highs = [0u64; LANES];
    for half in 0..2 {
        low[half].store_slice(&mut lows[8 * half..8 * half + 8]);
        high[half].store_slice(&mut highs[8 * half..8 * half + 8]);
    }
    for (lane, &at) in group.iter().enumerate().take(count) {
        let at = usize::from(at);
        work.low[at] = lows[lane];
        work.high[at] = highs[lane];
        work.errors[at] = error[lane];
    }
}

/// Where each lane's anchor's index, of the pixel `anchor` (the first
/// pixel's, but for a subset after the first, which is anchored further
/// on), has its top bit set: there the plane's ends change places and its
/// indices turn about. Nowhere for a lane of no pixel in `subset`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn turned<S: Simd>(
    simd: S,
    indices: &[U<S>; 16],
    (anchor, subset): (U<S>, U<S>),
    index_bits: u8,
) -> M<S> {
    let zero = U::splat(simd, 0);
    let top = 1u32 << (index_bits - 1);
    let farthest = anchor.reduce_max() as usize;
    let mut at_anchor = indices[0];
    for (pixel, &index) in indices.iter().enumerate().take(farthest + 1).skip(1) {
        let here = anchor.simd_eq(U::splat(simd, pixel as u32));
        at_anchor = here.select(index, at_anchor);
    }
    (at_anchor & U::splat(simd, top)).simd_ne(zero) & subset.simd_ne(zero)
}

/// The indices of each lane's subset, `subset`, a bit each, as their block
/// holds them: each pixel's after those before it, an anchor's a bit short
/// where `anchors` has it, all turned about where `turn`; as two halves of
/// 64 bits.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn index_set<S: Simd>(
    simd: S,
    indices: &[U<S>; 16],
    (subset, anchors): (U<S>, U<S>),
    index_bits: u8,
    turn: M<S>,
) -> [u64x8<S>; 2] {
    let zero = U::splat(simd, 0);
    let top = 1u32 << (index_bits - 1);
    let flip = turn.select(U::splat(simd, 2 * top - 1), zero);
    // The first eight pixels' and the last eight's.
    let width = U::splat(simd, u32::from(index_bits));
    let (mut first_eight, mut last_eight) = (zero, zero);
    let mut offset = zero;
    let mut middle = offset;
    for (pixel, &index) in indices.iter().enumerate() {
        let value = bit(simd, subset, pixel).select(index ^ flip, zero);
        if pixel < 8 {
            first_eight |= simd.shlv_u32x16(value, offset);
        } else {
            last_eight |= simd.shlv_u32x16(value, offset - middle);
        }
        offset = offset + width - ((anchors >> pixel as u32) & U::splat(simd, 1));
        if pixel == 7 {
            middle = offset;
        }
    }
    let (first_low, first_high) = first_eight.widen();
    let (last_low, last_high) = last_eight.widen();
    let (middle_low, middle_high) = middle.widen();
    [
        first_low | simd.shlv_u64x8(last_low, middle_low),
        first_high | simd.shlv_u64x8(last_high, middle_high),
    ]
}

/// Each lane's error, nothing where not `some`: where every weight is 1
/// (`unit`) its total `errors[0]`, a whole number under 2^23; otherwise its
/// channels' `errors` by their weights `w`, in 64 bits, which the weights
/// of a metric can take past 32.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn by_weight<S: Simd, const N: usize>(
    errors: &[F<S>; N],
    (w, unit): (&[F<S>; N], bool),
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
    for k in 0..N {
        let weight: [u32; LANES] = w[k].to_int::<U<S>>().into();
        let part: [u32; LANES] = some.select(errors[k].to_int::<U<S>>(), zero).into();
        for ((error, &weight), &part) in error.iter_mut().zip(&weight).zip(&part) {
            *error += u64::from(weight) * u64::from(part);
        }
    }
    error
}

/// The pixels at 0 or 255 of sixteen planes, a lane a plane: each lane's
/// that its plane fits, those of them at 255, and every lane's together, a
/// bit each.
#[derive(Clone, Copy)]
struct Extremes<S: Simd> {
    lanes: U<S>,
    high: U<S>,
    any: u16,
}

/// [`super::priced`] a lane a plane: each pixel of `extremes` whose alpha,
/// the channel of each lane's bit in `alpha`, decodes to something else
/// with `ends` and `indices`, moved to the first level of least error of
/// those that keep its alpha, where that error is at most its own and the
/// price, each channel's by its weight `w`. `extremes` gives each lane's
/// pixels at 0 or 255 that it fits, those of them at 255, and every lane's
/// together, a bit each; `x` the planes' pixels. Gives each channel's
/// change in squared error, unweighted, in each lane, or nothing where no
/// pixel decodes otherwise; `price` is with `index_bits`.
///
/// First each pixel's level is checked in every lane at once, and then
/// only the pixels some lane loses are tried at the levels that keep
/// their alpha: two passes, the second rare, so that the first holds few
/// values.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn priced<S: Simd, const N: usize>(
    simd: S,
    (x, extremes): (&[[F<S>; 16]; N], &Extremes<S>),
    (ends, w): (&[[F<S>; N]; 2], &[F<S>; N]),
    alpha: U<S>,
    (index_bits, price): (u8, u32),
    indices: &mut [U<S>; 16],
) -> Option<[I<S>; N]> {
    let zero = I::splat(simd, 0);
    let none = U::splat(simd, 0);
    let Extremes {
        lanes: extremes,
        high: highs,
        any,
    } = *extremes;
    let mut lanes = [alpha.simd_ne(none); N];
    let (mut alpha_low, mut alpha_high) = (zero, zero);
    for k in 0..N {
        lanes[k] = (alpha & U::splat(simd, 1 << k)).simd_ne(none);
        alpha_low = lanes[k].select(ends[0][k].to_int::<I<S>>(), alpha_low);
        alpha_high = lanes[k].select(ends[1][k].to_int::<I<S>>(), alpha_high);
    }
    let alpha_span = alpha_high - alpha_low;
    // The lanes whose pixel's alpha decodes otherwise at its level, a bit
    // each, and the pixels some lane loses.
    let mut lost = [0u16; 16];
    let mut losing = 0u16;
    let mut rest = any;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        let at = bit(simd, extremes, pixel);
        let value = bit(simd, highs, pixel).select(I::splat(simd, 255), zero);
        let w_now = level_weight(indices[pixel].cast_signed(), index_bits);
        let decoded = decode(alpha_low, alpha_span, w_now);
        let lanes = (at & decoded.simd_ne(value)).to_bitmask() as u16;
        lost[pixel] = lanes;
        losing |= u16::from(lanes != 0) << pixel;
    }
    if losing == 0 {
        return None;
    }
    let (mut low, mut span, mut wi) = ([zero; N], [zero; N], [zero; N]);
    for k in 0..N {
        low[k] = ends[0][k].to_int::<I<S>>();
        span[k] = ends[1][k].to_int::<I<S>>() - low[k];
        wi[k] = w[k].to_int::<I<S>>();
    }
    let levels = tables::weights(index_bits);
    let price = I::splat(simd, price as i32);
    let most = I::splat(simd, i32::MAX);
    let mut changes = [zero; N];
    let mut rest = losing;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        let lost = M::from_bitmask(simd, u64::from(lost[pixel]));
        let value = bit(simd, highs, pixel).select(I::splat(simd, 255), zero);
        let w_now = level_weight(indices[pixel].cast_signed(), index_bits);
        let mut xs = [zero; N];
        for (xs, x) in xs.iter_mut().zip(x) {
            *xs = x[pixel].to_int::<I<S>>();
        }
        let (current, now) = cost_at((&low, &span), &wi, &xs, w_now);
        // Of the levels that keep alpha, the first of the least error. What
        // alpha decodes to moves one way from either end, so the levels that
        // keep it are a run from an end that does: up from the first, and
        // down from the second where the first does not; each run walked
        // while some lane's keeps it, of two alike the lower kept.
        let up = lost & alpha_low.simd_eq(value);
        let down = lost & alpha_high.simd_eq(value) & !up;
        let (mut least, mut kept, mut squares) = (most, zero, now);
        for (run, mut live) in [up, down].into_iter().enumerate() {
            for step in 0..levels.len() {
                let level = if run == 0 {
                    step
                } else {
                    levels.len() - 1 - step
                };
                let w = I::splat(simd, i32::from(levels[level]));
                live &= decode(alpha_low, alpha_span, w).simd_eq(value);
                if live.to_bitmask() == 0 {
                    break;
                }
                let (cost, off) = cost_at((&low, &span), &wi, &xs, w);
                let under = if run == 0 {
                    cost.simd_lt(least)
                } else {
                    cost.simd_le(least)
                };
                let take = live & under;
                least = take.select(cost, least);
                kept = take.select(I::splat(simd, level as i32), kept);
                for (squares, &off) in squares.iter_mut().zip(&off) {
                    *squares = take.select(off, *squares);
                }
            }
        }
        let moved = lost & least.simd_lt(most) & least.simd_le(current + price);
        indices[pixel] = moved.select(kept.cast_unsigned(), indices[pixel]);
        for ((changes, &squares), &now) in changes.iter_mut().zip(&squares).zip(&now) {
            *changes += moved.select(squares - now, zero);
        }
    }
    Some(changes)
}

/// [`priced`] a lane at a time, each pixel's error in 64 bits, as
/// [`super::priced`] makes it: for weights whose sum is past what the
/// lanes' 32 bits hold.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn priced_alone<S: Simd, const N: usize>(
    simd: S,
    (x, extremes): (&[[F<S>; 16]; N], &Extremes<S>),
    (ends, w): (&[[F<S>; N]; 2], &[F<S>; N]),
    alpha: U<S>,
    (index_bits, price): (u8, u32),
    indices: &mut [U<S>; 16],
) -> Option<[I<S>; N]> {
    let mut values = [[[0u32; LANES]; 16]; N];
    let mut low = [[0i32; LANES]; N];
    let mut high = [[0i32; LANES]; N];
    let mut weight = [[0u32; LANES]; N];
    for k in 0..N {
        for (values, &x) in values[k].iter_mut().zip(&x[k]) {
            *values = x.to_int::<U<S>>().into();
        }
        low[k] = ends[0][k].to_int::<I<S>>().into();
        high[k] = ends[1][k].to_int::<I<S>>().into();
        weight[k] = w[k].to_int::<U<S>>().into();
    }
    let mut levels = [[0u32; LANES]; 16];
    for (levels, &index) in levels.iter_mut().zip(indices.iter()) {
        *levels = index.into();
    }
    let lanes: [u32; LANES] = extremes.lanes.into();
    let highs: [u32; LANES] = extremes.high.into();
    let alphas: [u32; LANES] = alpha.into();
    let weights = tables::weights(index_bits);
    let decode =
        |w: i32, k: usize, lane: usize| ((64 - w) * low[k][lane] + w * high[k][lane] + 32) >> 6;
    let mut changes = [[0i32; LANES]; N];
    let mut moved = false;
    for lane in 0..LANES {
        let at = (alphas[lane].trailing_zeros() as usize).min(N - 1);
        let mut rest = lanes[lane] & 0xFFFF;
        while rest != 0 {
            let pixel = (rest.trailing_zeros() & 15) as usize;
            rest &= rest - 1;
            let value = if highs[lane] >> pixel & 1 != 0 {
                255
            } else {
                0
            };
            let index = levels[pixel][lane] as usize;
            let (mut current, mut kept) = (0u64, false);
            let mut best: Option<(usize, u64)> = None;
            for (level, &w) in weights.iter().enumerate() {
                let (mut cost, mut exact) = (0u64, true);
                for k in 0..N {
                    let decoded = decode(i32::from(w), k, lane);
                    exact &= k != at || decoded == value;
                    let off = u64::from(decoded.abs_diff(values[k][pixel][lane] as i32));
                    cost += u64::from(weight[k][lane]) * off * off;
                }
                if level == index {
                    (current, kept) = (cost, exact);
                }
                if exact && best.is_none_or(|(_, least)| cost < least) {
                    best = Some((level, cost));
                }
            }
            if let Some((level, cost)) = best
                && !kept
                && cost <= current + u64::from(price)
            {
                levels[pixel][lane] = level as u32;
                moved = true;
                for (k, changes) in changes.iter_mut().enumerate() {
                    let x = values[k][pixel][lane] as i32;
                    let new = decode(i32::from(weights[level]), k, lane) - x;
                    let old = decode(i32::from(weights[index]), k, lane) - x;
                    changes[lane] += new * new - old * old;
                }
            }
        }
    }
    if !moved {
        return None;
    }
    for (index, levels) in indices.iter_mut().zip(&levels) {
        *index = U::from_slice(simd, levels);
    }
    let mut out = [I::splat(simd, 0); N];
    for (out, changes) in out.iter_mut().zip(&changes) {
        *out = I::from_slice(simd, changes);
    }
    Some(out)
}

/// A pixel's squared error at the weight `w`, each channel's by its weight
/// `wi`, its values `x` and the ends as they widen, the first and the step
/// to the second; and each channel's squared error alone.
#[cfg_attr(not(debug_assertions), inline(always))]
fn cost_at<S: Simd, const N: usize>(
    (low, span): (&[I<S>; N], &[I<S>; N]),
    wi: &[I<S>; N],
    x: &[I<S>; N],
    w: I<S>,
) -> (I<S>, [I<S>; N]) {
    let mut cost = I::splat(w.simd, 0);
    let mut squares = [cost; N];
    for k in 0..N {
        let off = decode(low[k], span[k], w) - x[k];
        squares[k] = off * off;
        cost += wi[k] * squares[k];
    }
    (cost, squares)
}

/// The format's weight of each lane's level `level` of `index_bits` bits:
/// the table's, by the rounding the quick fit takes it by.
#[cfg_attr(not(debug_assertions), inline(always))]
fn level_weight<S: Simd>(level: I<S>, index_bits: u8) -> I<S> {
    let simd = level.simd;
    let top = I::splat(simd, (1 << index_bits) - 1);
    let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
    (((level << 7) + top) * magic) >> 16
}

/// The value decoded at the weight `w` between the ends as they widen, the
/// first `low` and the step to the second `span`: the format's
/// interpolation, `(64 - w) low + w high + 32` over 64 and its floor, which
/// is `low` and the floor of `w span + 32` over 64.
#[cfg_attr(not(debug_assertions), inline(always))]
fn decode<S: Simd>(low: I<S>, span: I<S>, w: I<S>) -> I<S> {
    low + ((w * span + I::splat(low.simd, 32)) >> 6)
}

/// What alpha's ends must keep, a plane's worth: [`super::Pins`] for one
/// lane, its place among the plane's channels at `at`, 4 for none.
#[derive(Clone, Copy, Debug)]
struct Pins {
    at: u32,
    high: bool,
    low: bool,
    every: bool,
    /// The pixels at 255, and those at 0 or 255, a bit each.
    at_high: u16,
    extremes: u16,
}

impl Pins {
    const NONE: Self = Self {
        at: 4,
        high: false,
        low: false,
        every: false,
        at_high: 0,
        extremes: 0,
    };

    /// The pins of a plane over the pixels `present` whose alpha is
    /// `alpha`, alpha its `at`th channel: [`super::pins_of`].
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of<S: Simd>(simd: S, alpha: &[u8; 16], present: u16, at: u32) -> Self {
        let alpha = u8x16::from_slice(simd, alpha);
        let at_high = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16;
        let at_low = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16;
        let (at_high, at_low) = (at_high & present, at_low & present);
        let (high, low) = (at_high != 0, at_low != 0);
        if !high && !low {
            return Self::NONE;
        }
        let other = present & !(at_high | at_low) != 0;
        Self {
            at,
            high,
            low,
            every: !other && high != low,
            at_high,
            extremes: at_high | at_low,
        }
    }
}

/// `x` held within 0 and 255, as `f32::clamp` holds it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn clamp<S: Simd>(x: F<S>) -> F<S> {
    let simd = x.simd;
    let low = x.simd_lt(F::splat(simd, 0.0));
    let high = x.simd_gt(F::splat(simd, 255.0));
    pick(
        low,
        F::splat(simd, 0.0),
        pick(high, F::splat(simd, 255.0), x),
    )
}

/// Endpoints as rounded, a lane a plane: each end's channels as stored and
/// as they widen, and each end's P-bit.
struct Rounded<S: Simd, const N: usize> {
    stored: [[U<S>; N]; 2],
    wide: [[F<S>; N]; 2],
    p: [U<S>; 2],
}

/// `code` of `precision` bits as the decoder widens it to eight.
#[cfg_attr(not(debug_assertions), inline(always))]
fn widen<S: Simd>(code: U<S>, precision: u32) -> U<S> {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// The codes beside `value` of `precision` bits over each lane's P-bit `p`
/// where `paired`, a lane a plane: `[under, under widened, over, over widened]`
/// as the quick fit's table holds them, made by the same rule.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn beside<S: Simd>(value: U<S>, precision: u8, paired: bool, p: U<S>) -> [U<S>; 4] {
    let simd = value.simd;
    let precision = u32::from(precision);
    let step = if paired { 2 } else { 1 };
    let mut code = value >> (8 - precision);
    if paired {
        code = code - ((code ^ p) & U::splat(simd, 1));
    }
    // Signed whole numbers as patterns of 32 bits: a code under nothing,
    // with its top bit set, is on its way to being replaced.
    let sign = U::splat(simd, 1 << 31);
    let negative = (code & sign).simd_ne(U::splat(simd, 0));
    let past = widen(code, precision).simd_gt(value) & !negative;
    code = past.select(code - U::splat(simd, step), code);
    let most = (1u32 << precision) - 1;
    let none = (code & sign).simd_ne(U::splat(simd, 0));
    let next = code + U::splat(simd, step);
    let fits = next.simd_le(U::splat(simd, most));
    let over = none.select(p, fits.select(next, code));
    let code = none.select(p, code);
    let shift = u32::from(paired);
    [
        code >> shift,
        widen(code, precision),
        over >> shift,
        widen(over, precision),
    ]
}

/// The value nearest `target` of the two [`beside`] it: as stored, as it
/// widens, and its distance. Where `forced`, the one over it where `up`,
/// under otherwise: [`super::code`] a lane a plane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn code<S: Simd>(beside: &[U<S>; 4], target: F<S>, up: M<S>, forced: M<S>) -> (U<S>, F<S>, F<S>) {
    let under_wide = beside[1].to_float::<F<S>>();
    let over_wide = beside[3].to_float::<F<S>>();
    let (under, over) = (target - under_wide, over_wide - target);
    let up = forced.select(up, over.simd_lt(under));
    (
        up.select(beside[2], beside[0]),
        pick(up, over_wide, under_wide),
        pick(up, over, under),
    )
}

/// [`super::round_ends`] a lane a plane: the endpoints nearest `targets` as
/// `shape` stores them, each end's P-bit the one that leaves its channels
/// nearest, alpha's ends as `pins` say, and where the shape holds the
/// P-bits, each lane's `held_p`. `alpha` has a lane's bit `k` set where its
/// `k`th channel is alpha.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn round_ends<S: Simd, const N: usize>(
    simd: S,
    pins: &[Pins; LANES],
    targets: &[[F<S>; N]; 2],
    w: &[F<S>; N],
    alpha: U<S>,
    (shape, held_p): (Shape, U<S>),
    flat: M<S>,
) -> Rounded<S, N> {
    let zero = F::splat(simd, 0.0);
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let most = (1u32 << shape.bits) - 1;
    // Which end is of higher alpha, from the targets: `Pins::wanted`.
    let mut second_high = M::from_bitmask(simd, 0);
    let mut is_alpha = [M::from_bitmask(simd, 0); N];
    for k in 0..N {
        is_alpha[k] = bit(simd, alpha, k);
        let second = targets[0][k].simd_le(targets[1][k]);
        second_high |= is_alpha[k] & second;
    }
    let second_high = second_high.to_bitmask();
    // Each end's pin: a lane's bit where it is pinned, and where to 255.
    let (mut pinned, mut to_255) = ([0u64; 2], [0u64; 2]);
    for (lane, pins) in pins.iter().enumerate() {
        if pins.at as usize >= N {
            continue;
        }
        let one = 1u64 << lane;
        if pins.every {
            pinned = [pinned[0] | one, pinned[1] | one];
            if pins.high {
                to_255 = [to_255[0] | one, to_255[1] | one];
            }
            continue;
        }
        let high = usize::from(second_high >> lane & 1 != 0);
        if pins.high {
            pinned[high] |= one;
            to_255[high] |= one;
        }
        if pins.low {
            pinned[high ^ 1] |= one;
        }
    }
    let pinned = [
        M::from_bitmask(simd, pinned[0]),
        M::from_bitmask(simd, pinned[1]),
    ];
    let to_255 = [
        M::from_bitmask(simd, to_255[0]),
        M::from_bitmask(simd, to_255[1]),
    ];
    let pinned_code = [
        to_255[0].select(U::splat(simd, most), U::splat(simd, 0)),
        to_255[1].select(U::splat(simd, most), U::splat(simd, 0)),
    ];
    let pinned_wide = [
        pick(to_255[0], F::splat(simd, 255.0), zero),
        pick(to_255[1], F::splat(simd, 255.0), zero),
    ];
    let mut stored = [[U::splat(simd, 0); N]; 2];
    let mut wide = [[zero; N]; 2];
    let up = [M::from_bitmask(simd, 0), M::from_bitmask(simd, 0xFFFF)];
    let mut values = [[U::splat(simd, 0); N]; 2];
    for end in 0..2 {
        for k in 0..N {
            values[end][k] = targets[end][k].to_int::<U<S>>();
        }
    }
    if !paired || shape.held {
        // One row of values: no P-bits, or both held, at each lane's
        // `held_p`.
        let p_row = if paired { held_p } else { U::splat(simd, 0) };
        for end in 0..2 {
            for k in 0..N {
                let near = beside(values[end][k], precision, paired, p_row);
                let (code, value, _) = code(&near, targets[end][k], up[end], flat);
                let pin = pinned[end] & is_alpha[k];
                stored[end][k] = pin.select(pinned_code[end], code);
                wide[end][k] = pick(pin, pinned_wide[end], value);
            }
        }
        return Rounded {
            stored,
            wide,
            p: [p_row; 2],
        };
    }
    // Two rows, a P-bit each: each end under each, and its distance.
    let mut lifts = [zero; N];
    for k in 0..N {
        lifts[k] = pick(is_alpha[k], F::splat(simd, 4.0), F::splat(simd, 1.0));
    }
    let mut codes = [[[U::splat(simd, 0); N]; 2]; 2];
    let mut widened = [[[zero; N]; 2]; 2];
    let mut distance = [[zero; 2]; 2];
    for bit in 0..2 {
        for end in 0..2 {
            let mut far = zero;
            for k in 0..N {
                let near = beside(values[end][k], precision, true, U::splat(simd, bit as u32));
                let (code, value, off) = code(&near, targets[end][k], up[end], flat);
                codes[bit][end][k] = code;
                widened[bit][end][k] = value;
                far += lifts[k] * w[k] * off * off;
            }
            distance[bit][end] = far;
        }
    }
    // 255 is the greatest value stored over a P-bit of 1, and 0 the least
    // over 0: a pinned end reaches its value over one P-bit only, whose
    // row takes it.
    let mut reachable = [[M::from_bitmask(simd, 0xFFFF); 2]; 2];
    for end in 0..2 {
        let high = pinned[end] & to_255[end];
        let low = pinned[end] & !to_255[end];
        reachable[0][end] = !high;
        reachable[1][end] = !low;
        for k in 0..N {
            for (bit, take) in [(0, low & is_alpha[k]), (1, high & is_alpha[k])] {
                codes[bit][end][k] = take.select(pinned_code[end], codes[bit][end][k]);
                widened[bit][end][k] = pick(take, pinned_wide[end], widened[bit][end][k]);
            }
        }
    }
    let ones = if shape.p == PBits::Subset {
        let one = (distance[1][0] + distance[1][1]).simd_lt(distance[0][0] + distance[0][1]);
        [one, one]
    } else {
        [
            !reachable[0][0] | (reachable[1][0] & distance[1][0].simd_lt(distance[0][0])),
            !reachable[0][1] | (reachable[1][1] & distance[1][1].simd_lt(distance[0][1])),
        ]
    };
    let mut p = [U::splat(simd, 0); 2];
    for end in 0..2 {
        for k in 0..N {
            stored[end][k] = ones[end].select(codes[1][end][k], codes[0][end][k]);
            wide[end][k] = pick(ones[end], widened[1][end][k], widened[0][end][k]);
        }
        p[end] = ones[end].select(U::splat(simd, 1), U::splat(simd, 0));
    }
    Rounded { stored, wide, p }
}

/// [`super::last`] a lane a plane: each pixel's index on the line between
/// the endpoints `ends` as they widen, and each lane's squared error over
/// the pixels `keep` marks: in total where every weight is 1 (`unit`), and
/// by channel otherwise, whole numbers under 2^24. `FULL` where every
/// lane's plane fits all sixteen pixels, which `keep` then marks.
/// `CORRECTED` where a pixel's index is then the next level on the side of
/// its place wherever that decodes nearer, each channel by its weight in
/// `w`, summed in the channels' order, the nearest along the line on a
/// tie.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn last<S: Simd, const N: usize, const FULL: bool, const CORRECTED: bool>(
    simd: S,
    (x, keep): (&[[F<S>; 16]; N], &[M<S>; 16]),
    ends: &[[F<S>; N]; 2],
    w: &[F<S>; N],
    top: f32,
    unit: bool,
) -> ([U<S>; 16], [F<S>; N]) {
    let zero = F::splat(simd, 0.0);
    let one = F::splat(simd, 1.0);
    let round = F::splat(simd, ROUND);
    let topv = F::splat(simd, top);
    let mut step = [zero; N];
    let mut coefficient = [zero; N];
    let mut length = zero;
    for k in 0..N {
        let d = ends[1][k] - ends[0][k];
        step[k] = d;
        let weighted = if unit { d } else { w[k] * d };
        coefficient[k] = weighted;
        length += weighted * d;
    }
    let scale = pick(length.simd_gt(zero), topv / length, zero);
    let sixty_fourths = F::splat(simd, 64.0 / top);
    let half = F::splat(simd, 32.0);
    let sixty_fourth = F::splat(simd, 1.0 / 64.0);
    let low = U::splat(simd, 15);
    let mut levels = [U::splat(simd, 0); 16];
    let mut squares = zero;
    let mut errors = [zero; N];
    for p in 0..16 {
        let mut apart = [zero; N];
        let mut along = zero;
        for k in 0..N {
            apart[k] = x[k][p] - ends[0][k];
            along += apart[k] * coefficient[k];
        }
        let t = (along * scale).max(zero).min(topv);
        let level = t + round;
        let index = level - round;
        let weight = (index * sixty_fourths + round) - round;
        // The index is the low bits of the rounded float.
        let bits: U<S> = level.bitcast();
        let mut chosen = bits & low;
        // The shift by six of the format's interpolation: a whole number
        // over 64, exact, and its floor; and the pixel's distance from what
        // it decodes to, whole numbers under 2^9, exact in any order.
        let mut squares_of = [zero; N];
        for k in 0..N {
            let down = ((weight * step[k] + half) * sixty_fourth).floor();
            let off = down - apart[k];
            squares_of[k] = off * off;
        }
        let mut pixel = zero;
        if CORRECTED {
            let next = pick(t.simd_gt(index), index + one, index - one)
                .max(zero)
                .min(topv);
            let next_weight = (next * sixty_fourths + round) - round;
            let mut there = [zero; N];
            for k in 0..N {
                let down = ((next_weight * step[k] + half) * sixty_fourth).floor();
                let off = down - apart[k];
                there[k] = off * off;
            }
            // The next level kept where its error is the less: where every
            // weight is 1, in total, whole numbers under 2^24, which is
            // then the pixel's; otherwise by what it changes, each channel
            // by its weight, summed in the channels' order, as the code a
            // block at a time sums it.
            let nearer = if unit {
                let (mut near, mut far) = (zero, zero);
                for k in 0..N {
                    near += squares_of[k];
                    far += there[k];
                }
                let nearer = far.simd_lt(near);
                pixel = pick(nearer, far, near);
                nearer
            } else {
                let mut more = zero;
                for k in 0..N {
                    more += w[k] * (there[k] - squares_of[k]);
                }
                let nearer = more.simd_lt(zero);
                for k in 0..N {
                    squares_of[k] = pick(nearer, there[k], squares_of[k]);
                }
                nearer
            };
            let next_bits: U<S> = (next + round).bitcast();
            chosen = nearer.select(next_bits & low, chosen);
        } else if unit {
            for &square in &squares_of {
                pixel += square;
            }
        }
        levels[p] = chosen;
        if !unit {
            for (k, &square) in squares_of.iter().enumerate() {
                errors[k] += if FULL {
                    square
                } else {
                    pick(keep[p], square, zero)
                };
            }
        }
        if unit {
            squares += if FULL {
                pixel
            } else {
                pick(keep[p], pixel, zero)
            };
        }
    }
    if unit {
        errors[0] = squares;
    }
    (levels, errors)
}
