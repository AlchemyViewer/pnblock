//! [`Effort::Fast`](crate::Effort::Fast)'s encode with the predictor's
//! blocks and the fit's planes in vector lanes: what
//! [`super::encode_image`] runs.
//!
//! The predictor ([`super::rank_with`]) takes a block at a time, and most
//! of its steps are short chains of scalar arithmetic, each waiting on the
//! last. Here a lane is a block instead, sixteen at a time, and the steps
//! the predictor takes under [`Tuning::FAST`] are taken for all of them at
//! once:
//!
//! 1. **The batch.** Up to [`BATCH`] blocks are cut from the image, their
//!    channels laid out as planes. A block of one colour is coded by rule
//!    and goes no further; the rest are put in two bins, the opaque blocks,
//!    whose alpha is held, and the others.
//! 2. **The whole block.** For sixteen blocks of a bin at a time, each
//!    channel's sixteen pixels are turned so that a vector holds one pixel
//!    of every block, and each block's sums, scatter matrix and outlines are
//!    made lane by lane: mode 6's prediction, then each rotation's of modes
//!    5 and 4, offered after mode 6 to a list of as many choices as the
//!    tuning checks ([`Tuning::checked`]), a lane a block.
//! 3. **The partition.** The blocks mode 6 does not settle go into a second
//!    bin. Each one's partition into two nearest the split of its pixels by
//!    which side of their mean they lie on along its axis is found, and
//!    predicted in modes 1 and 3, or 7, sixteen at a time again.
//! 4. **The choices.** An opaque block that nothing so far predicts low is
//!    offered every partition into three, sixteen whole blocks at a time
//!    and a partition each, all sixteen blocks at once, and a block the
//!    image has only some pixels of a block at a time. A choice after the
//!    first is fitted where it is predicted within [`Tuning::margin`] of
//!    the first.
//! 5. **The fit.** Each choice is cut into its planes, and the planes are
//!    binned by how they are stored and fitted sixteen at a time, a plane a
//!    lane, by the quick fit's steps ([`fit`]). A block is the first of its
//!    choices of least error: its planes' shares of its bits and its
//!    choice's own.
//!
//! Every lane takes the operations the predictor and the quick fit take for
//! its block, on the same numbers in the same order, so each block's
//! list is the predictor's, and its bytes those of the encode a block at a time,
//! at every instruction set: the tests hold them so. Under a metric that
//! gives some channel no weight, where the predictor leaves that channel
//! out of its planes, the encode is made a block at a time; under one whose
//! weights sum to more than the fit's lanes hold, and for a block the image
//! has only some pixels of, the choice is fitted a block at a time.
//!
//! The larger functions here are inlined into the instruction set's code,
//! save in builds with debug assertions: unoptimised, one frame would hold
//! every value of every function inlined into it.

use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x16, mask32x16, u8x16, u8x64, u32x4, u32x16};

use crate::block::Mode;
use crate::choice::Choice;
use crate::encode::Report;
use crate::encode::solid;
use crate::encode::texels::Texels;
use crate::pixels::{Order, Pixels};

use super::super::lean::Shape;
use super::super::lean::lanes::{KIND_LIST, KINDS};
use super::super::model::{KNOTS, Principal};
use super::super::quick::LANE_WEIGHT;
use super::super::stats::{Moments, PAIR, SECOND, Stats, tied};
use super::super::{FAST, IN_ORDER, TWO_COLOURS, Tuning, encode_by, fit_under, grey_kept};
use super::{
    Axes, Best, Candidate, Families, List, M1, M3, M4_COLOR_2, M4_COLOR_3, M4_LONE_2, M4_LONE_3,
    M4_PAIR_2, M4_PAIR_3, M5_COLOR, M5_LONE, M5_PAIR, M6, M6_HELD, M7, Model, threes,
};
use crate::encode::grey::{self, Grey};
use crate::encode::weigh::Weigh;

/// Blocks a vector's lanes hold.
const LANES: usize = 16;

/// Blocks a batch holds: enough that the bins of a batch fill most of
/// their lanes, and as many as a block's place in its batch, a byte, can
/// number. With half as many, Fast's encode took a tenth longer.
const BATCH: usize = 256;

/// Planes a batch's choices can have: three a block at most for one
/// choice, and as many blocks of several choices as fill it; a power of
/// two, which a place is held within by a mask.
const PLANES: usize = (8 * BATCH).next_power_of_two();

/// The most choices the tuning fits a block: the first, and a second
/// where it is predicted within [`Tuning::margin`] of the first.
const KEPT: usize = Tuning::FAST.checked as usize;

// One choice or two for every block, the better of them kept as it is
// fitted: no fewer for a low prediction, no weight on alpha's error apart
// from the metric's, no floor, and no block coded from its extreme pixels.
const _: () = assert!(
    (KEPT == 1 || KEPT == 2)
        && Tuning::FAST.checked_alpha == 0
        && Tuning::FAST.narrow[0] <= 0.0
        && Tuning::FAST.narrow[1] <= 0.0
        && Tuning::FAST.narrow[2] <= 0.0
        && Tuning::FAST.alpha_weight <= 1
        && !Tuning::FAST.floor
        && Tuning::FAST.flat <= 0.0,
    "the better of one choice or two is the block"
);

// A batch's choices leave a group's room in the planes' places: two a
// block of three planes at most, or for a block with alpha, whose choices
// have two at most, three ([`Tuning::two_colours`]).
const _: () = assert!(
    2 * 3 * BATCH <= PLANES - LANES && Tuning::FAST.checked as usize <= 2,
    "a batch's planes and a group past them"
);

mod fit;
pub(super) mod listed;
use super::super::lean::lanes::{LAYOUTS, entries};
use fit::Job;

type F<S> = f32x16<S>;
type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;

/// The tuning's curves, laid out once.
static FAMILIES: Families = Families::of(&Tuning::FAST.model);

/// The tuning's curves laid out a kind at a time, in the families
/// [`Families`] lays out entry by entry, for a vector of planes to read.
static CURVES: Curves = Curves {
    six: columns([M6_HELD, M6, M6_HELD, M6]),
    colour: columns([M5_COLOR, M4_COLOR_2, M4_COLOR_3, M5_COLOR]),
    paired: columns([M5_PAIR, M4_PAIR_2, M4_PAIR_3, M5_PAIR]),
    lone: columns([M5_LONE, M4_LONE_3, M4_LONE_2, M5_LONE]),
    two: columns([M1, M3, M7, M7]),
};

/// The families of curves the predictor reads planes by: see
/// [`Families`].
struct Curves {
    six: Columns,
    colour: Columns,
    paired: Columns,
    lone: Columns,
    two: Columns,
}

/// Four kinds' curves laid out a kind at a time: each kind's cost at every
/// entry and the step from it to the next, nothing at the last, padded to
/// 32 entries, and its line's factor. The numbers are those
/// [`Laid`](super::super::model::Laid) holds, made by the same operations.
struct Columns {
    at: [[f32; 32]; 4],
    step: [[f32; 32]; 4],
    line: [f32; 4],
}

/// The curves of `kinds` of the tuning laid out a kind at a time.
const fn columns(kinds: [usize; 4]) -> Columns {
    let model = &Tuning::FAST.model;
    let mut columns = Columns {
        at: [[0.0; 32]; 4],
        step: [[0.0; 32]; 4],
        line: [0.0; 4],
    };
    let mut lane = 0;
    while lane < 4 {
        let curve = &model[kinds[lane]];
        columns.line[lane] = curve.line;
        let mut knot = 0;
        while knot < KNOTS {
            let next = if knot + 1 < KNOTS { knot + 1 } else { knot };
            columns.at[lane][knot] = curve.cost[knot];
            columns.step[lane][knot] = curve.cost[next] - curve.cost[knot];
            knot += 1;
        }
        lane += 1;
    }
    columns
}

/// The colours of each rotation of a block with alpha, and the channel it
/// puts alone.
const COLOURS: [[usize; 3]; 4] = [[0, 1, 2], [3, 1, 2], [0, 3, 2], [0, 1, 3]];
const ALONE: [usize; 4] = [3, 0, 1, 2];

/// The keys the axes are kept with ([`Axes`]): of the channels of a block
/// with alpha and of an opaque one, and of each rotation's colours.
const WHOLE_KEYS: [u16; 2] = [Axes::key(&[0, 1, 2, 3]), Axes::key(&[0, 1, 2])];
const COLOUR_KEYS: [u16; 4] = [
    Axes::key(&COLOURS[0]),
    Axes::key(&COLOURS[1]),
    Axes::key(&COLOURS[2]),
    Axes::key(&COLOURS[3]),
];

/// Each kind a family of modes 5 and 4 is read as: mode 5's, and mode 4's
/// with its index selector clear and set.
const FAMILY_KINDS: [bool; 4] = [true, true, true, false];

/// The choices of modes 5 and 4 in the order their predictions are kept,
/// four rotations a family, each as its bits.
const ROTATED: [u16; 12] = {
    let families = [(5, false), (4, false), (4, true)];
    let mut bits = [0; 12];
    let mut at = 0;
    while at < 12 {
        let (mode, selector) = families[at / 4];
        bits[at] = super::choice(mode, 0, (at % 4) as u8, selector).bits();
        at += 1;
    }
    bits
};

/// What an encode keeps from batch to batch.
pub(crate) struct Work {
    /// Each block's pixels that the image has, a bit each; its pixels are
    /// its planes, `x` ([`texels_of`]).
    mask: [u16; BATCH],
    /// Each block's channels as planes, the pixels the image lacks at
    /// nothing.
    x: [[[u8; 16]; 4]; BATCH],
    /// Whether a rule settled each block before any prediction, its bytes
    /// written and counted: a block of one colour, and a grey one its
    /// three colours coded exactly as one.
    ruled: [bool; BATCH],
    /// Each grey block's error coded as one channel where that is not
    /// exact, those bytes written, and infinity where it is not grey: kept
    /// unless its own block is better and of another mode ([`grey_kept`]).
    grey: [u64; BATCH],
    /// Whether each block has alpha and pixels of at most two colours
    /// ([`Tuning::two_colours`]).
    two: [bool; BATCH],
    /// Each block's colours equal to another on every pixel
    /// ([`Moments::tied`]).
    tied: [u8; BATCH],
    /// Each block's outline in mode 6's channels.
    whole: [Principal; BATCH],
    /// Whether each block is offered partitions into three.
    three: [bool; BATCH],
    /// The moments of each block's pixels.
    moments: [Moments; BATCH],
    /// The partition into two predicted for each block mode 6 does not
    /// settle, and the moments of its second subset.
    partition: [u8; BATCH],
    second: [Moments; BATCH],
    /// Whether each block is opaque.
    held: [bool; BATCH],
    /// The axes the fit would find again for each block, as the predictor
    /// keeps them ([`Axes`]): mode 6's, the colours' of the rotation of
    /// modes 5 and 4 offered on a block with alpha, and the subsets' of the
    /// partition into two; a bit each, in that order, where the plane has
    /// some trace and the axis is kept.
    axes: [[[f32; 4]; 4]; BATCH],
    kept: [u8; BATCH],
    /// The rotation of modes 5 and 4 offered for each block with alpha.
    rotation: [u8; BATCH],
    /// Each block's choices predicted best, the least first, as their
    /// bits, their predictions, and how many are fitted.
    listed: [[u16; Tuning::MOST_CHECKED]; BATCH],
    listed_cost: [[f32; Tuning::MOST_CHECKED]; BATCH],
    listed_count: [u8; BATCH],
    /// Whether each block is fitted a block at a time.
    alone: [bool; BATCH],
    /// The planes of every block's choice, in the order of the blocks.
    jobs: [Job; PLANES],
    /// The bin of each plane: its kind, and whether alpha's ends are
    /// pinned ([`BINS`]).
    kinds: [u8; PLANES],
    /// The planes by bin, and each plane's place in that order.
    order: [u16; PLANES + LANES],
    place: [u16; PLANES],
    /// Each plane's share of its block's bits, as fitted, in the planes'
    /// order by kind, the low 64 and the high 64, and its error: sixteen
    /// kept a group, past a group's end too, which a batch's planes,
    /// fewer than [`PLANES`] by a group at least, leave room for.
    low: [u64; PLANES],
    high: [u64; PLANES],
    errors: [u32; PLANES],
}

impl Work {
    pub(crate) const fn new() -> Self {
        Self {
            mask: [0; BATCH],
            x: [[[0; 16]; 4]; BATCH],
            ruled: [false; BATCH],
            grey: [u64::MAX; BATCH],
            two: [false; BATCH],
            tied: [0; BATCH],
            whole: [Principal {
                trace: 0.0,
                l1: 0.0,
                axis: [0.0; 4],
            }; BATCH],
            three: [false; BATCH],
            moments: [NOTHING; BATCH],
            partition: [0; BATCH],
            second: [NOTHING; BATCH],
            held: [false; BATCH],
            axes: [[[0.0; 4]; 4]; BATCH],
            kept: [0; BATCH],
            rotation: [0; BATCH],
            listed: [[0; Tuning::MOST_CHECKED]; BATCH],
            listed_cost: [[0.0; Tuning::MOST_CHECKED]; BATCH],
            listed_count: [0; BATCH],
            alone: [false; BATCH],
            jobs: [Job::NONE; PLANES],
            kinds: [0; PLANES],
            order: [0; PLANES + LANES],
            place: [0; PLANES],
            low: [0; PLANES],
            high: [0; PLANES],
            errors: [0; PLANES],
        }
    }
}

/// The moments of no pixel.
const NOTHING: Moments = Moments {
    n: 0,
    sum: [0; 4],
    products: [0; 10],
};

/// Encodes the image `pixels` into `blocks`, `across` a row, as
/// [`Effort::Fast`](crate::Effort::Fast) does a block at a time, with the
/// predictor's blocks and the fit's planes in the lanes of `simd`'s
/// vectors.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn encode_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
) -> Report {
    let weights = &weigh.weights;
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    if weights.contains(&0) {
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_by(&mut stats, &texels, weigh, &FAST, &FAMILIES);
            let packed = fitted.block.bytes();
            debug_assert_eq!(
                crate::encode::fit::pack(
                    &texels,
                    &fitted.block,
                    &weigh.at(texels.opaque()).weights
                ),
                (packed, fitted.error),
                "the fit's account against the decoder's"
            );
            *bytes = packed;
            report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
        }
        return report;
    }
    let mut start = 0;
    // The fit's lanes hold its numbers where the weights sum to little.
    let in_lanes = weigh.sum() <= LANE_WEIGHT;
    for chunk in blocks.chunks_mut(BATCH) {
        let place = Place {
            start,
            across,
            in_lanes,
        };
        batch(
            simd,
            work,
            &mut stats,
            pixels,
            chunk,
            place,
            weigh,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Where a batch is in its image: the number of its first block, and how
/// many blocks a row has; and whether its blocks are fitted in lanes.
#[derive(Clone, Copy)]
struct Place {
    start: usize,
    across: usize,
    in_lanes: bool,
}

/// Encodes the blocks `out` of the image at `place` in `work`, each
/// block's statistics made in `stats`.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn batch<S: Simd>(
    simd: S,
    work: &mut Work,
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    out: &mut [[u8; 16]],
    place: Place,
    weigh: &Weigh,
    report: &mut Report,
) {
    let count = out.len();
    let mut held = [0u8; BATCH];
    let mut free = [0u8; BATCH];
    let (mut held_count, mut free_count) = (0, 0);
    let mut texels = Texels {
        rgba: [[0; 4]; 16],
        mask: 0,
    };
    for (at, bytes) in out.iter_mut().enumerate() {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        work.three[at] = false;
        let (rows, solid) = cut(simd, pixels, left, top, &mut texels);
        work.mask[at] = texels.mask;
        let mask = work.mask[at];
        work.ruled[at] = solid.is_some();
        work.grey[at] = u64::MAX;
        if let Some(color) = solid {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let planes = planes_of(simd, &rows);
        for (plane, x) in planes.iter().zip(work.x[at].iter_mut()) {
            plane.store_slice(x);
        }
        // Opaque, as the alpha of the pixels the image has says; alpha
        // counts, so it is held.
        let opaque =
            planes[3].simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 | !mask == u16::MAX;
        if let Some(grey) = Grey::of_planes(simd, &planes, mask) {
            let coded = grey::code(simd, &grey, &weigh.at(opaque).weights);
            *bytes = coded.bytes;
            if coded.error == 0 {
                report.count(Mode::ALL[6], mask.count_ones(), 0);
                work.ruled[at] = true;
                continue;
            }
            if let Some(block) = grey::two(&grey) {
                *bytes = block.bytes();
                report.count(Mode::ALL[3], mask.count_ones(), 0);
                work.ruled[at] = true;
                continue;
            }
            work.grey[at] = coded.error;
        }
        work.held[at] = opaque;
        work.two[at] = FAST.two_colours && !opaque && two_colours(simd, &work.x[at], &planes, mask);
        work.tied[at] = tied_of(&planes, mask);
        if opaque {
            held[held_count] = at as u8;
            held_count += 1;
        } else {
            free[free_count] = at as u8;
            free_count += 1;
        }
    }
    // In the uniform metric's units, which the estimates' thresholds are
    // in: of the opaque blocks, and of the others.
    let (held_wf, wf) = (weigh.at(true).floats(), weigh.at(false).floats());

    // The whole blocks, then the partitions of those mode 6 leaves open.
    let mut open = [0u8; BATCH];
    let mut open_count = 0;
    for group in held[..held_count].chunks(LANES) {
        let settled = whole::<S, true>(simd, work, group, &held_wf);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                open[open_count] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        partition::<S, true>(simd, work, group, &held_wf);
    }
    open_count = 0;
    for group in free[..free_count].chunks(LANES) {
        let settled = whole::<S, false>(simd, work, group, &wf);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                open[open_count] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        partition::<S, false>(simd, work, group, &wf);
    }

    // The choices: partitions into three where they are asked for, and
    // the planes of each choice fitted, counted by kind. Only opaque blocks
    // are given partitions into three.
    let model = Model {
        tuning: &FAST,
        families: &FAMILIES,
        weight: held_wf,
        unit: held_wf.map(f32::to_bits) == [1f32.to_bits(); 4],
    };
    // Partitions into three, sixteen whole blocks at a time; of a block the
    // image has only some pixels of, a block at a time.
    let mut threes = [0u8; BATCH];
    let mut threes_count = 0;
    for at in 0..count {
        if !work.ruled[at] && work.three[at] && work.mask[at] == u16::MAX {
            threes[threes_count] = at as u8;
            threes_count += 1;
        }
    }
    for group in threes[..threes_count].chunks(LANES) {
        let (x, _, _) = gather::<S, 3>(simd, work, group);
        let mut ranked = Ranked::load(simd, work, group);
        let every = M::from_bitmask(simd, 0xFFFF);
        let partitions = (&held_wf, &x);
        let asked = (FAST.model_turns, every);
        if FAST.split {
            listed::rank::threes(simd, work, group, partitions, asked, &mut ranked);
        } else {
            listed::rank::threes_every(simd, partitions, asked, &mut ranked);
        }
        ranked.store(work, group);
    }
    let mut binned = Binned::NONE;
    for at in 0..count {
        if work.ruled[at] {
            continue;
        }
        let partial = work.mask[at] != u16::MAX;
        if (work.three[at] && partial) || cfg!(debug_assertions) {
            settle(stats, work, at, work.listed[at][0]);
            if work.three[at] && partial {
                threes_of(stats, &model, work, at);
            }
        }
        work.listed_count[at] = fitted_of(work, at);
        #[cfg(debug_assertions)]
        check(stats, weigh, work, at);
        // A block with alpha of two colours fitted as one more choice, as
        // the encode a block at a time fits it.
        let fitted = usize::from(work.listed_count[at]);
        if work.two[at] && !work.listed[at][..fitted].contains(&TWO_COLOURS.bits()) {
            work.listed[at][fitted % Tuning::MOST_CHECKED] = TWO_COLOURS.bits();
            work.listed_count[at] += 1;
        }
        // A block whose weights the lanes cannot hold is fitted alone; one
        // the image has only some pixels of has its planes fitted over
        // those, in the lanes with the rest.
        let alone = !place.in_lanes;
        work.alone[at] = alone;
        if alone {
            continue;
        }
        let extremes = extremes(simd, work, at);
        for place in 0..usize::from(work.listed_count[at]) {
            binned.add(work, at, work.listed[at][place], extremes);
        }
    }
    debug_assert!(binned.jobs <= PLANES, "at most six planes a block");
    fit_planes(simd, work, stats, &binned, weigh, &FAST);

    // The blocks: of each one's choices the first of the least error, its
    // planes' shares and its choice's own bits, or its choices fitted
    // alone.
    let mut job = 0;
    // The axes given a fit alone, one place changed block by block: the
    // fit reads an entry at a time, never the whole.
    let mut axes = Axes::NONE;
    for (at, bytes) in out.iter_mut().enumerate() {
        let mask = work.mask[at];
        if work.ruled[at] {
            continue;
        }
        let (bits, packed, error) = if work.alone[at] {
            fitted_alone(stats, work, at, weigh, &mut axes)
        } else {
            let (bits, packed, error, planes) = assembled(work, at, weigh, job);
            job += planes;
            (bits, packed, error)
        };
        // A grey block's bytes as one channel are written already.
        let grey = work.grey[at];
        let (bits, error) = if grey_kept((bits & 7) as u8, error, grey) {
            (6, grey)
        } else {
            *bytes = packed;
            (bits, error)
        };
        #[cfg(debug_assertions)]
        check_block(work, at, weigh, (*bytes, error));
        report.count(Mode::ALL[usize::from(bits & 7)], mask.count_ones(), error);
    }
}

/// [`encode_in`] for blocks told their choices, `told` a block: each
/// block coded as its choice says, as an encode told its choices codes it a
/// block at a time. Where the choice is a rule's, the rule's block: one
/// colour as the solid block's choice, one channel as mode 6, and two greys
/// as mode 3's first partition. Otherwise the choice's quick fit under
/// `tuning`, its planes fitted in the lanes with the rest, which hold the
/// weights `weigh` ([`tells_in_lanes`]).
pub(super) fn told_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    (told, blocks): (&[Choice], &mut [[u8; 16]]),
    across: usize,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    let mut start = 0;
    for (chunk, told) in blocks.chunks_mut(BATCH).zip(told.chunks(BATCH)) {
        let place = (start, across);
        told_batch(
            simd,
            work,
            &mut stats,
            pixels,
            (chunk, told),
            place,
            weigh,
            tuning,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Whether a quick effort's blocks told their choices are fitted in the
/// lanes under the weights `weigh`: where none is 0 and they sum to as much
/// as the lanes hold.
pub(crate) fn tells_in_lanes(weigh: &Weigh) -> bool {
    !weigh.weights.contains(&0) && weigh.sum() <= LANE_WEIGHT
}

/// [`told_in`]'s batch: the blocks `out` of the image at `place`, its first
/// and how many a row, told the choices `told`.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, what it is told, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn told_batch<S: Simd>(
    simd: S,
    work: &mut Work,
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    (out, told): (&mut [[u8; 16]], &[Choice]),
    (start, across): (usize, usize),
    weigh: &Weigh,
    tuning: &Tuning,
    report: &mut Report,
) {
    let mut texels = Texels {
        rgba: [[0; 4]; 16],
        mask: 0,
    };
    let mut binned = Binned::NONE;
    for (at, (bytes, &choice)) in out.iter_mut().zip(told).enumerate() {
        let n = start + at;
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let (rows, solid) = cut(simd, pixels, left, top, &mut texels);
        let mask = texels.mask;
        work.mask[at] = mask;
        work.ruled[at] = true;
        // The rules, where the choice is theirs.
        if choice == solid::CHOICE
            && let Some(color) = solid
        {
            let block = solid::block(color);
            *bytes = block.bytes();
            report.count(block.mode, mask.count_ones(), 0);
            continue;
        }
        let opaque = texels.opaque();
        if let Some(grey) = Grey::of(&texels) {
            if choice.mode() == Mode::ALL[6] {
                let fitted = grey::fitted(&grey, &weigh.at(opaque).weights).0;
                *bytes = fitted.block.bytes();
                report.count(fitted.block.mode, mask.count_ones(), fitted.error);
                continue;
            }
            if choice.mode() == Mode::ALL[3]
                && choice.partition() == 0
                && let Some(block) = grey::two(&grey)
            {
                *bytes = block.bytes();
                report.count(block.mode, mask.count_ones(), 0);
                continue;
            }
        }
        // The choice's planes, to be fitted in the lanes.
        let planes = planes_of(simd, &rows);
        for (plane, x) in planes.iter().zip(work.x[at].iter_mut()) {
            plane.store_slice(x);
        }
        stats.fill(&texels);
        work.moments[at] = stats.whole;
        work.held[at] = opaque;
        work.ruled[at] = false;
        work.listed[at][0] = choice.bits();
        work.listed_count[at] = 1;
        let extremes = extremes(simd, work, at);
        binned.add(work, at, choice.bits(), extremes);
    }
    debug_assert!(binned.jobs <= PLANES, "at most six planes a block");
    fit_planes(simd, work, stats, &binned, weigh, tuning);
    let mut job = 0;
    for (at, bytes) in out.iter_mut().enumerate() {
        if work.ruled[at] {
            continue;
        }
        let (bits, packed, error, planes) = assembled(work, at, weigh, job);
        job += planes;
        *bytes = packed;
        #[cfg(debug_assertions)]
        check_told(work, at, (weigh, tuning), (choice_of(bits), packed, error));
        report.count(
            Mode::ALL[usize::from(bits & 7)],
            work.mask[at].count_ones(),
            error,
        );
    }
}

/// Holds the block made of the `at`th block told its choice, its bytes and
/// error, to the fit of that choice a block at a time.
#[cfg(debug_assertions)]
fn check_told(
    work: &Work,
    at: usize,
    (weigh, tuning): (&Weigh, &Tuning),
    (choice, packed, error): (Choice, [u8; 16], u64),
) {
    let texels = texels_of(work, at);
    let stats = Stats::of(&texels);
    let fitted = super::super::fit_chosen_by(&texels, &stats, choice, weigh, tuning);
    assert_eq!(
        (packed, error),
        (fitted.block.bytes(), fitted.error),
        "the block a block at a time, told its choice"
    );
}

/// The partitions into three of the `at`th block, whose statistics are
/// `stats`, offered to its list as the predictor offers them: to the best
/// choice alone, or to a list of two.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn threes_of(stats: &Stats, model: &Model<'_>, work: &mut Work, at: usize) {
    let whole = &work.whole[at];
    if KEPT == 1 {
        let mut best = Best {
            choice: choice_of(work.listed[at][0]),
            predicted: work.listed_cost[at][0],
            any: true,
        };
        threes(stats, model, &[0, 1, 2], whole, &mut best);
        work.listed[at][0] = best.choice.bits();
        work.listed_cost[at][0] = best.predicted;
        return;
    }
    let mut out = [Candidate::NONE; KEPT];
    for (place, out) in out.iter_mut().enumerate() {
        out.choice = choice_of(work.listed[at][place]);
        out.predicted = work.listed_cost[at][place];
    }
    let mut list = List {
        out: &mut out,
        count: KEPT,
    };
    threes(stats, model, &[0, 1, 2], whole, &mut list);
    for (place, out) in out.iter().enumerate() {
        work.listed[at][place] = out.choice.bits();
        work.listed_cost[at][place] = out.predicted;
    }
}

/// The choice whose bits are `bits`, which the predictor offered.
#[cfg_attr(not(debug_assertions), inline(always))]
fn choice_of(bits: u16) -> Choice {
    let Some(choice) = Choice::from_bits(bits) else {
        unreachable!("the predictor offers only choices");
    };
    choice
}

/// How many of the `at`th block's choices are fitted: the first, and each
/// after it while it is predicted within [`Tuning::margin`] times the
/// first's, every one where there is no margin, as
/// [`rank_with`](super::rank_with) counts them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_of(work: &Work, at: usize) -> u8 {
    let cost = &work.listed_cost[at];
    let bar = FAST.margin * cost[0];
    let mut count = 1;
    while count < KEPT && (FAST.margin <= 0.0 || cost[count] <= bar) {
        count += 1;
    }
    count as u8
}

/// The `at`th block's choices fitted alone, a block at a time, each after
/// the first only while it may still beat the best so far, and the first
/// of the least error kept, as the encode a block at a time keeps it: its
/// bits, bytes and error.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_alone(
    stats: &mut Stats,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    axes: &mut Axes,
) -> (u16, [u8; 16], u64) {
    let weigh = &weigh.at(work.held[at]);
    let mut best = (0, [0; 16], u64::MAX);
    for place in 0..usize::from(work.listed_count[at]) {
        let bits = work.listed[at][place];
        let choice = settle(stats, work, at, bits);
        // A fit given up at the bound is not kept: the same block as the
        // whole fit's, in any order of its planes.
        let bound = if place == 0 { u64::MAX } else { best.2 };
        let fitted = fit_under(
            &texels_of(work, at),
            stats,
            choice,
            weigh,
            &FAST,
            bound,
            axes_of(axes, work, at, choice),
            IN_ORDER,
        );
        if place == 0 || fitted.error < best.2 {
            best = (bits, fitted.block.bytes(), fitted.error);
        }
    }
    best
}

/// The `at`th block made of the shares of its choices' planes, whose first
/// job is `job`: of its choices the first of the least error, its bits,
/// bytes and error, and how many planes its choices have.
#[cfg_attr(not(debug_assertions), inline(always))]
fn assembled(work: &Work, at: usize, weigh: &Weigh, job: usize) -> (u16, [u8; 16], u64, usize) {
    let weights = &weigh.at(work.held[at]).weights;
    let held = u16::from(work.held[at]);
    let (mut best, mut best_error, mut best_job) = (0, u64::MAX, job);
    let mut next = job;
    let size = usize::from(work.listed_count[at]);
    for (index, &bits) in work.listed[at][..size].iter().enumerate() {
        let layout = &LAYOUTS[usize::from((bits & 511) << 1 | held)];
        let mut error = 0;
        if layout.opaque {
            // A mode that stores no alpha decodes it to 255: the sum of
            // each pixel's `(255 - a)^2` from the count, the sum and the
            // sum of squares of the block's alpha.
            let whole = &work.moments[at];
            let squares = u64::from(whole.products[PAIR[3][3]]);
            let below = 65_025 * u64::from(whole.n) + squares - 510 * u64::from(whole.sum[3]);
            error = u64::from(weights[3]) * below;
        }
        let planes = usize::from(layout.count);
        for &place in &work.place[next..next + planes] {
            error += u64::from(work.errors[usize::from(place)]);
        }
        // A choice kept only where it is better than the best so far.
        if index == 0 || error < best_error {
            (best, best_error, best_job) = (index, error, next);
        }
        next += planes;
    }
    let bits = work.listed[at][best];
    let layout = &LAYOUTS[usize::from((bits & 511) << 1 | held)];
    let mut packed = layout.header;
    for &place in &work.place[best_job..best_job + usize::from(layout.count)] {
        let place = usize::from(place);
        packed |= u128::from(work.low[place]) | u128::from(work.high[place]) << 64;
    }
    (bits, packed.to_le_bytes(), best_error, next - job)
}

/// The planes of a batch's choices, a job each in the order of the blocks
/// and their choices, and how many there are of each kind: the jobs from
/// `start` to `jobs`, after those of an earlier set.
struct Binned {
    start: usize,
    jobs: usize,
    bins: [usize; BINS + 1],
}

/// The bins planes are put in order by: by kind, and in each kind those
/// whose alpha's ends are pinned after the rest, so that a group of the
/// rest is not fitted free as well, nor priced. A kind's planes are fitted
/// sixteen at a time in that order, the fewest groups, of which one at
/// most holds planes of both.
const BINS: usize = 2 * KINDS;

impl Binned {
    /// No plane yet.
    const NONE: Self = Self {
        start: 0,
        jobs: 0,
        bins: [0; BINS + 1],
    };

    /// No plane yet, after those of `before`.
    const fn after(before: &Self) -> Self {
        Self {
            start: before.jobs,
            jobs: before.jobs,
            bins: [0; BINS + 1],
        }
    }

    /// Adds the planes of the choice `bits` of the `at`th block, whose
    /// pixels at an alpha of 255 and of 0 are `extremes`, to `work`'s jobs.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(&mut self, work: &mut Work, at: usize, bits: u16, extremes: (u16, u16)) {
        self.add_planes(work, at, bits, extremes, u8::MAX);
    }

    /// Adds the planes of the choice `bits` of the `at`th block, whose
    /// pixels at an alpha of 255 and of 0 are `extremes`, to `work`'s jobs:
    /// those whose places among the choice's planes are in `which`, a bit
    /// each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add_planes(
        &mut self,
        work: &mut Work,
        at: usize,
        bits: u16,
        extremes: (u16, u16),
        which: u8,
    ) {
        let plan = (bits & 511) << 1 | u16::from(work.held[at]);
        let layout = &LAYOUTS[usize::from(plan)];
        let (high, low) = extremes;
        for index in 0..usize::from(layout.count) % 4 {
            if which >> index & 1 == 0 {
                continue;
            }
            let job = self.jobs & (PLANES - 1);
            let mask = layout.masks[index];
            // Of the subset's pixels, those the image has keep alpha.
            let pins = Job::pins_of(layout.alpha[index], mask & work.mask[at], high, low);
            work.jobs[job] = Job {
                block: at as u8,
                at: index as u8,
                plan,
                channels: layout.channels[index],
                mask,
                pins,
            };
            let bin = usize::from(layout.kinds[index]) % KINDS * 2 + usize::from(pins != 0);
            work.kinds[job] = bin as u8;
            self.bins[bin + 1] += 1;
            self.jobs += 1;
        }
    }
}

/// The pixels of the `at`th block whose alpha is 255, and those whose
/// alpha is 0, a bit each, of those the image has.
#[cfg_attr(not(debug_assertions), inline(always))]
fn extremes<S: Simd>(simd: S, work: &Work, at: usize) -> (u16, u16) {
    let alpha = u8x16::from_slice(simd, &work.x[at][3]);
    let mask = work.mask[at];
    let high = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 & mask;
    let low = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16 & mask;
    (high, low)
}

/// Fits every plane of `binned`, in order of kind, sixteen at a time,
/// under `tuning`: each plane's share and error kept in `work` at its
/// place in that order, which `work.place` gives a job.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fit_planes<S: Simd>(
    simd: S,
    work: &mut Work,
    stats: &mut Stats,
    binned: &Binned,
    weigh: &Weigh,
    tuning: &Tuning,
) {
    // The planes in order of their bins: counted, then placed, after the
    // places of any earlier set's.
    let mut bins = binned.bins;
    for bin in 0..BINS {
        bins[bin + 1] += bins[bin];
    }
    for bin in &mut bins {
        *bin += binned.start;
    }
    let starts = bins;
    for job in binned.start..binned.jobs {
        let bin = usize::from(work.kinds[job]) % BINS;
        let place = bins[bin] & (PLANES - 1);
        work.order[place] = job as u16;
        work.place[job & (PLANES - 1)] = place as u16;
        bins[bin] += 1;
    }
    for (index, kind) in KIND_LIST.iter().enumerate() {
        let (from, to) = (starts[2 * index], starts[2 * index + 2]);
        let mut at = from;
        while at < to {
            let count = (to - at).min(LANES);
            // A bin of whole blocks is fitted without the work a block at
            // the image's edge takes.
            let mut whole = true;
            for &plane in &work.order[at..at + count] {
                let block = work.jobs[usize::from(plane)].block;
                whole &= work.mask[usize::from(block)] == u16::MAX;
            }
            let (planes, kind) = ((at, count), (kind.n, kind.shape));
            if whole {
                group_of::<S, false>(simd, (work, stats), planes, kind, (weigh, tuning));
            } else {
                group_of::<S, true>(simd, (work, stats), planes, kind, (weigh, tuning));
            }
            at += count;
        }
    }
}

/// [`fit::group`] for the `count` planes at `at` of `n` channels stored
/// as `shape`, `EDGE` where a block of them is at the image's edge.
#[cfg_attr(not(debug_assertions), inline(always))]
fn group_of<S: Simd, const EDGE: bool>(
    simd: S,
    (work, stats): (&mut Work, &mut Stats),
    (at, count): (usize, usize),
    (n, shape): (u8, Shape),
    (w, t): (&Weigh, &Tuning),
) {
    match (n, fit::settings_of(&shape)) {
        (1, _) => fit::group::<S, 1, 2, EDGE>(simd, work, stats, at, count, shape, w, t),
        (2, _) => fit::group::<S, 2, 2, EDGE>(simd, work, stats, at, count, shape, w, t),
        (3, 0) => fit::group::<S, 3, 0, EDGE>(simd, work, stats, at, count, shape, w, t),
        (3, 1) => fit::group::<S, 3, 1, EDGE>(simd, work, stats, at, count, shape, w, t),
        (3, 3) => fit::group::<S, 3, 3, EDGE>(simd, work, stats, at, count, shape, w, t),
        (3, _) => fit::group::<S, 3, 2, EDGE>(simd, work, stats, at, count, shape, w, t),
        _ => fit::group::<S, 4, 0, EDGE>(simd, work, stats, at, count, shape, w, t),
    }
}

/// Holds the bytes and error made of the `at`th block, `made`, to those of
/// the encode a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check_block(work: &Work, at: usize, weigh: &Weigh, made: ([u8; 16], u64)) {
    let texels = &texels_of(work, at);
    let mut stats = Stats::EMPTY;
    let fitted = encode_by(&mut stats, texels, weigh, &FAST, &FAMILIES);
    assert_eq!(
        made,
        (fitted.block.bytes(), fitted.error),
        "the block encoded alone"
    );
    assert_eq!(
        crate::encode::fit::pack(texels, &fitted.block, &weigh.at(texels.opaque()).weights),
        made,
        "the fit's account against the decoder's"
    );
}

/// Makes `stats` the statistics of the `at`th block, with the moments of
/// the second subset of its partition into two known where the choice
/// `bits` is of that partition; the choice.
#[cfg_attr(not(debug_assertions), inline(always))]
fn settle(stats: &mut Stats, work: &Work, at: usize, bits: u16) -> Choice {
    stats.set(&work.x[at], work.mask[at], &work.moments[at]);
    let choice = choice_of(bits);
    // A choice of the partition into two predicted has its second
    // subset's moments made already.
    if choice.mode().info().subsets == 2 && choice.partition() == work.partition[at] {
        let second = SECOND[usize::from(work.partition[at] & 63)];
        stats.know(second, &work.second[at]);
    }
    choice
}

/// Makes `axes` the axes the predictor keeps for the `at`th block that the
/// fit of `choice` would find again: none for any other choice, and none
/// for a plane of no trace.
#[cfg_attr(not(debug_assertions), inline(always))]
fn axes_of<'a>(axes: &'a mut Axes, work: &Work, at: usize, choice: Choice) -> &'a Axes {
    axes.keys = [0; 7];
    let held = work.held[at];
    let whole = WHOLE_KEYS[usize::from(held)];
    match choice.mode().number() {
        6 => keep_for_fit(axes, work, at, (Axes::WHOLE, 0), whole),
        4 | 5 => {
            let rotation = usize::from(choice.rotation() & 3);
            if held && rotation == 0 {
                // Rotation 0's colours are the whole block's channels.
                keep_for_fit(axes, work, at, (Axes::ROTATION, 0), whole);
            } else if !held && rotation == usize::from(work.rotation[at]) {
                let place = (Axes::ROTATION + rotation, 1);
                keep_for_fit(axes, work, at, place, COLOUR_KEYS[rotation]);
            }
        }
        1 | 3 | 7 if choice.partition() == work.partition[at] => {
            keep_for_fit(axes, work, at, (Axes::SUBSET, 2), whole);
            keep_for_fit(axes, work, at, (Axes::SUBSET + 1, 3), whole);
            axes.partition = work.partition[at];
        }
        _ => {}
    }
    axes
}

/// Puts in `axes` at `place.0`, with `key`, the `place.1`th axis kept for
/// the `at`th block, where one is kept.
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_for_fit(axes: &mut Axes, work: &Work, at: usize, place: (usize, usize), key: u16) {
    let (to, plane) = place;
    if work.kept[at] >> plane & 1 != 0 {
        axes.planes[to] = work.axes[at][plane];
        axes.keys[to] = key;
    }
}

/// Holds the statistics `stats` made of the `at`th block, the choices
/// listed for it, how many are fitted, and the outline found of it to
/// those made a block at a time, to the bit.
#[cfg(debug_assertions)]
fn check(stats: &Stats, weigh: &Weigh, work: &Work, at: usize) {
    let weigh = &weigh.at(super::super::opaque(stats));
    let weights = &weigh.weights;
    let made = Stats::of(&texels_of(work, at));
    assert_eq!(
        (made.x, made.whole, made.mask),
        (stats.x, stats.whole, stats.mask),
        "the statistics a block at a time"
    );
    let opaque = super::super::opaque(stats);
    let mut out = [Candidate::NONE; KEPT];
    let mut axes = Axes::NONE;
    let size = FAST.checked_for(opaque);
    let wf = weigh.floats();
    let count = super::rank_by(
        stats,
        opaque,
        (weights, &wf),
        &FAST,
        &FAMILIES,
        &mut out[..size],
        &mut axes,
    );
    // The whole list, and how many of it are fitted.
    let mut expected = [(0u16, 0u32); KEPT];
    for (expected, candidate) in expected.iter_mut().zip(&out) {
        *expected = (candidate.choice.bits(), candidate.predicted.to_bits());
    }
    let mut listed = [(0u16, 0u32); KEPT];
    for (place, listed) in listed.iter_mut().enumerate() {
        *listed = (
            work.listed[at][place],
            work.listed_cost[at][place].to_bits(),
        );
    }
    let fitted = usize::from(work.listed_count[at]);
    assert_eq!((fitted, listed), (count, expected), "the predictor's list");
    let whole = &work.whole[at];
    let channels: &[usize] = if opaque { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let outline = super::principal(&stats.whole, channels, &wf, FAST.model_turns);
    let bits = |outline: &Principal| {
        [
            outline.trace.to_bits(),
            outline.l1.to_bits(),
            outline.axis[0].to_bits(),
            outline.axis[1].to_bits(),
            outline.axis[2].to_bits(),
            outline.axis[3].to_bits(),
        ]
    };
    assert_eq!(bits(whole), bits(&outline), "the predictor's outline");
}

/// Cuts the block whose top left pixel is `left` across and `top` down in
/// `pixels` into `texels`, as [`Texels::cut`] cuts it: its four rows of
/// pixels, and its one colour where every pixel the image has is the same
/// ([`Texels::solid`]).
///
/// A whole block of RGBA is four rows of sixteen bytes of the image,
/// stored and read as such: a row is never read back from the bytes stored
/// for it, nor the block in one read of more, which would wait for the
/// rows' stores to finish.
#[cfg_attr(not(debug_assertions), inline(always))]
fn cut<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    left: usize,
    top: usize,
    texels: &mut Texels,
) -> ([u8x16<S>; 4], Option<[u8; 4]>) {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let mut rows = [u8x16::splat(simd, 0); 4];
    if pixels.order == Order::Rgba && left + 4 <= width && top + 4 <= height {
        let (to, _) = texels.rgba.as_flattened_mut().as_chunks_mut::<16>();
        for (y, (row, to)) in rows.iter_mut().zip(to).enumerate() {
            let from = (top + y) * pixels.stride + 4 * left;
            *row = u8x16::from_slice(simd, &pixels.data[from..from + 16]);
            row.store_slice(to);
        }
        texels.mask = u16::MAX;
        debug_assert_eq!(*texels, Texels::cut(pixels, left, top));
        // Every pixel's four bytes as one word, held to the first's.
        let first: u32x4<S> = rows[0].bitcast();
        let first = u32x4::splat(simd, first[0]);
        let mut same = true;
        for row in &rows {
            let words: u32x4<S> = row.bitcast();
            same &= words.simd_eq(first).to_bitmask() & 15 == 15;
        }
        return (rows, same.then_some(texels.rgba[0]));
    }
    // A whole block of RGB: its rows spread to RGBA, and then as RGBA's.
    if pixels.order == Order::Rgb && left + 4 <= width && top + 4 <= height {
        let rows = crate::encode::texels::rgb_rows(simd, pixels, left, top);
        let (to, _) = texels.rgba.as_flattened_mut().as_chunks_mut::<16>();
        for (row, to) in rows.iter().zip(to) {
            row.store_slice(to);
        }
        texels.mask = u16::MAX;
        debug_assert_eq!(*texels, Texels::cut(pixels, left, top));
        let first: u32x4<S> = rows[0].bitcast();
        let first = u32x4::splat(simd, first[0]);
        let mut same = true;
        for row in &rows {
            let words: u32x4<S> = row.bitcast();
            same &= words.simd_eq(first).to_bitmask() & 15 == 15;
        }
        return (rows, same.then_some(texels.rgba[0]));
    }
    *texels = Texels::cut(pixels, left, top);
    let (from, _) = texels.rgba.as_flattened().as_chunks::<16>();
    for (row, from) in rows.iter_mut().zip(from) {
        *row = u8x16::from_slice(simd, from);
    }
    (rows, texels.solid())
}

/// Whether the pixels of a block that the image has, `mask`, take at most
/// two colours, their alpha apart: those like the first, and those like the
/// first of the rest. The block's planes are `planes`, stored as `x`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn two_colours<S: Simd>(simd: S, x: &[[u8; 16]; 4], planes: &[u8x16<S>; 4], mask: u16) -> bool {
    let rest = mask & !like(simd, x, planes, mask.trailing_zeros() as usize % 16);
    rest == 0 || rest & !like(simd, x, planes, rest.trailing_zeros() as usize % 16) == 0
}

/// The pixels of a block whose planes are `planes`, stored as `x`, of the
/// colour of its pixel `pixel`, alpha apart, a bit each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn like<S: Simd>(simd: S, x: &[[u8; 16]; 4], planes: &[u8x16<S>; 4], pixel: usize) -> u16 {
    let mut like = u16::MAX;
    for (plane, x) in planes[..3].iter().zip(x) {
        like &= plane.simd_eq(u8x16::splat(simd, x[pixel])).to_bitmask() as u16;
    }
    like
}

/// The pixels of the `at`th block, which is not of one colour, as a block
/// at a time cuts them ([`Texels::cut`]): its planes turned back, the
/// pixels the image lacks at nothing as there.
#[cfg_attr(not(debug_assertions), inline(always))]
fn texels_of(work: &Work, at: usize) -> Texels {
    let mut rgba = [[0u8; 4]; 16];
    for (pixel, rgba) in rgba.iter_mut().enumerate() {
        for (value, x) in rgba.iter_mut().zip(&work.x[at]) {
            *value = x[pixel];
        }
    }
    Texels {
        rgba,
        mask: work.mask[at],
    }
}

/// The four rows of pixels `rows`, each four pixels of red, green, blue and
/// alpha, as a plane of sixteen bytes a channel: each two rows' bytes
/// parted into the even and the odd, and those again.
#[cfg_attr(not(debug_assertions), inline(always))]
fn planes_of<S: Simd>(simd: S, rows: &[u8x16<S>; 4]) -> [u8x16<S>; 4] {
    let (even, odd) = (
        [
            simd.unzip_low_u8x16(rows[0], rows[1]),
            simd.unzip_low_u8x16(rows[2], rows[3]),
        ],
        [
            simd.unzip_high_u8x16(rows[0], rows[1]),
            simd.unzip_high_u8x16(rows[2], rows[3]),
        ],
    );
    [
        simd.unzip_low_u8x16(even[0], even[1]),
        simd.unzip_low_u8x16(odd[0], odd[1]),
        simd.unzip_high_u8x16(even[0], even[1]),
        simd.unzip_high_u8x16(odd[0], odd[1]),
    ]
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
        *out = floats_of(bytes);
    }
    out
}

/// The sixteen bytes of `bytes` as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn floats_of<S: Simd>(bytes: u8x16<S>) -> F<S> {
    let (low, high) = bytes.widen();
    let (a, b) = low.widen();
    let (c, d) = high.widen();
    quarter(a)
        .combine(quarter(b))
        .combine(quarter(c).combine(quarter(d)))
}

/// Four whole numbers under 2^31 as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn quarter<S: Simd>(v: u32x4<S>) -> f32x4<S> {
    v.cast_signed().to_float::<f32x4<S>>()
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

/// Whether each lane is not at or under nothing: [`super::something`],
/// which takes no number as some.
#[cfg_attr(not(debug_assertions), inline(always))]
fn something<S: Simd>(x: F<S>) -> M<S> {
    !x.simd_le(F::splat(x.simd, 0.0))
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
/// and `products`: whole numbers under 2^24, exact, the entries
/// [`Moments::scatter`](super::Moments::scatter) makes.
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

/// The mean weight of `channels`, as the predictor reads it: their
/// weights summed in their order, over their count.
#[cfg_attr(not(debug_assertions), inline(always))]
fn mean_of(wf: &[f32; 4], channels: &[usize]) -> f32 {
    let mut sum = 0.0;
    for &channel in channels {
        sum += wf[channel & 3];
    }
    sum / channels.len() as f32
}

/// A plane's scatter matrix in outline, a lane a plane: [`Principal`].
#[derive(Clone, Copy)]
struct Outline<S: Simd> {
    trace: F<S>,
    l1: F<S>,
    axis: [F<S>; 4],
}

/// The matrix `m` times the vector `v`, each of its entries first by its
/// weight `w`, in the order the predictor takes them.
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

/// [`super::principal_turned`] of the matrix `s` of `N` channels, three
/// or four, weighed by `w`, by `turns` multiplications before the one the
/// eigenvalue is read from, a lane a plane: the outline, whose axis is the
/// vector after those turns, and that vector one multiplication on.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn turned<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> (Outline<S>, [F<S>; N]) {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    // The trace, and the channel whose row is greatest in sum: a mask a
    // channel, the first where none is above nothing.
    let mut trace = zero;
    let mut first = [M::from_bitmask(simd, 0); N];
    first[0] = M::from_bitmask(simd, 0xFFFF);
    let mut most = zero;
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
    let some = something(trace);
    let scale = F::splat(simd, 1.0) / trace;
    let mut m = *s;
    for row in &mut m {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut column = [zero; N];
    for (i, column) in column.iter_mut().enumerate() {
        let mut entry = m[i][0];
        for k in 1..N {
            entry = pick(first[k], m[i][k], entry);
        }
        *column = entry;
    }
    for _ in 0..turns {
        column = times(&m, w, &column);
    }
    let next = times(&m, w, &column);
    let mut over = w[0] * column[0] * next[0];
    let mut under = w[0] * column[0] * column[0];
    for k in 1..N {
        over += w[k] * column[k] * next[k];
        under += w[k] * column[k] * column[k];
    }
    let estimate = trace * (over / under);
    let l1 = pick(
        under.simd_gt(zero),
        pick(estimate.simd_lt(trace), estimate, trace),
        zero,
    );
    let mut axis = [zero; 4];
    for k in 0..N {
        axis[k] = pick(some, column[k], zero);
    }
    let outline = Outline {
        trace: pick(some, trace, zero),
        l1: pick(some, l1, zero),
        axis,
    };
    (outline, next)
}

/// The outline of a plane of one channel whose entry of the scatter
/// matrix is `s`, of weight `w`, in closed form, a lane a plane: what
/// [`super::closed_of`] gives of it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn alone<S: Simd>(s: F<S>, w: F<S>) -> Outline<S> {
    let zero = F::splat(s.simd, 0.0);
    let trace = w * s;
    let some = something(trace);
    let trace = pick(some, trace, zero);
    Outline {
        trace,
        l1: trace,
        axis: [pick(some, F::splat(s.simd, 1.0), zero), zero, zero, zero],
    }
}

/// The outline of a plane of two channels whose part of the scatter
/// matrix is `s`, weighed by `w`, in closed form, a lane a plane: what
/// [`super::closed_of`] gives of it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn paired<S: Simd>(s: &[[F<S>; 2]; 2], w: &[F<S>; 2]) -> Outline<S> {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    let (a, e) = (w[0] * s[0][0], w[1] * s[1][1]);
    let trace = a + e;
    let some = something(trace);
    let half = F::splat(simd, 0.5) * (a - e);
    let root = (half * half + w[0] * w[1] * s[0][1] * s[0][1]).sqrt();
    let sum = F::splat(simd, 0.5) * trace + root;
    let l1 = pick(sum.simd_lt(trace), sum, trace);
    Outline {
        trace: pick(some, trace, zero),
        l1: pick(some, l1, zero),
        axis: [zero; 4],
    }
}

/// What the model reads of a plane, a lane a plane: what no line reaches
/// over the count, and the entry of the curves its spread is at and how
/// far along, as [`super::read_at`] finds them.
#[derive(Clone, Copy)]
struct Reading<S: Simd> {
    line: F<S>,
    knot: U<S>,
    along: F<S>,
}

/// What the model reads of a plane of `n` pixels with the outline
/// `outline`, its channels' mean weight `mean`: [`super::read_at`], its
/// quotients by the count and its square, and the place found as
/// [`Place::of`](super::Place::of) finds it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn read<S: Simd>(outline: &Outline<S>, n: F<S>, mean: f32) -> Reading<S> {
    let simd = n.simd;
    let line = (outline.trace - outline.l1) / n;
    let spread = outline.l1 / (n * n);
    // A quotient by 1 is the number itself, to the bit.
    let spread = if mean.to_bits() == 1f32.to_bits() {
        spread
    } else {
        spread / F::splat(simd, mean)
    };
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

/// Each lane's entry at its place `knot`, under 32, of each of three
/// columns: picked out by one shuffle of each column's bytes where AVX-512
/// has it, and read a lane at a time elsewhere, where the shuffle takes many
/// instructions. The same numbers either way.
#[cfg_attr(not(debug_assertions), inline(always))]
fn entries_at<S: Simd>(
    simd: S,
    columns: (&[f32; 32], &[f32; 32], &[f32; 32]),
    knot: U<S>,
) -> (F<S>, F<S>, F<S>) {
    let (first_column, second_column, third_column) = columns;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        // The bytes of each lane's entry: four from four times its place.
        let first = (knot & U::splat(simd, 31)) << 2;
        let bytes = first | (first << 8) | (first << 16) | (first << 24);
        let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
        return (
            entries(simd, first_column, indices),
            entries(simd, second_column, indices),
            entries(simd, third_column, indices),
        );
    }
    let knots: [u32; LANES] = knot.into();
    let (mut first, mut second, mut third) = ([0f32; LANES], [0f32; LANES], [0f32; LANES]);
    for (lane, &knot) in knots.iter().enumerate() {
        let knot = (knot & 31) as usize;
        first[lane] = first_column[knot];
        second[lane] = second_column[knot];
        third[lane] = third_column[knot];
    }
    (
        F::from_slice(simd, &first),
        F::from_slice(simd, &second),
        F::from_slice(simd, &third),
    )
}

/// The error each of the kinds `kinds` of `curves` predicts for a plane of
/// `n` pixels read at `reading`, its channels' mean weight `mean`:
/// [`Laid::costs`](super::super::model::Laid::costs) a lane a plane,
/// nothing for the kinds not asked for. Each lane's entry of a kind's
/// curve is picked out of the kind's 32 by its place among them: by a
/// shuffle where AVX-512 has it, a lane at a time elsewhere
/// ([`entries_at`]).
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn costs<S: Simd>(
    curves: &Columns,
    n: F<S>,
    reading: &Reading<S>,
    mean: f32,
    kinds: [bool; 4],
) -> [F<S>; 4] {
    let simd = n.simd;
    let mut costs = [F::splat(simd, 0.0); 4];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        // The bytes of each lane's entry: four from four times its place.
        let first = reading.knot << 2;
        let bytes = first | (first << 8) | (first << 16) | (first << 24);
        let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
        for kind in 0..4 {
            if kinds[kind] {
                let at = entries(simd, &curves.at[kind], indices);
                let step = entries(simd, &curves.step[kind], indices);
                let read = at + reading.along * step;
                // A product by 1 is the number itself, to the bit.
                let per = F::splat(simd, mean) * read;
                costs[kind] = F::splat(simd, curves.line[kind]) * reading.line + n * per;
            }
        }
        return costs;
    }
    // Elsewhere each lane's entries read a lane at a time: the same numbers.
    let knots: [u32; LANES] = reading.knot.into();
    for kind in 0..4 {
        if kinds[kind] {
            let (mut at, mut step) = ([0f32; LANES], [0f32; LANES]);
            for (lane, &knot) in knots.iter().enumerate() {
                let knot = (knot & 31) as usize;
                at[lane] = curves.at[kind][knot];
                step[lane] = curves.step[kind][knot];
            }
            let read = F::from_slice(simd, &at) + reading.along * F::from_slice(simd, &step);
            let per = F::splat(simd, mean) * read;
            costs[kind] = F::splat(simd, curves.line[kind]) * reading.line + n * per;
        }
    }
    costs
}

/// A list of choices in lanes, a lane a block, that takes a choice offered
/// after every one offered before it, as the predictor's list does.
trait Offered<S: Simd> {
    /// Offers `choice`, predicted at `cost`, in every lane.
    fn offer(&mut self, choice: U<S>, cost: F<S>);
}

impl<S: Simd> Offered<S> for Ranked<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        Ranked::offer(self, choice, cost);
    }
}

/// The choice predicted best so far, a lane a block, and its prediction:
/// [`Best`], or the list of [`KEPT`], the least first: each place's
/// choice as its bits and its prediction, infinity where none is yet.
#[derive(Clone, Copy)]
struct Ranked<S: Simd> {
    choice: [U<S>; KEPT],
    cost: [F<S>; KEPT],
}

impl<S: Simd> Ranked<S> {
    /// The first choice offered, `choice` at `cost`, in every lane.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn first(simd: S, choice: U<S>, cost: F<S>) -> Self {
        let mut ranked = Self {
            choice: [choice; KEPT],
            cost: [F::splat(simd, f32::INFINITY); KEPT],
        };
        ranked.cost[0] = cost;
        ranked
    }

    /// [`Best::offer`], or a list's, in every lane, after every choice
    /// offered before it: taken at the place of the first it is not
    /// predicted at or over, the rest moved down, so that of two alike the
    /// one offered first stays first.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        for at in (1..KEPT).rev() {
            let before = !cost.simd_ge(self.cost[at - 1]);
            let here = !cost.simd_ge(self.cost[at]);
            self.cost[at] = pick(before, self.cost[at - 1], pick(here, cost, self.cost[at]));
            self.choice[at] =
                before.select(self.choice[at - 1], here.select(choice, self.choice[at]));
        }
        let keep = cost.simd_ge(self.cost[0]);
        self.choice[0] = keep.select(self.choice[0], choice);
        self.cost[0] = pick(keep, self.cost[0], cost);
    }

    /// The choices and predictions of the blocks of `group` as kept.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: S, work: &Work, group: &[u8]) -> Self {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[0f32; LANES]; KEPT];
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                choices[place][lane] = u32::from(work.listed[at][place]);
                costs[place][lane] = work.listed_cost[at][place];
            }
        }
        let mut ranked = Self::first(simd, U::splat(simd, 0), F::splat(simd, 0.0));
        for place in 0..KEPT {
            ranked.choice[place] = U::from_slice(simd, &choices[place]);
            ranked.cost[place] = vector(simd, &costs[place]);
        }
        ranked
    }

    /// Keeps the choices and predictions of the blocks of `group`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(&self, work: &mut Work, group: &[u8]) {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[0f32; LANES]; KEPT];
        for place in 0..KEPT {
            choices[place] = self.choice[place].into();
            costs[place] = self.cost[place].into();
        }
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                work.listed[at][place] = choices[place][lane] as u16;
                work.listed_cost[at][place] = costs[place][lane];
            }
        }
    }

    /// Offers modes 5 and 4 at `predicted`, four rotations a family and
    /// infinity past the twelfth, in the predictor's order: to a list of one
    /// only the least, the first of the least, which it takes as it would
    /// take them all; `least` gives the least and its choice.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer_rotated(&mut self, simd: S, predicted: &[F<S>; 16], least: (U<S>, F<S>)) {
        if KEPT == 1 {
            self.offer(least.0, least.1);
            return;
        }
        for (&bits, &cost) in ROTATED.iter().zip(predicted) {
            self.offer(U::splat(simd, u32::from(bits)), cost);
        }
    }
}

/// Of the predictions of modes 5 and 4, `predicted`, four rotations a
/// family and infinity past the twelfth, the least and its choice, a lane
/// a block: found by neighbours, of two alike the earlier, as the
/// predictor finds it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn least<S: Simd>(simd: S, predicted: &[F<S>; 16]) -> (U<S>, F<S>) {
    let mut values = *predicted;
    let mut choices = [U::splat(simd, u32::from(ROTATED[0])); 16];
    for (choice, &bits) in choices.iter_mut().zip(&ROTATED) {
        *choice = U::splat(simd, u32::from(bits));
    }
    for width in [8, 4, 2, 1] {
        for at in 0..width {
            let (low, high) = (values[2 * at], values[2 * at + 1]);
            let take = high.simd_lt(low);
            values[at] = pick(take, high, low);
            choices[at] = take.select(choices[2 * at + 1], choices[2 * at]);
        }
    }
    (choices[0], values[0])
}

/// Mode 6's prediction for the blocks of `group`, then that of modes 5 and
/// 4 offered after it, kept in `work` with each block's outline: what
/// `whole_lean` does, opaque blocks' where `HELD` and others' otherwise.
/// Whether mode 6 settles each block, a bit a lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole<S: Simd, const HELD: bool>(simd: S, work: &mut Work, group: &[u8], wf: &[f32; 4]) -> u64 {
    if HELD {
        let (x, _, n) = gather::<S, 3>(simd, work, group);
        let (sum, products) = sums::<S, 3>(&x);
        keep_moments::<S, 3>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 3>(n, &sum, &products);
        held_whole(simd, work, group, wf, n, &s)
    } else {
        let (x, _, n) = gather::<S, 4>(simd, work, group);
        let (sum, products) = sums::<S, 4>(&x);
        keep_moments::<S, 4>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 4>(n, &sum, &products);
        free_whole(simd, work, group, wf, n, &s)
    }
}

/// Keeps in `kept` the moments of some pixels of each of the blocks of
/// `group`, their counts `n` and their sums `sum` and `products` in the
/// blocks' first `C` channels: all four, or the colours of opaque blocks,
/// whose alpha's sums are those of 255 at every pixel. Every number is a
/// whole number under 2^24, exact.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_moments<S: Simd, const C: usize>(
    kept: &mut [Moments; BATCH],
    group: &[u8],
    n: F<S>,
    sum: &[F<S>; C],
    products: &[[F<S>; C]; C],
) {
    let simd = n.simd;
    let counts = whole_numbers(n);
    let mut sums = [[0u32; LANES]; 4];
    let mut pairs = [[0u32; LANES]; 10];
    for c in 0..4 {
        sums[c] = if c < C {
            whole_numbers(sum[c])
        } else {
            whole_numbers(F::splat(simd, 255.0) * n)
        };
        for d in c..4 {
            pairs[PAIR[c][d]] = if d < C {
                whole_numbers(products[c % C][d % C])
            } else if c < C {
                whole_numbers(F::splat(simd, 255.0) * sum[c])
            } else {
                whole_numbers(F::splat(simd, 65_025.0) * n)
            };
        }
    }
    for (lane, &at) in group.iter().enumerate() {
        let moments = &mut kept[usize::from(at)];
        moments.n = counts[lane];
        for (sum, sums) in moments.sum.iter_mut().zip(&sums) {
            *sum = sums[lane];
        }
        for (product, pairs) in moments.products.iter_mut().zip(&pairs) {
            *product = pairs[lane];
        }
    }
}

/// The colours of the block whose planes are `planes` equal to another on
/// every pixel of `mask` ([`Moments::tied`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn tied_of<S: Simd>(planes: &[u8x16<S>; 4], mask: u16) -> u8 {
    // No closure over vectors: it would be built without the caller's
    // instruction set.
    let lacking = !mask;
    let red_green = planes[0].simd_eq(planes[1]).to_bitmask() as u16 | lacking == u16::MAX;
    let red_blue = planes[0].simd_eq(planes[2]).to_bitmask() as u16 | lacking == u16::MAX;
    let green_blue = planes[1].simd_eq(planes[2]).to_bitmask() as u16 | lacking == u16::MAX;
    tied(red_green, red_blue, green_blue)
}

/// `predicted`, four rotations of modes 5 and 4 a family, at infinity, and
/// so never taken, where the rotation would part colours that the block of
/// that lane of `group` has tied ([`Moments::tied`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn untie<S: Simd, const N: usize>(
    simd: S,
    work: &Work,
    group: &[u8],
    predicted: &mut [F<S>; N],
) {
    let mut tied = [0u32; LANES];
    let mut any = 0;
    for (tied, &at) in tied.iter_mut().zip(group) {
        *tied = u32::from(work.tied[usize::from(at)]);
        any |= *tied;
    }
    if any == 0 {
        return;
    }
    let tied = U::from_slice(simd, &tied);
    let infinity = F::splat(simd, f32::INFINITY);
    for rotation in 1..4 {
        let bit = U::splat(simd, 1 << (rotation - 1));
        let parts = (tied & bit).simd_eq(bit);
        for family in 0..3 {
            let at = 4 * family + rotation;
            predicted[at] = pick(parts, infinity, predicted[at]);
        }
    }
}

/// Each lane of `x`, a whole number under 2^24, as one.
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole_numbers<S: Simd>(x: F<S>) -> [u32; LANES] {
    x.to_int::<U<S>>().into()
}

/// [`whole`] for opaque blocks, of the scatter matrix `s` of their colours
/// and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_whole<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    n: F<S>,
    s: &[[F<S>; 3]; 3],
) -> u64 {
    let colours = [0, 1, 2];
    let mean = mean_of(wf, &colours);
    let turns = Tuning::FAST.model_turns;
    let (six, six_next) = turned::<S, 3>(s, &weighed(simd, wf, colours), turns);
    keep_axis(work, group, 0, &six_next, something(six.trace));
    let reading = read(&six, n, mean);
    let laid = &CURVES;
    let six_cost = costs(&laid.six, n, &reading, mean, [true, false, false, false])[0];
    let settled = six_cost.simd_lt(F::splat(simd, FAST.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 16];
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held, which is not fitted.
    let colour = costs(&laid.colour, n, &reading, mean, FAMILY_KINDS);
    for family in 0..3 {
        predicted[4 * family] = colour[family];
    }
    for rotation in 1..4 {
        let alone_at = rotation - 1;
        let pair = [[1, 2], [0, 2], [0, 1]][alone_at];
        let two = paired(&part(s, pair), &weighed(simd, wf, pair));
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_two = mean_of(wf, &pair);
        let colours = costs(
            &laid.paired,
            n,
            &read(&two, n, mean_two),
            mean_two,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = colours[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    let six_bits = U::splat(simd, u32::from(super::choice(6, 0, 0, false).bits()));
    let mut ranked = Ranked::first(simd, six_bits, six_cost);
    ranked.offer_rotated(simd, &predicted, least(simd, &predicted));
    keep(work, group, &ranked, &six);
    settled.to_bitmask()
}

/// [`whole`] for blocks with alpha, of the scatter matrix `s` of their
/// four channels and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn free_whole<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    n: F<S>,
    s: &[[F<S>; 4]; 4],
) -> u64 {
    let every = [0, 1, 2, 3];
    let mean = mean_of(wf, &every);
    let turns = Tuning::FAST.model_turns;
    let (six, six_next) = turned::<S, 4>(s, &weighed(simd, wf, every), turns);
    keep_axis(work, group, 0, &six_next, something(six.trace));
    let zero = F::splat(simd, 0.0);
    let no = M::from_bitmask(simd, 0);
    let mut nexts = [([zero; 3], no); 4];
    let laid = &CURVES;
    let six_cost = costs(
        &laid.six,
        n,
        &read(&six, n, mean),
        mean,
        [false, true, false, false],
    )[1];
    let settled = six_cost.simd_lt(F::splat(simd, FAST.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 16];
    for rotation in 0..4 {
        let colours = COLOURS[rotation];
        let alone_at = ALONE[rotation];
        let w = weighed(simd, wf, colours);
        let (three, next) = turned::<S, 3>(&part(s, colours), &w, turns);
        nexts[rotation] = (next, something(three.trace));
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_three = mean_of(wf, &colours);
        let colour = costs(
            &laid.colour,
            n,
            &read(&three, n, mean_three),
            mean_three,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = colour[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    let six_bits = U::splat(simd, u32::from(super::choice(6, 0, 0, false).bits()));
    let mut ranked = Ranked::first(simd, six_bits, six_cost);
    let (choice, cost) = least(simd, &predicted);
    ranked.offer_rotated(simd, &predicted, (choice, cost));
    keep(work, group, &ranked, &six);
    // The axis of the colours of the rotation predicted least.
    let rotation = (choice >> 3) & U::splat(simd, 3);
    let (mut next, mut some) = nexts[0];
    for (at, &(other, other_some)) in nexts.iter().enumerate().skip(1) {
        let here = rotation.simd_eq(U::splat(simd, at as u32));
        for (next, &other) in next.iter_mut().zip(&other) {
            *next = pick(here, other, *next);
        }
        some = (here & other_some) | (!here & some);
    }
    keep_axis(work, group, 1, &next, some);
    let rotations: [u32; LANES] = rotation.into();
    for (lane, &at) in group.iter().enumerate() {
        work.rotation[usize::from(at)] = rotations[lane] as u8;
    }
    settled.to_bitmask()
}

/// Keeps the `plane`th axis of each block of `group`, `next`, where `some`,
/// and none otherwise. The first, mode 6's, is kept before the others, and
/// clears them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_axis<S: Simd, const N: usize>(
    work: &mut Work,
    group: &[u8],
    plane: usize,
    next: &[F<S>; N],
    some: M<S>,
) {
    let mut axes = [[0f32; LANES]; N];
    for (axes, next) in axes.iter_mut().zip(next) {
        *axes = (*next).into();
    }
    let some = some.to_bitmask();
    for (lane, &at) in group.iter().enumerate() {
        let at = usize::from(at);
        for (k, axes) in axes.iter().enumerate() {
            work.axes[at][plane][k] = axes[lane];
        }
        let bit = u8::from(some >> lane & 1 != 0) << plane;
        work.kept[at] = if plane == 0 { bit } else { work.kept[at] | bit };
    }
}

/// Keeps the choices `ranked` of the blocks of `group`, and the outline
/// `six` of each in mode 6's channels.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep<S: Simd>(work: &mut Work, group: &[u8], ranked: &Ranked<S>, six: &Outline<S>) {
    ranked.store(work, group);
    let trace: [f32; LANES] = six.trace.into();
    let l1: [f32; LANES] = six.l1.into();
    let axes: [[f32; LANES]; 4] = [
        six.axis[0].into(),
        six.axis[1].into(),
        six.axis[2].into(),
        six.axis[3].into(),
    ];
    for (lane, &at) in group.iter().enumerate() {
        let whole = &mut work.whole[usize::from(at)];
        whole.trace = trace[lane];
        whole.l1 = l1[lane];
        for (k, axes) in axes.iter().enumerate() {
            whole.axis[k] = axes[lane];
        }
    }
}

/// The partitions into two of the blocks of `group`, which mode 6 did not
/// settle, predicted and offered: the rest of what the predictor does for
/// them before partitions into three, opaque blocks' where `HELD`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition<S: Simd, const HELD: bool>(simd: S, work: &mut Work, group: &[u8], wf: &[f32; 4]) {
    if HELD {
        let (x, masks, n) = gather::<S, 3>(simd, work, group);
        partition_of::<S, 3>(simd, work, group, wf, &x, masks, n);
    } else {
        let (x, masks, n) = gather::<S, 4>(simd, work, group);
        partition_of::<S, 4>(simd, work, group, wf, &x, masks, n);
    }
}

/// [`partition`] of the blocks of `group` in `C` channels, three where
/// they are opaque: their pixels `x`, which of them the image has,
/// `masks`, and how many, `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_of<S: Simd, const C: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; C],
    masks: U<S>,
    n: F<S>,
) {
    let held = C == 3;
    let zero = F::splat(simd, 0.0);
    let (sum, products) = sums::<S, C>(x);
    let mut ranked = Ranked::load(simd, work, group);
    let mut channels = [0usize; C];
    for (k, channel) in channels.iter_mut().enumerate() {
        *channel = k;
    }
    let w = weighed(simd, wf, channels);
    // Each pixel's place along the whole block's axis, nothing where the
    // image lacks it, and its side of their mean: the shortlist's.
    let mut axis = [[0f32; LANES]; 4];
    for (lane, &at) in group.iter().enumerate() {
        for (k, axis) in axis.iter_mut().enumerate() {
            axis[lane] = work.whole[usize::from(at)].axis[k];
        }
    }
    let mut scale = [zero; C];
    for k in 0..C {
        scale[k] = w[k] * vector(simd, &axis[k]);
    }
    let mut at = [zero; 16];
    let mut total = zero;
    for (p, at) in at.iter_mut().enumerate() {
        let mut place = scale[0] * x[0][p];
        for k in 1..C {
            place += scale[k] * x[k][p];
        }
        *at = pick(bit(simd, masks, p), place, zero);
        total += *at;
    }
    let mut upper = U::splat(simd, 0);
    for (p, &at) in at.iter().enumerate() {
        let over = (n * at).simd_gt(total);
        upper |= over.select(U::splat(simd, 1 << p), U::splat(simd, 0));
    }
    upper &= masks;
    let partition = nearest(simd, upper, masks);
    // The partition's second subset, and its sums under its mask; the
    // first's are the block's less those.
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
    keep_moments::<S, C>(
        &mut work.second,
        group,
        second_n,
        &second_sum,
        &second_products,
    );
    for (lane, &at) in group.iter().enumerate() {
        work.partition[usize::from(at)] = parts[lane] as u8;
    }
    let mean = mean_of(wf, &channels);
    let kinds = if held {
        [true, true, false, false]
    } else {
        [false, false, true, false]
    };
    let mut cost = [[zero; 4]; 2];
    for (subset, (cost, (count, sum, products))) in cost
        .iter_mut()
        .zip([
            (first_n, &first_sum, &first_products),
            (second_n, &second_sum, &second_products),
        ])
        .enumerate()
    {
        let s = scatter::<S, C>(count, sum, products);
        let (outline, next) = turned::<S, C>(&s, &w, Tuning::FAST.model_turns);
        keep_axis(work, group, 2 + subset, &next, something(outline.trace));
        let parts = costs(
            &CURVES.two,
            count,
            &read(&outline, count, mean),
            mean,
            kinds,
        );
        // A subset of no pixel costs nothing.
        let some = count.simd_ne(zero);
        for (cost, part) in cost.iter_mut().zip(parts) {
            *cost = pick(some, part, zero);
        }
    }
    let partition_bits = partition << 3;
    if held {
        ranked.offer(partition_bits | U::splat(simd, 1), cost[0][0] + cost[1][0]);
        ranked.offer(partition_bits | U::splat(simd, 3), cost[0][1] + cost[1][1]);
    } else {
        ranked.offer(partition_bits | U::splat(simd, 7), cost[0][2] + cost[1][2]);
    }
    ranked.store(work, group);
    // Partitions into three for opaque blocks nothing listed yet predicts
    // under the setting.
    if held {
        let three = ranked.cost[0]
            .simd_ge(F::splat(simd, FAST.settle_three))
            .to_bitmask();
        for (lane, &at) in group.iter().enumerate() {
            work.three[usize::from(at)] = three >> lane & 1 != 0;
        }
    }
}

/// The first partition into two nearest the split of each lane's pixels
/// `present` into `upper` and the rest, either way round:
/// [`super::nearest`] a lane a block.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// SplitMix64.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A made-up image of `width` by `height` pixels: ramps, noise, hard
    /// edges, flat runs, small steps and alpha of every kind, a kind a row
    /// of blocks; where `soft`, alpha's soft edges among them.
    pub(super) fn image(width: usize, height: usize, seed: u64, soft: bool) -> Vec<u8> {
        let mut state = seed;
        let mut rgba = vec![0u8; 4 * width * height];
        for y in 0..height {
            let kind = (y / 4) % 6;
            for x in 0..width {
                let noise = next(&mut state).to_le_bytes();
                let at = 4 * (y * width + x);
                for channel in 0..4 {
                    let ramp = ((x * 37 + y * 11 + channel * 53) % 256) as u8;
                    rgba[at + channel] = match kind {
                        0 => ramp,
                        1 => noise[channel],
                        2 => {
                            if noise[4] & 1 == 0 {
                                30
                            } else {
                                220
                            }
                        }
                        3 => ramp / 8 + noise[channel] % 3,
                        4 => ramp ^ (noise[channel] & 7),
                        _ => {
                            if noise[6].is_multiple_of(5) {
                                noise[channel]
                            } else {
                                90
                            }
                        }
                    };
                }
                match (y / 4 + x / 4) % if soft { 5 } else { 4 } {
                    0 => rgba[at + 3] = 255,
                    1 => rgba[at + 3] = if noise[5].is_multiple_of(4) { 0 } else { 255 },
                    // A soft edge: 0 and 255, and alpha just off them.
                    2 if soft => {
                        rgba[at + 3] = match noise[5] % 4 {
                            0 => 0,
                            1 => 255,
                            2 => noise[7] % 6,
                            _ => 255 - noise[7] % 6,
                        };
                    }
                    _ => {}
                }
            }
        }
        rgba
    }

    /// The image `pixels` encoded as [`Effort::Fast`](crate::Effort::Fast)
    /// encodes a block at a time.
    fn by_block(
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        across: usize,
        weigh: &Weigh,
    ) -> Report {
        let mut report = Report::default();
        let mut stats = Stats::EMPTY;
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_by(&mut stats, &texels, weigh, &FAST, &FAMILIES);
            *bytes = fitted.block.bytes();
            report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
        }
        report
    }

    /// The encode with the predictor's blocks and the fit's planes in lanes
    /// makes the blocks and the report of the encode a block at a time, at
    /// every instruction set the machine has, the scalar fallback included,
    /// under several metrics (weights that sum to as much as the fit's
    /// lanes hold, and to more): on a thread of a large stack, since the
    /// fallback's lanes, one at a time and unoptimised, take far more than a
    /// test thread has.
    #[test]
    fn every_level_makes_the_blocks_of_a_block_at_a_time() {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(every_level_alike)
            .expect("a thread")
            .join()
            .expect("no panic");
    }

    fn every_level_alike() {
        // One batch with blocks past the image's edges, several, and
        // alpha's soft edges.
        for (width, height, seed, soft) in [
            (37, 29, 7, false),
            (130, 45, 8, false),
            (37, 29, 7, true),
            (130, 45, 8, true),
        ] {
            let rgba = image(width, height, seed, soft);
            let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
            let across = width.div_ceil(4);
            let count = across * height.div_ceil(4);
            // Read in their unit, as an encode reads them, and an opaque
            // block's apart.
            for weigh in [
                [1; 4],
                [3, 5, 1, 0],
                [1, 1, 1, 7],
                [2, 1, 1, 1],
                [1, 2, 3, 4],
                [0, 1, 1, 1],
                [9, 1, 1, 244],
                [200, 30, 20, 6],
            ]
            .map(Weigh::normalised)
            .into_iter()
            .chain([Weigh::perceptual(crate::Effort::Fast)])
            {
                let mut first = vec![[0u8; 16]; count];
                let expected = by_block(&pixels, &mut first, across, &weigh);
                for level in crate::decode::every_level() {
                    let mut blocks = vec![[0u8; 16]; count];
                    let report =
                        super::super::encode_image(level, &pixels, &mut blocks, across, &weigh);
                    assert!(
                        blocks == first && report == expected,
                        "{level:?}, {weigh:?}"
                    );
                }
            }
        }
    }
}
