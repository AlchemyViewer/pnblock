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
//!    5 and 4, the least of which is offered after mode 6.
//! 3. **The partition.** The blocks mode 6 does not settle go into a second
//!    bin. Each one's partition into two nearest the split of its pixels by
//!    which side of their mean they lie on along its axis is found, and
//!    predicted in modes 1 and 3, or 7, sixteen at a time again.
//! 4. **The choices.** An opaque block that nothing so far predicts low is
//!    offered a partition into three by the predictor's own way, a block
//!    at a time, which few blocks take.
//! 5. **The fit.** Each choice is cut into its planes, and the planes are
//!    binned by how they are stored and fitted sixteen at a time, a plane a
//!    lane, by the quick fit's steps ([`fit`]). A block is its planes'
//!    shares of its bits and its choice's own.
//!
//! Every lane takes the operations the predictor and the quick fit take for
//! its block, on the same numbers in the same order, so each block's choice
//! is the predictor's, and its bytes those of the encode a block at a time,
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

use super::super::lean::lanes::{KIND_LIST, KINDS};
use super::super::model::{KNOTS, Principal};
use super::super::quick::LANE_WEIGHT;
use super::super::stats::{Moments, PAIR, SECOND, Stats};
use super::super::{FAST, IN_ORDER, Tuning, encode_with, fit_under};
use super::{
    Axes, Best, Families, M1, M3, M4_COLOR_2, M4_COLOR_3, M4_LONE_2, M4_LONE_3, M4_PAIR_2,
    M4_PAIR_3, M5_COLOR, M5_LONE, M5_PAIR, M6, M6_HELD, M7, Model, threes,
};

/// Blocks a vector's lanes hold.
const LANES: usize = 16;

/// Blocks a batch holds: enough that the bins of a batch fill most of
/// their lanes.
const BATCH: usize = 128;

/// Planes a batch's choices can have: three a block at most for one
/// choice, and as many blocks of several choices as fill it; a power of
/// two, which a place is held within by a mask.
const PLANES: usize = (8 * BATCH).next_power_of_two();

mod fit;
pub(super) mod listed;
use fit::{Job, LAYOUTS};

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
    /// Each block's pixels, as a block at a time cuts them.
    texels: [Texels; BATCH],
    /// Each block's channels as planes, the pixels the image lacks at
    /// nothing.
    x: [[[u8; 16]; 4]; BATCH],
    /// Each block's one colour, where it has one.
    solid: [Option<[u8; 4]>; BATCH],
    /// Each block's choice predicted best so far, as its bits, and its
    /// prediction.
    choice: [u16; BATCH],
    cost: [f32; BATCH],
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
    /// Where an effort fits several choices a block: each block's, as
    /// their bits, their predictions, and how many.
    listed: [[u16; Tuning::MOST_CHECKED]; BATCH],
    listed_cost: [[f32; Tuning::MOST_CHECKED]; BATCH],
    listed_count: [u8; BATCH],
    /// Whether each block is fitted a block at a time.
    alone: [bool; BATCH],
    /// The planes of every block's choice, in the order of the blocks.
    jobs: [Job; PLANES],
    /// The kind of each plane.
    kinds: [u8; PLANES],
    /// The planes by kind, and each plane's place in that order.
    order: [u16; PLANES + LANES],
    place: [u16; PLANES],
    /// Each plane's share of its block's bits, as fitted, in the planes'
    /// order by kind, the low 64 and the high 64, and its error: sixteen
    /// kept a group, past a group's end too.
    low: [u64; PLANES + LANES],
    high: [u64; PLANES + LANES],
    errors: [u32; PLANES + LANES],
}

impl Work {
    pub(crate) const fn new() -> Self {
        Self {
            texels: [Texels {
                rgba: [[0; 4]; 16],
                mask: 0,
            }; BATCH],
            x: [[[0; 16]; 4]; BATCH],
            solid: [None; BATCH],
            choice: [0; BATCH],
            cost: [0.0; BATCH],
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
            low: [0; PLANES + LANES],
            high: [0; PLANES + LANES],
            errors: [0; PLANES + LANES],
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
    weights: &[u32; 4],
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    if weights.contains(&0) {
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_with(&mut stats, &texels, weights, &FAST, &FAMILIES);
            let packed = fitted.block.bytes();
            debug_assert_eq!(
                crate::encode::fit::pack(&texels, &fitted.block, weights),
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
    let in_lanes = weights.iter().sum::<u32>() <= LANE_WEIGHT;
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
            weights,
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
    weights: &[u32; 4],
    report: &mut Report,
) {
    let count = out.len();
    let mut held = [0u8; BATCH];
    let mut free = [0u8; BATCH];
    let (mut held_count, mut free_count) = (0, 0);
    for at in 0..count {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        work.three[at] = false;
        let (rows, solid) = cut(simd, pixels, left, top, &mut work.texels[at]);
        work.solid[at] = solid;
        if solid.is_some() {
            continue;
        }
        let planes = planes_of(simd, &rows);
        for (plane, x) in planes.iter().zip(work.x[at].iter_mut()) {
            plane.store_slice(x);
        }
        // Opaque, as the sum of alpha over the pixels the image has says;
        // alpha counts, so it is held.
        let mask = work.texels[at].mask;
        let opaque =
            planes[3].simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 | !mask == u16::MAX;
        work.held[at] = opaque;
        if opaque {
            held[held_count] = at as u8;
            held_count += 1;
        } else {
            free[free_count] = at as u8;
            free_count += 1;
        }
    }
    let mut wf = [0f32; 4];
    for (wf, &weight) in wf.iter_mut().zip(weights) {
        *wf = weight as f32;
    }

    // The whole blocks, then the partitions of those mode 6 leaves open.
    let mut open = [0u8; BATCH];
    let mut open_count = 0;
    for group in held[..held_count].chunks(LANES) {
        let settled = whole::<S, true>(simd, work, group, &wf);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                open[open_count] = at;
                open_count += 1;
            }
        }
    }
    for group in open[..open_count].chunks(LANES) {
        partition::<S, true>(simd, work, group, &wf);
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
    // each choice's planes, counted by kind.
    let model = Model {
        tuning: &FAST,
        families: &FAMILIES,
        weight: wf,
        unit: *weights == [1; 4],
    };
    let mut binned = Binned::NONE;
    for at in 0..count {
        if work.solid[at].is_some() {
            continue;
        }
        if work.three[at] || cfg!(debug_assertions) {
            let choice = settle(stats, work, at);
            let mut best = Best {
                choice,
                predicted: work.cost[at],
                any: true,
            };
            if work.three[at] {
                threes(stats, &model, &[0, 1, 2], &work.whole[at], &mut best);
            }
            #[cfg(debug_assertions)]
            check(&work.texels[at], stats, weights, &work.whole[at], &best);
            work.choice[at] = best.choice.bits();
        }
        // A block the image has only some pixels of is fitted alone.
        let alone = !place.in_lanes || work.texels[at].mask != u16::MAX;
        work.alone[at] = alone;
        if alone {
            continue;
        }
        let extremes = extremes(simd, work, at);
        binned.add(work, at, work.choice[at], extremes);
    }
    debug_assert!(binned.jobs <= PLANES, "at most three planes a block");
    fit_planes(simd, work, stats, &binned, weights, &FAST);

    // The blocks: each one's planes' shares and its choice's own bits, or
    // its choice fitted alone.
    let mut job = 0;
    // The axes given a fit alone, one place changed block by block: the
    // fit reads an entry at a time, never the whole.
    let mut axes = Axes::NONE;
    for (at, bytes) in out.iter_mut().enumerate() {
        let mask = work.texels[at].mask;
        if let Some(color) = work.solid[at] {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let bits = work.choice[at];
        let (packed, error) = if work.alone[at] {
            let choice = settle(stats, work, at);
            let fitted = fit_under(
                &work.texels[at],
                stats,
                choice,
                weights,
                &FAST,
                u64::MAX,
                axes_of(&mut axes, work, at, choice),
                IN_ORDER,
            );
            (fitted.block.bytes(), fitted.error)
        } else {
            let layout = &LAYOUTS[usize::from((bits & 511) << 1 | u16::from(work.held[at]))];
            let mut packed = layout.header;
            let mut error = 0;
            if layout.opaque {
                // A mode that stores no alpha decodes it to 255: the sum of
                // each pixel's `(255 - a)^2` from the count, the sum and
                // the sum of squares of the block's alpha.
                let whole = &work.moments[at];
                let squares = u64::from(whole.products[PAIR[3][3]]);
                let below = 65_025 * u64::from(whole.n) + squares - 510 * u64::from(whole.sum[3]);
                error = u64::from(weights[3]) * below;
            }
            let planes = usize::from(layout.count);
            for &place in &work.place[job..job + planes] {
                let place = usize::from(place);
                packed |= u128::from(work.low[place]) | u128::from(work.high[place]) << 64;
                error += u64::from(work.errors[place]);
            }
            job += planes;
            (packed.to_le_bytes(), error)
        };
        #[cfg(debug_assertions)]
        check_block(stats, work, at, weights, (packed, error));
        *bytes = packed;
        report.count(Mode::ALL[usize::from(bits & 7)], mask.count_ones(), error);
    }
}

/// The planes of a batch's choices, a job each in the order of the blocks
/// and their choices, and how many there are of each kind.
struct Binned {
    jobs: usize,
    kinds: [usize; KINDS + 1],
}

impl Binned {
    /// No plane yet.
    const NONE: Self = Self {
        jobs: 0,
        kinds: [0; KINDS + 1],
    };

    /// Adds the planes of the choice `bits` of the `at`th block, whose
    /// pixels at an alpha of 255 and of 0 are `extremes`, to `work`'s jobs.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(&mut self, work: &mut Work, at: usize, bits: u16, extremes: (u16, u16)) {
        let plan = (bits & 511) << 1 | u16::from(work.held[at]);
        let layout = &LAYOUTS[usize::from(plan)];
        let (high, low) = extremes;
        for index in 0..usize::from(layout.count) % 4 {
            let job = self.jobs & (PLANES - 1);
            let mask = layout.masks[index];
            work.jobs[job] = Job {
                block: at as u8,
                at: index as u8,
                plan,
                channels: layout.channels[index],
                mask,
                pins: Job::pins_of(layout.alpha[index], mask, high, low),
            };
            let kind = layout.kinds[index];
            work.kinds[job] = kind;
            self.kinds[usize::from(kind) % KINDS + 1] += 1;
            self.jobs += 1;
        }
    }
}

/// The pixels of the `at`th block whose alpha is 255, and those whose
/// alpha is 0, a bit each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn extremes<S: Simd>(simd: S, work: &Work, at: usize) -> (u16, u16) {
    let alpha = u8x16::from_slice(simd, &work.x[at][3]);
    let high = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16;
    let low = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16;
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
    weights: &[u32; 4],
    tuning: &Tuning,
) {
    // The planes in order of kind: counted, then placed.
    let mut kinds = binned.kinds;
    for kind in 0..KINDS {
        kinds[kind + 1] += kinds[kind];
    }
    let starts = kinds;
    for job in 0..binned.jobs {
        let kind = usize::from(work.kinds[job]) % KINDS;
        let place = kinds[kind] & (PLANES - 1);
        work.order[place] = job as u16;
        work.place[job & (PLANES - 1)] = place as u16;
        kinds[kind] += 1;
    }
    for (index, kind) in KIND_LIST.iter().enumerate() {
        let (from, to) = (starts[index], starts[index + 1]);
        let mut at = from;
        while at < to {
            let count = (to - at).min(LANES);
            let shape = kind.shape;
            let (w, t) = (weights, tuning);
            match (kind.n, fit::settings_of(&shape)) {
                (1, _) => fit::group::<S, 1, 2>(simd, work, stats, at, count, shape, w, t),
                (2, _) => fit::group::<S, 2, 2>(simd, work, stats, at, count, shape, w, t),
                (3, 0) => fit::group::<S, 3, 0>(simd, work, stats, at, count, shape, w, t),
                (3, 1) => fit::group::<S, 3, 1>(simd, work, stats, at, count, shape, w, t),
                (3, 3) => fit::group::<S, 3, 3>(simd, work, stats, at, count, shape, w, t),
                (3, _) => fit::group::<S, 3, 2>(simd, work, stats, at, count, shape, w, t),
                _ => fit::group::<S, 4, 0>(simd, work, stats, at, count, shape, w, t),
            }
            at += count;
        }
    }
}

/// Holds the bytes and error made of the `at`th block, `made`, to the fit
/// of its choice a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check_block(
    stats: &mut Stats,
    work: &Work,
    at: usize,
    weights: &[u32; 4],
    made: ([u8; 16], u64),
) {
    let choice = settle(stats, work, at);
    let alone = fit_under(
        &work.texels[at],
        stats,
        choice,
        weights,
        &FAST,
        u64::MAX,
        &Axes::NONE,
        IN_ORDER,
    );
    assert_eq!(
        made,
        (alone.block.bytes(), alone.error),
        "the block fitted alone"
    );
    assert_eq!(
        crate::encode::fit::pack(&work.texels[at], &alone.block, weights),
        made,
        "the fit's account against the decoder's"
    );
}

/// Makes `stats` the statistics of the `at`th block, with the moments of
/// the second subset of its partition into two known where its choice is
/// of that partition; its choice.
#[cfg_attr(not(debug_assertions), inline(always))]
fn settle(stats: &mut Stats, work: &Work, at: usize) -> Choice {
    stats.set(&work.x[at], work.texels[at].mask, &work.moments[at]);
    let Some(choice) = Choice::from_bits(work.choice[at]) else {
        unreachable!("the predictor offers only choices");
    };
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

/// Holds the statistics `stats` made of the block `texels`, the choice
/// `best` made for it and the outline `whole` found of it to those made a
/// block at a time, to the bit.
#[cfg(debug_assertions)]
fn check(texels: &Texels, stats: &Stats, weights: &[u32; 4], whole: &Principal, best: &Best) {
    let made = Stats::of(texels);
    assert_eq!(
        (made.x, made.whole, made.mask),
        (stats.x, stats.whole, stats.mask),
        "the statistics a block at a time"
    );
    let opaque = super::super::opaque(stats);
    let mut out = [super::Candidate::NONE];
    let mut axes = Axes::NONE;
    let count = super::rank_with(
        stats, opaque, weights, &FAST, &FAMILIES, &mut out, &mut axes,
    );
    assert_eq!(count, 1, "one choice");
    assert_eq!(out[0].choice, best.choice, "the predictor's choice");
    assert_eq!(
        out[0].predicted.to_bits(),
        best.predicted.to_bits(),
        "the predictor's prediction"
    );
    let channels: &[usize] = if opaque { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let wf = weights.map(|weight| weight as f32);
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
        let mask = work.texels[usize::from(ids[lane])].mask;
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

/// The error each of the kinds `kinds` of `curves` predicts for a plane of
/// `n` pixels read at `reading`, its channels' mean weight `mean`:
/// [`Laid::costs`](super::super::model::Laid::costs) a lane a plane,
/// nothing for the kinds not asked for. Each lane's entry of a kind's
/// curve is picked out of the kind's 32 by its place among them.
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
    // The bytes of each lane's entry: four from four times its place.
    let first = reading.knot << 2;
    let bytes = first | (first << 8) | (first << 16) | (first << 24);
    let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
    let mut costs = [F::splat(simd, 0.0); 4];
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
    costs
}

/// The entries of `column` the bytes `indices` pick out, a lane each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn entries<S: Simd>(simd: S, column: &[f32; 32], indices: u8x64<S>) -> F<S> {
    let low = F::from_slice(simd, &column[..16]).bitcast::<u8x64<S>>();
    let high = F::from_slice(simd, &column[16..]).bitcast::<u8x64<S>>();
    simd.concat_swizzle_dyn_u8x64(low, high, indices).bitcast()
}

/// The choice predicted best so far, a lane a block, and its prediction:
/// [`Best`].
#[derive(Clone, Copy)]
struct Ranked<S: Simd> {
    choice: U<S>,
    cost: F<S>,
}

impl<S: Simd> Ranked<S> {
    /// [`Best::offer`] in every lane, a choice having been offered: taken
    /// unless predicted at or over the best.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        let keep = cost.simd_ge(self.cost);
        self.choice = keep.select(self.choice, choice);
        self.cost = pick(keep, self.cost, cost);
    }

    /// The choices and predictions of the blocks of `group` as kept.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: S, work: &Work, group: &[u8]) -> Self {
        let mut choices = [0u32; LANES];
        let mut costs = [0f32; LANES];
        for (lane, &at) in group.iter().enumerate() {
            choices[lane] = u32::from(work.choice[usize::from(at)]);
            costs[lane] = work.cost[usize::from(at)];
        }
        Self {
            choice: U::from_slice(simd, &choices),
            cost: vector(simd, &costs),
        }
    }

    /// Keeps the choices and predictions of the blocks of `group`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(&self, work: &mut Work, group: &[u8]) {
        let choices: [u32; LANES] = self.choice.into();
        let costs: [f32; LANES] = self.cost.into();
        for (lane, &at) in group.iter().enumerate() {
            work.choice[usize::from(at)] = choices[lane] as u16;
            work.cost[usize::from(at)] = costs[lane];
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
    let six_bits = U::splat(simd, u32::from(super::choice(6, 0, 0, false).bits()));
    let mut ranked = Ranked {
        choice: six_bits,
        cost: six_cost,
    };
    let (choice, cost) = least(simd, &predicted);
    ranked.offer(choice, cost);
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
    let six_bits = U::splat(simd, u32::from(super::choice(6, 0, 0, false).bits()));
    let mut ranked = Ranked {
        choice: six_bits,
        cost: six_cost,
    };
    let (choice, cost) = least(simd, &predicted);
    ranked.offer(choice, cost);
    keep(work, group, &ranked, &six);
    // The axis of the colours of the rotation offered.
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
        let three = ranked
            .cost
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
    /// of blocks.
    pub(super) fn image(width: usize, height: usize, seed: u64) -> Vec<u8> {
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
                match (y / 4 + x / 4) % 4 {
                    0 => rgba[at + 3] = 255,
                    1 => rgba[at + 3] = if noise[5].is_multiple_of(4) { 0 } else { 255 },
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
        weights: &[u32; 4],
    ) -> Report {
        let mut report = Report::default();
        let mut stats = Stats::EMPTY;
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_with(&mut stats, &texels, weights, &FAST, &FAMILIES);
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
        // One batch with blocks past the image's edges, and several.
        for (width, height, seed) in [(37, 29, 7), (130, 45, 8)] {
            let rgba = image(width, height, seed);
            let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
            let across = width.div_ceil(4);
            let count = across * height.div_ceil(4);
            for weights in [
                [1; 4],
                [3, 5, 1, 0],
                [1, 1, 1, 7],
                [2, 1, 1, 1],
                [1, 2, 3, 4],
                [0, 1, 1, 1],
                [9, 1, 1, 244],
                [200, 30, 20, 6],
            ] {
                let mut first = vec![[0u8; 16]; count];
                let expected = by_block(&pixels, &mut first, across, &weights);
                for level in crate::decode::every_level() {
                    let mut blocks = vec![[0u8; 16]; count];
                    let report =
                        super::super::encode_image(level, &pixels, &mut blocks, across, &weights);
                    assert!(
                        blocks == first && report == expected,
                        "{level:?}, weights {weights:?}"
                    );
                }
            }
        }
    }
}
