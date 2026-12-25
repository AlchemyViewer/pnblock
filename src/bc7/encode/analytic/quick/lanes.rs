//! The batches the quick efforts, Fast and Default, share in lanes: what
//! an encode keeps from batch to batch ([`Work`]), the planes of a batch's
//! choices binned by how they are stored ([`Binned`]), their fit, sixteen
//! planes at a time ([`fit_planes`]), and each block's assembly from its
//! planes' shares ([`assembled`]). Each effort's own estimates and the
//! batch that drives them stay with its predictor
//! (`predict::lanes` and `predict::lanes::listed`); the lean path's
//! batches are `lean::lanes`.

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

use crate::bc7::encode::fit::planes::Shape;
use crate::encode::color::texels::Texels;

use super::super::cut;
use super::super::kernel::layout::{KIND_LIST, KINDS, LAYOUTS};
use super::super::kernel::load::{lanes_in, turn};
use super::super::kernel::{BATCH, F, LANES, M, Room, U, bit, settle};
use super::super::model::Principal;
#[cfg(doc)]
use super::super::shows_better;
use super::super::stats::{Moments, Stats};
use super::super::{FAST, FAST_EXACT, Holds, Tuning};
#[cfg(any(feature = "unstable-measure", test))]
use crate::bc7::encode::visible::{Scales, Visible};
use crate::encode::color::check::Limit;
use crate::encode::color::weigh::Weigh;

pub(in crate::bc7::encode::analytic) mod fit;
#[cfg(any(feature = "unstable-measure", test))]
pub(in crate::bc7::encode::analytic) mod scaled;
pub(in crate::bc7::encode::analytic) mod within;
use fit::Job;

/// Planes a batch's choices can have: three a block at most for one
/// choice, and as many blocks of several choices as fill it; a power of
/// two, which a place is held within by a mask.
pub(in crate::bc7::encode::analytic) const PLANES: usize = (8 * BATCH).next_power_of_two();

/// What an encode keeps from batch to batch.
pub(crate) struct Work {
    /// Each block's pixels that the image has, a bit each; its pixels are
    /// its planes, `x` ([`texels_of`]).
    pub(in crate::bc7::encode::analytic) mask: [u16; BATCH],
    /// Each block's channels as planes, the pixels the image lacks at
    /// nothing.
    pub(in crate::bc7::encode::analytic) x: [[[u8; 16]; 4]; BATCH],
    /// Whether a rule settled each block before any prediction, its bytes
    /// written and counted: a block of one colour, and a grey one its
    /// three colours coded exactly as one.
    pub(in crate::bc7::encode::analytic) ruled: [bool; BATCH],
    /// Each grey block's error coded as one channel where that is not
    /// exact, those bytes written, and infinity where it is not grey: kept
    /// unless its own block is better and of another mode ([`grey_kept`]).
    pub(in crate::bc7::encode::analytic) grey: [u64; BATCH],
    /// Whether each block has alpha and pixels of at most two colours
    /// ([`Tuning::two_colors`]).
    pub(in crate::bc7::encode::analytic) two: [bool; BATCH],
    /// Each block's pixels whose alpha is 0 where the planes don't say so
    /// ([`Cut::clear`](super::cut::Cut::clear)).
    pub(in crate::bc7::encode::analytic) clear: [u16; BATCH],
    /// Each block's colours equal to another on every pixel
    /// ([`Moments::tied`]).
    pub(in crate::bc7::encode::analytic) tied: [u8; BATCH],
    /// Each block's outline in mode 6's channels.
    pub(in crate::bc7::encode::analytic) whole: [Principal; BATCH],
    /// Whether each block is offered partitions into three.
    pub(in crate::bc7::encode::analytic) three: [bool; BATCH],
    /// The moments of each block's pixels.
    pub(in crate::bc7::encode::analytic) moments: [Moments; BATCH],
    /// The partition into two predicted for each block mode 6 does not
    /// settle, and the moments of its second subset.
    pub(in crate::bc7::encode::analytic) partition: [u8; BATCH],
    pub(in crate::bc7::encode::analytic) second: [Moments; BATCH],
    /// Whether each block is opaque.
    pub(in crate::bc7::encode::analytic) held: [bool; BATCH],
    /// Whether every pixel at 0 or 255 decodes to it, where alpha counts:
    /// the encode's own, which the effort's tuning follows ([`Work::fast`]).
    pub(crate) exact: bool,
    /// What a block is looked for within where the one kept is over it
    /// ([`within::held_to`]): the encode's own.
    pub(in crate::bc7::encode::analytic) limit: Option<Limit>,
    /// How colour counts by what shows, where it does: an encode's own.
    #[cfg(any(feature = "unstable-measure", test))]
    pub(crate) visible: Option<Visible>,
    /// Whether each block's planes are fitted with its pixels' scales,
    /// some pixel showing less than in full: the scales are kept apart
    /// ([`Shown`]).
    #[cfg(any(feature = "unstable-measure", test))]
    pub(in crate::bc7::encode::analytic) scaled: [bool; BATCH],
    /// The axes the fit would find again for each block, as the predictor
    /// keeps them ([`Axes`]): mode 6's, the colours' of the rotation of
    /// modes 5 and 4 offered on a block with alpha, and the subsets' of the
    /// partition into two; a bit each, in that order, where the plane has
    /// some trace and the axis is kept.
    pub(in crate::bc7::encode::analytic) axes: [[[f32; 4]; 4]; BATCH],
    pub(in crate::bc7::encode::analytic) kept: [u8; BATCH],
    /// The rotation of modes 5 and 4 offered for each block with alpha.
    pub(in crate::bc7::encode::analytic) rotation: [u8; BATCH],
    /// Each block's choices predicted best, the least first, as their
    /// bits, their predictions, and how many are fitted.
    pub(in crate::bc7::encode::analytic) listed: [[u16; Tuning::MOST_CHECKED]; BATCH],
    pub(in crate::bc7::encode::analytic) listed_cost: [[f32; Tuning::MOST_CHECKED]; BATCH],
    pub(in crate::bc7::encode::analytic) listed_count: [u8; BATCH],
    /// Whether each block is fitted a block at a time.
    pub(in crate::bc7::encode::analytic) alone: [bool; BATCH],
    /// The planes of every block's choice, in the order of the blocks.
    pub(in crate::bc7::encode::analytic) jobs: [Job; PLANES],
    /// The bin of each plane: its kind, and whether alpha's ends are
    /// pinned ([`BINS`]).
    pub(in crate::bc7::encode::analytic) kinds: [u8; PLANES],
    /// The planes by bin, and each plane's place in that order.
    pub(in crate::bc7::encode::analytic) order: [u16; PLANES + LANES],
    pub(in crate::bc7::encode::analytic) place: [u16; PLANES],
    /// Each plane's share of its block's bits, as fitted, in the planes'
    /// order by kind, the low 64 and the high 64, and its error: sixteen
    /// kept a group, past a group's end too, which a batch's planes,
    /// fewer than [`PLANES`] by a group at least, leave room for.
    pub(in crate::bc7::encode::analytic) low: [u64; PLANES],
    pub(in crate::bc7::encode::analytic) high: [u64; PLANES],
    pub(in crate::bc7::encode::analytic) errors: [u32; PLANES],
}

impl Work {
    /// [`Effort::Fast`](crate::Effort::Fast)'s tuning for the encode: with
    /// exact extremes where it asks for them.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn fast(&self) -> &'static Tuning {
        if self.exact { &FAST_EXACT } else { &FAST }
    }

    /// Makes the work that of an encode that holds its blocks to `holds`.
    pub(in crate::bc7::encode::analytic) fn hold(&mut self, holds: Holds) {
        self.exact = holds.exact;
        self.limit = holds.limit;
    }

    pub(crate) const fn new() -> Self {
        Self {
            mask: [0; BATCH],
            x: [[[0; 16]; 4]; BATCH],
            ruled: [false; BATCH],
            grey: [u64::MAX; BATCH],
            two: [false; BATCH],
            clear: [0; BATCH],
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
            exact: false,
            limit: None,
            #[cfg(any(feature = "unstable-measure", test))]
            visible: None,
            #[cfg(any(feature = "unstable-measure", test))]
            scaled: [false; BATCH],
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

/// Each block's scales of a batch, where colour counts by what shows: held
/// by such an encode alone and lent to its batches, so that every other
/// encode's [`Work`], on a main thread's stack unoptimised, is no larger.
#[cfg(any(feature = "unstable-measure", test))]
pub(in crate::bc7::encode::analytic) type Shown = [Scales; BATCH];

/// No block's scales yet.
#[cfg(any(feature = "unstable-measure", test))]
pub(in crate::bc7::encode::analytic) const SHOWN: Shown = [Scales::FULL; BATCH];

/// The moments of no pixel.
pub(in crate::bc7::encode::analytic) const NOTHING: Moments = Moments {
    n: 0,
    sum: [0; 4],
    products: [0; 10],
};

/// The `at`th block made of the shares of its choices' planes, whose first
/// job is `job`: of its choices the first of the least error, its bits,
/// bytes and error, and how many planes its choices have.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn assembled(
    work: &Work,
    at: usize,
    weigh: &Weigh,
    job: usize,
) -> (u16, [u8; 16], u64, usize) {
    let weights = &weigh.at(work.held[at]).weights;
    let held = u16::from(work.held[at]);
    let (mut best, mut best_error, mut best_job) = (0, u64::MAX, job);
    let mut next = job;
    let size = usize::from(work.listed_count[at]);
    for (index, &bits) in work.listed[at][..size].iter().enumerate() {
        let layout = &LAYOUTS[usize::from((bits & 511) << 1 | held)];
        let mut error = 0;
        if layout.opaque {
            // A mode that stores no alpha decodes it to 255.
            error = u64::from(weights[3]) * work.moments[at].below_opaque();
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

/// The `at`th block where [`assembled`] makes it, `made`, of a choice at a
/// place from `past.0` to `past.1`: that one where it is better by both its
/// error and [`shows_better`] than the best of its choices at other places,
/// and otherwise that best ([`Tuning::shown`]). Of any other choice, the
/// block is `made` as it is, and this need not be asked: a function of its
/// own, as few blocks ask.
#[inline(never)]
pub(in crate::bc7::encode::analytic) fn shown<S: Simd>(
    simd: S,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    job: usize,
    past: (usize, usize),
    made: (u16, [u8; 16], u64),
) -> (u16, [u8; 16], u64) {
    simd.vectorize(
        #[inline(always)]
        || {
            let rest = plain(work, at, job, past);
            let weights = &weigh.at(work.held[at]).weights;
            if shows_better_as(simd, &work.x[at], weights, &rest, &made) {
                made
            } else {
                rest
            }
        },
    )
}

/// What [`assembled`] makes of the `at`th block's choices but those at the
/// places from `past.0` to `past.1`: its bits, bytes and error.
#[cfg_attr(not(debug_assertions), inline(always))]
fn plain(work: &Work, at: usize, job: usize, past: (usize, usize)) -> (u16, [u8; 16], u64) {
    let mut best = (0, [0; 16], u64::MAX);
    let mut next = job;
    let size = usize::from(work.listed_count[at]);
    for (index, &bits) in work.listed[at][..size].iter().enumerate() {
        // A block with alpha, whose alpha is not held.
        let layout = &LAYOUTS[usize::from((bits & 511) << 1)];
        debug_assert!(!work.held[at] && !layout.opaque, "a block with alpha");
        let places = &work.place[next..next + usize::from(layout.count)];
        next += places.len();
        if past.0 <= index && index < past.1 {
            continue;
        }
        let mut error = 0;
        let mut packed = layout.header;
        for &place in places {
            let place = usize::from(place);
            error += u64::from(work.errors[place]);
            packed |= u128::from(work.low[place]) | u128::from(work.high[place]) << 64;
        }
        if index == 0 || error < best.2 {
            best = (bits, packed.to_le_bytes(), error);
        }
    }
    best
}

/// Whether a block is better as `new` than as `old`, each its bits, its
/// bytes and its error: of less error, and of a smaller sum of that error
/// and its colours' as they show ([`shows_better`]), decoded with the
/// vectors of `simd`. Its channels are `x`, the pixels the image lacks at
/// nothing.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn shows_better_as<S: Simd>(
    simd: S,
    x: &[[u8; 16]; 4],
    weights: &[u32; 4],
    old: &(u16, [u8; 16], u64),
    new: &(u16, [u8; 16], u64),
) -> bool {
    if new.2 >= old.2 {
        return false;
    }
    // The colours as they show are never further than the block is, so the
    // sum is at most twice the error: at under half the error of `old`,
    // `new` has the smaller sum whatever its colours are.
    if 2 * new.2 < old.2 {
        return true;
    }
    let [was, is] = [old, new].map(|(_, bytes, error)| {
        let mut decoded = [0u8; 64];
        for (row, out) in crate::bc7::fast::block(simd, bytes)
            .iter()
            .zip(decoded.as_chunks_mut::<16>().0)
        {
            row.store_slice(out);
        }
        // Each pixel's four channels as one number, red the lowest: the
        // steps after are the same in every lane.
        let mut pixels = [0u32; 16];
        for (pixel, bytes) in pixels.iter_mut().zip(decoded.as_chunks::<4>().0) {
            *pixel = u32::from_le_bytes(*bytes);
        }
        let mut shown = 0;
        for (channel, &weight) in weights[..3].iter().enumerate() {
            // Under 2^32: sixteen pixels' 255 cubed.
            let mut sum = 0u32;
            for pixel in 0..16 {
                let decoded = pixels[pixel] >> (8 * channel) & 255;
                let off = u32::from(x[channel][pixel]).abs_diff(decoded);
                sum += u32::from(x[3][pixel]) * off * off;
            }
            shown += u64::from(weight) * u64::from(sum);
        }
        255 * error + shown
    });
    is < was
}

/// The planes of a batch's choices, a job each in the order of the blocks
/// and their choices, and how many there are of each kind: the jobs from
/// `start` to `jobs`, after those of an earlier set.
pub(in crate::bc7::encode::analytic) struct Binned {
    pub(in crate::bc7::encode::analytic) start: usize,
    pub(in crate::bc7::encode::analytic) jobs: usize,
    pub(in crate::bc7::encode::analytic) bins: [usize; BINS + 1],
    /// Those of Scaled blocks, which are counted apart from the rest.
    #[cfg(any(feature = "unstable-measure", test))]
    pub(in crate::bc7::encode::analytic) scaled: [usize; BINS + 1],
}

/// The bins planes are put in order by: by kind, and in each kind those
/// whose alpha's ends are pinned after the rest, so that a group of the
/// rest is not fitted free as well, nor priced. A kind's planes are fitted
/// sixteen at a time in that order, the fewest groups, of which one at
/// most holds planes of both. The planes of Scaled blocks take as many bins
/// again, after every kind of the rest, in a build that has them.
pub(in crate::bc7::encode::analytic) const BINS: usize = 2 * KINDS;

impl Binned {
    /// No plane yet.
    pub(in crate::bc7::encode::analytic) const NONE: Self = Self {
        start: 0,
        jobs: 0,
        bins: [0; BINS + 1],
        #[cfg(any(feature = "unstable-measure", test))]
        scaled: [0; BINS + 1],
    };

    /// No plane yet, after those of `before`.
    pub(in crate::bc7::encode::analytic) const fn after(before: &Self) -> Self {
        Self {
            start: before.jobs,
            jobs: before.jobs,
            bins: [0; BINS + 1],
            #[cfg(any(feature = "unstable-measure", test))]
            scaled: [0; BINS + 1],
        }
    }

    /// Adds the planes of the choice `bits` of the `at`th block, whose
    /// pixels at an alpha of 255 and of 0 are `extremes`, to `work`'s jobs.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn add(
        &mut self,
        work: &mut Work,
        at: usize,
        bits: u16,
        extremes: (u16, u16),
    ) {
        self.add_planes(work, at, bits, extremes, u8::MAX);
    }

    /// Adds the planes of the choice `bits` of the `at`th block, whose
    /// pixels at an alpha of 255 and of 0 are `extremes`, to `work`'s jobs:
    /// those whose places among the choice's planes are in `which`, a bit
    /// each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn add_planes(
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
            let pins = settle::code_of(layout.alpha[index], mask & work.mask[at], high, low);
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
            let bins = &mut self.bins;
            #[cfg(any(feature = "unstable-measure", test))]
            let bins = if work.scaled[at] {
                &mut self.scaled
            } else {
                bins
            };
            bins[bin + 1] += 1;
            self.jobs += 1;
        }
    }
}

/// The pixels of the `at`th block whose alpha is 255, and those whose
/// alpha is 0, a bit each, of those the image has: none where alpha has no
/// weight under `weigh`, which keeps no pixel's alpha.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn extremes<S: Simd>(
    simd: S,
    work: &Work,
    at: usize,
    weigh: &Weigh,
) -> (u16, u16) {
    if weigh.weights[3] == 0 {
        return (0, 0);
    }
    let alpha = u8x16::from_slice(simd, &work.x[at][3]);
    let mask = work.mask[at];
    let high = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 & mask;
    let low = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16 & mask;
    (high, low)
}

/// Fits every plane of `binned`, in order of kind, sixteen at a time,
/// under `tuning`, a Scaled block's with its scales in `shown`: each
/// plane's share and error kept in `work` at its place in that order,
/// which `work.place` gives a job. The groups' arrays are written in
/// `room`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn fit_planes<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    stats: &mut Stats,
    binned: &Binned,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] shown: Option<&Shown>,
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
    // The planes of Scaled blocks likewise, after every kind of the rest.
    #[cfg(any(feature = "unstable-measure", test))]
    let mut scaled = binned.scaled;
    #[cfg(any(feature = "unstable-measure", test))]
    let scaled_starts = {
        scaled[0] = starts[BINS];
        for bin in 0..BINS {
            scaled[bin + 1] += scaled[bin];
        }
        scaled
    };
    for job in binned.start..binned.jobs {
        let bin = usize::from(work.kinds[job]) % BINS;
        let bins = &mut bins;
        #[cfg(any(feature = "unstable-measure", test))]
        let bins = if work.scaled[usize::from(work.jobs[job].block)] {
            &mut scaled
        } else {
            bins
        };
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
                group_of::<S, false>(simd, (work, room, stats), planes, kind, (weigh, tuning));
            } else {
                group_of::<S, true>(simd, (work, room, stats), planes, kind, (weigh, tuning));
            }
            at += count;
        }
    }
    // The planes of Scaled blocks, whole blocks all, with their scales.
    #[cfg(any(feature = "unstable-measure", test))]
    if let Some(shown) = shown {
        for (index, kind) in KIND_LIST.iter().enumerate() {
            let (from, to) = (scaled_starts[2 * index], scaled_starts[2 * index + 2]);
            let mut at = from;
            while at < to {
                let count = (to - at).min(LANES);
                scaled_group_of(
                    simd,
                    (work, stats, shown),
                    (at, count),
                    (kind.n, kind.shape),
                    tuning,
                );
                at += count;
            }
        }
    }
}

/// [`scaled::group`] for the `count` Scaled planes at `at` of `n` channels
/// stored as `shape`.
#[cfg(any(feature = "unstable-measure", test))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn scaled_group_of<S: Simd>(
    simd: S,
    (work, stats, shown): (&mut Work, &mut Stats, &Shown),
    (at, count): (usize, usize),
    (n, shape): (u8, Shape),
    t: &Tuning,
) {
    match (n, fit::settings_of(&shape)) {
        (1, _) => scaled::group::<S, 1, 2>(simd, (work, stats, shown), (at, count), shape, t),
        (2, _) => scaled::group::<S, 2, 2>(simd, (work, stats, shown), (at, count), shape, t),
        (3, 0) => scaled::group::<S, 3, 0>(simd, (work, stats, shown), (at, count), shape, t),
        (3, 1) => scaled::group::<S, 3, 1>(simd, (work, stats, shown), (at, count), shape, t),
        (3, 3) => scaled::group::<S, 3, 3>(simd, (work, stats, shown), (at, count), shape, t),
        (3, _) => scaled::group::<S, 3, 2>(simd, (work, stats, shown), (at, count), shape, t),
        _ => scaled::group::<S, 4, 0>(simd, (work, stats, shown), (at, count), shape, t),
    }
}

/// [`fit::group`] for the `count` planes at `at` of `n` channels stored
/// as `shape`, `EDGE` where a block of them is at the image's edge.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn group_of<S: Simd, const EDGE: bool>(
    simd: S,
    (work, room, stats): (&mut Work, &mut Room<S>, &mut Stats),
    (at, count): (usize, usize),
    (n, shape): (u8, Shape),
    (w, t): (&Weigh, &Tuning),
) {
    let r = (work, room);
    match (n, fit::settings_of(&shape)) {
        (1, _) => fit::group::<S, 1, 2, EDGE>(simd, r, stats, at, count, shape, w, t),
        (2, _) => fit::group::<S, 2, 2, EDGE>(simd, r, stats, at, count, shape, w, t),
        (3, 0) => fit::group::<S, 3, 0, EDGE>(simd, r, stats, at, count, shape, w, t),
        (3, 1) => fit::group::<S, 3, 1, EDGE>(simd, r, stats, at, count, shape, w, t),
        (3, 3) => fit::group::<S, 3, 3, EDGE>(simd, r, stats, at, count, shape, w, t),
        (3, _) => fit::group::<S, 3, 2, EDGE>(simd, r, stats, at, count, shape, w, t),
        _ => fit::group::<S, 4, 0, EDGE>(simd, r, stats, at, count, shape, w, t),
    }
}

/// The pixels of the `at`th block, which is not of one colour, as a block
/// at a time cuts them ([`Texels::cut`]): its planes turned back, the
/// pixels the image lacks at nothing as there.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn texels_of(work: &Work, at: usize) -> Texels {
    cut::texels_of(&work.x[at], work.mask[at])
}

/// [`texels_of`] with the alpha of the clear pixels as the image has it, where
/// the planes leave alpha out: what a limit looks at.
pub(in crate::bc7::encode::analytic) fn own_texels_of(work: &Work, at: usize) -> Texels {
    let mut texels = texels_of(work, at);
    let clear = work.clear[at];
    for pixel in (0..16).filter(|&pixel| clear >> pixel & 1 != 0) {
        texels.rgba[pixel][3] = 0;
    }
    texels
}
