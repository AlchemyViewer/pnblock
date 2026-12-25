//! The fits: the colours of sixteen blocks at a time, a block a lane, to a
//! [`Plan`] of how much is tried.
//!
//! What a lane comes to never depends on another, and nothing here is fused
//! or approximate, so a block comes out the same whatever lies beside it and
//! at every level.
//!
//! # The search
//!
//! A block's colours lie between two endpoints, and each pixel takes one of
//! the *places* along the way: 0 to 3, or 0 to 2 in a block of three colours.
//!
//! 1. **The box.** The least and the greatest value of each channel are the
//!    corners of a box around the colours. Of its four diagonals the colours
//!    lie along one, by the signs of the channels' covariances.
//! 2. **Starts.** Each start draws the ends of that diagonal in, or puts them
//!    further out, so that the colours fall on places further in. The nearest
//!    places to the colours follow, and the endpoints that best fit those,
//!    by least squares. A plan without moves does that once more from the best.
//! 3. **One colour.** The average of a block is tried too, by
//!    [the table](super::solid) of the endpoints that decode nearest to it.
//!    Where a block's colours lie within a few steps of each other, that is
//!    better than any line that fits them.
//! 4. **Moves.** From the best so far, an end moves a step along the line in
//!    all three channels at once. The places change, and the endpoints that
//!    best fit those are often better than any a step away.
//!
//! The starts and the average are ranked by what least squares says of them,
//! which needs no look at the pixels. The best of them, and every move, is
//! measured: its error is exact, in whole numbers, by what the reference
//! decoder makes of the block.
//!
//! A block that may have three colours is searched so too, by plans that try
//! both, and has them where they are nearer. One with transparent pixels
//! can't have four. No opaque pixel takes the black that comes with three,
//! whatever the [`Palettes`] allow: [`black`](super::black) gives it to them.
//!
//! # How near the best
//!
//! Measured against [the best block there is](super::exhaustive) on 27 colour
//! maps and 19 normal maps of materials, in the mean over the maps of each
//! kind of what their PSNR loses:
//!
//! | Plan | Colour | Normals |
//! |---|---|---|
//! | [`Plan::FASTEST`] | 2.3 dB | 2.1 dB |
//! | [`Plan::FASTER`] | 0.65 dB | 0.7 dB |
//! | [`Plan::FAST`] | 0.27 dB | 0.25 dB |
//! | [`Plan::DEFAULT`] | 0.13 dB | 0.12 dB |

mod batch;
mod error;
mod lanes;
mod line;
mod pack;
mod search;
#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i16x32, i32x16, mask32x16, u32x16};

use super::colors::Palettes;
use crate::encode::Effort;
pub(crate) use batch::Batch;
pub(in crate::s3tc::encode) use batch::codes;
use batch::{Split, split};
use error::{Error, Weights};
use lanes::{Lanes, bounds, kinds};
use line::{beside, diagonal, drawn_in, picked};
use pack::Coded;
pub(crate) use pack::Fits;
use search::searched;

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

/// How far the box's diagonal is drawn in at each end where one start is all
/// there is.
const INSET: f32 = 1.0 / 16.0;

/// How much of the search a fit makes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How far each start draws in the ends of the box's diagonal, as parts
    /// of the way between them; under 0, how far out it puts them. Without
    /// any, the diagonal drawn in is the block's, and nothing is searched.
    starts: &'static [[f32; 2]],
    /// The moves from the best so far, two at a time: the steps each end goes
    /// along the line, from the first towards the second.
    moves: &'static [[f32; 2]],
    /// How many times more the best of the starts is refitted, each to the
    /// places its own endpoints give.
    rounds: usize,
    /// Whether every block that may have three colours is searched so too,
    /// from the first start and without moves. Those that can't have four
    /// always are, and with the moves.
    both: bool,
}

impl Plan {
    /// The search `effort` makes, or none for the reference, which tries
    /// every pair.
    pub(crate) const fn of(effort: Effort) -> Option<Self> {
        match effort {
            Effort::Fastest => Some(Self::FASTEST),
            Effort::Faster => Some(Self::FASTER),
            Effort::Fast => Some(Self::FAST),
            Effort::Default => Some(Self::DEFAULT),
            Effort::Reference => None,
        }
    }

    /// The plan of every effort that has one.
    pub(crate) const EVERY: [Self; 4] = [Self::FASTEST, Self::FASTER, Self::FAST, Self::DEFAULT];

    /// The box's diagonal, drawn in, as it is.
    pub(crate) const FASTEST: Self = Self {
        starts: &[],
        moves: &[],
        rounds: 0,
        both: false,
    };
    /// One start, refitted twice, and the average.
    pub(crate) const FASTER: Self = Self {
        starts: STARTS.split_at(1).0,
        moves: &[],
        rounds: 1,
        both: false,
    };
    /// Two starts, the average, and each end moved out; and three colours.
    pub(crate) const FAST: Self = Self {
        starts: STARTS.split_at(2).0,
        moves: MOVES.split_at(2).0,
        rounds: 0,
        both: true,
    };
    /// Six starts, the average, and each end moved out and then in; and three
    /// colours. More starts, more moves or a longer search with three colours
    /// gain next to nothing.
    pub(crate) const DEFAULT: Self = Self {
        starts: &STARTS,
        moves: &MOVES,
        rounds: 0,
        both: true,
    };
}

/// The starts: the box's diagonal; the colours on the places between the
/// ends, and on those and one end; and at three quarters of it.
const STARTS: [[f32; 2]; 6] = [
    [INSET, INSET],
    [-1.0, -1.0],
    [0.0, -0.5],
    [-0.5, 0.0],
    [0.25, 0.0],
    [0.0, 0.25],
];

/// An end moved out, then in.
const MOVES: [[f32; 2]; 4] = [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]];

/// What a fit does beside its plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct How {
    /// What a unit of squared error counts for in each channel, of 16 bits.
    pub(crate) weights: [u32; 3],
    /// The palettes a block may have. [`Palettes::Black`] is as
    /// [`Palettes::Either`] is.
    pub(crate) palettes: Palettes,
    /// Whether to measure each block's error.
    pub(crate) measured: bool,
}

type F<S> = f32x16<S>;
type W<S> = i32x16<S>;
type M<S> = mask32x16<S>;
/// Two 16-bit numbers for each block.
type I<S> = i16x32<S>;

/// [`Batch::blocks`] of `batch`, `WEIGHTED` or not, by the plan that searches
/// nothing.
#[cfg_attr(not(debug_assertions), inline(always))]
fn boxed<S: Simd, const WEIGHTED: bool>(simd: S, batch: &Batch, how: &How, fits: &mut Fits) {
    let bounds = bounds::<S, WEIGHTED>(simd, batch);
    let (must, clear, apart) = kinds::<S, WEIGHTED>(simd, batch, &bounds, how.weights);
    let colors = Lanes::of(simd, batch, batch, how.weights);
    let weights = &Weights::of(how.weights);
    let falls = colors.falling::<WEIGHTED>(simd, &bounds, how.weights);
    let mut ends = drawn_in(simd, &diagonal(&bounds, falls));
    // Where the ends come out the same but the colours are not, the middle of
    // the box is nearer to a colour between that end and the one beside it.
    let same = ends[0][0].simd_eq(ends[0][1])
        & ends[1][0].simd_eq(ends[1][1])
        & ends[2][0].simd_eq(ends[2][1]);
    if (same & apart).any_true() {
        for channel in 0..3 {
            let last = beside(simd, channel, &bounds[channel], must);
            ends[channel][1] = same.select(last, ends[channel][1]);
        }
    }
    let mut coded = Coded {
        ends,
        three: must,
        alone: !apart,
        error: Error::none(simd),
        words: None,
    };
    if how.measured {
        let [mut is] = colors.measured::<false, WEIGHTED, 1>(simd, &[ends], weights);
        if WEIGHTED && must.any_true() {
            let [three] = colors.measured::<true, WEIGHTED, 1>(simd, &[ends], weights);
            is.error = three.error.or(must, &is.error, weights);
            is.words = must.select(three.words, is.words);
        }
        coded.error = is.error;
        coded.words = Some(is.words);
    }
    if !apart.all_true() {
        coded.look_up::<WEIGHTED>(simd, batch, (&bounds, must), (how, weights));
    }
    if apart.all_true() && !coded.three.any_true() {
        coded.packed::<_, true>(simd, &colors, clear, (weights, how.measured), fits);
    } else {
        coded.packed::<_, false>(simd, &colors, clear, (weights, how.measured), fits);
    }
}

/// [`Batch::blocks`] of `batch`, `WEIGHTED` or not, by a plan that searches.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    how: &How,
    fits: &mut Fits,
) {
    let zero = F::splat(simd, 0.0);
    let bounds = bounds::<S, WEIGHTED>(simd, batch);
    let (must, clear, apart) = kinds::<S, WEIGHTED>(simd, batch, &bounds, how.weights);
    let split = Split([
        split(simd, &batch.rows[0]),
        split(simd, &batch.rows[1]),
        split(simd, &batch.rows[2]),
    ]);
    let colors = Lanes::of(simd, batch, &split, how.weights);
    let weights = &Weights::of(how.weights);
    let mut coded = Coded {
        ends: [[zero; 2]; 3],
        three: must,
        alone: !apart,
        error: Error::none(simd),
        words: None,
    };
    if apart.any_true() {
        let totals = colors.totals::<WEIGHTED>(simd);
        let falls = colors.falling::<WEIGHTED>(simd, &bounds, how.weights);
        let ends = diagonal(&bounds, falls);
        let mut line = [[zero; 2]; 3];
        let mut averages = [W::splat(simd, 0); 3];
        let (n, half) = (totals.n.max(F::splat(simd, 1.0)), F::splat(simd, 0.5));
        for channel in 0..3 {
            let [a, b] = ends[channel];
            line[channel] = [F::float_from(a), F::float_from(b)];
            averages[channel] = (totals.sums[channel] / n + half).to_int();
        }
        let from = (&line, &totals, &averages);
        let measured = (weights, how.measured || plan.both);
        let both = plan.both && how.palettes != Palettes::Four;
        let mut words = u32x16::splat(simd, 0);
        if !(WEIGHTED && must.all_true()) {
            let found =
                searched::<S, _, false, WEIGHTED>(simd, &colors, from, (plan, must), measured);
            (coded.ends, coded.error) = (found.ends, found.is.error);
            words = found.is.words;
        }
        if both || WEIGHTED && must.any_true() {
            let found =
                searched::<S, _, true, WEIGHTED>(simd, &colors, from, (plan, must), measured);
            if both {
                coded.three |= found.is.error.under(&coded.error, weights);
            }
            coded.ends = picked(coded.three, &found.ends, &coded.ends);
            coded.error = found.is.error.or(coded.three, &coded.error, weights);
            words = coded.three.select(found.is.words, words);
        }
        if measured.1 && plan.moves.is_empty() {
            coded.words = Some(words);
        }
    }
    if !apart.all_true() {
        // Of a block the searches took, only this says how many colours it has.
        coded.three = (coded.three & apart) | must;
        coded.look_up::<WEIGHTED>(simd, batch, (&bounds, must), (how, weights));
    }
    if apart.all_true() && !coded.three.any_true() {
        coded.packed::<_, true>(simd, &colors, clear, (weights, how.measured), fits);
    } else {
        coded.packed::<_, false>(simd, &colors, clear, (weights, how.measured), fits);
    }
}
