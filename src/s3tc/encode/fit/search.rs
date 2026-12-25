//! The search for a block's endpoints: the starts and the average, and the
//! moves from the best of them ([`searched`]).

use fearless_simd::prelude::*;
use fearless_simd::u32x16;

use super::batch::Halves;
use super::error::{Error, Weights};
use super::lanes::{Lanes, Measured, Totals};
use super::line::{Ends, moved, picked, start};
use super::{F, LANES, M, Plan, STARTS, W};
use crate::s3tc::encode::colors::Palette;
use crate::s3tc::encode::solid;
use crate::s3tc::palette::BITS;

/// The endpoints [the table](solid) has for a colour a lane.
pub(super) struct Tabled<S: Simd> {
    pub(super) ends: Ends<S>,
    /// What each channel is at place 1.
    pub(super) values: [W<S>; 3],
    /// How far off each is by the vendor's rounding furthest off.
    pub(super) furthest: [W<S>; 3],
}

/// The endpoints whose value at place 1 is nearest to `colors`, whole numbers
/// of eight bits, for four colours or for `HALF`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn tabled<S: Simd, const HALF: bool>(simd: S, colors: &[W<S>; 3]) -> Tabled<S> {
    let table = solid::nearest(if HALF { Palette::Half } else { Palette::Thirds });
    let byte = u32x16::splat(simd, 0xFF);
    let mut found = Tabled {
        ends: [[F::splat(simd, 0.0); 2]; 3],
        values: [W::splat(simd, 0); 3],
        furthest: [W::splat(simd, 0); 3],
    };
    for channel in 0..3 {
        let table = &table[(BITS[channel] - 5) as usize];
        let mut words = [0; LANES];
        colors[channel]
            .bitcast::<u32x16<S>>()
            .store_array(&mut words);
        for word in &mut words {
            *word = table[(*word & 0xFF) as usize].word();
        }
        let words = u32x16::load_array_ref(simd, &words);
        found.ends[channel] = [
            F::float_from(words & byte),
            F::float_from((words >> 8) & byte),
        ];
        found.values[channel] = ((words >> 16) & byte).bitcast();
        found.furthest[channel] = (words >> 24).bitcast();
    }
    found
}

/// The best endpoints a search finds, and what they come to: where it is
/// measured, their error, and where it is and nothing moved after, the places.
pub(super) struct Found<S: Simd> {
    pub(super) ends: Ends<S>,
    pub(super) is: Measured<S>,
}

/// The best that `plan` finds with four colours, from the box's diagonal and
/// the blocks' averages; or with `HALF`, what the first start and the average
/// find with three, and of the blocks in `must`, which can't have four, the
/// moves from it too.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn searched<S: Simd, H: Halves<S>, const HALF: bool, const WEIGHTED: bool>(
    simd: S,
    colors: &Lanes<'_, S, H>,
    (line, totals, averages): (&Ends<S>, &Totals<S>, &[W<S>; 3]),
    (plan, must): (&Plan, M<S>),
    (weights, measured): (&Weights, bool),
) -> Found<S> {
    let Tabled { ends, values, .. } = tabled::<S, HALF>(simd, averages);
    // The average's error, less the block's own spread.
    let mut score = F::splat(simd, 0.0);
    for channel in 0..3 {
        let off = F::float_from(values[channel]) * totals.n - totals.sums[channel];
        score += colors.weights[channel] * (off * off / totals.n);
    }
    let mut found = Tried { ends, score };
    // Three colours have one start, and moves where some block can't have
    // four, which only one of a batch with pixels that don't count can't.
    let starts = if HALF {
        STARTS.split_at(1).0
    } else {
        plan.starts
    };
    let moves = if HALF && !(WEIGHTED && must.any_true()) {
        &[]
    } else {
        plan.moves
    };
    let (pairs, one) = starts.as_chunks::<2>();
    for insets in pairs {
        found.start::<_, HALF, WEIGHTED, 2>(simd, colors, (line, totals), insets);
    }
    if let [inset] = one {
        found.start::<_, HALF, WEIGHTED, 1>(simd, colors, (line, totals), &[*inset]);
    }
    for _ in 0..plan.rounds {
        found.refit::<_, HALF, WEIGHTED, 1>(simd, colors, totals, &[found.ends]);
    }
    let mut ends = found.ends;
    if !measured && moves.is_empty() {
        let none = Measured {
            error: Error::none(simd),
            words: u32x16::splat(simd, 0),
        };
        return Found { ends, is: none };
    }
    let [mut is] = colors.measured::<HALF, WEIGHTED, 1>(simd, &[ends], weights);
    for by in moves.as_chunks::<2>().0 {
        let from = [moved(simd, &ends, by[0]), moved(simd, &ends, by[1])];
        let sums = colors.placed::<HALF, WEIGHTED, 2>(simd, &from);
        let (one, _, no_one) = colors.solved::<HALF, false>(simd, totals, &sums[0]);
        let (other, _, no_other) = colors.solved::<HALF, false>(simd, totals, &sums[1]);
        let tried = colors.measured::<HALF, WEIGHTED, 2>(simd, &[one, other], weights);
        for (found, tried, one_place) in [(one, tried[0], no_one), (other, tried[1], no_other)] {
            let mut better = tried.error.under(&is.error, weights) & !one_place;
            if HALF {
                better &= must;
            }
            ends = picked(better, &found, &ends);
            is.error = tried.error.or(better, &is.error, weights);
        }
    }
    Found { ends, is }
}

/// The best endpoints of the starts tried so far.
struct Tried<S: Simd> {
    ends: Ends<S>,
    /// Their error, less the block's own spread about its average.
    score: F<S>,
}

impl<S: Simd> Tried<S> {
    /// Tries the starts that draw the ends of `line` in by each of `insets`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn start<H: Halves<S>, const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &mut self,
        simd: S,
        colors: &Lanes<'_, S, H>,
        (line, totals): (&Ends<S>, &Totals<S>),
        insets: &[[f32; 2]; N],
    ) {
        let mut from = [*line; N];
        for n in 0..N {
            from[n] = start(simd, line, insets[n]);
        }
        self.refit::<_, HALF, WEIGHTED, N>(simd, colors, totals, &from);
    }

    /// Tries the endpoints that best fit the places between each of `from`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn refit<H: Halves<S>, const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &mut self,
        simd: S,
        colors: &Lanes<'_, S, H>,
        totals: &Totals<S>,
        from: &[Ends<S>; N],
    ) {
        let sums = colors.placed::<HALF, WEIGHTED, N>(simd, from);
        for sums in &sums {
            let (found, less, one_place) = colors.solved::<HALF, true>(simd, totals, sums);
            let better = less.simd_lt(self.score) & !one_place;
            self.ends = picked(better, &found, &self.ends);
            self.score = better.select(less, self.score);
        }
    }
}
