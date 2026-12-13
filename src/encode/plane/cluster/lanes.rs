//! The scan of a plane's cuts in vector lanes, sixteen cuts at a time.
//!
//! For each place of the third cut and of the second, the first takes
//! every place from 0 up, a lane each: the running sums at those places
//! are the same sixteen numbers for every pair, loaded once, and no lane
//! gathers anything. A lane past the second cut's place is scored and
//! dropped. Every lane takes the operations [`Plane::scan`] takes for its
//! cut, on the same numbers in the same order, so the scores are the same
//! to the bit at every instruction set.
//!
//! The scores are kept in the order of [`CUTS`], and the best are found in
//! two passes. The first takes, for each of sixteen columns of the scores
//! (those whose place in the order is the same past a multiple of
//! sixteen), the greatest, and the least of those sixteen: at least sixteen
//! scores, one a column, are at or above it, so no score below it is among
//! the best sixteen. The second offers [`Best`] only the scores at or above
//! it, in order, which keeps what offering every score in order keeps.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16};

use super::{Best, CUTS, How, ROOM};
use crate::encode::plane::{Fit, Plane};

type F<S> = f32x16<S>;
type I<S> = i32x16<S>;

/// [`Plane::cluster`] with the cuts scanned in `simd`'s lanes.
#[inline(never)]
pub(super) fn cluster<S: Simd>(simd: S, plane: &Plane, how: &How) -> Fit {
    simd.vectorize(
        #[inline(always)]
        || plane.cluster_with(how, |sorted, best| scan(simd, sorted, best)),
    )
}

/// The best `most` cuts of `plane`'s pixels as they stand, scanned in the
/// lanes of `level`'s instruction set.
#[cfg(test)]
pub(super) fn best_at(level: fearless_simd::Level, plane: &Plane, most: usize) -> Best {
    fearless_simd::dispatch!(level, simd => simd.vectorize(
        #[inline(always)]
        || {
            let mut best = Best::new(most);
            scan(simd, plane, &mut best);
            best
        },
    ))
}

/// Scores every cut of `plane`'s pixels as they stand, which are sorted,
/// and offers `best` those that can be among the best it keeps.
#[inline(always)]
fn scan<S: Simd>(simd: S, plane: &Plane, best: &mut Best) {
    let mut scores = [0f32; ROOM];
    let count = scores_of(simd, plane, &mut scores);
    debug_assert_eq!(count as u64, super::super::cuts(plane.n, 4));
    // Past the last score, none that can pass.
    scores[count..count + 16].fill(-1.0);
    let mut columns = F::splat(simd, -1.0);
    for start in (0..count).step_by(16) {
        columns = columns.max(F::from_slice(simd, &scores[start..start + 16]));
    }
    let bar = F::splat(simd, columns.reduce_min());
    for start in (0..count).step_by(16) {
        let mut passed = F::from_slice(simd, &scores[start..start + 16])
            .simd_ge(bar)
            .to_bitmask();
        while passed != 0 {
            let at = start + passed.trailing_zeros() as usize;
            passed &= passed - 1;
            if at < count {
                best.offer(scores[at], CUTS[at]);
            }
        }
    }
}

/// Fills `scores` with the score of every cut of `plane`'s pixels as they
/// stand, in the order of [`CUTS`], and gives how many there are.
#[inline(always)]
fn scores_of<S: Simd>(simd: S, plane: &Plane, scores: &mut [f32; ROOM]) -> usize {
    let n = plane.n;
    let count = n as i32;
    let prefix = plane.running();
    let place = I::from_fn(simd, |lane| lane as i32);
    let (w1_of_place, w2_of_place) = (place * 21, place * 441);
    // Each channel's running sums at the first sixteen places, times 21.
    let mut first = [I::splat(simd, 0); 4];
    for (channel, first) in first.iter_mut().enumerate().take(plane.channels) {
        *first = I::from_fn(simd, |at| 21 * prefix[at][channel]);
    }
    let weight = plane.weight.map(|weight| weight as f32);
    let zero = I::splat(simd, 0);
    let mut at = 0;
    for c3 in 0..=n {
        for c2 in 0..=c3 {
            let (c2_i, c3_i) = (c2 as i32, c3 as i32);
            let w1 = I::splat(simd, 64 * count - (22 * c2_i + 21 * c3_i)) - w1_of_place;
            let w2 = I::splat(simd, 4096 * count - (1408 * c2_i + 2247 * c3_i)) - w2_of_place;
            let d = I::splat(simd, count) * w2 - w1 * w1;
            let mut numerator = F::splat(simd, 0.0);
            for (channel, &first) in first.iter().enumerate().take(plane.channels) {
                let part = 22 * prefix[c2][channel] + 21 * prefix[c3][channel];
                let q = (first + I::splat(simd, part)).to_float::<F<S>>();
                numerator += F::splat(simd, weight[channel]) * (q * q);
            }
            let score = d
                .simd_eq(zero)
                .select(F::splat(simd, 0.0), numerator / d.to_float::<F<S>>());
            score.store_slice(&mut scores[at..at + 16]);
            at += (c2 + 1).min(16);
            if c2 == 16 {
                // Every pixel at the first index: one weight, no score.
                scores[at] = 0.0;
                at += 1;
            }
        }
    }
    at
}
