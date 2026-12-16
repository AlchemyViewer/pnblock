//! The cluster fit in vector lanes: the pixels sorted, every cut scored
//! sixteen at a time, the best of them picked out and ranked again, each
//! to the same result as one at a time.
//!
//! # The order
//!
//! Each pixel's place in the sorted order is how many pixels lie before it
//! along the axis, or at its place and before it as they came: a count of
//! sixteen lanes, one a pixel, over the pixels, which is the order the
//! sort by insertion gives.
//!
//! # The scan
//!
//! For each place of the third cut and of the second, the first takes
//! every place from 0 up, a lane each: the running sums at those places
//! are the same sixteen numbers for every pair, loaded once, and no lane
//! gathers anything. A lane past the second cut's place is scored and
//! dropped. Every lane takes the operations [`Plane::scan`] takes for its
//! cut, on the same numbers in the same order, so the scores are the same
//! to the bit at every instruction set.
//!
//! # The best
//!
//! The scores are kept in the order of [`CUTS`], and the best are found in
//! two passes. The first takes, for each of sixteen columns of the scores
//! (those whose place in the order is the same past a multiple of
//! sixteen), the greatest, and the least of those sixteen: at least sixteen
//! scores, one a column, are at or above it, so no score below it is among
//! the best sixteen. The second gathers the scores at or above it, with
//! where they stand, into consecutive lanes, and gives each its rank: how
//! many of them score higher, or as high and stand before it. That is the
//! order [`Best`] keeps them in, offered one at a time. Where more than
//! [`CANDIDATES`] score at or above it, which only many cuts alike do, they
//! are offered to [`Best`] one at a time.
//!
//! # Ranking again
//!
//! The best cuts, sixteen at most, are a lane each. Their sums are whole
//! numbers and their products under 2^53, so 64-bit floating point holds
//! every one exactly: the least-squares endpoints are found by the one
//! division and the one product the one-at-a-time rank takes, each held
//! within 0 to 255 and rounded the same way, and the rank, a sum of whole
//! numbers under 2^53, is exact.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, f64x8, i32x16};

use super::{Best, CUTS, How, MOST_KEPT, Polish, ROOM, Scored};
use crate::bc7::encode::plane::{Ends, Fit, NEAR, Plane};
use crate::bc7::encode::scalar::interpolate;
use crate::bptc;

type F<S> = f32x16<S>;
type I<S> = i32x16<S>;
type D<S> = f64x8<S>;

/// The most scores at or above the bar that are ranked in lanes.
const CANDIDATES: usize = 64;

/// [`Plane::cluster`] in `simd`'s lanes.
#[inline(never)]
pub(super) fn cluster<S: Simd>(simd: S, plane: &Plane, how: &How) -> Fit {
    simd.vectorize(
        #[inline(always)]
        || {
            plane.cluster_with(
                how,
                #[inline(always)]
                |plane, turns| order(simd, plane, turns),
                #[inline(always)]
                |sorted, stops, runs, best| scan(simd, sorted, stops, runs, best),
                #[inline(always)]
                |sorted, scored, kept, cuts| rerank(simd, sorted, scored, kept, cuts),
                #[inline(always)]
                |sorted, ends| assign(simd, sorted, ends),
                #[inline(always)]
                |sorted, fit, how| polish(simd, sorted, fit, how),
            )
        },
    )
}

/// [`Plane::order`] in the lanes of `level`'s instruction set.
#[cfg(test)]
pub(super) fn order_at(level: fearless_simd::Level, plane: &mut Plane, turns: u8) -> [u8; 16] {
    fearless_simd::dispatch!(level, simd => simd.vectorize(
        #[inline(always)]
        || order(simd, plane, turns),
    ))
}

/// The best `most` cuts of `plane`'s pixels as they stand, at the places
/// `stops` gives, scanned in the lanes of `level`'s instruction set.
#[cfg(test)]
pub(super) fn best_at(
    level: fearless_simd::Level,
    plane: &Plane,
    stops: &[u8; 17],
    runs: usize,
    most: usize,
) -> Best {
    fearless_simd::dispatch!(level, simd => simd.vectorize(
        #[inline(always)]
        || {
            let mut best = Best::new(most);
            scan(simd, plane, stops, runs, &mut best);
            best
        },
    ))
}

/// [`Plane::rerank`] in the lanes of `level`'s instruction set.
#[cfg(test)]
pub(super) fn rerank_at(
    level: fearless_simd::Level,
    plane: &Plane,
    scored: &[Scored],
    kept: usize,
    cuts: &mut [[u8; 3]; MOST_KEPT],
) -> usize {
    fearless_simd::dispatch!(level, simd => simd.vectorize(
        #[inline(always)]
        || rerank(simd, plane, scored, kept, cuts),
    ))
}

/// [`Plane::assign_two`] in the lanes of `level`'s instruction set.
#[cfg(test)]
pub(super) fn assign_at(level: fearless_simd::Level, plane: &Plane, ends: &Ends) -> Fit {
    fearless_simd::dispatch!(level, simd => simd.vectorize(
        #[inline(always)]
        || assign(simd, plane, ends),
    ))
}

/// Each channel of the pixels, a lane a pixel, 0 past the last.
#[inline(always)]
fn columns<S: Simd>(simd: S, plane: &Plane) -> [I<S>; 4] {
    let mut columns = [I::splat(simd, 0); 4];
    for (channel, column) in columns.iter_mut().enumerate().take(plane.channels) {
        *column = I::from_fn(simd, |pixel| {
            if pixel < plane.n {
                i32::from(plane.x[pixel][channel])
            } else {
                0
            }
        });
    }
    columns
}

/// [`Plane::along`], the pixels a lane each: the same sums, and the same
/// operations in the same order for each pixel's place.
#[inline(always)]
fn along<S: Simd>(simd: S, plane: &Plane, turns: u8) -> [f32; 16] {
    let n = plane.n as i32;
    let zero = I::splat(simd, 0);
    let present = I::from_fn(simd, |lane| lane as i32).simd_lt(I::splat(simd, n));
    let mut centred = columns(simd, plane);
    for centred in centred.iter_mut().take(plane.channels) {
        let sum = centred.reduce_sum();
        *centred = present.select(*centred * I::splat(simd, n) - I::splat(simd, sum), zero);
    }
    let mut scatter = [[0f32; 4]; 4];
    for c in 0..plane.channels {
        for d in c..plane.channels {
            let entry = (centred[c] * centred[d]).reduce_sum() as f32;
            scatter[c][d] = entry;
            scatter[d][c] = entry;
        }
    }
    let scale = plane.axis(&scatter, turns);
    let mut along = F::splat(simd, 0.0);
    for (channel, &centred) in centred.iter().enumerate().take(plane.channels) {
        along += F::splat(simd, scale[channel]) * centred.to_float::<F<S>>();
    }
    let mut places = [0f32; 16];
    along.store_slice(&mut places);
    places
}

/// [`Plane::assign_two`], the pixels a lane each. Each level's error is a
/// sum of whole numbers, kept in 32-bit integers where the weights are
/// small enough that no sum passes 2^31, and in 64-bit floating point,
/// which holds every one exactly, where they are not.
#[inline(always)]
fn assign<S: Simd>(simd: S, plane: &Plane, ends: &Ends) -> Fit {
    let mut palette = [[0i32; 4]; 4];
    for channel in 0..plane.channels {
        let low = plane.widened(ends.stored[0][channel], ends.p[0]);
        let high = plane.widened(ends.stored[1][channel], ends.p[1]);
        for (entry, &w) in palette.iter_mut().zip(bptc::weights(2)) {
            let w = i64::from(w);
            entry[channel] = interpolate(low, high, w) as i32;
        }
    }
    let columns = columns(simd, plane);
    let weights: u64 = plane.weight[..plane.channels]
        .iter()
        .map(|&w| u64::from(w))
        .sum();
    let mut least = [0u64; 16];
    let mut index = [0i32; 16];
    if weights * 255 * 255 < 1 << 31 {
        let mut errors = [I::splat(simd, 0); 4];
        for (error, entry) in errors.iter_mut().zip(&palette) {
            for (channel, &column) in columns.iter().enumerate().take(plane.channels) {
                let difference = I::splat(simd, entry[channel]) - column;
                *error += I::splat(simd, plane.weight[channel] as i32) * (difference * difference);
            }
        }
        let mut best = errors[0];
        let mut level = I::splat(simd, 0);
        for (at, &error) in errors.iter().enumerate().skip(1) {
            let lower = error.simd_lt(best);
            best = lower.select(error, best);
            level = lower.select(I::splat(simd, at as i32), level);
        }
        let mut errors = [0i32; 16];
        best.store_slice(&mut errors);
        for (least, &error) in least.iter_mut().zip(&errors) {
            *least = error as u64;
        }
        level.store_slice(&mut index);
    } else {
        let zero = D::splat(simd, 0.0);
        let mut errors = [[zero; 2]; 4];
        for (error, entry) in errors.iter_mut().zip(&palette) {
            for (channel, &column) in columns.iter().enumerate().take(plane.channels) {
                let difference = I::splat(simd, entry[channel]) - column;
                let squared = halves(difference * difference);
                let weight = D::splat(simd, f64::from(plane.weight[channel]));
                for h in 0..2 {
                    error[h] += weight * squared[h];
                }
            }
        }
        let mut best = errors[0];
        let mut level = [D::splat(simd, 0.0); 2];
        for (at, error) in errors.iter().enumerate().skip(1) {
            for h in 0..2 {
                let lower = error[h].simd_lt(best[h]);
                best[h] = lower.select(error[h], best[h]);
                level[h] = lower.select(D::splat(simd, at as f64), level[h]);
            }
        }
        let mut errors = [0f64; 16];
        best[0].store_slice(&mut errors[..8]);
        best[1].store_slice(&mut errors[8..]);
        for (least, &error) in least.iter_mut().zip(&errors) {
            *least = error as u64;
        }
        level[0]
            .narrow(level[1])
            .to_int::<I<S>>()
            .store_slice(&mut index);
    }
    let mut fit = Fit {
        ends: *ends,
        indices: [0; 16],
        error: 0,
    };
    for ((index, &level), &least) in fit.indices.iter_mut().zip(&index).zip(&least).take(plane.n) {
        *index = level as u8;
        fit.error += least;
    }
    fit
}

/// [`Plane::polish`], with the rounding searches in lanes, the pixels a
/// lane each, where the weights are small enough that no error a plane can
/// have passes 2^31: the same search, whose every error is exact.
#[inline(always)]
fn polish<S: Simd>(simd: S, plane: &Plane, fit: Fit, polish: Polish) -> Fit {
    let weights: u64 = plane.weight[..plane.channels]
        .iter()
        .map(|&weight| u64::from(weight))
        .sum();
    let small = weights * 255 * 255 * 16 < 1 << 31;
    match polish {
        Polish::Rounding(rounds) if small => rounding(simd, plane, fit, rounds, false),
        Polish::RoundingAndBits(rounds) if small => rounding(simd, plane, fit, rounds, true),
        _ => plane.polish(fit, polish),
    }
}

/// `channel`'s part of each pixel's error at each level, by its weight,
/// with its stored values `low` and `high` over the P-bits `p`; `column`
/// is the channel's pixels.
#[inline(always)]
fn part_of<S: Simd>(
    simd: S,
    plane: &Plane,
    column: I<S>,
    channel: usize,
    stored: [u8; 2],
    p: [u8; 2],
) -> [I<S>; 4] {
    let e0 = plane.widened(stored[0], p[0]);
    let e1 = plane.widened(stored[1], p[1]);
    let weight = I::splat(simd, plane.weight[channel] as i32);
    let mut part = [I::splat(simd, 0); 4];
    for (part, &w) in part.iter_mut().zip(bptc::weights(2)) {
        let w = i64::from(w);
        let difference = I::splat(simd, interpolate(e0, e1, w) as i32) - column;
        *part = weight * (difference * difference);
    }
    part
}

/// Every channel's part of each pixel's error at each level with the
/// endpoints `ends`.
#[inline(always)]
fn parts_of<S: Simd>(simd: S, plane: &Plane, columns: &[I<S>; 4], ends: &Ends) -> [[I<S>; 4]; 4] {
    let mut parts = [[I::splat(simd, 0); 4]; 4];
    for (channel, part) in parts.iter_mut().enumerate().take(plane.channels) {
        let stored = [ends.stored[0][channel], ends.stored[1][channel]];
        *part = part_of(simd, plane, columns[channel], channel, stored, ends.p);
    }
    parts
}

/// The rounding search of [`Polish::Rounding`], or with `bits` of
/// [`Polish::RoundingAndBits`], the pixels a lane each: each trial's error
/// a sum of whole numbers under 2^31, so the same trials win.
#[inline(always)]
fn rounding<S: Simd>(simd: S, plane: &Plane, fit: Fit, rounds: u8, bits: bool) -> Fit {
    let zero = I::splat(simd, 0);
    let present = I::from_fn(simd, |lane| lane as i32).simd_lt(I::splat(simd, plane.n as i32));
    let columns = columns(simd, plane);
    let most = plane.most();
    let mut best = fit;
    let mut parts = parts_of(simd, plane, &columns, &best.ends);
    for _ in 0..rounds {
        if best.error == 0 {
            break;
        }
        let sums = plane.sums(&best.indices);
        let targets = plane.targets(&sums);
        let mut ends = best.ends;
        let mut error = best.error;
        for channel in 0..plane.channels {
            if plane.weight[channel] == 0 {
                continue;
            }
            let mut others = [zero; 4];
            for (_, part) in parts
                .iter()
                .enumerate()
                .take(plane.channels)
                .filter(|&(other, _)| other != channel)
            {
                for (other, &part) in others.iter_mut().zip(part) {
                    *other += part;
                }
            }
            let low = plane.under_target(targets[0][channel], ends.p[0]);
            let high = plane.under_target(targets[1][channel], ends.p[1]);
            let now = [ends.stored[0][channel], ends.stored[1][channel]];
            let mut chosen = now;
            for low in [low, low + u8::from(low < most)] {
                for high in [high, high + u8::from(high < most)] {
                    if [low, high] == now {
                        continue;
                    }
                    let part = part_of(simd, plane, columns[channel], channel, [low, high], ends.p);
                    let mut least = others[0] + part[0];
                    for (&other, &part) in others.iter().zip(&part).skip(1) {
                        least = least.min(other + part);
                    }
                    let total = present.select(least, zero).reduce_sum() as u64;
                    if total < error {
                        error = total;
                        chosen = [low, high];
                    }
                }
            }
            if chosen != now {
                [ends.stored[0][channel], ends.stored[1][channel]] = chosen;
                parts[channel] = part_of(simd, plane, columns[channel], channel, chosen, ends.p);
            }
        }
        let mut next = if error < best.error {
            assign(simd, plane, &ends)
        } else {
            best
        };
        debug_assert_eq!(next.error, error, "the parts against the fit");
        if bits {
            for &p in plane.settings() {
                if p == ends.p {
                    continue;
                }
                for moved in [
                    plane.quantise(&sums, &targets, p),
                    plane.turn(&ends, p, &sums),
                ] {
                    let other = assign(simd, plane, &moved);
                    if other.error < next.error {
                        next = other;
                    }
                }
            }
        }
        if next.error >= best.error {
            break;
        }
        if next.ends != ends {
            parts = parts_of(simd, plane, &columns, &next.ends);
        }
        best = next;
    }
    best
}

/// [`Plane::order`]: the same order, each pixel's place in it counted in
/// lanes.
#[inline(always)]
fn order<S: Simd>(simd: S, plane: &mut Plane, turns: u8) -> [u8; 16] {
    let along = along(simd, plane, turns);
    let places = F::from_slice(simd, &along);
    let lane = I::from_fn(simd, |lane| lane as i32);
    let (one, none) = (I::splat(simd, 1), I::splat(simd, 0));
    let mut rank = none;
    for (pixel, &place) in along[..plane.n].iter().enumerate() {
        let place = F::splat(simd, place);
        let came_first = I::splat(simd, pixel as i32).simd_lt(lane);
        let before = place.simd_lt(places) | (place.simd_eq(places) & came_first);
        rank += before.select(one, none);
    }
    let mut ranks = [0i32; 16];
    rank.store_slice(&mut ranks);
    let mut order: [u8; 16] = core::array::from_fn(|pixel| pixel as u8);
    for (pixel, &rank) in ranks[..plane.n].iter().enumerate() {
        order[rank as usize] = pixel as u8;
    }
    plane.reorder(&order);
    order
}

/// The cut at `at` in the order of [`CUTS`], with the places `stops`
/// gives.
fn cut_at(stops: &[u8; 17], at: usize) -> [u8; 3] {
    CUTS[at].map(|run| stops[usize::from(run)])
}

/// Scores every cut of `plane`'s pixels as they stand, which are sorted, at
/// the places `stops` gives for its first `runs + 1` entries, and keeps in
/// `best` what offering it every score in order keeps.
#[inline(always)]
fn scan<S: Simd>(simd: S, plane: &Plane, stops: &[u8; 17], runs: usize, best: &mut Best) {
    let mut scores = [0f32; ROOM];
    let count = scores_of(simd, plane, stops, runs, &mut scores);
    debug_assert_eq!(count as u64, super::super::cuts(runs, 4));
    // Past the last score, none that can pass.
    scores[count..count + 16].fill(-1.0);
    let mut columns = F::splat(simd, -1.0);
    for start in (0..count).step_by(16) {
        columns = columns.max(F::from_slice(simd, &scores[start..start + 16]));
    }
    let bar = columns.reduce_min();
    if !select(simd, &scores, count, bar, stops, best) {
        offer_all(simd, &scores, count, bar, stops, best);
    }
}

/// Offers `best` every one of the `count` scores at or above `bar`, in
/// order.
#[inline(always)]
fn offer_all<S: Simd>(
    simd: S,
    scores: &[f32; ROOM],
    count: usize,
    bar: f32,
    stops: &[u8; 17],
    best: &mut Best,
) {
    let bar = F::splat(simd, bar);
    for start in (0..count).step_by(16) {
        let mut passed = F::from_slice(simd, &scores[start..start + 16])
            .simd_ge(bar)
            .to_bitmask();
        while passed != 0 {
            let at = start + passed.trailing_zeros() as usize;
            passed &= passed - 1;
            if at < count {
                best.offer(scores[at], cut_at(stops, at));
            }
        }
    }
}

/// Fills `best` with what offering it every one of the `count` scores at
/// or above `bar` in order keeps, each ranked in lanes; or, where more
/// than [`CANDIDATES`] are, leaves it as it was and gives false.
#[inline(always)]
fn select<S: Simd>(
    simd: S,
    scores: &[f32; ROOM],
    count: usize,
    bar: f32,
    stops: &[u8; 17],
    best: &mut Best,
) -> bool {
    let lane = I::from_fn(simd, |lane| lane as i32);
    let (bar, last) = (F::splat(simd, bar), I::splat(simd, count as i32));
    // The scores at or above the bar, and where each stands, in order.
    let mut passed_scores = [0f32; CANDIDATES + 16];
    let mut passed_at = [0i32; CANDIDATES + 16];
    let mut passed = 0;
    for start in (0..count).step_by(16) {
        let at = lane + I::splat(simd, start as i32);
        let score = F::from_slice(simd, &scores[start..start + 16]);
        let over = score.simd_ge(bar) & at.simd_lt(last);
        let more = over.to_bitmask().count_ones() as usize;
        if passed + more > CANDIDATES {
            return false;
        }
        score
            .compress(over)
            .store_slice(&mut passed_scores[passed..passed + 16]);
        at.compress(over)
            .store_slice(&mut passed_at[passed..passed + 16]);
        passed += more;
    }
    let (one, none) = (I::splat(simd, 1), I::splat(simd, 0));
    for start in (0..passed).step_by(16) {
        let score = F::from_slice(simd, &passed_scores[start..start + 16]);
        let place = lane + I::splat(simd, start as i32);
        let end = (start + 16).min(passed);
        let mut rank = none;
        // Those that stand before these sixteen come before any they score
        // as high as; those after, only any they score higher than.
        for &other in &passed_scores[..start] {
            rank += F::splat(simd, other).simd_ge(score).select(one, none);
        }
        for (other, &other_score) in passed_scores[start..end].iter().enumerate() {
            let other_score = F::splat(simd, other_score);
            let stands_first = I::splat(simd, (start + other) as i32).simd_lt(place);
            let before = other_score.simd_gt(score) | (other_score.simd_eq(score) & stands_first);
            rank += before.select(one, none);
        }
        for &other in &passed_scores[end..passed] {
            rank += F::splat(simd, other).simd_gt(score).select(one, none);
        }
        let mut ranks = [0i32; 16];
        rank.store_slice(&mut ranks);
        for (lane, &rank) in ranks[..(passed - start).min(16)].iter().enumerate() {
            let rank = rank as usize;
            if rank < best.most {
                best.kept[rank] = Scored {
                    score: passed_scores[start + lane],
                    cut: cut_at(stops, passed_at[start + lane] as usize),
                };
            }
        }
    }
    best.count = passed.min(best.most);
    true
}

/// Fills `scores` with the score of every cut of `plane`'s pixels as they
/// stand, at the places `stops` gives for its first `runs + 1` entries, in
/// the order of [`CUTS`], and gives how many there are.
#[inline(always)]
fn scores_of<S: Simd>(
    simd: S,
    plane: &Plane,
    stops: &[u8; 17],
    runs: usize,
    scores: &mut [f32; ROOM],
) -> usize {
    let count = plane.n as i32;
    let prefix = plane.running();
    let place = I::from_fn(simd, |lane| i32::from(stops[lane]));
    let (w1_of_place, w2_of_place) = (place * 21, place * 441);
    // Each channel's running sums at the first sixteen places, times 21.
    let mut first = [I::splat(simd, 0); 4];
    for (channel, first) in first.iter_mut().enumerate().take(plane.channels) {
        *first = I::from_fn(simd, |lane| 21 * prefix[usize::from(stops[lane])][channel]);
    }
    let weight = plane.weight.map(|weight| weight as f32);
    let zero = I::splat(simd, 0);
    let mut at = 0;
    for k3 in 0..=runs {
        let c3 = usize::from(stops[k3]);
        for (k2, &c2) in stops[..=k3].iter().enumerate() {
            let c2 = usize::from(c2);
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
            at += (k2 + 1).min(16);
            if k2 == 16 {
                // Every pixel at the first index: one weight, no score.
                scores[at] = 0.0;
                at += 1;
            }
        }
    }
    at
}

/// A vector of whole numbers under 2^24 as two of 64-bit floating point,
/// its lower lanes first.
#[inline(always)]
fn halves<S: Simd>(whole: I<S>) -> [D<S>; 2] {
    let (low, high) = whole.to_float::<F<S>>().widen();
    [low, high]
}

/// The nearest of 0 to 255 to each lane's value, as the one-at-a-time
/// rank rounds it: held within 0 to 255, a half added and cut off.
#[inline(always)]
fn rounded<S: Simd>(simd: S, value: D<S>) -> D<S> {
    let held = value.max(D::splat(simd, 0.0)).min(D::splat(simd, 255.0));
    (held + D::splat(simd, 0.5)).trunc()
}

/// Each lane's code of `precision` bits, widened to eight: the bits at the
/// top, and the top bits again below them.
#[inline(always)]
fn spread<S: Simd>(code: I<S>, precision: u32) -> I<S> {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// The entry of [`NEAR`] for `precision` at each lane's value, from 0 to
/// 255: of the values the codes under and over the value's top bits
/// widen to, the nearest, the lower of two as near.
#[inline(always)]
fn nearest<S: Simd>(simd: S, value: I<S>, precision: u32) -> I<S> {
    let code = value >> (8 - precision);
    let below = (code - I::splat(simd, 1)).max(I::splat(simd, 0));
    let above = (code + I::splat(simd, 1)).min(I::splat(simd, (1 << precision) - 1));
    let mut nearest = spread(below, precision);
    let mut distance = (nearest - value).abs();
    for next in [spread(code, precision), spread(above, precision)] {
        let apart = (next - value).abs();
        let nearer = apart.simd_lt(distance);
        nearest = nearer.select(next, nearest);
        distance = nearer.select(apart, distance);
    }
    nearest
}

/// [`Plane::rerank`], the cuts a lane each.
#[inline(always)]
fn rerank<S: Simd>(
    simd: S,
    plane: &Plane,
    scored: &[Scored],
    kept: usize,
    cuts: &mut [[u8; 3]; MOST_KEPT],
) -> usize {
    let n = plane.n;
    let mut prefix = [[0i32; 4]; 17];
    for pixel in 0..n {
        for channel in 0..4 {
            prefix[pixel + 1][channel] =
                prefix[pixel][channel] + i32::from(plane.x[pixel][channel]);
        }
    }
    // Each cut's places, and in each channel the sum of the pixels'
    // values, each by 64 less the weight of its index. A lane past the
    // last cut has every pixel at the last index.
    let mut places = [[0i32; 16]; 3];
    let mut low_weighted = [[0i32; 16]; 4];
    for (lane, scored) in scored.iter().enumerate() {
        for (places, &place) in places.iter_mut().zip(&scored.cut) {
            places[lane] = i32::from(place);
        }
        let [c1, c2, c3] = scored.cut.map(usize::from);
        for (channel, low_weighted) in low_weighted.iter_mut().enumerate().take(plane.channels) {
            low_weighted[lane] =
                21 * prefix[c1][channel] + 22 * prefix[c2][channel] + 21 * prefix[c3][channel];
        }
    }
    let c1 = I::from_slice(simd, &places[0]);
    let c2 = I::from_slice(simd, &places[1]);
    let c3 = I::from_slice(simd, &places[2]);
    let (n0, n1, n2, n3) = (c1, c2 - c1, c3 - c2, I::splat(simd, n as i32) - c3);
    // The sums of `w^2`, `w * (64 - w)` and `(64 - w)^2`.
    let a = halves(n1 * 441 + n2 * 1849 + n3 * 4096);
    let b = halves((n1 + n2) * 903);
    let g = halves(n0 * 4096 + n1 * 1849 + n2 * 441);
    let zero = D::splat(simd, 0.0);
    let mut scale = [zero; 2];
    let mut alone = [zero.simd_eq(zero); 2];
    for h in 0..2 {
        let divisor = a[h] * g[h] - b[h] * b[h];
        scale[h] = D::splat(simd, 64.0) / divisor;
        alone[h] = divisor.simd_eq(zero);
    }
    let precision = plane.precision();
    let near = &NEAR[precision - 5];
    let mut ranks = [zero; 2];
    for (channel, low_weighted) in low_weighted.iter().enumerate().take(plane.channels) {
        let total = 64 * prefix[n][channel];
        let p = halves(I::from_slice(simd, low_weighted));
        let mut q = [zero; 2];
        let (mut low, mut high) = ([zero; 2], [zero; 2]);
        for h in 0..2 {
            q[h] = D::splat(simd, f64::from(total)) - p[h];
            low[h] = rounded(simd, (a[h] * p[h] - b[h] * q[h]) * scale[h]);
            high[h] = rounded(simd, (g[h] * q[h] - b[h] * p[h]) * scale[h]);
        }
        let low = halves(nearest(
            simd,
            low[0].narrow(low[1]).to_int::<I<S>>(),
            precision as u32,
        ));
        let high = halves(nearest(
            simd,
            high[0].narrow(high[1]).to_int::<I<S>>(),
            precision as u32,
        ));
        // Every pixel at one index: their mean.
        let mean = (2 * total + 64 * n as i32) / (128 * n as i32);
        let mean = D::splat(simd, f64::from(near[(mean as usize).min(255)]));
        let weight = D::splat(simd, f64::from(plane.weight[channel]));
        for h in 0..2 {
            let e0 = alone[h].select(mean, low[h]);
            let e1 = alone[h].select(mean, high[h]);
            let form = g[h] * e0 * e0 + D::splat(simd, 2.0) * b[h] * e0 * e1 + a[h] * e1 * e1
                - D::splat(simd, 128.0) * (p[h] * e0 + q[h] * e1);
            ranks[h] += weight * form;
        }
    }
    let mut ranked = [0f64; 16];
    ranks[0].store_slice(&mut ranked[..8]);
    ranks[1].store_slice(&mut ranked[8..]);
    let count = scored.len();
    if count == 0 {
        return 0;
    }
    if kept == 1 {
        let mut least = 0;
        for (lane, &rank) in ranked[..count].iter().enumerate().skip(1) {
            if rank < ranked[least] {
                least = lane;
            }
        }
        cuts[0] = scored[least].cut;
        return 1;
    }
    let mut order: [(f64, [u8; 3]); MOST_KEPT] = [(0.0, [0; 3]); MOST_KEPT];
    for ((entry, &rank), scored) in order.iter_mut().zip(&ranked).zip(scored) {
        *entry = (rank, scored.cut);
    }
    let order = &mut order[..count];
    // By insertion, so the cut scored higher stays first of two alike.
    for at in 1..order.len() {
        let mut to = at;
        while to > 0 && order[to - 1].0 > order[to].0 {
            order.swap(to - 1, to);
            to -= 1;
        }
    }
    let count = kept.min(count);
    for (cut, &(_, ranked)) in cuts.iter_mut().zip(&order[..count]) {
        *cut = ranked;
    }
    count
}
