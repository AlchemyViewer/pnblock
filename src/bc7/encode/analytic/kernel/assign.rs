//! Assign: each pixel's first level in a plane, along its axis.

use fearless_simd::prelude::*;

use super::{F, I, M, U};

use crate::bptc;

use super::super::Tuning;
use super::super::stats::SECOND;
use super::layout::ROUND;
use super::solve::clamp;
use super::{Planes, level_weight, pick};

/// The first assignment of sixteen planes, a lane a plane: the count of
/// each subset's pixels, each channel's sum over them, each pixel's weight,
/// that of the level it is assigned, nothing for a pixel the plane does not
/// fit, where it was written; and the lanes whose plane has no axis, a bit
/// each.
pub(in crate::bc7::encode::analytic) struct Assigned<'a, S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) n: F<S>,
    pub(in crate::bc7::encode::analytic) sum: [F<S>; N],
    pub(in crate::bc7::encode::analytic) weight: &'a [F<S>; 16],
    pub(in crate::bc7::encode::analytic) flat: u16,
}

/// The first assignment of the planes `planes` of `index_bits`-bit indices:
/// the quick fit's axis, span and spread, the levels spread evenly over the
/// span of the pixels' places along the axis, drawn in by the tuning's
/// insets, each pixel at the level nearest it. The pixels each lane keeps,
/// their places and their weights are written in `kept`, `at` and
/// `weight`.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn spread<'a, S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    (index_bits, tuning, edge): (u8, &Tuning, bool),
    kept: &mut [[F<S>; 16]; N],
    (at, weight): (&mut [F<S>; 16], &'a mut [F<S>; 16]),
) -> Assigned<'a, S, N> {
    let Scatter { n, sum, s } = scatter_of(simd, planes, edge, kept);
    let (axis, flat) = axis::<S, N>(&s, &planes.w, tuning.fit_turns);
    let ends = places_along(simd, planes, &axis, at);
    levels_along(simd, (index_bits, tuning), at, ends, weight);
    Assigned {
        n,
        sum,
        weight,
        flat,
    }
}

/// A subset's count of pixels, its sums and its scatter matrix times the
/// count, a lane a plane, for [`spread`].
struct Scatter<S: Simd, const N: usize> {
    n: F<S>,
    sum: [F<S>; N],
    s: [[F<S>; N]; N],
}

/// The subset's count of pixels, at the image's edge one where it has
/// none, its sums, and its scatter matrix times the count, for [`spread`]:
/// the pixels each lane keeps written in `kept`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn scatter_of<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    edge: bool,
    kept: &mut [[F<S>; 16]; N],
) -> Scatter<S, N> {
    let zero = F::splat(simd, 0.0);
    let (x, keep) = (planes.x, planes.keep);
    // At the image's edge, a subset of no pixel the image has is counted as
    // one, so that its lane holds numbers: it is fitted alone
    // ([`super::fit`]).
    let count = planes.mask.count_ones();
    let n = if edge {
        count.max(U::splat(simd, 1))
    } else {
        count
    }
    .to_float::<F<S>>();
    // The subset's sums: whole numbers under 2^24, exact in any order.
    super::masked::<S, N>(simd, x, keep, kept);
    let mut sum = [zero; N];
    let mut products = [[zero; N]; N];
    for c in 0..N {
        let mut total = kept[c][0];
        for &x in &kept[c][1..] {
            total += x;
        }
        sum[c] = total;
        for d in c..N {
            let mut total = kept[c][0] * kept[d][0];
            for pixel in 1..16 {
                total = kept[c][pixel].mul_add(kept[d][pixel], total);
            }
            products[c][d] = total;
            products[d][c] = total;
        }
    }
    // The scatter matrix times the count: whole numbers under 2^24, exact.
    let mut s = products;
    for c in 0..N {
        for d in 0..N {
            s[c][d] = n.mul_sub(products[c][d], sum[c] * sum[d]);
        }
    }
    Scatter { n, sum, s }
}

/// Each pixel's place along the axis `axis` of the planes `planes`, from
/// nothing in the channels' order, written in `at`, and the least and
/// greatest of the subset's, for [`spread`].
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn places_along<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    axis: &[F<S>; N],
    at: &mut [F<S>; 16],
) -> (F<S>, F<S>) {
    let zero = F::splat(simd, 0.0);
    let (x, keep, w) = (planes.x, planes.keep, &planes.w);
    // Each pixel's place along the axis, from nothing in the channels'
    // order, and the least and greatest of the subset's.
    let mut scale = [zero; N];
    for k in 0..N {
        scale[k] = w[k] * axis[k];
    }
    let mut low = F::splat(simd, f32::INFINITY);
    let mut high = F::splat(simd, f32::NEG_INFINITY);
    for (pixel, at) in at.iter_mut().enumerate() {
        let mut place = zero;
        for k in 0..N {
            place += scale[k] * x[k][pixel];
        }
        *at = place;
        low = low.min(pick(keep[pixel], place, F::splat(simd, f32::INFINITY)));
        high = high.max(pick(keep[pixel], place, F::splat(simd, f32::NEG_INFINITY)));
    }
    (low, high)
}

/// Each pixel's weight, that of the level nearest its place `at`, of
/// `index_bits`-bit indices, the levels spread between the least and
/// greatest places `low` and `high` drawn in by the tuning's insets, for
/// [`spread`]: written in `weight`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn levels_along<S: Simd>(
    simd: S,
    (index_bits, tuning): (u8, &Tuning),
    at: &[F<S>; 16],
    (low, high): (F<S>, F<S>),
    weight: &mut [F<S>; 16],
) {
    let zero = F::splat(simd, 0.0);
    // The levels spread over the span drawn in by the tuning's insets, and
    // each pixel's weight that of the level it is nearest: the count of
    // the midpoints under it, which rise with the levels, the span being
    // at or above nothing, so that each midpoint passed adds the step
    // between the levels either side of it.
    let span = high - low;
    let [inset_low, inset_high] = tuning.insets[0];
    let from = low + F::splat(simd, inset_low) * span;
    let to = high - F::splat(simd, inset_high) * span;
    let reach = to - from;
    if index_bits == 2 {
        // Each pixel's steps passed, summed from the first, which is the
        // sum from nothing: the three midpoints of four levels.
        let levels = &PADDED[0];
        let mut middle = [zero; 3];
        let mut step = [zero; 3];
        for (k, pair) in levels.windows(2).take(3).enumerate() {
            middle[k] = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
            step[k] = F::splat(simd, f32::from(pair[1] - pair[0]));
        }
        for (weight, &at) in weight.iter_mut().zip(at.iter()) {
            let mut passed = pick(at.simd_gt(middle[0]), step[0], zero);
            for k in 1..3 {
                passed += pick(at.simd_gt(middle[k]), step[k], zero);
            }
            *weight = passed;
        }
    } else {
        // Of more levels, the count found by halves, and its weight by the
        // format's rounding. Every one of fifteen midpoints is written, of
        // levels past the last at the last, which no count reads: an array
        // set in full needs no zeros first.
        let levels = &PADDED[usize::from(index_bits == 4) + 1];
        let mut middles = [zero; 15];
        for (middle, pair) in middles.iter_mut().zip(levels.windows(2)) {
            *middle = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
        }
        for (weight, &at) in weight.iter_mut().zip(at.iter()) {
            let count = if index_bits == 3 {
                under::<S, 7>(simd, at, &middles)
            } else {
                under::<S, 15>(simd, at, &middles)
            };
            *weight = level_weight(count, index_bits).to_float::<F<S>>();
        }
    }
}

/// The format's weights of 2-, 3- and 4-bit indices, each row past its
/// last repeated to sixteen.
const PADDED: [[u8; 16]; 3] = {
    let mut padded = [[0; 16]; 3];
    let mut row = 0;
    while row < 3 {
        let levels = bptc::weights(row as u8 + 2);
        let mut at = 0;
        while at < 16 {
            padded[row][at] = levels[if at < levels.len() {
                at
            } else {
                levels.len() - 1
            }];
            at += 1;
        }
        row += 1;
    }
    padded
};

/// The quick fit's axis of the scatter matrices `s` of `N` channels weighed
/// by `w`, a lane a plane, by `turns` multiplications: the same floats by the
/// same operations in the same order. With it the lanes whose trace is
/// not above nothing, a bit each, whose axis is none.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn axis<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> ([F<S>; N], u16) {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    let (trace, first) = greatest_row(s, w);
    let flat = !trace.simd_gt(zero).to_bitmask() as u16;
    let (m, mut axis) = column_of(s, trace, &first);
    for _ in 0..turns {
        let mut scaled = [zero; N];
        for k in 0..N {
            scaled[k] = w[k] * axis[k];
        }
        for (i, axis) in axis.iter_mut().enumerate() {
            let mut total = m[i][0] * scaled[0];
            for k in 1..N {
                total += m[i][k] * scaled[k];
            }
            *axis = total;
        }
    }
    (axis, flat)
}

/// The trace of the scatter matrices `s` of `N` channels weighed by `w`, a
/// lane a plane, and the channel whose row, each entry by its channel's
/// weight, is greatest in sum by its own: a mask a channel, the first
/// where none is above nothing. Where [`axis`] and the predictor's
/// outline begin.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn greatest_row<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
) -> (F<S>, [M<S>; N]) {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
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
    (trace, first)
}

/// The scatter matrices `s` over their trace `trace`, and the column of
/// them the mask `first` picks: where [`axis`] and the predictor's
/// outline turn from.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn column_of<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    trace: F<S>,
    first: &[M<S>; N],
) -> ([[F<S>; N]; N], [F<S>; N]) {
    let simd = trace.simd;
    let scale = F::splat(simd, 1.0) / trace;
    let mut m = *s;
    for row in &mut m {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut column = [F::splat(simd, 0.0); N];
    for (i, column) in column.iter_mut().enumerate() {
        let mut entry = m[i][0];
        for k in 1..N {
            entry = pick(first[k], m[i][k], entry);
        }
        *column = entry;
    }
    (m, column)
}

/// How many of the `T` floats `sorted`, each at or above the one before
/// it in every lane, lie under `x`, a lane each: by halves, each step
/// keeping the upper or the lower half of those left as `x` is over their
/// middle or not. `T` is one less than a power of two.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn under<S: Simd, const T: usize>(
    simd: S,
    x: F<S>,
    sorted: &[F<S>; 15],
) -> I<S> {
    let zero = I::splat(simd, 0);
    let mut left = *sorted;
    let mut count = zero;
    let mut span = T;
    while span > 0 {
        let half = span / 2;
        let past = x.simd_gt(left[half]);
        count += past.select(I::splat(simd, half as i32 + 1), zero);
        for at in 0..half {
            left[at] = pick(past, left[half + 1 + at], left[at]);
        }
        span = half;
    }
    count
}

/// The sums of `x`'s channels over its pixels, and of the products of
/// each two: whole numbers, exact in any order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn sums<S: Simd, const C: usize>(
    x: &[[F<S>; 16]; C],
) -> ([F<S>; C], [[F<S>; C]; C]) {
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
                total = x[c][p].mul_add(x[d][p], total);
            }
            products[c][d] = total;
            products[d][c] = total;
        }
    }
    (sum, products)
}

/// The scatter matrix times the count `n` of pixels whose sums are `sum`
/// and `products`: whole numbers under 2^24, exact, the entries
/// [`Moments::scatter`](super::super::stats::Moments::scatter) makes.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn scatter<S: Simd, const C: usize>(
    n: F<S>,
    sum: &[F<S>; C],
    products: &[[F<S>; C]; C],
) -> [[F<S>; C]; C] {
    let mut s = *products;
    for c in 0..C {
        for d in 0..C {
            s[c][d] = n.mul_sub(products[c][d], sum[c] * sum[d]);
        }
    }
    s
}

/// A plane's scatter matrix in outline, a lane a plane: the lean fit's
/// `Outline`, and the predictor's
/// [`Principal`](super::super::model::Principal).
#[derive(Clone, Copy)]
pub(in crate::bc7::encode::analytic) struct Outline<S: Simd> {
    pub(in crate::bc7::encode::analytic) trace: F<S>,
    pub(in crate::bc7::encode::analytic) l1: F<S>,
    pub(in crate::bc7::encode::analytic) axis: [F<S>; 4],
}

/// The matrix `m` times the vector `v`, each of its entries first by its
/// weight `w`, in the order the lean fit's `outline_in` and the predictor
/// take them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn times<S: Simd, const N: usize>(
    m: &[[F<S>; N]; N],
    w: &[F<S>; N],
    v: &[F<S>; N],
) -> [F<S>; N] {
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

/// The lean fit's `outline_in` of the matrix `s` of `N` channels, weighed by
/// `w`, a lane a plane: the same operations on each lane's numbers.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn outline<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> Outline<S> {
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

/// The least-squares endpoints of a plane's first indices, a lane a
/// plane: each pixel placed along `axis`, the `top` levels spread evenly
/// over the span of the places of the pixels `keep` has, and the line
/// through the pixels against their levels' weights. Also where a lane's
/// pixels all take one level, whose ends are the mean. `FULL` where every
/// lane's plane fits all sixteen pixels, which `keep` then marks. Each
/// pixel's place is written in `at`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn even<S: Simd, const N: usize, const FULL: bool>(
    simd: S,
    (x, keep): (&[[F<S>; 16]; N], &[M<S>; 16]),
    (n, sum): (F<S>, &[F<S>; N]),
    (wv, axis, top): (&[F<S>; N], &[F<S>; 4], f32),
    at: &mut [F<S>; 16],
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
        w2 = weight.mul_add(weight, w2);
        for k in 0..N {
            wx[k] = weight.mul_add(x[k][p], wx[k]);
        }
    }
    // The least-squares endpoints. Every product and difference of whole
    // numbers here is under 2^24, exact in a float as in an integer.
    let divisor = n.mul_sub(w2, w1 * w1);
    let flat = divisor.simd_eq(zero);
    let each = F::splat(simd, 1.0) / n;
    let over = pick(flat, zero, F::splat(simd, 1.0) / (n * divisor));
    let below = F::splat(simd, 64.0).mul_sub(n, w1);
    let mut targets = [[zero; N]; 2];
    for k in 0..N {
        let mean = sum[k] * each;
        let q = n.mul_sub(wx[k], sum[k] * w1);
        let first = pick(flat, mean, mean - (q * w1) * over);
        let second = pick(flat, mean, mean + (q * below) * over);
        targets[0][k] = clamp(first);
        targets[1][k] = clamp(second);
    }
    (targets, flat)
}

/// The part of the matrix `s` in `channels`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn part<S: Simd, const C: usize, const N: usize>(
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
pub(in crate::bc7::encode::analytic) fn weighed<S: Simd, const N: usize>(
    simd: S,
    wf: &[f32; 4],
    channels: [usize; N],
) -> [F<S>; N] {
    let mut w = [F::splat(simd, 0.0); N];
    for (w, &channel) in w.iter_mut().zip(&channels) {
        *w = F::splat(simd, wf[channel & 3]);
    }
    w
}

/// The first partition into two nearest the split of each lane's pixels
/// `present` into `upper` and the rest, either way round:
/// `stats::nearest` a lane a block.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn nearest<S: Simd>(
    simd: S,
    upper: U<S>,
    present: U<S>,
) -> U<S> {
    let n = present.count_ones();
    let mut least = U::splat(simd, u32::MAX);
    for (partition, &second) in SECOND.iter().enumerate() {
        let apart = ((upper ^ U::splat(simd, u32::from(second))) & present).count_ones();
        let key = (apart.min(n - apart) << 6) | U::splat(simd, partition as u32);
        least = least.min(key);
    }
    least & U::splat(simd, 63)
}
