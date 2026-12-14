//! Assign: each pixel's first level in a plane, along its axis.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, mask32x16};

type F<S> = f32x16<S>;
type M<S> = mask32x16<S>;
type I<S> = i32x16<S>;

use crate::tables;

use super::super::Tuning;
use super::super::quick::WEIGHT_MAGIC;
use super::{Planes, pick};

/// The first assignment of sixteen planes, a lane a plane: the count of
/// each subset's pixels, each channel's sum over them, each pixel's weight,
/// that of the level it is assigned, nothing for a pixel the plane does not
/// fit; and the lanes whose plane has no axis, a bit each.
pub(in crate::encode::analytic) struct Assigned<S: Simd, const N: usize> {
    pub(in crate::encode::analytic) n: F<S>,
    pub(in crate::encode::analytic) sum: [F<S>; N],
    pub(in crate::encode::analytic) weight: [F<S>; 16],
    pub(in crate::encode::analytic) flat: u16,
}

/// The first assignment of the planes `planes` of `index_bits`-bit indices:
/// the quick fit's axis, span and spread, the levels spread evenly over the
/// span of the pixels' places along the axis, drawn in by the tuning's
/// insets, each pixel at the level nearest it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn spread<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<S, N>,
    index_bits: u8,
    tuning: &Tuning,
) -> Assigned<S, N> {
    let zero = F::splat(simd, 0.0);
    let (x, keep, w) = (&planes.x, &planes.keep, &planes.w);
    let n = planes.mask.count_ones().to_float::<F<S>>();
    // The subset's sums: whole numbers under 2^24, exact in any order.
    let mut kept = *x;
    for (pixel, keep) in keep.iter().enumerate() {
        for kept in &mut kept {
            kept[pixel] = pick(*keep, kept[pixel], zero);
        }
    }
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
                total += kept[c][pixel] * kept[d][pixel];
            }
            products[c][d] = total;
            products[d][c] = total;
        }
    }
    // The scatter matrix times the count: whole numbers under 2^24, exact.
    let mut s = products;
    for c in 0..N {
        for d in 0..N {
            s[c][d] = n * products[c][d] - sum[c] * sum[d];
        }
    }
    let (axis, flat) = axis::<S, N>(&s, w, tuning.fit_turns);
    // Each pixel's place along the axis, from nothing in the channels'
    // order, and the least and greatest of the subset's.
    let mut scale = [zero; N];
    for k in 0..N {
        scale[k] = w[k] * axis[k];
    }
    let mut at = [zero; 16];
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
    let levels = tables::weights(index_bits);
    let mut weight = [zero; 16];
    if index_bits == 2 {
        for pair in levels.windows(2) {
            let middle = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
            let step = F::splat(simd, f32::from(pair[1] - pair[0]));
            for (weight, &at) in weight.iter_mut().zip(&at) {
                *weight += pick(at.simd_gt(middle), step, zero);
            }
        }
    } else {
        // Of more levels, the count found by halves, and its weight by the
        // format's rounding.
        let mut middles = [zero; 15];
        for (middle, pair) in middles.iter_mut().zip(levels.windows(2)) {
            *middle = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
        }
        let top = I::splat(simd, levels.len() as i32 - 1);
        let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
        for (weight, &at) in weight.iter_mut().zip(&at) {
            let count = if index_bits == 3 {
                under::<S, 7>(simd, at, &middles)
            } else {
                under::<S, 15>(simd, at, &middles)
            };
            *weight = ((((count << 7) + top) * magic) >> 16).to_float::<F<S>>();
        }
    }
    Assigned {
        n,
        sum,
        weight,
        flat,
    }
}

/// The quick fit's axis of the scatter matrices `s` of `N` channels weighed
/// by `w`, a lane a plane, by `turns` multiplications: the same floats by the
/// same operations in the same order. With it the lanes whose trace is
/// not above nothing, a bit each, whose axis is none.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn axis<S: Simd, const N: usize>(s: &[[F<S>; N]; N], w: &[F<S>; N], turns: u8) -> ([F<S>; N], u16) {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    // The trace, and the channel whose row, each entry by its channel's
    // weight, is greatest in sum by its own: a mask a channel, the first
    // where none is above nothing.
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
    let flat = !trace.simd_gt(zero).to_bitmask() as u16;
    let scale = F::splat(simd, 1.0) / trace;
    let mut m = *s;
    for row in &mut m {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut axis = [zero; N];
    for (i, axis) in axis.iter_mut().enumerate() {
        let mut entry = m[i][0];
        for k in 1..N {
            entry = pick(first[k], m[i][k], entry);
        }
        *axis = entry;
    }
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

/// How many of the `T` floats `sorted`, each at or above the one before
/// it in every lane, lie under `x`, a lane each: by halves, each step
/// keeping the upper or the lower half of those left as `x` is over their
/// middle or not. `T` is one less than a power of two.
#[cfg_attr(not(debug_assertions), inline(always))]
fn under<S: Simd, const T: usize>(simd: S, x: F<S>, sorted: &[F<S>; 15]) -> I<S> {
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
