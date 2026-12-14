//! Index: each pixel's last level against a plane's rounded endpoints.

use fearless_simd::prelude::*;
use fearless_simd::{i32x16, u32x16};

use crate::tables;

use super::super::quick::WEIGHT_MAGIC;
use super::{Ends, Planes};

type U<S> = u32x16<S>;
type I<S> = i32x16<S>;

/// How many of the `T` whole numbers `sorted`, each at or above the one
/// before it in every lane, lie under `x`, a lane each: by halves, each
/// step keeping the upper or the lower half of those left as `x` is over
/// their middle or not. `T` is one less than a power of two.
#[cfg_attr(not(debug_assertions), inline(always))]
fn under_whole<S: Simd, const T: usize>(simd: S, x: I<S>, sorted: &[I<S>; 15]) -> I<S> {
    let zero = I::splat(simd, 0);
    let mut left = *sorted;
    let mut count = zero;
    let mut span = T;
    while span > 0 {
        let half = span / 2;
        let past = x.simd_gt(left[half]);
        count += past.select(I::splat(simd, half as i32 + 1), zero);
        for at in 0..half {
            left[at] = past.select(left[half + 1 + at], left[at]);
        }
        span = half;
    }
    count
}

/// The last indices of the planes `planes` against their endpoints `ends`,
/// of `index_bits` bits, and the error of each subset's pixels as they
/// then decode, each channel's by its weight (none where `unit`): the
/// quick fit's corrected indices, each pixel's level along the line and
/// whichever of that and the next on the side of its projection decodes
/// nearer, the lower of two as near.
///
/// Every number is a whole number within 32 bits where the channels'
/// weights sum to at most [`LANE_WEIGHT`](super::super::quick::LANE_WEIGHT): a projection times 128 is at
/// most `128 * 255 * 255^2`, under 2^31.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn corrected<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<S, N>,
    ends: &Ends<S, N>,
    index_bits: u8,
    unit: bool,
) -> ([U<S>; 16], U<S>) {
    let levels = tables::weights(index_bits);
    let top = levels.len() as i32 - 1;
    let half = levels.len() / 2 - 1;
    let zero = I::splat(simd, 0);
    let one = I::splat(simd, 1);
    // Each channel's first endpoint, the step to the second, and the
    // line's squared length.
    let mut from = [zero; N];
    let mut span = [zero; N];
    let mut length = zero;
    for k in 0..N {
        from[k] = ends.wide[0][k].cast_signed();
        span[k] = ends.wide[1][k].cast_signed() - from[k];
        let square = span[k] * span[k];
        length += if unit { square } else { planes.wi[k] * square };
    }
    // Each pixel's projection from the first endpoint.
    let mut place = [zero; 16];
    for k in 0..N {
        for (place, &x) in place.iter_mut().zip(&planes.x[k]) {
            let term = span[k] * (x.to_int::<I<S>>() - from[k]);
            *place += if unit { term } else { planes.wi[k] * term };
        }
    }
    // The lower half's points of the levels, `2 * w * L` each, and the
    // midpoints between them, `(w + w') * L`.
    let mut points = [zero; 15];
    let mut count = 0;
    for level in 0..=half {
        points[count] = length * (2 * i32::from(levels[level]));
        count += 1;
        if level < half {
            points[count] = length * i32::from(levels[level] + levels[level + 1]);
            count += 1;
        }
    }
    debug_assert_eq!(
        count,
        levels.len() - 1,
        "a point or a midpoint a level but the last"
    );
    let (middle, wide) = (length << 6, (length << 7) + one);
    let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
    let topv = I::splat(simd, top);
    let mut indices = [U::splat(simd, 0); 16];
    let mut total = zero;
    for (pixel, &place) in place.iter().enumerate() {
        // Turned about the middle where past it, and counted against the
        // points: the level, and the side of it the projection is on.
        let scaled = place << 7;
        let past = scaled.simd_gt(middle);
        let turned = past.select(wide - scaled, scaled);
        let passed = match index_bits {
            2 => under_whole::<S, 3>(simd, turned, &points),
            3 => under_whole::<S, 7>(simd, turned, &points),
            _ => under_whole::<S, 15>(simd, turned, &points),
        };
        let folded = passed >> 1;
        let odd = (passed & one).simd_ne(zero);
        let beyond = odd ^ past;
        let level = past.select(topv - folded, folded);
        let other = beyond.select((level + one).min(topv), (level - one).max(zero));
        // Each one's weight by the format's rounding, and its error as it
        // decodes.
        let near = (((level << 7) + topv) * magic) >> 16;
        let far = (((other << 7) + topv) * magic) >> 16;
        let half_step = I::splat(simd, 32);
        let (mut least, mut error) = (zero, zero);
        for k in 0..N {
            let x = planes.x[k][pixel].to_int::<I<S>>();
            let a = from[k] + ((near * span[k] + half_step) >> 6) - x;
            let b = from[k] + ((far * span[k] + half_step) >> 6) - x;
            if unit {
                least += a * a;
                error += b * b;
            } else {
                least += planes.wi[k] * (a * a);
                error += planes.wi[k] * (b * b);
            }
        }
        let take = error.simd_lt(least) | (error.simd_eq(least) & other.simd_lt(level));
        let keep = planes.keep[pixel];
        indices[pixel] = keep.select(take.select(other, level), zero).cast_unsigned();
        total += keep.select(take.select(error, least), zero);
    }
    (indices, total.cast_unsigned())
}
