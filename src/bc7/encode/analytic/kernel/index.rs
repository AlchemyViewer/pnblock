//! Index: each pixel's last level against a plane's rounded endpoints.

use fearless_simd::prelude::*;

use super::{F, I, M, U};

use crate::bptc;

use super::layout::ROUND;
use super::{Ends, Planes, decode, level_weight, pick};

/// How many of the `T` whole numbers `sorted`, each at or above the one
/// before it in every lane, lie under `x`, a lane each: by halves, each
/// step keeping the upper or the lower half of those left as `x` is over
/// their middle or not. `T` is one less than a power of two.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn under_whole<S: Simd, const T: usize>(simd: S, x: I<S>, sorted: &[I<S>; 15]) -> I<S> {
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
/// weights sum to at most [`LANE_WEIGHT`](super::layout::LANE_WEIGHT): a
/// projection times 128 is at most `128 * 255 * 255^2`, under 2^31.
///
/// The indices are written in `indices`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn corrected<S: Simd, const N: usize>(
    simd: S,
    (planes, inside): (&Planes<'_, S, N>, &[M<S>; 16]),
    ends: &Ends<S, N>,
    (index_bits, unit): (u8, bool),
    indices: &mut [U<S>; 16],
) -> U<S> {
    let levels = bptc::weights(index_bits);
    let top = levels.len() as i32 - 1;
    let zero = I::splat(simd, 0);
    let one = I::splat(simd, 1);
    // Each channel's first endpoint, the step to the second, and the
    // line's squared length.
    let mut from = [zero; N];
    let mut span = [zero; N];
    let mut length = zero;
    for k in 0..N {
        from[k] = ends.wide[0][k].to_int::<I<S>>();
        span[k] = ends.wide[1][k].to_int::<I<S>>() - from[k];
        let square = span[k] * span[k];
        length += if unit { square } else { planes.wi[k] * square };
    }
    // The lower half's points of the levels, `2 * w * L` each, and the
    // midpoints between them, `(w + w') * L`: a pair for each level but
    // the half's last, then its point. All fifteen places are written,
    // of levels past the half's last at it, which no count reads: an array
    // set in full needs no zeros first.
    let lower = &LOWER[usize::from(index_bits - 2) % 3];
    let mut points = [zero; 15];
    let (pairs, last) = points.as_chunks_mut::<2>();
    for (pair, two) in pairs.iter_mut().zip(lower.windows(2)) {
        pair[0] = length * (2 * i32::from(two[0]));
        pair[1] = length * i32::from(two[0] + two[1]);
    }
    last[0] = length * (2 * i32::from(lower[7]));
    let (middle, wide) = (length << 6, (length << 7) + one);
    let topv = I::splat(simd, top);
    let mut total = zero;
    for (pixel, index) in indices.iter_mut().enumerate() {
        // The pixel's projection from the first endpoint, each channel's
        // term added to nothing in the channels' order.
        let mut place = zero;
        for k in 0..N {
            let term = span[k] * (planes.x[k][pixel].to_int::<I<S>>() - from[k]);
            place += if unit { term } else { planes.wi[k] * term };
        }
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
        let near = level_weight(level, index_bits);
        let far = level_weight(other, index_bits);
        let (mut least, mut error) = (zero, zero);
        for k in 0..N {
            let x = planes.x[k][pixel].to_int::<I<S>>();
            let a = decode(from[k], span[k], near) - x;
            let b = decode(from[k], span[k], far) - x;
            if unit {
                least += a * a;
                error += b * b;
            } else {
                least += planes.wi[k] * (a * a);
                error += planes.wi[k] * (b * b);
            }
        }
        let take = error.simd_lt(least) | (error.simd_eq(least) & other.simd_lt(level));
        let (keep, inside) = (planes.keep[pixel], inside[pixel]);
        *index = inside
            .select(take.select(other, level), zero)
            .cast_unsigned();
        total += keep.select(take.select(error, least), zero);
    }
    total.cast_unsigned()
}

/// The lower half of the format's weights of 2-, 3- and 4-bit indices,
/// each row past the half's last repeated to eight.
const LOWER: [[u8; 8]; 3] = {
    let mut lower = [[0; 8]; 3];
    let mut row = 0;
    while row < 3 {
        let levels = bptc::weights(row as u8 + 2);
        let half = levels.len() / 2 - 1;
        let mut at = 0;
        while at < 8 {
            lower[row][at] = levels[if at < half { at } else { half }];
            at += 1;
        }
        row += 1;
    }
    lower
};

/// The lean fit's `last` a lane a plane: each pixel's index on the line between
/// the endpoints `ends` as they widen, and each lane's squared error over
/// the pixels `keep` marks: in total where every weight is 1 (`unit`), and
/// by channel otherwise, whole numbers under 2^24. `FULL` where every
/// lane's plane fits all sixteen pixels, which `keep` then marks.
/// `CORRECTED` where a pixel's index is then the next level on the side of
/// its place wherever that decodes nearer, each channel by its weight in
/// `w`, summed in the channels' order, the nearest along the line on a
/// tie. The indices are written in `levels`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn along<
    S: Simd,
    const N: usize,
    const FULL: bool,
    const CORRECTED: bool,
>(
    simd: S,
    (x, keep): (&[[F<S>; 16]; N], &[M<S>; 16]),
    (ends, w): (&[[F<S>; N]; 2], &[F<S>; N]),
    (top, unit): (f32, bool),
    levels: &mut [U<S>; 16],
) -> [F<S>; N] {
    let zero = F::splat(simd, 0.0);
    let one = F::splat(simd, 1.0);
    let round = F::splat(simd, ROUND);
    let topv = F::splat(simd, top);
    let mut step = [zero; N];
    let mut coefficient = [zero; N];
    let mut length = zero;
    for k in 0..N {
        let d = ends[1][k] - ends[0][k];
        step[k] = d;
        let weighted = if unit { d } else { w[k] * d };
        coefficient[k] = weighted;
        length += weighted * d;
    }
    let scale = pick(length.simd_gt(zero), topv / length, zero);
    let sixty_fourths = F::splat(simd, 64.0 / top);
    let half = F::splat(simd, 32.0);
    let sixty_fourth = F::splat(simd, 1.0 / 64.0);
    let low = U::splat(simd, 15);
    let mut squares = zero;
    let mut errors = [zero; N];
    for p in 0..16 {
        let mut apart = [zero; N];
        let mut along = zero;
        for k in 0..N {
            apart[k] = x[k][p] - ends[0][k];
            along += apart[k] * coefficient[k];
        }
        let t = (along * scale).max(zero).min(topv);
        let level = t + round;
        let index = level - round;
        let weight = (index * sixty_fourths + round) - round;
        // The index is the low bits of the rounded float.
        let bits: U<S> = level.bitcast();
        let mut chosen = bits & low;
        // The shift by six of the format's interpolation: a whole number
        // over 64, exact, and its floor; and the pixel's distance from what
        // it decodes to, whole numbers under 2^9, exact in any order.
        let mut squares_of = [zero; N];
        for k in 0..N {
            let down = (weight.mul_add(step[k], half) * sixty_fourth).floor();
            let off = down - apart[k];
            squares_of[k] = off * off;
        }
        let mut pixel = zero;
        if CORRECTED {
            let next = pick(t.simd_gt(index), index + one, index - one)
                .max(zero)
                .min(topv);
            let next_weight = (next * sixty_fourths + round) - round;
            let mut there = [zero; N];
            for k in 0..N {
                let down = (next_weight.mul_add(step[k], half) * sixty_fourth).floor();
                let off = down - apart[k];
                there[k] = off * off;
            }
            // The next level kept where its error is the less: where every
            // weight is 1, in total, whole numbers under 2^24, which is
            // then the pixel's; otherwise by what it changes, each channel
            // by its weight, summed in the channels' order, as the code a
            // block at a time sums it.
            let nearer = if unit {
                let (mut near, mut far) = (zero, zero);
                for k in 0..N {
                    near += squares_of[k];
                    far += there[k];
                }
                let nearer = far.simd_lt(near);
                pixel = pick(nearer, far, near);
                nearer
            } else {
                let mut more = zero;
                for k in 0..N {
                    more += w[k] * (there[k] - squares_of[k]);
                }
                let nearer = more.simd_lt(zero);
                for k in 0..N {
                    squares_of[k] = pick(nearer, there[k], squares_of[k]);
                }
                nearer
            };
            let next_bits: U<S> = (next + round).bitcast();
            chosen = nearer.select(next_bits & low, chosen);
        } else if unit {
            for &square in &squares_of {
                pixel += square;
            }
        }
        levels[p] = chosen;
        if !unit {
            for (k, &square) in squares_of.iter().enumerate() {
                errors[k] += if FULL {
                    square
                } else {
                    pick(keep[p], square, zero)
                };
            }
        }
        if unit {
            squares += if FULL {
                pixel
            } else {
                pick(keep[p], pixel, zero)
            };
        }
    }
    if unit {
        errors[0] = squares;
    }
    errors
}
