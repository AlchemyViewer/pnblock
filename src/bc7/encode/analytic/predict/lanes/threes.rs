//! The partitions into three subsets of the opaque blocks of a group, a
//! lane a block, offered to their lists as each effort's predictor offers
//! them: every partition, Fast's ([`every`]), or one a mode found by
//! splitting the block twice, Default's ([`by_splitting`]).

use fearless_simd::prelude::*;

use crate::bc7::encode::analytic::model::lanes::{CURVES, costs};
use crate::bc7::encode::analytic::stats::{THIRD, THIRD_LANES};

use super::{
    F, LANES, M, Offered, U, Work, bit, mean_of, pick, read, scatter, sums, turned, vector, weighed,
};

type I<S> = fearless_simd::i32x16<S>;

/// The partitions into three of the opaque blocks of `group`, whose pixels
/// are `x`, offered to their lists: for each block one in mode 0, of the
/// first sixteen, and one in mode 2, found by splitting the block twice, as
/// the predictor's `threes` and `split` find and predict them, a lane a
/// block.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn by_splitting<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, x): (&[f32; 4], &[[F<S>; 16]; 3]),
    (turns, wanted): (u8, M<S>),
    list: &mut impl Offered<S>,
) {
    let found = split(simd, work, group, wf, x);
    let (sum, products) = sums::<S, 3>(x);
    let w = weighed(simd, wf, [0, 1, 2]);
    let mean = mean_of(wf, &[0, 1, 2]);
    let mut pairs = [[F::splat(simd, 0.0); 16]; 6];
    let mut pair = 0;
    for c in 0..3 {
        for d in c..3 {
            for pixel in 0..16 {
                pairs[pair][pixel] = x[c][pixel] * x[d][pixel];
            }
            pair += 1;
        }
    }
    let whole = Whole {
        x,
        pairs: &pairs,
        sum: &sum,
        products: &products,
        w: &w,
        mean,
        turns,
    };
    // Mode 0's of the partition found for it, mode 2's of its own; each
    // block's two offered in the predictor's order, by number.
    let zero_cost = three_cost(simd, &whole, found.zero, 0);
    let two_cost = three_cost(simd, &whole, found.two, 1);
    // A choice predicted at infinity is not taken.
    let infinity = F::splat(simd, f32::INFINITY);
    let ok = found.some & wanted;
    let zero_cost = pick(ok, zero_cost, infinity);
    let two_cost = pick(ok, two_cost, infinity);
    let zero_bits = found.zero << 3;
    let two_bits = found.two << 3 | U::splat(simd, 2);
    // Mode 0 at partition `z` comes at `141 + 2 z`, mode 2 at `t` at `142 +
    // 2 t`: mode 0 first where `z <= t`.
    let zero_first = found.zero.simd_le(found.two);
    list.offer(
        zero_first.select(zero_bits, two_bits),
        pick(zero_first, zero_cost, two_cost),
    );
    list.offer(
        zero_first.select(two_bits, zero_bits),
        pick(zero_first, two_cost, zero_cost),
    );
}

/// What the partitions into three of sixteen opaque blocks are predicted
/// from: each block's pixels, each pixel's products of two colours, the
/// block's sums, its channels' weights and their mean.
struct Whole<'a, S: Simd> {
    x: &'a [[F<S>; 16]; 3],
    pairs: &'a [[F<S>; 16]; 6],
    sum: &'a [F<S>; 3],
    products: &'a [[F<S>; 3]; 3],
    w: &'a [F<S>; 3],
    mean: f32,
    /// The power method's turns before the one each subset's eigenvalue is
    /// read from: the tuning's.
    turns: u8,
}

/// The partitions into three a split found for sixteen blocks, a lane a
/// block: mode 0's and mode 2's numbers, and the lanes where one was found.
struct Found<S: Simd> {
    zero: U<S>,
    two: U<S>,
    some: M<S>,
}

/// What the predictor predicts for the partitions into three `partition`
/// of the blocks `whole` is of, a lane a block, as the kind of mode 0 where
/// `kind` is 0 and of mode 2 where 1: each subset's moments from its pixels,
/// the first's as the block's less the others', whole numbers under 2^24,
/// exact; each outlined, read and costed, the three costs summed in order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn three_cost<S: Simd>(simd: S, whole: &Whole<'_, S>, partition: U<S>, kind: usize) -> F<S> {
    let zero = F::splat(simd, 0.0);
    let parts: [u32; LANES] = partition.into();
    let (mut second, mut third) = ([0u32; LANES], [0u32; LANES]);
    for (lane, &part) in parts.iter().enumerate() {
        let [a, b] = THIRD[(part & 63) as usize];
        second[lane] = u32::from(a);
        third[lane] = u32::from(b);
    }
    let masks = [U::from_slice(simd, &second), U::from_slice(simd, &third)];
    // The second and third subsets' counts and sums.
    let mut counts = [zero; 2];
    let mut subset_sums = [[zero; 3]; 2];
    let mut subset_products = [[[zero; 3]; 3]; 2];
    for (at, &mask) in masks.iter().enumerate() {
        counts[at] = mask.count_ones().to_float::<F<S>>();
        for pixel in 0..16 {
            let inside = bit(simd, mask, pixel);
            let mut pair = 0;
            for c in 0..3 {
                subset_sums[at][c] += pick(inside, whole.x[c][pixel], zero);
                for product in &mut subset_products[at][c][c..] {
                    *product += pick(inside, whole.pairs[pair][pixel], zero);
                    pair += 1;
                }
            }
        }
        for c in 0..3 {
            for d in 0..c {
                subset_products[at][c][d] = subset_products[at][d][c];
            }
        }
    }
    let first_n = F::splat(simd, 16.0) - counts[0] - counts[1];
    let mut first_sum = *whole.sum;
    let mut first_products = *whole.products;
    for c in 0..3 {
        first_sum[c] = whole.sum[c] - subset_sums[0][c] - subset_sums[1][c];
        for d in 0..3 {
            first_products[c][d] =
                whole.products[c][d] - subset_products[0][c][d] - subset_products[1][c][d];
        }
    }
    let kinds = [kind == 0, kind == 1, false, false];
    // The subsets' costs added in turn to nothing.
    let mut total = zero;
    for (count, sum, products) in [
        (first_n, &first_sum, &first_products),
        (counts[0], &subset_sums[0], &subset_products[0]),
        (counts[1], &subset_sums[1], &subset_products[1]),
    ] {
        let s = scatter::<S, 3>(count, sum, products);
        let (outline, _) = turned::<S, 3>(&s, whole.w, whole.turns);
        let reading = read(&outline, count, whole.mean);
        total += costs(&CURVES.three, count, &reading, whole.mean, kinds)[kind];
    }
    total
}

/// Every partition into three of the opaque blocks of `group`, whose pixels
/// are `x`, offered to their lists in the predictor's order: each partition
/// in turn, in mode 0 where it is of the first sixteen and then in mode 2,
/// as the scalar predictor offers them where the tuning does not split the
/// block, a
/// lane a block. A partition is the same in every lane, so each subset's
/// sums are its own pixels' and its outlines serve both modes.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn every<S: Simd>(
    simd: S,
    (wf, x): (&[f32; 4], &[[F<S>; 16]; 3]),
    (turns, wanted): (u8, M<S>),
    list: &mut impl Offered<S>,
) {
    let (sum, products) = sums::<S, 3>(x);
    let w = weighed(simd, wf, [0, 1, 2]);
    let mean = mean_of(wf, &[0, 1, 2]);
    let mut pairs = [[F::splat(simd, 0.0); 16]; 6];
    let mut pair = 0;
    for c in 0..3 {
        for d in c..3 {
            for pixel in 0..16 {
                pairs[pair][pixel] = x[c][pixel] * x[d][pixel];
            }
            pair += 1;
        }
    }
    let whole = Whole {
        x,
        pairs: &pairs,
        sum: &sum,
        products: &products,
        w: &w,
        mean,
        turns,
    };
    // A choice predicted at infinity is not taken.
    let infinity = F::splat(simd, f32::INFINITY);
    for partition in 0..THIRD.len() {
        let both = partition < 16;
        let [zero_cost, two_cost] = three_costs_at(simd, &whole, partition, both);
        let bits = U::splat(simd, (partition as u32) << 3);
        if both {
            list.offer(bits, pick(wanted, zero_cost, infinity));
        }
        list.offer(bits | U::splat(simd, 2), pick(wanted, two_cost, infinity));
    }
}

/// What the predictor predicts for the partition into three `partition`,
/// the same in every lane, of the blocks `whole` is of: as [`three_cost`]
/// reckons it, each subset's moments its own pixels' sums, the first's the
/// block's less the others', whole numbers under 2^24, exact; each subset
/// outlined and read once, and costed as mode 2 and, where `both`, as mode
/// 0, each mode's three costs summed in order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn three_costs_at<S: Simd>(
    simd: S,
    whole: &Whole<'_, S>,
    partition: usize,
    both: bool,
) -> [F<S>; 2] {
    let zero = F::splat(simd, 0.0);
    let masks = THIRD[partition];
    let mut counts = [zero; 2];
    let mut subset_sums = [[zero; 3]; 2];
    let mut subset_products = [[[zero; 3]; 3]; 2];
    for (at, &mask) in masks.iter().enumerate() {
        counts[at] = F::splat(simd, mask.count_ones() as f32);
        let mut rest = mask;
        while rest != 0 {
            let pixel = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let mut pair = 0;
            for c in 0..3 {
                subset_sums[at][c] += whole.x[c][pixel];
                for product in &mut subset_products[at][c][c..] {
                    *product += whole.pairs[pair][pixel];
                    pair += 1;
                }
            }
        }
        for c in 0..3 {
            for d in 0..c {
                subset_products[at][c][d] = subset_products[at][d][c];
            }
        }
    }
    let first_n = F::splat(simd, 16.0) - counts[0] - counts[1];
    let mut first_sum = *whole.sum;
    let mut first_products = *whole.products;
    for c in 0..3 {
        first_sum[c] = whole.sum[c] - subset_sums[0][c] - subset_sums[1][c];
        for d in 0..3 {
            first_products[c][d] =
                whole.products[c][d] - subset_products[0][c][d] - subset_products[1][c][d];
        }
    }
    let kinds = [both, true, false, false];
    let mut total = [zero; 2];
    for (count, sum, products) in [
        (first_n, &first_sum, &first_products),
        (counts[0], &subset_sums[0], &subset_products[0]),
        (counts[1], &subset_sums[1], &subset_products[1]),
    ] {
        let s = scatter::<S, 3>(count, sum, products);
        let (outline, _) = turned::<S, 3>(&s, whole.w, whole.turns);
        let reading = read(&outline, count, whole.mean);
        let cost = costs(&CURVES.three, count, &reading, whole.mean, kinds);
        total[0] += cost[0];
        total[1] += cost[1];
    }
    total
}

/// The partitions into three of sixteen opaque blocks, whose pixels are
/// `x`, that `split` finds, a lane a block: the block split at the mean of
/// its pixels' places along its axis; the part of the greater spread split
/// again between its darkest and its brightest pixel, each of its pixels
/// going with the nearer; and of every partition, the first that puts most
/// pixels with the same others under the best match of its subsets to the
/// parts, of the first sixteen for mode 0 and of all for mode 2.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn split<S: Simd>(
    simd: S,
    work: &Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; 3],
) -> Found<S> {
    let none = U::splat(simd, 0);
    let every = U::splat(simd, 0xFFFF);
    let upper = upper_of(simd, work, group, wf, x);
    let lower = every & !upper;
    let mut some = upper.simd_ne(none) & lower.simd_ne(none);
    let (upper_spread, lower_spread) = (spread(simd, x, wf, upper), spread(simd, x, wf, lower));
    let half = upper_spread.simd_gt(lower_spread).select(upper, lower);
    some &= half.count_ones().simd_ge(U::splat(simd, 2));
    let (dark, light) = ends(simd, x, half);
    some &= dark.simd_ne(light);
    let near_light = nearer(simd, x, wf, dark, light) & half;
    let (zero, two) = matched(simd, [every & !half, half & !near_light, near_light]);
    Found { zero, two, some }
}

/// The pixels of each of sixteen blocks, whose pixels are `x`, that lie
/// past the mean of their places along the block's axis, kept in `work`: a
/// pixel's place its channels' by their weights and the axis's, summed
/// from nothing in the channels' order, and the places' sum in the pixels'.
#[cfg_attr(not(debug_assertions), inline(always))]
fn upper_of<S: Simd>(
    simd: S,
    work: &Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; 3],
) -> U<S> {
    let zero = F::splat(simd, 0.0);
    let mut axes = [[0f32; LANES]; 3];
    for (lane, &at) in group.iter().enumerate() {
        for (axes, &axis) in axes.iter_mut().zip(&work.whole[usize::from(at)].axis) {
            axes[lane] = axis;
        }
    }
    let mut scale = [zero; 3];
    for c in 0..3 {
        scale[c] = F::splat(simd, wf[c]) * vector(simd, &axes[c]);
    }
    let mut at = [zero; 16];
    let mut total = zero;
    for (pixel, at) in at.iter_mut().enumerate() {
        let mut place = zero;
        for c in 0..3 {
            place += scale[c] * x[c][pixel];
        }
        *at = place;
        total += place;
    }
    let n = F::splat(simd, 16.0);
    let none = U::splat(simd, 0);
    let mut upper = none;
    for (pixel, &at) in at.iter().enumerate() {
        upper |= (n * at)
            .simd_gt(total)
            .select(U::splat(simd, 1 << pixel), none);
    }
    upper
}

/// The spread of the pixels of `mask` of each of sixteen blocks whose
/// pixels are `x`: each channel's sum of squares about the mean times the
/// count, by its weight, summed in the channels' order, over the count.
/// Whole numbers under 2^24 until the weights, exact.
#[cfg_attr(not(debug_assertions), inline(always))]
fn spread<S: Simd>(simd: S, x: &[[F<S>; 16]; 3], wf: &[f32; 4], mask: U<S>) -> F<S> {
    let zero = F::splat(simd, 0.0);
    let count = mask.count_ones().to_float::<F<S>>();
    let mut total = zero;
    for c in 0..3 {
        let (mut sum, mut squares) = (zero, zero);
        for (pixel, &x) in x[c].iter().enumerate() {
            let value = pick(bit(simd, mask, pixel), x, zero);
            sum += value;
            squares = value.mul_add(value, squares);
        }
        total += F::splat(simd, wf[c]) * count.mul_sub(squares, sum * sum);
    }
    total / count
}

/// The darkest pixel of `half` of each of sixteen blocks whose pixels are
/// `x`, by the sum of the channels, the first of the least alike, and the
/// brightest, the last of the greatest: the least and the greatest of
/// whole numbers with each pixel's number in their low bits.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ends<S: Simd>(simd: S, x: &[[F<S>; 16]; 3], half: U<S>) -> (U<S>, U<S>) {
    let (none, all) = (U::splat(simd, 0), U::splat(simd, u32::MAX));
    let (mut least, mut most) = (all, none);
    for pixel in 0..16 {
        let bright = (x[0][pixel] + x[1][pixel] + x[2][pixel]).to_int::<I<S>>();
        let key = bright.cast_unsigned() << 4 | U::splat(simd, pixel as u32);
        let inside = bit(simd, half, pixel);
        least = least.min(inside.select(key, all));
        most = most.max(inside.select(key, none));
    }
    let low = U::splat(simd, 15);
    (least & low, most & low)
}

/// The pixels of each of sixteen blocks whose pixels are `x` nearer the
/// pixel `light` than the pixel `dark`, the lower of two as near: each
/// pixel's squared distance to the two, each channel's by its weight,
/// summed in the channels' order.
#[cfg_attr(not(debug_assertions), inline(always))]
fn nearer<S: Simd>(simd: S, x: &[[F<S>; 16]; 3], wf: &[f32; 4], dark: U<S>, light: U<S>) -> U<S> {
    let (light_x, dark_x) = (pixel_of(simd, x, light), pixel_of(simd, x, dark));
    let zero = F::splat(simd, 0.0);
    let (mut to_light, mut to_dark) = ([zero; 16], [zero; 16]);
    for c in 0..3 {
        let w = F::splat(simd, wf[c]);
        for ((&x, to_light), to_dark) in x[c].iter().zip(&mut to_light).zip(&mut to_dark) {
            let (a, b) = (x - light_x[c], x - dark_x[c]);
            *to_light += w * a * a;
            *to_dark += w * b * b;
        }
    }
    let none = U::splat(simd, 0);
    let mut near = none;
    for (pixel, (to_light, &to_dark)) in to_light.iter().zip(&to_dark).enumerate() {
        near |= to_light
            .simd_le(to_dark)
            .select(U::splat(simd, 1 << pixel), none);
    }
    near
}

/// The pixel `which` of each of sixteen blocks whose pixels are `x`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pixel_of<S: Simd>(simd: S, x: &[[F<S>; 16]; 3], which: U<S>) -> [F<S>; 3] {
    let mut at = [F::splat(simd, 0.0); 3];
    for (at, x) in at.iter_mut().zip(x) {
        for (pixel, &x) in x.iter().enumerate() {
            *at = pick(which.simd_eq(U::splat(simd, pixel as u32)), x, *at);
        }
    }
    at
}

/// `matched` a lane a block, every pixel the image's: of the partitions
/// into three, the first of those that put most pixels with the same others
/// under the best of the six ways to match their subsets to `parts`, of the
/// first sixteen and of all.
#[cfg_attr(not(debug_assertions), inline(always))]
fn matched<S: Simd>(simd: S, parts: [U<S>; 3]) -> (U<S>, U<S>) {
    let rows = [ones(parts[0]), ones(parts[1]), ones(parts[2])];
    let (mut first, mut all) = (I::splat(simd, 0), I::splat(simd, 0));
    for partition in 0..64 {
        let key = key_of(simd, &parts, &rows, partition);
        all = all.max(key);
        if partition < 16 {
            first = first.max(key);
        }
    }
    let low = I::splat(simd, 63);
    (
        (low - (first & low)).cast_unsigned(),
        (low - (all & low)).cast_unsigned(),
    )
}

/// The partition into three `partition`'s score against `parts`, of
/// `rows` pixels each, over the count of partitions after it, as one key:
/// the greatest key is of the first partition of the best score. How many
/// pixels of each part each subset holds: six counts, and the other three
/// by what is left of a part's or a subset's own count.
#[cfg_attr(not(debug_assertions), inline(always))]
fn key_of<S: Simd>(simd: S, parts: &[U<S>; 3], rows: &[I<S>; 3], partition: usize) -> I<S> {
    let (one, two) = (THIRD_LANES[0][partition], THIRD_LANES[1][partition]);
    let (one_v, two_v) = (
        U::splat(simd, u32::from(one)),
        U::splat(simd, u32::from(two)),
    );
    let (c01, c02) = (ones(parts[0] & one_v), ones(parts[0] & two_v));
    let (c11, c12) = (ones(parts[1] & one_v), ones(parts[1] & two_v));
    let c00 = left(rows[0], c01, c02);
    let c10 = left(rows[1], c11, c12);
    let c21 = left(I::splat(simd, one.count_ones() as i32), c01, c11);
    let c22 = left(I::splat(simd, two.count_ones() as i32), c02, c12);
    let c20 = left(rows[2], c21, c22);
    let score = best_way([[c00, c01, c02], [c10, c11, c12], [c20, c21, c22]]);
    (score << 6) + I::splat(simd, 63 - partition as i32)
}

/// What is left of `whole` less `a` and `b`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn left<S: Simd>(whole: I<S>, a: I<S>, b: I<S>) -> I<S> {
    whole - a - b
}

/// The best of the six ways to match parts to subsets, of the counts `c`
/// of each part's pixels in each subset.
#[cfg_attr(not(debug_assertions), inline(always))]
fn best_way<S: Simd>(c: [[I<S>; 3]; 3]) -> I<S> {
    (c[0][0] + c[1][1] + c[2][2])
        .max(c[0][0] + c[1][2] + c[2][1])
        .max(c[0][1] + c[1][0] + c[2][2])
        .max(c[0][1] + c[1][2] + c[2][0])
        .max(c[0][2] + c[1][0] + c[2][1])
        .max(c[0][2] + c[1][1] + c[2][0])
}

/// The count of set bits of each lane of `mask`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ones<S: Simd>(mask: U<S>) -> I<S> {
    mask.count_ones().cast_signed()
}
