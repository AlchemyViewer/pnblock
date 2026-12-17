//! The partitions into three subsets of the opaque blocks of a group, a
//! lane a block, offered to their lists as each effort's predictor offers
//! them: every partition, Fast's ([`every`]), or one a mode found by
//! splitting the block twice, Default's ([`by_splitting`]).

use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u8x64;

use crate::bc7::encode::analytic::model::lanes::{CURVES, costs};
use crate::bc7::encode::analytic::stats::{THIRD, THIRD_LANES};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::entries;

use super::{
    F, LANES, M, Offered, Outline, Reading, U, Work, bit, mean_of, pick, read, scatter, sums,
    turned, vector, weighed,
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

/// Each pixel's products of two colours of sixteen blocks whose pixels are
/// `x`, in the order [`Whole::pairs`] holds them: red by red, by green and
/// by blue, green by green and by blue, and blue by blue.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pairs_of<S: Simd>(x: &[[F<S>; 16]; 3]) -> [[F<S>; 16]; 6] {
    [
        pixel_products(&x[0], &x[0]),
        pixel_products(&x[0], &x[1]),
        pixel_products(&x[0], &x[2]),
        pixel_products(&x[1], &x[1]),
        pixel_products(&x[1], &x[2]),
        pixel_products(&x[2], &x[2]),
    ]
}

/// The products of `a` and `b`, pixel by pixel: made in place, with no
/// copy or zeroing of the array first.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pixel_products<S: Simd>(a: &[F<S>; 16], b: &[F<S>; 16]) -> [F<S>; 16] {
    let mut products = [a[0] * b[0]; 16];
    for ((product, &a), &b) in products.iter_mut().zip(a).zip(b).skip(1) {
        *product = a * b;
    }
    products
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
/// block, a lane a block.
///
/// A partition is the same in every lane, and the 64 partitions have 192
/// subsets but only [`SUBSETS`] different ones. So each different subset is
/// predicted once first, into `costs`, its sums its own pixels', and its
/// outline serves both modes ([`subset_costs`]); then each partition's
/// prediction is its three subsets' costs added in its subsets' order,
/// first, second and third, as the predictor adds them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn every<S: Simd>(
    simd: S,
    (wf, x): (&[f32; 4], &[[F<S>; 16]; 3]),
    (turns, wanted): (u8, M<S>),
    list: &mut impl Offered<S>,
    costs: &mut Costs<S>,
) {
    let (sum, products) = sums::<S, 3>(x);
    let w = weighed(simd, wf, [0, 1, 2]);
    let mean = mean_of(wf, &[0, 1, 2]);
    let pairs = pairs_of(x);
    let whole = Whole {
        x,
        pairs: &pairs,
        sum: &sum,
        products: &products,
        w: &w,
        mean,
        turns,
    };
    // Each different subset's costs: in modes 0 and 2 for those of the
    // first sixteen partitions, and in mode 2 for the rest.
    for (at, (zero_cost, two_cost)) in costs.zero.iter_mut().zip(&mut costs.two).enumerate() {
        [*zero_cost, *two_cost] = subset_costs::<S, true>(simd, &whole, at);
    }
    for (at, two_cost) in costs.two.iter_mut().enumerate().skip(EARLY) {
        *two_cost = subset_costs::<S, false>(simd, &whole, at)[1];
    }
    let (zero_costs, two_costs) = (&costs.zero, &costs.two);
    // Each partition's costs added in turn to nothing, as the predictor adds
    // them. A choice predicted at infinity is not taken.
    let zero = F::splat(simd, 0.0);
    let infinity = F::splat(simd, f32::INFINITY);
    for (partition, of) in SUBSETS_OF.of.iter().enumerate() {
        // The table's places are within the tables, and the first sixteen
        // partitions' within mode 0's: `min` changes none of them, and lets
        // the compiler leave out the bounds checks.
        let first = usize::from(of[0]).min(SUBSETS - 1);
        let second = usize::from(of[1]).min(SUBSETS - 1);
        let third = usize::from(of[2]).min(SUBSETS - 1);
        let bits = U::splat(simd, (partition as u32) << 3);
        if partition < 16 {
            let (first, second, third) = (
                first.min(EARLY - 1),
                second.min(EARLY - 1),
                third.min(EARLY - 1),
            );
            let cost = zero + zero_costs[first] + zero_costs[second] + zero_costs[third];
            list.offer(bits, pick(wanted, cost, infinity));
        }
        let cost = zero + two_costs[first] + two_costs[second] + two_costs[third];
        list.offer(bits | U::splat(simd, 2), pick(wanted, cost, infinity));
    }
}

/// How many different subsets the partitions into three have, and how
/// many of those the first sixteen partitions have, which mode 0 has too.
const SUBSETS: usize = 140;
const EARLY: usize = 36;

/// What [`every`] predicts of each different subset of the partitions into
/// three for sixteen blocks, a lane a block: its cost in mode 0, of those
/// of the first sixteen partitions, and in mode 2, of all. Set up once a
/// batch and written over by each group's.
pub(super) struct Costs<S: Simd> {
    zero: [F<S>; EARLY],
    two: [F<S>; SUBSETS],
}

impl<S: Simd> Costs<S> {
    /// Nothing predicted yet.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S) -> Self {
        let zero = F::splat(simd, 0.0);
        Self {
            zero: [zero; EARLY],
            two: [zero; SUBSETS],
        }
    }
}

/// The different subsets of the partitions into three, as [`every`] takes
/// them: those of the first sixteen partitions first, then the rest, each
/// part by how many pixels its sums are made from; and each partition's
/// subsets by their places.
struct Subsets {
    /// The pixels each subset's sums are made from, as many as `listed`
    /// says: the subset's own, or, where `apart`, those it leaves, of
    /// a subset of more than eight pixels.
    pixels: [[u8; 8]; SUBSETS],
    listed: [u8; SUBSETS],
    apart: [bool; SUBSETS],
    /// How many pixels each subset has.
    size: [u8; SUBSETS],
    /// Each partition's subsets, first, second and third, by their places.
    of: [[u8; 3]; 64],
}

/// The partitions into three's subsets, each once.
static SUBSETS_OF: Subsets = {
    // Each partition's subsets: its first is the pixels the other two
    // leave.
    let mut masks = [[0u16; 3]; 64];
    let mut partition = 0;
    while partition < 64 {
        let [second, third] = THIRD[partition];
        masks[partition] = [!(second | third), second, third];
        partition += 1;
    }
    // Each different subset, in the order met, and whether one of the
    // first sixteen partitions has it.
    let mut found = [0u16; 192];
    let mut early = [false; 192];
    let mut count = 0;
    let mut partition = 0;
    while partition < 64 {
        let mut subset = 0;
        while subset < 3 {
            let mask = masks[partition][subset];
            let mut at = 0;
            while at < count && found[at] != mask {
                at += 1;
            }
            if at == count {
                found[count] = mask;
                count += 1;
            }
            if partition < 16 {
                early[at] = true;
            }
            subset += 1;
        }
        partition += 1;
    }
    assert!(count == SUBSETS, "the partitions into three's subsets");
    // The order they are predicted in: the first sixteen partitions'
    // first, then by how many pixels are listed, then as met.
    let mut table = Subsets {
        pixels: [[0; 8]; SUBSETS],
        listed: [0; SUBSETS],
        apart: [false; SUBSETS],
        size: [0; SUBSETS],
        of: [[0; 3]; 64],
    };
    let mut order = [0u16; SUBSETS];
    let mut placed = 0;
    let mut part = 0;
    while part < 2 {
        let mut listed = 1;
        while listed <= 8 {
            let mut at = 0;
            while at < SUBSETS {
                let size = found[at].count_ones();
                let apart = size > 8;
                let pixels = if apart { !found[at] } else { found[at] };
                if early[at] == (part == 0) && pixels.count_ones() == listed {
                    order[placed] = found[at];
                    table.listed[placed] = listed as u8;
                    table.apart[placed] = apart;
                    table.size[placed] = size as u8;
                    let mut pixel = 0;
                    let mut taken = 0;
                    while pixel < 16 {
                        if pixels & (1 << pixel) != 0 {
                            table.pixels[placed][taken] = pixel;
                            taken += 1;
                        }
                        pixel += 1;
                    }
                    placed += 1;
                }
                at += 1;
            }
            listed += 1;
        }
        if part == 0 {
            assert!(placed == EARLY, "the first sixteen partitions' subsets");
        }
        part += 1;
    }
    assert!(placed == SUBSETS, "every subset placed once");
    let mut at = 0;
    while at < SUBSETS {
        assert!(table.listed[at] >= 2, "at least two pixels listed");
        at += 1;
    }
    // Each partition's subsets by their places.
    let mut partition = 0;
    while partition < 64 {
        let mut subset = 0;
        while subset < 3 {
            let mut at = 0;
            while order[at] != masks[partition][subset] {
                at += 1;
            }
            assert!(partition >= 16 || at < EARLY, "mode 0's subsets first");
            table.of[partition][subset] = at as u8;
            subset += 1;
        }
        partition += 1;
    }
    table
};

/// What the predictor predicts for the subset at `at` of [`SUBSETS_OF`], the
/// same in every lane, of the blocks `whole` is of: as [`three_cost`]
/// reckons a subset, its moments its listed pixels' sums, or the block's
/// less those, whole numbers under 2^24, exact; outlined and read once, and
/// costed as mode 2 and, where `BOTH`, as mode 0.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn subset_costs<S: Simd, const BOTH: bool>(simd: S, whole: &Whole<'_, S>, at: usize) -> [F<S>; 2] {
    let pixels = &SUBSETS_OF.pixels[at];
    // Each count of pixels summed in straight-line code of its own.
    let (mut sum, mut pairs) = match SUBSETS_OF.listed[at] {
        2 => listed_sums::<S, 2>(whole, pixels),
        3 => listed_sums::<S, 3>(whole, pixels),
        4 => listed_sums::<S, 4>(whole, pixels),
        5 => listed_sums::<S, 5>(whole, pixels),
        6 => listed_sums::<S, 6>(whole, pixels),
        7 => listed_sums::<S, 7>(whole, pixels),
        _ => listed_sums::<S, 8>(whole, pixels),
    };
    if SUBSETS_OF.apart[at] {
        let mut pair = 0;
        for c in 0..3 {
            sum[c] = whole.sum[c] - sum[c];
            for &product in &whole.products[c][c..] {
                pairs[pair] = product - pairs[pair];
                pair += 1;
            }
        }
    }
    let mut products = [[F::splat(simd, 0.0); 3]; 3];
    let mut pair = 0;
    for c in 0..3 {
        for d in c..3 {
            products[c][d] = pairs[pair];
            products[d][c] = pairs[pair];
            pair += 1;
        }
    }
    let count = F::splat(simd, f32::from(SUBSETS_OF.size[at]));
    let s = scatter::<S, 3>(count, &sum, &products);
    let (outline, _) = turned::<S, 3>(&s, whole.w, whole.turns);
    let reading = read_counted(&outline, SUBSETS_OF.size[at], whole.mean);
    three_costs::<S, BOTH>(count, &reading, whole.mean)
}

/// [`read`] of a plane of `size` pixels, the same numbers: where `size` is
/// a power of two, the quotients by it and by its square are products by
/// their reciprocals, which are powers of two and give every quotient to
/// the bit, at a fraction of a division's time.
#[cfg_attr(not(debug_assertions), inline(always))]
fn read_counted<S: Simd>(outline: &Outline<S>, size: u8, mean: f32) -> Reading<S> {
    let simd = outline.trace.simd;
    let count = F::splat(simd, f32::from(size));
    let (line, spread) = if size.is_power_of_two() {
        let inverse = 1.0 / f32::from(size);
        (
            (outline.trace - outline.l1) * F::splat(simd, inverse),
            outline.l1 * F::splat(simd, inverse * inverse),
        )
    } else {
        (
            (outline.trace - outline.l1) / count,
            outline.l1 / (count * count),
        )
    };
    // The rest as `read` takes it.
    let spread = if mean.to_bits() == 1f32.to_bits() {
        spread
    } else {
        spread / F::splat(simd, mean)
    };
    let small = spread.simd_lt(F::splat(simd, 0.125));
    let bits: U<S> = spread.bitcast();
    let knot = ((bits >> 23) - U::splat(simd, 127 - 3 - 1)).min(U::splat(simd, 18));
    let fraction: F<S> =
        ((bits & U::splat(simd, 0x007F_FFFF)) | U::splat(simd, 0x3F80_0000)).bitcast();
    Reading {
        line,
        knot: small.select(U::splat(simd, 0), knot),
        along: pick(
            small,
            spread * F::splat(simd, 8.0),
            fraction - F::splat(simd, 1.0),
        ),
    }
}

/// The costs [`costs`] reads of modes 0 and 2 for a subset of `count`
/// pixels read at `reading`, its colours' mean weight `mean`: in mode 2,
/// and in mode 0 where `BOTH`, nothing otherwise; each the same numbers by
/// the same operations, with no loop over the kinds not asked for.
#[cfg_attr(not(debug_assertions), inline(always))]
fn three_costs<S: Simd, const BOTH: bool>(
    count: F<S>,
    reading: &Reading<S>,
    mean: f32,
) -> [F<S>; 2] {
    let simd = count.simd;
    let curves = &CURVES.three;
    let mut cost = [F::splat(simd, 0.0); 2];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        // The bytes of each lane's entry: four from four times its place.
        let first = reading.knot << 2;
        let bytes = first | (first << 8) | (first << 16) | (first << 24);
        let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
        let at = entries(simd, &curves.at[1], indices);
        let step = entries(simd, &curves.step[1], indices);
        cost[1] = curve_cost(curves.line[1], count, reading, mean, (at, step));
        if BOTH {
            let at = entries(simd, &curves.at[0], indices);
            let step = entries(simd, &curves.step[0], indices);
            cost[0] = curve_cost(curves.line[0], count, reading, mean, (at, step));
        }
        return cost;
    }
    // Elsewhere each lane's entries read a lane at a time.
    let knots: [u32; LANES] = reading.knot.into();
    let (mut at, mut step) = ([[0f32; LANES]; 2], [[0f32; LANES]; 2]);
    for (lane, &knot) in knots.iter().enumerate() {
        let knot = (knot & 31) as usize;
        at[1][lane] = curves.at[1][knot];
        step[1][lane] = curves.step[1][knot];
        if BOTH {
            at[0][lane] = curves.at[0][knot];
            step[0][lane] = curves.step[0][knot];
        }
    }
    let entries = (F::from_slice(simd, &at[1]), F::from_slice(simd, &step[1]));
    cost[1] = curve_cost(curves.line[1], count, reading, mean, entries);
    if BOTH {
        let entries = (F::from_slice(simd, &at[0]), F::from_slice(simd, &step[0]));
        cost[0] = curve_cost(curves.line[0], count, reading, mean, entries);
    }
    cost
}

/// A kind's cost of a plane of `count` pixels read at `reading`, from its
/// curve's entries and steps at the plane's places, `entries`, and its
/// line's factor `line`: as [`costs`] reckons it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn curve_cost<S: Simd>(
    line: f32,
    count: F<S>,
    reading: &Reading<S>,
    mean: f32,
    (at, step): (F<S>, F<S>),
) -> F<S> {
    let simd = count.simd;
    let read = at + reading.along * step;
    // A product by 1 is the number itself, to the bit.
    let per = F::splat(simd, mean) * read;
    F::splat(simd, line) * reading.line + count * per
}

/// The sums of the first `L` of `pixels` of the blocks `whole` is of: of
/// each channel, and of each pixel's products of two channels, in the order
/// [`Whole::pairs`] holds them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn listed_sums<S: Simd, const L: usize>(
    whole: &Whole<'_, S>,
    pixels: &[u8; 8],
) -> ([F<S>; 3], [F<S>; 6]) {
    let at = usize::from(pixels[0] & 15);
    let mut sum = [whole.x[0][at], whole.x[1][at], whole.x[2][at]];
    let mut pairs = [whole.pairs[0][at]; 6];
    for (pair, total) in pairs.iter_mut().enumerate().skip(1) {
        *total = whole.pairs[pair][at];
    }
    for &pixel in &pixels[1..L] {
        let at = usize::from(pixel & 15);
        for (c, total) in sum.iter_mut().enumerate() {
            *total += whole.x[c][at];
        }
        for (pair, total) in pairs.iter_mut().enumerate() {
            *total += whole.pairs[pair][at];
        }
    }
    (sum, pairs)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The different subsets are each partition into three's, first, second
    /// and third, each listed once, with its size and the pixels its sums
    /// are made from; and the first sixteen partitions' come first.
    #[test]
    fn the_subsets_are_the_partitions() {
        let table = &SUBSETS_OF;
        let mut masks = [0u16; SUBSETS];
        for at in 0..SUBSETS {
            let listed = usize::from(table.listed[at]);
            let mut pixels = 0u16;
            for &pixel in &table.pixels[at][..listed] {
                pixels |= 1 << pixel;
            }
            assert_eq!(pixels.count_ones() as usize, listed, "pixels listed once");
            let mask = if table.apart[at] { !pixels } else { pixels };
            assert_eq!(mask.count_ones(), u32::from(table.size[at]), "its size");
            assert!(!masks[..at].contains(&mask), "a subset listed once");
            masks[at] = mask;
        }
        for (partition, &[second, third]) in THIRD.iter().enumerate() {
            let of = table.of[partition].map(usize::from);
            assert_eq!(
                [masks[of[0]], masks[of[1]], masks[of[2]]],
                [!(second | third), second, third],
                "partition {partition}"
            );
            assert!(partition >= 16 || of.iter().all(|&at| at < EARLY));
        }
    }
}
