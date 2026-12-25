//! Every partition into three subsets of the opaque blocks of a group, a
//! lane a block, offered to their lists as the predictor offers them, at
//! Fast and at Default ([`every`]).

use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u8x64;

use crate::bc7::encode::analytic::model::lanes::CURVES;
use crate::bc7::encode::analytic::stats::THIRD;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::super::kernel::load::entries;

use super::super::super::kernel::assign::{scatter, sums, weighed};
use super::super::super::kernel::load::gather_in;
use super::super::super::kernel::outline::{Outline, outline};
use super::super::super::kernel::{BATCH, F, LANES, U, channels};
use super::super::super::model::lanes::Reading;
use super::ranked::{Offered, Ranked};
use super::whole::mean_of;
use super::{Rooms, Work};

/// Every partition into three of the whole blocks that ask for them
/// ([`Work::three`]), of the first `count` of a batch, predicted sixteen
/// blocks at a time ([`every`]) and offered to their lists of
/// `KEPT` choices: the opaque blocks' weights `wf`, and `turns` the power
/// method's turns before the one each eigenvalue is read from.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn offer_threes<S: Simd, const KEPT: usize>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    count: usize,
    wf: &[f32; 4],
    turns: u8,
) {
    let mut asking = [0u8; BATCH];
    let mut asked = 0;
    for at in 0..count {
        if !work.ruled[at] && work.three[at] && work.mask[at] == u16::MAX {
            asking[asked] = at as u8;
            asked += 1;
        }
    }
    // Each group's predictions of the partitions' subsets, in room set up
    // once an encode.
    let mut costs = Costs::in_room(&mut rooms.threes, &mut rooms.leasts);
    for group in asking[..asked].chunks(LANES) {
        let x = channels::<_, 3>(&mut rooms.lanes.x);
        gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let mut ranked = Ranked::<S, KEPT>::load(simd, work, group);
        every(simd, (wf, &*x), turns, &mut ranked, &mut costs);
        ranked.store(work, group);
    }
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

/// Every partition into three of sixteen opaque blocks, whose pixels are
/// `x`, offered to their lists in the predictor's order: each partition in
/// turn, in mode 0 where it is of the first sixteen and then in mode 2, as
/// the scalar predictor offers them where the tuning does not split the
/// block, a lane a block. `turns` are the power method's before the one
/// each subset's eigenvalue is read from.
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
    turns: u8,
    list: &mut impl Offered<S>,
    costs: &mut Costs<'_, S>,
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
    for (at, (zero_cost, two_cost)) in costs.zero.iter_mut().zip(costs.two.iter_mut()).enumerate() {
        [*zero_cost, *two_cost] = subset_costs::<S, true>(simd, &whole, at);
    }
    for (at, two_cost) in costs.two.iter_mut().enumerate().skip(EARLY) {
        *two_cost = subset_costs::<S, false>(simd, &whole, at)[1];
    }
    let (zero_costs, two_costs) = (&*costs.zero, &*costs.two);
    // Each partition's costs added in turn to nothing, as the predictor adds
    // them.
    let zero = F::splat(simd, 0.0);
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
            list.offer(bits, cost);
        }
        let cost = zero + two_costs[first] + two_costs[second] + two_costs[third];
        list.offer(bits | U::splat(simd, 2), cost);
    }
}

/// How many different subsets the partitions into three have, and how
/// many of those the first sixteen partitions have, which mode 0 has too.
pub(super) const SUBSETS: usize = 140;
const EARLY: usize = 36;

/// What [`every`] predicts of each different subset of the partitions into
/// three for sixteen blocks, a lane a block: its cost in mode 0, of those
/// of the first sixteen partitions, and in mode 2, of all. Each group's
/// written over the last's, in room an encode keeps
/// ([`Rooms`](super::Rooms)): made in the batch's frame, its 11 KB were
/// there beside the frames of the planes' fits.
pub(super) struct Costs<'a, S: Simd> {
    zero: &'a mut [F<S>; EARLY],
    two: &'a mut [F<S>; SUBSETS],
}

impl<'a, S: Simd> Costs<'a, S> {
    /// The costs written in the room's `threes`, and in `leasts`, which
    /// Default's ranking has read by then and Fast has no other use for.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn in_room(two: &'a mut [F<S>; SUBSETS], leasts: &'a mut [F<S>; 64]) -> Self {
        let Some(zero) = leasts.first_chunk_mut::<EARLY>() else {
            unreachable!("the least of each of 64 partitions, room for 36 costs")
        };
        Self { zero, two }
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
/// same in every lane, of the blocks `whole` is of: its moments its listed
/// pixels' sums, or the block's less those, whole numbers under 2^24,
/// exact; outlined and read once, and costed as mode 2 and, where `BOTH`,
/// as mode 0.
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
    let outline = outline::<S, 3>(&s, whole.w, whole.turns);
    let reading = read_counted(&outline, SUBSETS_OF.size[at], whole.mean);
    three_costs::<S, BOTH>(count, &reading, whole.mean)
}

/// [`read`](super::whole::read) of a plane of `size` pixels, the same numbers:
/// where `size` is a power of two, the quotients by it and by its square are products by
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
    Reading::of(line, spread, mean)
}

/// The costs [`costs`] reads of modes 0 and 2 for a subset of `count`
/// pixels read at `reading`, its colours' mean weight `mean`: in mode 2,
/// and in mode 0 where `BOTH`, nothing otherwise; each the same numbers by
/// the same operations, with no loop over the kinds not asked for.
///
/// [`costs`]: crate::bc7::encode::analytic::model::lanes::costs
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
///
/// [`costs`]: crate::bc7::encode::analytic::model::lanes::costs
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

#[cfg(test)]
mod tests;
