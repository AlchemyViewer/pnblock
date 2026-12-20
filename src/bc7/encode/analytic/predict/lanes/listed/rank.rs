//! [`Effort::Default`](crate::Effort::Default)'s predictor with blocks in
//! vector lanes: the choices [`rank_with`](super::super::super::rank_with)
//! lists for each block, sixteen blocks at a time.
//!
//! Under [`Tuning::DEFAULT`] the predictor offers a block mode 6, mode 5's
//! four rotations and mode 4's eight; where mode 6 does not settle the
//! block, every partition into two in modes 1 and 3, or 7; and for an
//! opaque block every partition into three, in modes 0 and 2. A list keeps
//! the four predicted least, of two alike the one offered first.
//!
//! Here the whole blocks' outlines and the predictions of mode 6 and of the
//! rotations are made for sixteen blocks of a bin at a time, as Fast's are,
//! by one more turn of the power method, and offered to a list of four in
//! lanes in the predictor's order, so that of two predicted alike the one
//! offered first stays first, as the predictor's list keeps them.
//!
//! For the blocks mode 6 leaves open, the least each partition into two
//! could be predicted at is found for sixteen blocks at once, as the
//! predictor bounds it, its subsets' sums the second subset's pixels' and
//! the block's less those. Each block's four of least bound are predicted
//! first, a lane a block and a partition each, by the predictor's steps on
//! the same numbers; then each block's others in order, while their least
//! is not over what its list takes. Offered out of the predictor's order,
//! they are kept by it on a tie, as its list keeps them, and a partition
//! passed over would not have been taken: the list is the predictor's.
//!
//! The partitions into three are predicted last, as Fast's are
//! (`lanes::offer_threes`), for the opaque blocks left open whose four
//! choices are not all predicted low ([`Tuning::settle_last`]). Those
//! blocks are put together sixteen at a time again, so that the blocks
//! passed over take no time.
//!
//! The whole blocks' estimates and the list in lanes are Fast's too
//! (`lanes::whole` and `lanes::Ranked`), under Default's constants and a
//! list of four.
//!
use fearless_simd::prelude::*;

use crate::bc7::encode::analytic::model::lanes::{CURVES, costs};
use crate::bc7::encode::analytic::model::{Curve, KINDS, KNOTS, M1, M3, M7};
use crate::bc7::encode::analytic::stats::{PAIR, SECOND};

use super::super::super::super::kernel::channels;
use super::super::super::{Form, MARGIN, Shortlist, Tuning};
use super::super::{
    F, LANES, M, Ranked, Rooms, U, Work, bit, entries_at, gather_in, mean_of, offer_threes, pick,
    read, scatter, sums, turned, weighed,
};

type I<S> = fearless_simd::i32x16<S>;

/// Whether two models' curves are the same, to the bit.
const fn same_curves(a: &[Curve; KINDS], b: &[Curve; KINDS]) -> bool {
    let mut kind = 0;
    while kind < KINDS {
        if a[kind].line.to_bits() != b[kind].line.to_bits() {
            return false;
        }
        let mut knot = 0;
        while knot < KNOTS {
            if a[kind].cost[knot].to_bits() != b[kind].cost[knot].to_bits() {
                return false;
            }
            knot += 1;
        }
        kind += 1;
    }
    true
}

// The curves laid out for Fast's lanes are this tuning's too.
const _: () = assert!(
    same_curves(&Tuning::FAST.model, &Tuning::DEFAULT.model),
    "Fast's curves are Default's"
);

// The predictor as it is here: every mode, every partition scored, no
// gates, the small planes in closed form, and costs read off the curves.
const _: () = assert!(
    Tuning::DEFAULT.modes == 0xFF
        && matches!(Tuning::DEFAULT.shortlist, Shortlist::Every)
        && !Tuning::DEFAULT.gates
        && !Tuning::DEFAULT.split
        && Tuning::DEFAULT.closed
        && matches!(Tuning::DEFAULT.form, Form::Curves),
    "Default's predictor as offered here"
);

/// The most choices a list keeps here: the tuning's.
pub(super) const KEPT: usize = Tuning::DEFAULT.checked as usize;

const _: () = assert!(
    KEPT == 4 && Tuning::DEFAULT.checked_alpha as usize == KEPT,
    "four choices kept for every block"
);

/// A list of four in lanes that takes choices offered in any order, as the
/// predictor's list does: by their prediction, and of two predicted alike,
/// the one earlier in the predictor's order first, each place's order kept
/// beside its choice. What it is made of was offered before any partition
/// into two, and comes before them all.
struct Ordered<S: Simd> {
    list: Ranked<S, KEPT>,
    order: [U<S>; KEPT],
}

impl<S: Simd> Ordered<S> {
    /// The list `list`, every choice it holds first in the order.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(list: Ranked<S, KEPT>) -> Self {
        let simd = list.cost[0].simd;
        Self {
            list,
            order: [U::splat(simd, 0); KEPT],
        }
    }

    /// Offers `choice`, predicted at `cost`, at the place `order` in the
    /// predictor's order, in the lanes of `live`: taken at the place of the
    /// first it comes before, the rest moved down.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>, order: U<S>, live: M<S>) {
        let list = &mut self.list;
        for at in (1..KEPT).rev() {
            let before = live & ahead(cost, order, list.cost[at - 1], self.order[at - 1]);
            let here = live & ahead(cost, order, list.cost[at], self.order[at]);
            list.cost[at] = pick(before, list.cost[at - 1], pick(here, cost, list.cost[at]));
            list.choice[at] =
                before.select(list.choice[at - 1], here.select(choice, list.choice[at]));
            self.order[at] = before.select(self.order[at - 1], here.select(order, self.order[at]));
        }
        let here = live & ahead(cost, order, list.cost[0], self.order[0]);
        list.cost[0] = pick(here, cost, list.cost[0]);
        list.choice[0] = here.select(choice, list.choice[0]);
        self.order[0] = here.select(order, self.order[0]);
    }
}

/// Whether a choice predicted at `cost`, at `order` in the predictor's
/// order, comes before one predicted at `other`, at `other_order`, a lane
/// each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ahead<S: Simd>(cost: F<S>, order: U<S>, other: F<S>, other_order: U<S>) -> M<S> {
    cost.simd_lt(other) | (cost.simd_eq(other) & order.simd_lt(other_order))
}

/// A curve under each of some kinds' curves, laid out to be read a lane a
/// block, as the predictor's bound takes it: at each entry the least of
/// their costs, and the least of their lines' factors; each entry's cost,
/// the step from it to the next, nothing at the last, and its floor
/// ([`Curve::floors`]), padded to 32 entries.
struct Under {
    at: [f32; 32],
    step: [f32; 32],
    floor: [f32; 32],
    line: f32,
}

/// The curve under the curves of `kinds` of the tuning.
const fn under(kinds: &[usize]) -> Under {
    let model = &Tuning::DEFAULT.model;
    let mut cost = model[kinds[0]].cost;
    let mut line = model[kinds[0]].line;
    let mut kind = 1;
    while kind < kinds.len() {
        let other = &model[kinds[kind]];
        if other.line < line {
            line = other.line;
        }
        let mut knot = 0;
        while knot < KNOTS {
            if other.cost[knot] < cost[knot] {
                cost[knot] = other.cost[knot];
            }
            knot += 1;
        }
        kind += 1;
    }
    let mut under = Under {
        at: [0.0; 32],
        step: [0.0; 32],
        floor: [0.0; 32],
        line,
    };
    let mut least = f32::INFINITY;
    let mut spread = 0.0;
    let mut knot = 0;
    while knot < KNOTS {
        let next = if knot + 1 < KNOTS { knot + 1 } else { knot };
        under.at[knot] = cost[knot];
        under.step[knot] = cost[next] - cost[knot];
        let term = cost[knot] - line * spread;
        if term < least {
            least = term;
        }
        under.floor[knot] = least;
        spread = if knot == 0 { 0.125 } else { 2.0 * spread };
        knot += 1;
    }
    under
}

// Every partition's second subset holds a pixel, its anchor: the sums of
// its pixels begin at the first's ([`least_of`]).
const _: () = {
    let mut partition = 0;
    while partition < 64 {
        assert!(SECOND[partition] != 0, "a second subset of some pixel");
        partition += 1;
    }
};

/// How many partitions of least bound each block has predicted first: as
/// quick as five or six, and quicker than two or three.
const FIRST: usize = 4;

/// The curves the bound reads for modes 1 and 3, and for mode 7.
static UNDER_TWO: Under = under(&[M1, M3]);
static UNDER_SEVEN: Under = under(&[M7]);

/// Every partition into two of the blocks of `group`, which mode 6 does not
/// settle, predicted and offered to each block's list in the predictor's
/// order: in modes 1 and 3 for opaque blocks (`HELD`), and in mode 7 for
/// others. Where alpha has no weight, every block's subsets are in its
/// colours alone, as the predictor reads them.
///
/// The group's pixels and each pixel's products of two channels are arrays
/// of this frame's own, which the encode's room (a scratch's, [`Rooms`])
/// cannot be: reading the pixels through a reference, the compiler could
/// not tell them from the sums [`least_of`] adds them into, and wrote each
/// sum back to memory at every pixel, which made Default's encode up to
/// 4% slower.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn partitions<S: Simd, const HELD: bool>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    group: &[u8],
    wf: &[f32; 4],
) {
    let zero = F::splat(simd, 0.0);
    let mut x = [[zero; 16]; 4];
    let mut pairs = [[zero; 16]; 10];
    let leasts = &mut rooms.leasts;
    if !HELD && wf[3].to_bits() == 0 {
        colors_partitions(
            simd,
            work,
            channels(&mut x),
            (&mut pairs, leasts),
            group,
            wf,
        );
    } else if HELD {
        let x = channels::<_, 3>(&mut x);
        let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        partitions_of::<S, 3, false>(simd, work, group, wf, x, (&mut pairs, leasts), n);
        // A block asks for partitions into three where nothing listed is
        // predicted under the one setting, nor the last under the other.
        for &at in group {
            let at = usize::from(at);
            let cost = &work.listed_cost[at];
            work.three[at] = cost[0] >= Tuning::DEFAULT.settle_three
                && cost[KEPT - 1] >= Tuning::DEFAULT.settle_last;
        }
    } else {
        let x = channels::<_, 4>(&mut x);
        let (_, n) = gather_in::<S, 4>(simd, (&work.x, &work.mask), group, x);
        partitions_of::<S, 4, true>(simd, work, group, wf, x, (&mut pairs, leasts), n);
    }
}

/// [`partitions`] as a function of its own, made for `simd`'s instruction
/// set, so that its arrays are in a frame of their own: inlined, they sat
/// in the batch's frame beside the frames of the planes' fits, which come
/// after.
#[inline(never)]
pub(super) fn partitions_apart<S: Simd, const HELD: bool>(
    simd: S,
    room: (&mut Work, &mut Rooms<S>),
    group: &[u8],
    wf: &[f32; 4],
) {
    simd.vectorize(
        #[inline(always)]
        || partitions::<S, HELD>(simd, room, group, wf),
    );
}

/// Every partition into three of the first `count` blocks of a batch that
/// ask for them, offered to their lists ([`offer_threes`]): a function of
/// its own, made for `simd`'s instruction set, as [`partitions_apart`] is.
#[inline(never)]
pub(in super::super) fn threes_apart<S: Simd>(
    simd: S,
    room: (&mut Work, &mut Rooms<S>),
    count: usize,
    wf: &[f32; 4],
) {
    simd.vectorize(
        #[inline(always)]
        || offer_threes::<S, KEPT>(simd, room, count, wf, Tuning::DEFAULT.model_turns),
    );
}

/// [`partitions`] of blocks with alpha where alpha has no weight, their
/// subsets in their colours alone, in mode 7: a function of its own, made
/// for `simd`'s instruction set, so that the code of the encodes that weigh
/// alpha is not made larger by it.
#[inline(never)]
fn colors_partitions<S: Simd>(
    simd: S,
    work: &mut Work,
    x: &mut [[F<S>; 16]; 3],
    room: (&mut [[F<S>; 16]; 10], &mut [F<S>; 64]),
    group: &[u8],
    wf: &[f32; 4],
) {
    simd.vectorize(
        #[inline(always)]
        || colors_partitions_in(simd, work, x, room, group, wf),
    );
}

/// [`colors_partitions`], made in the place it is called.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn colors_partitions_in<S: Simd>(
    simd: S,
    work: &mut Work,
    x: &mut [[F<S>; 16]; 3],
    room: (&mut [[F<S>; 16]; 10], &mut [F<S>; 64]),
    group: &[u8],
    wf: &[f32; 4],
) {
    let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
    partitions_of::<S, 3, true>(simd, work, group, wf, x, room, n);
}

/// What a partition's subsets are outlined and predicted from, for sixteen
/// blocks in their first `C` channels: each block's pixels, each pixel's
/// products of two channels, those two where they were written, and the
/// block's count, sums and sums of products; the channels' weights and
/// their mean.
struct Block<'a, S: Simd, const C: usize> {
    x: &'a [[F<S>; 16]; C],
    pairs: &'a [[F<S>; 16]; 10],
    n: F<S>,
    sum: [F<S>; C],
    products: [[F<S>; C]; C],
    w: [F<S>; C],
    mean: f32,
}

/// [`partitions`] of the blocks of `group` in `C` channels, three where
/// they are opaque or alpha has no weight, in mode 7 where `SEVEN` and in
/// modes 1 and 3 otherwise: their pixels `x`, of which there are `n`, each
/// pixel's products of two channels written in `pairs` and each partition's
/// least in `leasts`.
///
/// Every partition's least possible prediction is found for every block
/// ([`least_of`]), from the same sums the prediction is made of. Each block
/// then has its four partitions of least bound predicted first, each lane
/// its own ([`partition_lanes`]), which bring down what its list takes the
/// soonest; then the rest in order, each lane taking its next partition
/// whose least is not over what its list takes, until none is left. The
/// list keeps choices by their prediction and, of two alike, by their
/// place in the predictor's order, whatever order they are offered in
/// ([`Ordered`]), so it keeps what it would keep of every partition offered
/// in order: one whose least is over what it takes would not be taken.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partitions_of<S: Simd, const C: usize, const SEVEN: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; C],
    (pairs, leasts): (&mut [[F<S>; 16]; 10], &mut [F<S>; 64]),
    n: F<S>,
) {
    let (sum, products) = sums::<S, C>(x);
    let mut channels = [0usize; C];
    for (k, channel) in channels.iter_mut().enumerate() {
        *channel = k;
    }
    // Each pixel's products of two channels, at their places in `PAIR`:
    // a subset's sums of products are those of its pixels'. Only those of
    // the block's channels are written, and only those read.
    for c in 0..C {
        for d in c..C {
            for pixel in 0..16 {
                pairs[PAIR[c][d]][pixel] = x[c][pixel] * x[d][pixel];
            }
        }
    }
    let block = Block {
        x,
        pairs,
        n,
        sum,
        products,
        w: weighed(simd, wf, channels),
        mean: mean_of(wf, &channels),
    };
    // Whole blocks, whose subsets' counts each partition fixes.
    debug_assert_eq!(
        n.simd_eq(F::splat(simd, 16.0)).to_bitmask(),
        0xFFFF,
        "sixteen pixels a block"
    );
    let under = if SEVEN { &UNDER_SEVEN } else { &UNDER_TWO };
    let mut list = Ordered::of(Ranked::<S, KEPT>::load(simd, work, group));
    // Every partition's least, and each block's first few partitions of
    // least bound, of two alike the lower numbered.
    let mut least = [F::splat(simd, f32::INFINITY); FIRST];
    let mut least_at = [U::splat(simd, 0); FIRST];
    for (partition, leasts) in leasts.iter_mut().enumerate() {
        let bound = least_of::<S, C>(simd, &block, partition, under);
        *leasts = bound;
        let number = U::splat(simd, partition as u32);
        for at in (1..FIRST).rev() {
            let before = bound.simd_lt(least[at - 1]);
            let here = bound.simd_lt(least[at]);
            least[at] = pick(before, least[at - 1], pick(here, bound, least[at]));
            least_at[at] = before.select(least_at[at - 1], here.select(number, least_at[at]));
        }
        let here = bound.simd_lt(least[0]);
        least[0] = pick(here, bound, least[0]);
        least_at[0] = here.select(number, least_at[0]);
    }
    // Each block's least first, where they may be taken, a lane each.
    let mut done = [0u64; LANES];
    for (&least, &numbers) in least.iter().zip(&least_at) {
        let live = !least.simd_gt(list.list.cost[KEPT - 1]);
        let lanes = live.to_bitmask();
        let numbers_of: [u32; LANES] = numbers.into();
        for (lane, done) in done.iter_mut().enumerate() {
            *done |= (lanes >> lane & 1) << (numbers_of[lane] & 63);
        }
        partition_lanes::<S, C, SEVEN>(simd, &block, numbers, live, &mut list);
    }
    // Then each block's others whose least is not over what its list
    // takes, in order, a lane each; once each has been offered one, those
    // left are found again against the lists as they are then.
    loop {
        let bar = list.list.cost[KEPT - 1];
        let mut under = [0u64; LANES];
        for (partition, &leasts) in leasts.iter().enumerate() {
            let lanes = !leasts.simd_gt(bar);
            let lanes = lanes.to_bitmask();
            for (lane, under) in under.iter_mut().enumerate() {
                *under |= (lanes >> lane & 1) << partition;
            }
        }
        let mut numbers = [0u32; LANES];
        let mut live = 0u64;
        for lane in 0..group.len() {
            let rest = under[lane] & !done[lane];
            if rest != 0 {
                let partition = rest.trailing_zeros();
                numbers[lane] = partition;
                done[lane] |= 1 << partition;
                live |= 1 << lane;
            }
        }
        if live == 0 {
            break;
        }
        let live = M::from_bitmask(simd, live);
        partition_lanes::<S, C, SEVEN>(
            simd,
            &block,
            U::from_slice(simd, &numbers),
            live,
            &mut list,
        );
    }
    list.list.store(work, group);
}

/// The least the predictor can predict for the partition into two
/// `partition` of each of the blocks `block` holds, in the modes `under`
/// lies under, whatever its subsets' outlines, held under by a part in a
/// thousand: what the predictor's bound takes ([`Model::least`] of each
/// subset, summed), from the subsets' moments, the second's from its
/// pixels and the first's as the block's less those.
///
/// [`Model::least`]: super::super::super::Model::least
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn least_of<S: Simd, const C: usize>(
    simd: S,
    block: &Block<'_, S, C>,
    partition: usize,
    under: &Under,
) -> F<S> {
    let mask = SECOND[partition & 63];
    // The sums begin at the first pixel's own, which is that added to
    // nothing, every number here being nothing or more: an array set by
    // the pixel needs no zeros first. Only the products at and over the
    // diagonal are read; the rest stay the first pixel's square.
    let mut bits = mask;
    let pixel = (bits.trailing_zeros() & 15) as usize;
    bits &= bits.wrapping_sub(1);
    let mut second_sum = [block.x[0][pixel]; C];
    let mut second_products = [[block.pairs[0][pixel]; C]; C];
    for c in 0..C {
        second_sum[c] = block.x[c][pixel];
        for d in c..C {
            second_products[c][d] = block.pairs[PAIR[c][d]][pixel];
        }
    }
    while bits != 0 {
        let pixel = (bits.trailing_zeros() & 15) as usize;
        bits &= bits - 1;
        for c in 0..C {
            second_sum[c] += block.x[c][pixel];
            for d in c..C {
                second_products[c][d] += block.pairs[PAIR[c][d]][pixel];
            }
        }
    }
    let second_n = F::splat(simd, mask.count_ones() as f32);
    let first_n = block.n - second_n;
    let count = mask.count_ones() as f32;
    // The first subset's sums, the block's less the second's, are taken as
    // they are read.
    let second = (&second_sum, &second_products);
    let first = reach_least::<S, C>(
        (first_n, 16.0 - count),
        (&block.sum, &block.products),
        Some(second),
        block,
        under,
    );
    let second = reach_least::<S, C>((second_n, count), second, None, block, under);
    (first + second) * F::splat(simd, MARGIN)
}

/// A subset's sums of each channel, and of the products of each two, a lane
/// a block.
type Sums<'a, S, const C: usize> = (&'a [F<S>; C], &'a [[F<S>; C]; C]);

/// The least the curve `under` can cost a subset of `n` pixels, the same
/// count in every lane, whose sums are `sum` and, at and over the
/// diagonal, `products`, less those of `less` where given, of the channels
/// of `block`, whatever its largest eigenvalue: [`Model::reach`] and
/// [`Curve::least`] a lane a block. The eigenvalue is at most the trace,
/// and at most the most the trace and the sum of the squares of the
/// matrix's entries allow, taken a little wide for its rounding.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
///
/// [`Model::reach`]: super::super::super::Model::reach
#[cfg_attr(not(debug_assertions), inline(always))]
fn reach_least<S: Simd, const C: usize>(
    (n, count): (F<S>, f32),
    (sum, products): Sums<'_, S, C>,
    less: Option<Sums<'_, S, C>>,
    block: &Block<'_, S, C>,
    under: &Under,
) -> F<S> {
    let simd = n.simd;
    let spread = spread_of::<S, C>(n, (sum, products), less, &block.w);
    let (whole, top) = top_of::<S, C>(spread, (block.mean, count));
    let (knot, along) = knot_of(top);
    let entries = entries_at(simd, (&under.at, &under.step, &under.floor), knot);
    read_at(
        entries,
        along,
        (whole, top),
        (under.line, count * block.mean),
    )
}

/// The trace of a subset's scatter by the channels' weights `w`, and the
/// sum of the squares of its entries by them, for [`reach_least`]: the
/// subset of `n` pixels whose sums are `sum` and `products`, less those of
/// `less` where given.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn spread_of<S: Simd, const C: usize>(
    n: F<S>,
    (sum, products): Sums<'_, S, C>,
    less: Option<Sums<'_, S, C>>,
    w: &[F<S>; C],
) -> (F<S>, F<S>) {
    let simd = n.simd;
    let (mut trace, mut squares) = (F::splat(simd, 0.0), F::splat(simd, 0.0));
    for c in 0..C {
        let (sum_c, product) = match less {
            Some((less_sum, less_products)) => {
                (sum[c] - less_sum[c], products[c][c] - less_products[c][c])
            }
            None => (sum[c], products[c][c]),
        };
        let entry = w[c] * (n * product - sum_c * sum_c);
        trace += entry;
        squares += entry * entry;
        for d in c + 1..C {
            let (sum_d, product) = match less {
                Some((less_sum, less_products)) => {
                    (sum[d] - less_sum[d], products[c][d] - less_products[c][d])
                }
                None => (sum[d], products[c][d]),
            };
            let entry = n * product - sum_c * sum_d;
            squares += F::splat(simd, 2.0) * w[c] * w[d] * (entry * entry);
        }
    }
    (trace, squares)
}

/// The trace `trace` and a bound on the largest eigenvalue, from it and the
/// sum of the squares `squares`, each over the square of the subset's
/// `count` pixels and the block's `mean`: where [`reach_least`] reads the
/// curve.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn top_of<S: Simd, const C: usize>(
    (trace, squares): (F<S>, F<S>),
    (mean, count): (f32, f32),
) -> (F<S>, F<S>) {
    let simd = trace.simd;
    let k = C as f32;
    let wide = F::splat(simd, k) * squares;
    let inner =
        F::splat(simd, k - 1.0) * ((wide - trace * trace) + wide * F::splat(simd, 1.0 / 65_536.0));
    let top = (trace + root_above(inner)) * F::splat(simd, (1.0 / k) * (1.0 + 1.0 / 65_536.0));
    let top = pick(top.simd_lt(trace), top, trace);
    let over = F::splat(simd, (1.0 / mean) / (count * count));
    (trace * over, top * over)
}

/// Where the curves are read at the top `top`: the entry, under the second
/// at 0 or less, and how far along it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn knot_of<S: Simd>(top: F<S>) -> (U<S>, F<S>) {
    let simd = top.simd;
    // The exponent says between which two entries, and the fraction how
    // far along.
    let bits: U<S> = top.bitcast();
    let at = (bits >> 23).cast_signed() - I::splat(simd, 127 - 3 - 1);
    let fraction: F<S> =
        ((bits & U::splat(simd, 0x007F_FFFF)) | U::splat(simd, 0x3F80_0000)).bitcast();
    let last = KNOTS as i32 - 2;
    let inside = pick(
        at.simd_gt(I::splat(simd, last)),
        F::splat(simd, 1.0),
        fraction - F::splat(simd, 1.0),
    );
    let along = pick(
        at.simd_le(I::splat(simd, 0)),
        top * F::splat(simd, 8.0),
        inside,
    );
    let knot = at
        .max(I::splat(simd, 0))
        .min(I::splat(simd, last))
        .cast_unsigned();
    (knot, along)
}

/// The least the curve costs, read `along` from its entry's cost `at` by
/// the step `step`, or along its line from the floor `floor` at the trace
/// `whole` where that is less; at the top `top`, of the curve's `line`,
/// times `scale`, the subset's count and the block's mean.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn read_at<S: Simd>(
    (at, step, floor): (F<S>, F<S>, F<S>),
    along: F<S>,
    (whole, top): (F<S>, F<S>),
    (line, scale): (f32, f32),
) -> F<S> {
    let simd = at.simd;
    let read = at + along * step;
    let line = F::splat(simd, line);
    let at_top = line * (whole - top) + read;
    let below = line * whole + floor;
    F::splat(simd, scale) * pick(below.simd_lt(at_top), below, at_top)
}

/// A number no less than the square root of each lane of `x`, which is 0
/// or a normal number, and within a part in two hundred of it:
/// [`root_above`](crate::bc7::encode::analytic::model::root_above) a lane a
/// block.
#[cfg_attr(not(debug_assertions), inline(always))]
fn root_above<S: Simd>(x: F<S>) -> F<S> {
    let simd = x.simd;
    let bits: U<S> = x.bitcast();
    let guess: F<S> = (U::splat(simd, 0x5F37_5A86) - (bits >> 1)).bitcast();
    let reciprocal = guess * (F::splat(simd, 1.5) - F::splat(simd, 0.5) * x * guess * guess);
    x * reciprocal * F::splat(simd, 1.0025)
}

/// The partition into two each lane's `partition` gives of the block it
/// holds of `block`, predicted and offered to its list where `live`: the
/// subsets' moments, the second's from its pixels and the first's as the
/// block's less those, whole numbers under 2^24, exact; each subset
/// outlined and read, and costed as each mode's kind, the subsets' costs
/// summed, first and second: in mode 7 where `SEVEN`, and in modes 1 and 3
/// otherwise.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_lanes<S: Simd, const C: usize, const SEVEN: bool>(
    simd: S,
    block: &Block<'_, S, C>,
    partition: U<S>,
    live: M<S>,
    list: &mut Ordered<S>,
) {
    let zero = F::splat(simd, 0.0);
    let numbers: [u32; LANES] = partition.into();
    let mut masks = [0u32; LANES];
    for (mask, &number) in masks.iter_mut().zip(&numbers) {
        *mask = u32::from(SECOND[(number & 63) as usize]);
    }
    let mask = U::from_slice(simd, &masks);
    let mut second_sum = [zero; C];
    let mut second_products = [[zero; C]; C];
    for pixel in 0..16 {
        let inside = bit(simd, mask, pixel);
        for c in 0..C {
            second_sum[c] += pick(inside, block.x[c][pixel], zero);
            for d in c..C {
                second_products[c][d] += pick(inside, block.pairs[PAIR[c][d]][pixel], zero);
            }
        }
    }
    for c in 0..C {
        for d in 0..c {
            second_products[c][d] = second_products[d][c];
        }
    }
    let second_n = mask.count_ones().to_float::<F<S>>();
    let mut first_sum = block.sum;
    let mut first_products = block.products;
    for c in 0..C {
        first_sum[c] = block.sum[c] - second_sum[c];
        for d in 0..C {
            first_products[c][d] = block.products[c][d] - second_products[c][d];
        }
    }
    let first_n = block.n - second_n;
    let kinds = if SEVEN {
        [false, false, true, false]
    } else {
        [true, true, false, false]
    };
    let mut cost = [[zero; 4]; 2];
    for (cost, (count, sum, products)) in cost.iter_mut().zip([
        (first_n, &first_sum, &first_products),
        (second_n, &second_sum, &second_products),
    ]) {
        let s = scatter::<S, C>(count, sum, products);
        let (outline, _) = turned::<S, C>(&s, &block.w, Tuning::DEFAULT.model_turns);
        let reading = read(&outline, count, block.mean);
        *cost = costs(&CURVES.two, count, &reading, block.mean, kinds);
    }
    // The predictor's order: a partition's choices after the whole block's,
    // two a partition, mode 1's or 7's first.
    let bits = partition << 3;
    let order = U::splat(simd, 13) + (partition << 1);
    if SEVEN {
        list.offer(
            bits | U::splat(simd, 7),
            cost[0][2] + cost[1][2],
            order,
            live,
        );
    } else {
        list.offer(
            bits | U::splat(simd, 1),
            cost[0][0] + cost[1][0],
            order,
            live,
        );
        let after = order + U::splat(simd, 1);
        list.offer(
            bits | U::splat(simd, 3),
            cost[0][1] + cost[1][1],
            after,
            live,
        );
    }
}
