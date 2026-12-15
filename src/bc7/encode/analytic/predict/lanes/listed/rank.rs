//! [`Effort::Default`](crate::Effort::Default)'s predictor with blocks in
//! vector lanes: the choices [`rank_with`](super::super::super::rank_with)
//! lists for each block, sixteen blocks at a time.
//!
//! Under [`Tuning::DEFAULT`] the predictor offers a block mode 6, mode 5's
//! four rotations and mode 4's eight; where mode 6 does not settle the
//! block, every partition into two in modes 1 and 3, or 7; and for an
//! opaque block one partition into three a mode, found by splitting the
//! block twice. A list keeps the four predicted least, of two alike the one
//! offered first.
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
//! For the opaque blocks left open, the partitions into three are found by
//! splitting each block's pixels twice and matching partitions to the
//! parts, and predicted, sixteen blocks at a time again. A tuning that
//! does not split the block has every partition into three predicted, one
//! partition at a time for all sixteen blocks ([`threes_every`]), as
//! Fast's does.
//!
use fearless_simd::prelude::*;

use crate::bc7::encode::analytic::model::{Curve, KNOTS, Principal};
use crate::bc7::encode::analytic::stats::{PAIR, SECOND};

use super::super::super::{
    Form, KINDS, M0, M1, M2, M3, M7, MARGIN, Shortlist, THIRD, THIRD_LANES, Tuning, choice,
};
use super::super::{
    ALONE, COLOURS, CURVES, Columns, F, FAMILY_KINDS, LANES, M, Offered, Outline, ROTATED, U, Work,
    alone, bit, columns, costs, entries_at, gather, keep_moments, mean_of, paired, part, pick,
    read, scatter, sums, turned, untie, vector, weighed,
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

// The predictor as it is here: every mode, every partition into two
// scored, no gates, the partitions into three found by splitting, the
// small planes in closed form, and costs read off the curves.
const _: () = assert!(
    Tuning::DEFAULT.modes == 0xFF
        && matches!(Tuning::DEFAULT.shortlist, Shortlist::Every)
        && !Tuning::DEFAULT.gates
        && Tuning::DEFAULT.split
        && Tuning::DEFAULT.closed
        && matches!(Tuning::DEFAULT.form, Form::Curves),
    "Default's predictor as offered here"
);

/// The curves of modes 0 and 2, laid out a kind at a time.
static THREE: Columns = columns([M0, M2, M0, M2]);

/// The most choices a list keeps here: the tuning's.
const KEPT: usize = Tuning::DEFAULT.checked as usize;

const _: () = assert!(
    KEPT == 4 && Tuning::DEFAULT.checked_alpha as usize == KEPT,
    "four choices kept for every block"
);

/// The four choices predicted best so far for sixteen blocks, a lane a
/// block, the least first: each place's choice as its bits, and its
/// prediction, infinity where none is yet.
struct Listed<S: Simd> {
    choice: [U<S>; KEPT],
    cost: [F<S>; KEPT],
}

impl<S: Simd> Listed<S> {
    /// No choice yet.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S) -> Self {
        Self {
            choice: [U::splat(simd, 0); KEPT],
            cost: [F::splat(simd, f32::INFINITY); KEPT],
        }
    }

    /// Offers `choice`, predicted at `cost`, in every lane, after every
    /// choice offered before it: taken at the place of the first it is
    /// predicted under, the rest moved down, as the predictor's list takes
    /// a choice that comes after those it holds.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        for at in (1..KEPT).rev() {
            let before = cost.simd_lt(self.cost[at - 1]);
            let here = cost.simd_lt(self.cost[at]);
            self.cost[at] = pick(before, self.cost[at - 1], pick(here, cost, self.cost[at]));
            self.choice[at] =
                before.select(self.choice[at - 1], here.select(choice, self.choice[at]));
        }
        let here = cost.simd_lt(self.cost[0]);
        self.cost[0] = pick(here, cost, self.cost[0]);
        self.choice[0] = here.select(choice, self.choice[0]);
    }

    /// The lists of the blocks of `group` as kept in `work`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: S, work: &Work, group: &[u8]) -> Self {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[f32::INFINITY; LANES]; KEPT];
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                choices[place][lane] = u32::from(work.listed[at][place]);
                costs[place][lane] = work.listed_cost[at][place];
            }
        }
        let mut list = Self::new(simd);
        for place in 0..KEPT {
            list.choice[place] = U::from_slice(simd, &choices[place]);
            list.cost[place] = F::from_slice(simd, &costs[place]);
        }
        list
    }

    /// Keeps the lists of the blocks of `group` in `work`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(&self, work: &mut Work, group: &[u8]) {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[0f32; LANES]; KEPT];
        for place in 0..KEPT {
            choices[place] = self.choice[place].into();
            costs[place] = self.cost[place].into();
        }
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                work.listed[at][place] = choices[place][lane] as u16;
                work.listed_cost[at][place] = costs[place][lane];
            }
            work.listed_count[at] = KEPT as u8;
        }
    }
}

impl<S: Simd> Offered<S> for Listed<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        Listed::offer(self, choice, cost);
    }
}

/// A list of four in lanes that takes choices offered in any order, as the
/// predictor's list does: by their prediction, and of two predicted alike,
/// the one earlier in the predictor's order first, each place's order kept
/// beside its choice. What it is made of was offered before any partition
/// into two, and comes before them all.
struct Ordered<S: Simd> {
    list: Listed<S>,
    order: [U<S>; KEPT],
}

impl<S: Simd> Ordered<S> {
    /// The list `list`, every choice it holds first in the order.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(list: Listed<S>) -> Self {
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

/// How many partitions of least bound each block has predicted first: as
/// quick as five or six, and quicker than two or three.
const FIRST: usize = 4;

/// The curves the bound reads for modes 1 and 3, and for mode 7.
static UNDER_TWO: Under = under(&[M1, M3]);
static UNDER_SEVEN: Under = under(&[M7]);

/// Mode 6's prediction for the blocks of `group`, then each rotation's of
/// modes 5 and 4 in turn, offered to each block's list, kept in `work` with
/// each block's moments and its outline in mode 6's channels: what
/// `whole_lean` offers a list, opaque blocks' where `HELD` and others'
/// otherwise. Whether mode 6 settles each block, a bit a lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn whole<S: Simd, const HELD: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
) -> u64 {
    if HELD {
        let (x, _, n) = gather::<S, 3>(simd, (&work.x, &work.mask), group);
        let (sum, products) = sums::<S, 3>(&x);
        keep_moments::<S, 3>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 3>(n, &sum, &products);
        held_whole(simd, work, group, wf, n, &s)
    } else {
        let (x, _, n) = gather::<S, 4>(simd, (&work.x, &work.mask), group);
        let (sum, products) = sums::<S, 4>(&x);
        keep_moments::<S, 4>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 4>(n, &sum, &products);
        free_whole(simd, work, group, wf, n, &s)
    }
}

/// [`whole`] for opaque blocks, of the scatter matrix `s` of their colours
/// and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_whole<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    n: F<S>,
    s: &[[F<S>; 3]; 3],
) -> u64 {
    let turns = Tuning::DEFAULT.model_turns;
    let colours = [0, 1, 2];
    let mean = mean_of(wf, &colours);
    let (six, _) = turned::<S, 3>(s, &weighed(simd, wf, colours), turns);
    let reading = read(&six, n, mean);
    let laid = &CURVES;
    let six_cost = costs(&laid.six, n, &reading, mean, [true, false, false, false])[0];
    let settled = six_cost.simd_lt(F::splat(simd, Tuning::DEFAULT.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 12];
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held, which is not fitted.
    let colour = costs(&laid.colour, n, &reading, mean, FAMILY_KINDS);
    for family in 0..3 {
        predicted[4 * family] = colour[family];
    }
    for rotation in 1..4 {
        let alone_at = rotation - 1;
        let pair = [[1, 2], [0, 2], [0, 1]][alone_at];
        let two = paired(&part(s, pair), &weighed(simd, wf, pair));
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_two = mean_of(wf, &pair);
        let colours = costs(
            &laid.paired,
            n,
            &read(&two, n, mean_two),
            mean_two,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = colours[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    offer_whole(simd, work, group, six_cost, &predicted, &six);
    settled.to_bitmask()
}

/// [`whole`] for blocks with alpha, of the scatter matrix `s` of their
/// four channels and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn free_whole<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    n: F<S>,
    s: &[[F<S>; 4]; 4],
) -> u64 {
    let turns = Tuning::DEFAULT.model_turns;
    let every = [0, 1, 2, 3];
    let mean = mean_of(wf, &every);
    let (six, _) = turned::<S, 4>(s, &weighed(simd, wf, every), turns);
    let laid = &CURVES;
    let six_cost = costs(
        &laid.six,
        n,
        &read(&six, n, mean),
        mean,
        [false, true, false, false],
    )[1];
    let settled = six_cost.simd_lt(F::splat(simd, Tuning::DEFAULT.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 12];
    for rotation in 0..4 {
        let colours = COLOURS[rotation];
        let alone_at = ALONE[rotation];
        let w = weighed(simd, wf, colours);
        let (three, _) = turned::<S, 3>(&part(s, colours), &w, turns);
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_three = mean_of(wf, &colours);
        let colour = costs(
            &laid.colour,
            n,
            &read(&three, n, mean_three),
            mean_three,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = colour[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    offer_whole(simd, work, group, six_cost, &predicted, &six);
    settled.to_bitmask()
}

/// Offers each block of `group` mode 6 at `six_cost`, then modes 5 and 4 at
/// `predicted`, four rotations a family, in that order, to a new list;
/// keeps the lists, and the outline `six` of each block in mode 6's
/// channels.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_whole<S: Simd>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    six_cost: F<S>,
    predicted: &[F<S>; 12],
    six: &Outline<S>,
) {
    let mut list = Listed::new(simd);
    let six_bits = U::splat(simd, u32::from(choice(6, 0, 0, false).bits()));
    list.offer(six_bits, six_cost);
    for (&bits, &cost) in ROTATED.iter().zip(predicted) {
        list.offer(U::splat(simd, u32::from(bits)), cost);
    }
    list.store(work, group);
    let trace: [f32; LANES] = six.trace.into();
    let l1: [f32; LANES] = six.l1.into();
    let axes: [[f32; LANES]; 4] = [
        six.axis[0].into(),
        six.axis[1].into(),
        six.axis[2].into(),
        six.axis[3].into(),
    ];
    for (lane, &at) in group.iter().enumerate() {
        let mut axis = [0f32; 4];
        for (axis, axes) in axis.iter_mut().zip(&axes) {
            *axis = axes[lane];
        }
        work.whole[usize::from(at)] = Principal {
            trace: trace[lane],
            l1: l1[lane],
            axis,
        };
    }
}

/// Every partition into two of the blocks of `group`, which mode 6 does not
/// settle, predicted and offered to each block's list in the predictor's
/// order: in modes 1 and 3 for opaque blocks (`HELD`), and in mode 7 for
/// others.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn partitions<S: Simd, const HELD: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
) {
    if HELD {
        let (x, _, n) = gather::<S, 3>(simd, (&work.x, &work.mask), group);
        partitions_of::<S, 3>(simd, work, group, wf, &x, n);
        let mut list = Listed::load(simd, work, group);
        // A block's partitions are offered only where nothing listed is
        // predicted under the setting.
        let wanted = list.cost[0].simd_ge(F::splat(simd, Tuning::DEFAULT.settle_three));
        let asked = (Tuning::DEFAULT.model_turns, wanted);
        if Tuning::DEFAULT.split {
            threes(simd, work, group, (wf, &x), asked, &mut list);
        } else {
            threes_every(simd, (wf, &x), asked, &mut list);
        }
        list.store(work, group);
    } else {
        let (x, _, n) = gather::<S, 4>(simd, (&work.x, &work.mask), group);
        partitions_of::<S, 4>(simd, work, group, wf, &x, n);
    }
}

/// What a partition's subsets are outlined and predicted from, for sixteen
/// blocks in their first `C` channels: each block's pixels, each pixel's
/// products of two channels, and the block's count, sums and sums of
/// products; the channels' weights and their mean.
struct Block<S: Simd, const C: usize> {
    x: [[F<S>; 16]; C],
    pairs: [[F<S>; 16]; 10],
    n: F<S>,
    sum: [F<S>; C],
    products: [[F<S>; C]; C],
    w: [F<S>; C],
    mean: f32,
}

/// [`partitions`] of the blocks of `group` in `C` channels, three where
/// they are opaque: their pixels `x`, of which there are `n`.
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
fn partitions_of<S: Simd, const C: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; C],
    n: F<S>,
) {
    let zero = F::splat(simd, 0.0);
    let (sum, products) = sums::<S, C>(x);
    let mut channels = [0usize; C];
    for (k, channel) in channels.iter_mut().enumerate() {
        *channel = k;
    }
    // Each pixel's products of two channels, at their places in `PAIR`:
    // a subset's sums of products are those of its pixels'.
    let mut pairs = [[zero; 16]; 10];
    for c in 0..C {
        for d in c..C {
            for pixel in 0..16 {
                pairs[PAIR[c][d]][pixel] = x[c][pixel] * x[d][pixel];
            }
        }
    }
    let block = Block {
        x: *x,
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
    let under = if C == 3 { &UNDER_TWO } else { &UNDER_SEVEN };
    let mut list = Ordered::of(Listed::load(simd, work, group));
    // Every partition's least, kept a block at a time, and each block's
    // first few partitions of least bound, of two alike the lower numbered.
    let mut leasts = [[0f32; LANES]; 64];
    let mut least = [F::splat(simd, f32::INFINITY); FIRST];
    let mut least_at = [U::splat(simd, 0); FIRST];
    for (partition, leasts) in leasts.iter_mut().enumerate() {
        let bound = least_of::<S, C>(simd, &block, partition, under);
        *leasts = bound.into();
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
        partition_lanes::<S, C>(simd, &block, numbers, live, &mut list);
    }
    // Then each block's others whose least is not over what its list
    // takes, in order, a lane each; once each has been offered one, those
    // left are found again against the lists as they are then.
    loop {
        let bar = list.list.cost[KEPT - 1];
        let mut under = [0u64; LANES];
        for (partition, leasts) in leasts.iter().enumerate() {
            let lanes = !F::from_slice(simd, leasts).simd_gt(bar);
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
        partition_lanes::<S, C>(simd, &block, U::from_slice(simd, &numbers), live, &mut list);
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
    block: &Block<S, C>,
    partition: usize,
    under: &Under,
) -> F<S> {
    let zero = F::splat(simd, 0.0);
    let mask = SECOND[partition & 63];
    let mut second_sum = [zero; C];
    let mut second_products = [[zero; C]; C];
    let mut bits = mask;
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
    let mut first_sum = block.sum;
    let mut first_products = block.products;
    for c in 0..C {
        first_sum[c] = block.sum[c] - second_sum[c];
        for d in c..C {
            first_products[c][d] = block.products[c][d] - second_products[c][d];
        }
    }
    let first_n = block.n - second_n;
    let count = mask.count_ones() as f32;
    let first = reach_least::<S, C>(
        (first_n, 16.0 - count),
        &first_sum,
        &first_products,
        block,
        under,
    );
    let second = reach_least::<S, C>(
        (second_n, count),
        &second_sum,
        &second_products,
        block,
        under,
    );
    (first + second) * F::splat(simd, MARGIN)
}

/// The least the curve `under` can cost a subset of `n` pixels, the same
/// count in every lane, whose sums are `sum` and, at and over the
/// diagonal, `products`, of the channels of `block`, whatever its largest
/// eigenvalue: [`Model::reach`] and [`Curve::least`] a lane a block. The
/// eigenvalue is at most the trace, and at most the most the trace and the
/// sum of the squares of the matrix's entries allow, taken a little wide
/// for its rounding.
///
/// [`Model::reach`]: super::super::super::Model::reach
#[cfg_attr(not(debug_assertions), inline(always))]
fn reach_least<S: Simd, const C: usize>(
    (n, count): (F<S>, f32),
    sum: &[F<S>; C],
    products: &[[F<S>; C]; C],
    block: &Block<S, C>,
    under: &Under,
) -> F<S> {
    let simd = n.simd;
    let w = &block.w;
    let (mut trace, mut squares) = (F::splat(simd, 0.0), F::splat(simd, 0.0));
    for c in 0..C {
        let entry = w[c] * (n * products[c][c] - sum[c] * sum[c]);
        trace += entry;
        squares += entry * entry;
        for d in c + 1..C {
            let entry = n * products[c][d] - sum[c] * sum[d];
            squares += F::splat(simd, 2.0) * w[c] * w[d] * (entry * entry);
        }
    }
    let k = C as f32;
    let wide = F::splat(simd, k) * squares;
    let inner =
        F::splat(simd, k - 1.0) * ((wide - trace * trace) + wide * F::splat(simd, 1.0 / 65_536.0));
    let top = (trace + root_above(inner)) * F::splat(simd, (1.0 / k) * (1.0 + 1.0 / 65_536.0));
    let top = pick(top.simd_lt(trace), top, trace);
    let over = F::splat(simd, (1.0 / block.mean) / (count * count));
    let (whole, top) = (trace * over, top * over);
    // Where the curves are read at the top: the exponent says between
    // which two entries, under the second at 0 or less, and the fraction
    // how far along.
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
    let (at, step, floor) = entries_at(simd, (&under.at, &under.step, &under.floor), knot);
    let read = at + along * step;
    let line = F::splat(simd, under.line);
    let at_top = line * (whole - top) + read;
    let below = line * whole + floor;
    F::splat(simd, count * block.mean) * pick(below.simd_lt(at_top), below, at_top)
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
/// summed, first and second.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_lanes<S: Simd, const C: usize>(
    simd: S,
    block: &Block<S, C>,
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
    let kinds = if C == 3 {
        [true, true, false, false]
    } else {
        [false, false, true, false]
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
    if C == 3 {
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
    } else {
        list.offer(
            bits | U::splat(simd, 7),
            cost[0][2] + cost[1][2],
            order,
            live,
        );
    }
}

/// The partitions into three of the opaque blocks of `group`, whose pixels
/// are `x`, offered to their lists: for each block one in mode 0, of the
/// first sixteen, and one in mode 2, found by splitting the block twice, as
/// `threes` and `split` find and predict them, a lane a block.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in super::super) fn threes<S: Simd>(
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
        total += costs(&THREE, count, &reading, whole.mean, kinds)[kind];
    }
    total
}

/// Every partition into three of the opaque blocks of `group`, whose pixels
/// are `x`, offered to their lists in the predictor's order: each partition
/// in turn, in mode 0 where it is of the first sixteen and then in mode 2,
/// as `threes` offers them where the tuning does not split the block, a
/// lane a block. A partition is the same in every lane, so each subset's
/// sums are its own pixels' and its outlines serve both modes.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in super::super) fn threes_every<S: Simd>(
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
        let cost = costs(&THREE, count, &reading, whole.mean, kinds);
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
