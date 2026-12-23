//! The fits: sixteen blocks of one channel at a time, a block a lane, to a
//! [`Plan`] of how much is tried.
//!
//! Endpoints are counted in their own steps, as floats, for every source. So
//! the search is one, and what differs is how it reads the pixels
//! ([`Samples`]): values of 16 bits as floats ([`floats`]), and those of 8 as
//! the bytes they are, four times as many to a vector ([`bytes`]). What a
//! lane comes to never depends on another, and nothing here is fused or
//! approximate, so a block comes out the same whatever lies beside it and at
//! every level.
//!
//! # Blocks that are exact by rule
//!
//! Endpoints seven steps apart have a step between each two of a block's
//! eight values: every whole number from one to the other. A block of whole
//! numbers that spread no further is exact between such a pair, and in
//! maps of 8 bits that is about half of all blocks. Every plan has the
//! rule, and nothing is searched where it holds.
//!
//! # The search
//!
//! 1. **Starts.** The least and the greatest value, each drawn in by a part
//!    of the way between them, and rounded. In a map, a block that reaches
//!    the channel's own least or greatest value tends to be there in many
//!    of its pixels, so an endpoint at one stays there. Where a block has few
//!    values, as far apart as each other, its best endpoints can lie well
//!    outside them, so that each value falls on a place. A gradient along
//!    the rows or the columns leaves such blocks, and a start of their own
//!    puts the endpoints out.
//! 2. **Least squares.** Each value takes the nearest place between a
//!    start's endpoints, and the endpoints that best fit those places,
//!    rounded, are tried too.
//! 3. **Neighbours.** Rounding to whole steps moves the values between the
//!    endpoints off the block's own by more than least squares knows, so
//!    the pairs a step away from the best so far are tried last.
//!
//! Every pair tried is judged by its squared error with each value given
//! the nearest of the block's eight, or among [`bytes`] one all but as near.
//! [`Mode::Six`](crate::rgtc::block::Mode) is searched as well where a block
//! comes near the channel's least or greatest value, which it has beside its
//! endpoints, and where a block's values lie within a step, where fifths may
//! fall better than sevenths. Values close by the channel's least or greatest
//! are left to it there, and the endpoints fitted to the rest. Where the rest
//! are one value or none, an endpoint is free for those close by, and
//! [`Plan::FAST`] and [`Plan::DEFAULT`] have one start more that takes them in.
//!
//! # How near the best
//!
//! Measured against [the best block there is](super::exhaustive) on the maps
//! of 17 materials: roughness, occlusion, metalness and opacity of 8 bits,
//! displacement of 16, and both channels of normals at 8 and 16. In the
//! mean PSNR of each kind of map, [`Plan::DEFAULT`] loses 0.07 to 0.18 dB,
//! [`Plan::FAST`] 0.3 to 0.5, [`Plan::FASTER`] about 0.8 and
//! [`Plan::FASTEST`] 1.2 to 1.5.

pub(crate) mod bytes;
pub(crate) mod floats;
#[cfg(test)]
pub(crate) mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, mask32x16, u8x64, u32x16};

use super::read::Slot;
use super::values::{Source, Values};
use crate::encode::Effort;
use crate::pixels::Pixels;

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

/// More than a batch's blocks: for `blocks`, that it leaves none unfitted.
pub(crate) const NEVER: u32 = LANES as u32 + 1;

/// 1.5 times 2^23: a float of that size has a unit for its last bit, so a
/// number under 2^22 added to it is rounded to a whole one, of two as near
/// the even.
const ROUND: f32 = 12_582_912.0;

/// How far from the channel's least and greatest value, in steps, a value
/// is left to them where a block is searched in the mode that has both.
const MARGIN: f32 = 8.0;

/// More than any block's error: what a pair costs that loses a value to be
/// kept.
const BARRED: f32 = 1e20;

/// How much of the search a fit makes.
///
/// A start draws the endpoints in from the least and the greatest value, or
/// where told a part less than none, puts them out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How far each start draws in the least and the greatest value, as
    /// parts of the way between them.
    starts: &'static [[f32; 2]],
    /// Whether a [`striped`](Samples::striped) block has a start of its own
    /// beside them, put out by [`OUTSET`].
    striped: bool,
    /// Whether a block with one value left to fit in the second mode, or
    /// none, has a start there that takes in those close by the channel's
    /// least or greatest.
    close: bool,
    /// The steps from the best pair to the neighbours tried.
    around: &'static [[f32; 2]],
}

impl Plan {
    /// How many of a batch's blocks must be exact by rule for it to pay to
    /// gather the rest with other batches', and search them there: the fewer,
    /// the more the search costs. A fit without one never makes up for the
    /// gathering.
    pub(crate) const fn worth_gathering(&self) -> u32 {
        match (self.starts.len(), self.around.len()) {
            (0, _) => NEVER,
            (_, 0) => 8,
            (_, 1..=4) => 6,
            _ => 4,
        }
    }

    /// How few of a batch's blocks must need the search in the second mode
    /// for it to pay to gather them with other batches', and make it there:
    /// fewer than this, and the more, the more the search costs.
    pub(crate) const fn worth_leaving(&self) -> u32 {
        match (self.starts.len(), self.around.len()) {
            (0, _) => 0,
            (_, 0) => 6,
            (_, 1..=4) => 10,
            _ => 12,
        }
    }

    /// The search `effort` makes, or none for the reference, which tries
    /// every pair.
    pub(crate) const fn of(effort: Effort) -> Option<Self> {
        match effort {
            Effort::Fastest => Some(Self::FASTEST),
            Effort::Faster => Some(Self::FASTER),
            Effort::Fast => Some(Self::FAST),
            Effort::Default => Some(Self::DEFAULT),
            Effort::Reference => None,
        }
    }

    /// One start, taken as it is, in the mode with six values between the
    /// endpoints, or a striped block's own; and one in the other mode, for a
    /// block that has the channel's least or greatest value.
    pub(crate) const FASTEST: Self = Self {
        starts: &[],
        striped: true,
        close: false,
        around: &[],
    };
    /// One start and a striped block's own, and least squares from each.
    pub(crate) const FASTER: Self = Self {
        starts: &[[INSET, INSET]],
        striped: true,
        close: false,
        around: &[],
    };
    /// All that [`Plan::FASTER`] tries, a start for the values close by the
    /// channel's least or greatest, and the four neighbours that move one
    /// endpoint.
    pub(crate) const FAST: Self = Self {
        starts: Self::FASTER.starts,
        striped: true,
        close: true,
        around: BESIDE.split_at(4).0,
    };
    /// Four starts, least squares from each, and all eight neighbours. The
    /// last start puts the upper endpoint out, a seventh part past the
    /// greatest value, which serves striped blocks as well as their own does.
    pub(crate) const DEFAULT: Self = Self {
        starts: &[[0.0, 0.0], [0.06, 0.0], [0.0, 0.06], [0.0, -1.0 / 6.0]],
        striped: false,
        close: true,
        around: &BESIDE,
    };
}

/// How far a single start is drawn in at each end.
const INSET: f32 = 1.0 / 45.0;

/// How far a [`striped`](Samples::striped) block's own start is drawn in at
/// each end: less than none, so that it is put out. The values then span
/// three of the seven parts between the endpoints, with two on either side.
const OUTSET: f32 = -2.0 / 3.0;

/// The pairs a step from one: an endpoint moved, then both.
const BESIDE: [[f32; 2]; 8] = [
    [-1.0, 0.0],
    [1.0, 0.0],
    [0.0, -1.0],
    [0.0, 1.0],
    [-1.0, -1.0],
    [1.0, 1.0],
    [-1.0, 1.0],
    [1.0, -1.0],
];

/// Sixteen blocks as fitted, aligned as the widest vectors are, and those
/// first in the struct: a block read back from a vector that straddles two
/// lines of the cache waits for it.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Fits {
    /// The blocks' bytes, eight blocks and then the rest.
    halves: [[u8; 4 * LANES]; 2],
    /// The squared error of each, on the scale of its values' source: of every
    /// value that counts, whatever its weight. 0 where it isn't measured.
    pub(crate) errors: [u64; LANES],
    /// The blocks in the mode with six values between the endpoints or fewer,
    /// a bit each.
    pub(crate) six: u16,
    /// The blocks that were fitted, a bit each. The rest are to be fitted in
    /// another batch.
    pub(crate) done: u16,
    /// Those of the rest that were searched in the first mode, a bit each,
    /// and need only the second.
    pub(crate) begun: u16,
}

/// What a batch's blocks still need, and which a fit may leave for another
/// batch.
#[derive(Debug)]
pub(crate) enum Stage<'a> {
    /// The whole search.
    New {
        /// Where this many of the blocks or more are exact by rule, those
        /// alone are done, and the rest left for a batch of blocks that all
        /// need the search.
        exact: u32,
        /// Where fewer of the blocks than this need the search in the second
        /// mode, those are left for a batch of blocks that all do.
        second: u32,
        /// What the search in the first mode found of the blocks left so.
        begun: &'a mut Begun,
    },
    /// The search in the second mode, all of them. The one in the first
    /// found this.
    Begun(&'a Begun),
}

/// The best pair of each of sixteen blocks in the first mode, and its error,
/// as the search has them.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub(crate) struct Begun {
    low: [f32; LANES],
    high: [f32; LANES],
    error: [f32; LANES],
}

impl Begun {
    /// Puts what `other` has of the block in its `lane` in the lane `to`.
    #[inline(always)]
    pub(crate) fn take(&mut self, to: usize, other: &Self, lane: usize) {
        self.low[to] = other.low[lane];
        self.high[to] = other.high[lane];
        self.error[to] = other.error[lane];
    }

    /// Puts what the first lane has in every lane from `count` on.
    pub(crate) fn fill(&mut self, count: usize) {
        for lanes in [&mut self.low, &mut self.high, &mut self.error] {
            let first = lanes[0];
            lanes[count..].fill(first);
        }
    }
}

impl Fits {
    /// The bytes of the block in `lane`.
    #[inline(always)]
    pub(crate) fn block(&self, lane: usize) -> &[u8; 8] {
        &self.halves[lane / 8].as_chunks::<8>().0[lane % 8]
    }
}

/// Sixteen blocks of one channel's values, ready for the fits.
pub(crate) trait Batch: Copy {
    /// Sixteen blocks of nothing, their values to be of `source`.
    fn new(source: Source) -> Self;

    /// Puts up to sixteen `blocks` in the lanes, the first of them standing
    /// in for those there are too few of.
    fn put(&mut self, blocks: impl IntoIterator<Item = Values>);

    /// Puts the first block in every lane from `count` on.
    fn fill(&mut self, count: usize);

    /// Puts the block in `lane` of `other` in the lane `to`.
    fn take(&mut self, to: usize, other: &Self, lane: usize);

    /// Says that every value counts, of the blocks to be put here next.
    fn clear(&mut self);

    /// Reads the `slots` of the sixteen blocks of a row whose first has its
    /// top left pixel at `at`, across and down, in `pixels`, every pixel of
    /// which the image has, into a batch each.
    fn read<S: Simd, const CHANNELS: usize>(
        simd: S,
        pixels: &Pixels<'_>,
        slots: &[Slot; CHANNELS],
        at: [usize; 2],
        batches: &mut [Self; CHANNELS],
    );

    /// Each block fitted to `plan`, and where `measured`, its error. Where
    /// `keep`, every value that counts and is the channel's least or greatest
    /// decodes to exactly that.
    ///
    /// A value that doesn't count takes the nearest of what the others gave
    /// the block, but where those are all one value: then every code is 0.
    ///
    /// Some may be left for another batch, as `stage` says.
    fn blocks<S: Simd>(&self, simd: S, plan: &Plan, how: How, stage: Stage<'_>) -> Fits;
}

/// What a fit does beside its plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct How {
    /// Keep the channel's least and greatest values exact.
    pub(crate) keep: bool,
    /// Measure each block's error.
    pub(crate) measured: bool,
}

type F<S> = f32x16<S>;
type M<S> = mask32x16<S>;

/// A batch's values in vectors, as the search reads them. Endpoints are in
/// their own steps, as floats, a block to a lane.
///
/// `WEIGHTED` is whether some values don't count, or count for more than
/// others, and `SIX` whether the mode is the one with four values between
/// the endpoints ([`Mode::Six`](crate::rgtc::block::Mode)).
trait Samples<S: Simd>: Copy {
    /// Whether every value is a whole number of steps, so that the rule
    /// holds.
    const WHOLE: bool;

    /// The same, with what [`Samples::error`] reads beside the values.
    fn ready(self, simd: S) -> Self;

    /// The least and the greatest endpoint.
    fn range(&self) -> [F<S>; 2];

    /// The blocks that may be striped, by their first and last pixels alone,
    /// which hardly another gets by.
    fn maybe_striped(&self, simd: S) -> M<S>;

    /// The blocks whose every row is one value, or whose every column is, if
    /// all their values count.
    fn striped<const WEIGHTED: bool>(&self, simd: S) -> M<S>;

    /// The least and the greatest value that counts, and with `INSIDE`, of
    /// those over `low` and under `high`. Where there is none, the first is
    /// the greater.
    fn bounds<const WEIGHTED: bool, const INSIDE: bool>(
        &self,
        simd: S,
        between: [F<S>; 2],
    ) -> [F<S>; 2];

    /// The squared error between the endpoints of `pair`, in steps, each
    /// value given the nearest of the block's; and with `SUMS`, what least
    /// squares needs of the places they took. With `KEEP`, [`BARRED`] for a
    /// pair that loses a value to be kept.
    fn error<const SIX: bool, const WEIGHTED: bool, const KEEP: bool, const SUMS: bool>(
        &self,
        simd: S,
        pair: [F<S>; 2],
    ) -> (F<S>, Sums<S>);

    /// Each block between the endpoints of `pair`, equal only where a block
    /// is one value `alone`, and otherwise in the mode with seven parts
    /// between them. `state` is what the [`Fits`] says of the blocks: which
    /// are done, and which begun.
    fn eights<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        pair: [F<S>; 2],
        alone: M<S>,
        state: [u16; 2],
    ) -> Fits;

    /// Each block between the endpoints of `pair`, in the mode with the
    /// channel's least and greatest where `six`. A block of one value `alone`
    /// has code 0 throughout, as [`Samples::eights`] gives it, and every
    /// other block not `six` comes out as it does there.
    fn coded<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        pair: [F<S>; 2],
        six: M<S>,
        alone: M<S>,
        state: [u16; 2],
    ) -> Fits;
}

/// A pair of endpoints a lane, and its error.
#[derive(Clone, Copy)]
struct Pair<S: Simd> {
    low: F<S>,
    high: F<S>,
    error: F<S>,
}

/// The blocks that are exact by rule.
struct Rule<S: Simd> {
    /// Which they are.
    exact: M<S>,
    /// Their endpoints.
    ends: [F<S>; 2],
    /// Which of them are one value, whose endpoints are equal.
    alone: M<S>,
}

/// What least squares needs of the places a pair gives a block's values:
/// the sums of the weights, the places, their squares, the values over the
/// lower endpoint, and those times the places.
struct Sums<S: Simd> {
    n: F<S>,
    k: F<S>,
    kk: F<S>,
    v: F<S>,
    kv: F<S>,
}

impl<S: Simd> Sums<S> {
    /// The sums of nothing.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn none(simd: S) -> Self {
        let zero = F::splat(simd, 0.0);
        Self {
            n: zero,
            k: zero,
            kk: zero,
            v: zero,
            kv: zero,
        }
    }
}

/// `x` rounded to a whole number, of two as near the even.
#[cfg_attr(not(debug_assertions), inline(always))]
fn round<S: Simd>(simd: S, x: F<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    (x + unit) - unit
}

/// How many parts the way between the endpoints has: five in the mode with
/// four values between them (`SIX`), or seven.
const fn parts<const SIX: bool>() -> f32 {
    if SIX { 5.0 } else { 7.0 }
}

/// The least and the greatest value that counts of each block, and what the
/// rule makes of the block.
///
/// Whole numbers at most seven steps apart are exact by rule: a value alone
/// as both endpoints, two neighbours as one each, and the rest between
/// endpoints seven steps apart. A block of no value that counts is as one of
/// the least.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ruled<S: Simd, X: Samples<S>, const WEIGHTED: bool>(
    simd: S,
    samples: &X,
) -> ([F<S>; 2], Rule<S>) {
    let zero = F::splat(simd, 0.0);
    let one = F::splat(simd, 1.0);
    let seven = F::splat(simd, 7.0);
    let [least, most] = samples.range();
    let bounds = samples.bounds::<WEIGHTED, false>(simd, [zero; 2]);
    let none = bounds[0].simd_gt(bounds[1]);
    let bounds = [none.select(least, bounds[0]), none.select(least, bounds[1])];
    let span = bounds[1] - bounds[0];
    let exact = if X::WHOLE { span.simd_le(seven) } else { none };
    let width = span.simd_le(one).select(span, seven);
    let low = bounds[0].min(most - width);
    let rule = Rule {
        exact,
        ends: [low, low + width],
        alone: exact & span.simd_le(zero),
    };
    (bounds, rule)
}

/// `low` and `high` brought within the channel's range from `least` to
/// `most`, and to a pair the mode can have: any but equal ones, or with `SIX`
/// those too.
#[cfg_attr(not(debug_assertions), inline(always))]
fn proper<S: Simd, const SIX: bool>(
    simd: S,
    [least, most]: [F<S>; 2],
    [low, high]: [F<S>; 2],
) -> [F<S>; 2] {
    let apart = F::splat(simd, if SIX { 0.0 } else { 1.0 });
    let low = low.max(least).min(most - apart);
    [low, high.max(low + apart).min(most)]
}

/// The start that draws in the values' own `low` and `high` by `inset` parts
/// of the way between them, but for one that is the least or the greatest of
/// the channel's `range`. The mode with `SIX` has those beside its endpoints,
/// and draws in both.
///
/// Where both would round to one number, they are taken outwards instead, but
/// not for a value that is nearer a whole step than to anything between two.
#[cfg_attr(not(debug_assertions), inline(always))]
fn start<S: Simd, const SIX: bool>(
    simd: S,
    range: [F<S>; 2],
    [low, high]: [F<S>; 2],
    inset: [F<S>; 2],
) -> [F<S>; 2] {
    let span = high - low;
    let [mut from_low, mut from_high] = inset;
    if !SIX {
        let zero = F::splat(simd, 0.0);
        from_low = low.simd_eq(range[0]).select(zero, from_low);
        from_high = high.simd_eq(range[1]).select(zero, from_high);
    }
    let first = round(simd, low + span * from_low);
    let last = round(simd, high - span * from_high);
    let near = F::splat(simd, 1.0 / 14.0);
    let one = first.simd_ge(last);
    let first = one.select((low + near).floor(), first);
    let last = one.select((high - near).ceil(), last);
    proper::<S, SIX>(simd, range, [first, last])
}

/// The endpoints that best fit the places behind `sums`, which the pair `low`
/// and `high` gave, rounded; or that pair where every value has one place.
#[cfg_attr(not(debug_assertions), inline(always))]
fn solved<S: Simd, const SIX: bool>(
    simd: S,
    range: [F<S>; 2],
    [low, high]: [F<S>; 2],
    sums: &Sums<S>,
) -> [F<S>; 2] {
    let one = F::splat(simd, 1.0);
    let divisor = sums.n * sums.kk - sums.k * sums.k;
    let one_place = divisor.simd_le(F::splat(simd, 0.0));
    let share = one / one_place.select(one, divisor);
    let first = (sums.kk * sums.v - sums.k * sums.kv) * share;
    let each = (sums.n * sums.kv - sums.k * sums.v) * share;
    let last = first + each * F::splat(simd, parts::<SIX>());
    let first = one_place.select(low, round(simd, first + low));
    let last = one_place.select(high, round(simd, last + low));
    proper::<S, SIX>(simd, range, [first, last])
}

/// The best pair `plan` finds for the blocks whose values lie between
/// `bounds`. The blocks in `more` have one start more: put out by
/// [`OUTSET`], or in the mode with `SIX`, from every value but the channel's
/// own least and greatest, drawn in by nothing.
#[cfg_attr(not(debug_assertions), inline(always))]
fn search<S: Simd, X: Samples<S>, const SIX: bool, const WEIGHTED: bool, const KEEP: bool>(
    simd: S,
    samples: &X,
    bounds: [F<S>; 2],
    more: M<S>,
    plan: &Plan,
) -> Pair<S> {
    let range = samples.range();
    let mut best = Pair {
        low: bounds[0],
        high: bounds[1],
        error: F::splat(simd, f32::INFINITY),
    };
    for &[a, b] in plan.starts {
        let inset = [F::splat(simd, a), F::splat(simd, b)];
        let pair = start::<S, SIX>(simd, range, bounds, inset);
        let (error, sums) = samples.error::<SIX, WEIGHTED, KEEP, true>(simd, pair);
        best.take(pair, error);
        let pair = solved::<S, SIX>(simd, range, pair, &sums);
        let (error, _) = samples.error::<SIX, WEIGHTED, KEEP, false>(simd, pair);
        best.take(pair, error);
    }
    if more.any_true() {
        let (bounds, inset) = if SIX {
            (samples.bounds::<WEIGHTED, true>(simd, range), 0.0)
        } else {
            (bounds, OUTSET)
        };
        let pair = start::<S, SIX>(simd, range, bounds, [F::splat(simd, inset); 2]);
        // Another block beside them is given an error it can't take.
        let never = F::splat(simd, f32::INFINITY);
        let (error, sums) = samples.error::<SIX, WEIGHTED, KEEP, true>(simd, pair);
        best.take(pair, more.select(error, never));
        let pair = solved::<S, SIX>(simd, range, pair, &sums);
        let (error, _) = samples.error::<SIX, WEIGHTED, KEEP, false>(simd, pair);
        best.take(pair, more.select(error, never));
    }
    let Pair { low, high, .. } = best;
    for &[a, b] in plan.around {
        let pair = [low + F::splat(simd, a), high + F::splat(simd, b)];
        let pair = proper::<S, SIX>(simd, range, pair);
        let (error, _) = samples.error::<SIX, WEIGHTED, KEEP, false>(simd, pair);
        best.take(pair, error);
    }
    best
}

impl<S: Simd> Pair<S> {
    /// Takes `pair` in the lanes where its `error` is less.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn take(&mut self, pair: [F<S>; 2], error: F<S>) {
        let [low, high] = pair;
        self.put(error.simd_lt(self.error), &Pair { low, high, error });
    }

    /// The pairs `begun` has.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: S, begun: &Begun) -> Self {
        Self {
            low: F::load_array_ref(simd, &begun.low),
            high: F::load_array_ref(simd, &begun.high),
            error: F::load_array_ref(simd, &begun.error),
        }
    }

    /// Puts the pairs in `begun`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(&self, begun: &mut Begun) {
        self.low.store_array(&mut begun.low);
        self.high.store_array(&mut begun.high);
        self.error.store_array(&mut begun.error);
    }

    /// Takes `other` in the lanes of `which`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn put(&mut self, which: M<S>, other: &Self) {
        self.low = which.select(other.low, self.low);
        self.high = which.select(other.high, self.high);
        self.error = which.select(other.error, self.error);
    }
}

/// The best pair `plan` finds for each of the blocks not `exact` whose values
/// lie between `bounds`, and those it is in the second mode for; and the
/// blocks left without the search in the second mode, as `stage` says, a bit
/// each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn searched<S: Simd, X: Samples<S>, const WEIGHTED: bool, const KEEP: bool>(
    simd: S,
    samples: &X,
    bounds: [F<S>; 2],
    exact: M<S>,
    (plan, stage): (&Plan, Stage<'_>),
) -> (Pair<S>, M<S>, u16) {
    let samples = &samples.ready(simd);
    let one = F::splat(simd, 1.0);
    let span = bounds[1] - bounds[0];
    let mut best = if let Stage::Begun(begun) = stage {
        Pair::load(simd, begun)
    } else {
        let mut striped = M::splat(simd, false);
        if plan.striped {
            striped = samples.maybe_striped(simd) & span.simd_gt(one) & !exact;
            if striped.any_true() {
                striped &= samples.striped::<WEIGHTED>(simd);
            }
        }
        search::<S, X, false, WEIGHTED, KEEP>(simd, samples, bounds, striped, plan)
    };
    // The blocks to search in the other mode too are those that come near
    // the channel's least or greatest value.
    let range = samples.range();
    let margin = F::splat(simd, MARGIN);
    let between = [range[0] + margin, range[1] - margin];
    let near = bounds[0].simd_le(between[0]) | bounds[1].simd_ge(between[1]);
    let near = (near | span.simd_le(one)) & !exact;
    let need = near.to_bitmask() as u16;
    if need == 0 {
        return (best, M::splat(simd, false), 0);
    }
    if let Stage::New { second, begun, .. } = stage
        && need.count_ones() < second
    {
        best.store(begun);
        return (best, M::splat(simd, false), need);
    }
    let inside = samples.bounds::<WEIGHTED, true>(simd, between);
    // Those with one value left, or none.
    let few = near & inside[0].simd_ge(inside[1]) & M::splat(simd, plan.close);
    let inside = or_least(inside, bounds);
    let other = search::<S, X, true, WEIGHTED, KEEP>(simd, samples, inside, few, plan);
    let six = near & other.error.simd_lt(best.error);
    best.put(six, &other);
    (best, six, 0)
}

/// [`searched`] by [`Plan::FASTEST`]: the pair each block starts from, or
/// where a block has another beside it, the better of the two. The error is
/// only of blocks beside one that has.
#[cfg_attr(not(debug_assertions), inline(always))]
fn started<S: Simd, X: Samples<S>, const WEIGHTED: bool, const KEEP: bool>(
    simd: S,
    samples: &X,
    bounds: [F<S>; 2],
    exact: M<S>,
) -> (Pair<S>, M<S>) {
    let range = samples.range();
    let inset = [F::splat(simd, INSET); 2];
    let pair = start::<S, false>(simd, range, bounds, inset);
    let mut best = Pair {
        low: pair[0],
        high: pair[1],
        error: F::splat(simd, 0.0),
    };
    let mut striped = samples.maybe_striped(simd) & !exact;
    if !X::WHOLE {
        striped &= (bounds[1] - bounds[0]).simd_gt(F::splat(simd, 1.0));
    }
    // The blocks to try in the other mode too are those that have the
    // channel's least or greatest value.
    let at_end = bounds[0].simd_eq(range[0]) | bounds[1].simd_eq(range[1]);
    let at_end = at_end & !exact;
    let mut six = M::splat(simd, false);
    if !(striped | at_end).any_true() {
        return (best, six);
    }
    if striped.any_true() {
        striped &= samples.striped::<WEIGHTED>(simd);
        if !(striped | at_end).any_true() {
            return (best, six);
        }
    }
    let samples = &samples.ready(simd);
    best.error = samples.error::<false, WEIGHTED, KEEP, false>(simd, pair).0;
    if striped.any_true() {
        let outset = [F::splat(simd, OUTSET); 2];
        let pair = start::<S, false>(simd, range, bounds, outset);
        let (error, _) = samples.error::<false, WEIGHTED, KEEP, false>(simd, pair);
        best.take(pair, striped.select(error, best.error));
    }
    if at_end.any_true() {
        let margin = F::splat(simd, MARGIN);
        let between = [range[0] + margin, range[1] - margin];
        let inside = or_least(samples.bounds::<WEIGHTED, true>(simd, between), bounds);
        let [low, high] = start::<S, true>(simd, range, inside, inset);
        let (error, _) = samples.error::<true, WEIGHTED, KEEP, false>(simd, [low, high]);
        six = at_end & error.simd_lt(best.error);
        best.put(six, &Pair { low, high, error });
    }
    (best, six)
}

/// What lies `inside` some bounds, or where nothing does, the least of the
/// block's own `bounds`, twice.
#[cfg_attr(not(debug_assertions), inline(always))]
fn or_least<S: Simd>(inside: [F<S>; 2], bounds: [F<S>; 2]) -> [F<S>; 2] {
    let none = inside[0].simd_gt(inside[1]);
    [
        none.select(bounds[0], inside[0]),
        none.select(bounds[0], inside[1]),
    ]
}

/// [`Batch::blocks`] of `samples`, `WEIGHTED` or not, with `KEEP` or not, by
/// a plan that has starts to `SEARCH` from or none: the plan, whether the
/// errors are measured, and what the blocks need.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, X: Samples<S>, const SEARCH: bool, const WEIGHTED: bool, const KEEP: bool>(
    simd: S,
    samples: X,
    (plan, measured, stage): (&Plan, bool, Stage<'_>),
) -> Fits {
    let (bounds, rule) = ruled::<S, X, WEIGHTED>(simd, &samples);
    let Rule { exact, ends, alone } = rule;
    let done = exact.to_bitmask() as u16;
    let least = match stage {
        Stage::New { exact, .. } => exact,
        Stage::Begun(_) => NEVER,
    };
    if done == u16::MAX || done.count_ones() >= least {
        // Their error is 0, and needs no measuring.
        return samples.eights::<WEIGHTED, false>(simd, ends, alone, [done, 0]);
    }
    let (best, six, left) = if SEARCH {
        searched::<S, X, WEIGHTED, KEEP>(simd, &samples, bounds, exact, (plan, stage))
    } else {
        let (best, six) = started::<S, X, WEIGHTED, KEEP>(simd, &samples, bounds, exact);
        (best, six, 0)
    };
    let pair = [
        exact.select(ends[0], best.low),
        exact.select(ends[1], best.high),
    ];
    let state = [!left, left];
    match (six.any_true(), measured) {
        (true, true) => samples.coded::<WEIGHTED, true>(simd, pair, six | alone, alone, state),
        (true, false) => samples.coded::<WEIGHTED, false>(simd, pair, six | alone, alone, state),
        (false, true) => samples.eights::<WEIGHTED, true>(simd, pair, alone, state),
        (false, false) => samples.eights::<WEIGHTED, false>(simd, pair, alone, state),
    }
}

/// The codes of eight places, three bits each, for a block with seven parts
/// between its endpoints; or none where a block is one value `alone`.
///
/// A place counts from the lower endpoint, the second: place 7 is code 0, 0
/// is 1, and `k` between them is `8 - k`. That is `-k` of three bits, and
/// where it comes to 0 or 1, the other.
#[cfg_attr(not(debug_assertions), inline(always))]
fn codes<S: Simd>(simd: S, places: u32x16<S>, alone: M<S>) -> u32x16<S> {
    let ones = u32x16::splat(simd, 0o11_111_111);
    let low = places & ones;
    let middle = (places >> 1) & ones;
    let high = (places >> 2) & ones;
    let upper = high ^ (middle | low);
    let middle = middle ^ low;
    let low = low ^ ones ^ (upper | middle);
    let codes = low | (middle << 1) | (upper << 2);
    alone.select(u32x16::splat(simd, 0), codes)
}

/// The bytes of blocks whose endpoints are `ends`, in their order, and whose
/// codes are `words`, eight to each: eight blocks, and then the rest.
#[cfg_attr(not(debug_assertions), inline(always))]
fn packed<S: Simd>(simd: S, ends: [F<S>; 2], words: [u32x16<S>; 2]) -> [[u8; 4 * LANES]; 2] {
    let byte = u32x16::splat(simd, 0xFF);
    let first = ends[0].to_int::<i32x16<S>>().bitcast::<u32x16<S>>() & byte;
    let second = ends[1].to_int::<i32x16<S>>().bitcast::<u32x16<S>>() & byte;
    let front = first | (second << 8) | (words[0] << 16);
    let back = (words[0] >> 16) | (words[1] << 8);
    let (start, rest) = front.interleave(back);
    let mut halves = [[0; 4 * LANES]; 2];
    start.bitcast::<u8x64<S>>().store_array(&mut halves[0]);
    rest.bitcast::<u8x64<S>>().store_array(&mut halves[1]);
    halves
}
