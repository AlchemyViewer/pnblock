//! The fits: sixteen blocks of one channel at a time, a block a lane, to a
//! [`Plan`] of how much is tried.
//!
//! Values are counted in steps of an endpoint, as floats, so that sources of
//! 8 and of 16 bits, signed or not, run the same code. What a lane comes to
//! never depends on another, and nothing here is fused or approximate, so a
//! block comes out the same whatever lies beside it and at every level.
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
//!    of the way between them, and rounded.
//! 2. **Least squares.** Each value takes the nearest place between a
//!    start's endpoints, and the endpoints that best fit those places,
//!    rounded, are tried too.
//! 3. **Neighbours.** Rounding to whole steps moves the values between the
//!    endpoints off the block's own by more than least squares knows, so
//!    the pairs a step away from the best so far are tried last.
//!
//! Every pair tried is judged by its squared error with each value given
//! the nearest of the block's eight. [`Mode::Six`](crate::rgtc::block::Mode)
//! is searched as well where a block comes near the channel's least or
//! greatest value, which it has beside its endpoints, and where a block's
//! values lie within a step, where fifths may fall better than sevenths.
//!
//! # How near the best
//!
//! Measured against [the best block there is](super::exhaustive) on the maps
//! of 17 materials: roughness, occlusion, metalness and opacity of 8 bits,
//! displacement of 16, and both channels of normals at 8 and 16. In the
//! mean PSNR of each kind of map, [`Plan::DEFAULT`] loses 0.12 to 0.24 dB,
//! [`Plan::FAST`] 0.3 to 0.5, [`Plan::FASTER`] 0.8 to 0.9 and
//! [`Plan::FASTEST`] 1.3 to 2.4.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, f32x16, i32x16, mask32x16, u32x16};

use super::values::{Source, Values};

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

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
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How far each start draws in the least and the greatest value, as
    /// parts of the way between them.
    starts: &'static [[f32; 2]],
    /// The steps from the best pair to the neighbours tried.
    around: &'static [[f32; 2]],
}

impl Plan {
    /// One start, taken as it is, in the mode with six values between the
    /// endpoints.
    pub(crate) const FASTEST: Self = Self {
        starts: &[],
        around: &[],
    };
    /// One start, and least squares from it.
    pub(crate) const FASTER: Self = Self {
        starts: &[[INSET, INSET]],
        around: &[],
    };
    /// All that [`Plan::FASTER`] tries, and the four neighbours that move
    /// one endpoint.
    pub(crate) const FAST: Self = Self {
        starts: Self::FASTER.starts,
        around: BESIDE.split_at(4).0,
    };
    /// Four starts, least squares from each, and all eight neighbours.
    pub(crate) const DEFAULT: Self = Self {
        starts: &[[0.0, 0.0], [0.08, 0.0], [0.0, 0.08], [0.08, 0.08]],
        around: &BESIDE,
    };
}

/// How far a single start is drawn in at each end.
const INSET: f32 = 1.0 / 32.0;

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

/// Sixteen blocks' values, ready for lanes: aligned as the widest vectors
/// are, since every pair tried reads all of them.
#[derive(Clone, Debug)]
#[repr(align(64))]
pub(crate) struct Batch {
    /// For each pixel, every block's value in steps of an endpoint.
    steps: [[f32; LANES]; 16],
    /// For each pixel, every block's weight.
    weights: [[f32; LANES]; 16],
    /// Whether any weight is not 1.
    weighted: bool,
    source: Source,
}

impl Batch {
    /// The values of up to sixteen `blocks` of one source, the first
    /// standing in for those there are too few of.
    pub(crate) fn of(blocks: &[Values]) -> Self {
        let block = |lane: usize| blocks.get(lane).unwrap_or(&blocks[0]);
        debug_assert!(blocks.iter().all(|one| one.source() == blocks[0].source()));
        let steps =
            core::array::from_fn(|pixel| core::array::from_fn(|lane| block(lane).steps(pixel)));
        let weights = core::array::from_fn(|pixel| {
            core::array::from_fn(|lane| f32::from(block(lane).weight(pixel)))
        });
        Self {
            steps,
            weights,
            weighted: blocks
                .iter()
                .any(|block| (0..16).any(|pixel| block.weight(pixel) != 1)),
            source: blocks[0].source(),
        }
    }
}

/// The eight bytes of each block of `batch`, fitted to `plan`. With `keep`,
/// every value that counts and is the channel's least or greatest decodes to
/// exactly that.
///
/// A value that doesn't count takes the nearest of what the others gave the
/// block, but where those are all one value: then every code is 0.
pub(crate) fn fit(level: Level, batch: &Batch, plan: &Plan, keep: bool) -> [[u8; 8]; LANES] {
    dispatch!(level, simd => match (batch.weighted, keep) {
        (false, false) => fitted::<_, false, false>(simd, batch, plan),
        (false, true) => fitted::<_, false, true>(simd, batch, plan),
        (true, false) => fitted::<_, true, false>(simd, batch, plan),
        (true, true) => fitted::<_, true, true>(simd, batch, plan),
    })
}

type F<S> = f32x16<S>;
type M<S> = mask32x16<S>;

/// The blocks' values in lanes, and the channel's range.
struct Lanes<'a, S: Simd> {
    batch: &'a Batch,
    /// How far each value is from the channel's least or greatest,
    /// whichever is nearer.
    fixed: [F<S>; 16],
    least: F<S>,
    most: F<S>,
}

/// A pair of endpoints a lane, and its error.
#[derive(Clone, Copy)]
struct Pair<S: Simd> {
    low: F<S>,
    high: F<S>,
    error: F<S>,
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

impl<'a, S: Simd> Lanes<'a, S> {
    /// The lanes of `batch`; where `searched`, all that a search reads.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, batch: &'a Batch, searched: bool) -> Self {
        let [least, most] = batch.source.scale().ends;
        let mut lanes = Self {
            batch,
            fixed: [F::splat(simd, 0.0); 16],
            least: F::splat(simd, least as f32),
            most: F::splat(simd, most as f32),
        };
        if searched {
            for pixel in 0..16 {
                let x = lanes.x(simd, pixel);
                lanes.fixed[pixel] = (x - lanes.least).min(lanes.most - x);
            }
        }
        lanes
    }

    /// The value of `pixel` in each block.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn x(&self, simd: S, pixel: usize) -> F<S> {
        F::load_array_ref(simd, &self.batch.steps[pixel])
    }

    /// The weight of `pixel` in each block.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn w(&self, simd: S, pixel: usize) -> F<S> {
        F::load_array_ref(simd, &self.batch.weights[pixel])
    }

    /// The least and the greatest value that counts of those over `low` and
    /// under `high`, or infinity and its negative where none is.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn bounds<const WEIGHTED: bool, const INSIDE: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
    ) -> [F<S>; 2] {
        let far = F::splat(simd, f32::INFINITY);
        let zero = F::splat(simd, 0.0);
        let (mut least, mut most) = (far, -far);
        for pixel in 0..16 {
            let x = self.x(simd, pixel);
            let (mut under, mut over) = (x, x);
            if WEIGHTED {
                let counts = self.w(simd, pixel).simd_gt(zero);
                under = counts.select(under, far);
                over = counts.select(over, -far);
            }
            if INSIDE {
                let inside = x.simd_gt(low) & x.simd_lt(high);
                under = inside.select(under, far);
                over = inside.select(over, -far);
            }
            least = least.min(under);
            most = most.max(over);
        }
        [least, most]
    }

    /// `low` and `high` brought within the channel's range, and to a pair
    /// the mode can have: any but equal ones, or with `SIX` those too.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn proper<const SIX: bool>(&self, simd: S, low: F<S>, high: F<S>) -> [F<S>; 2] {
        let apart = F::splat(simd, if SIX { 0.0 } else { 1.0 });
        let low = low.max(self.least).min(self.most - apart);
        [low, high.max(low + apart).min(self.most)]
    }

    /// The start that draws in the values' own `low` and `high` by `inset`
    /// parts of the way between them.
    ///
    /// Where both would round to one number, they are taken outwards
    /// instead, but not for a value that is nearer a whole step than to
    /// anything between two.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn start<const SIX: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        inset: [F<S>; 2],
    ) -> [F<S>; 2] {
        let span = high - low;
        let first = round(simd, low + span * inset[0]);
        let last = round(simd, high - span * inset[1]);
        let near = F::splat(simd, 1.0 / 14.0);
        let one = first.simd_ge(last);
        let first = one.select((low + near).floor(), first);
        let last = one.select((high - near).ceil(), last);
        self.proper::<SIX>(simd, first, last)
    }

    /// The error between `low` and `high`, each value given the nearest of
    /// the block's, and with `SUMS` what least squares needs of it.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn error<const SIX: bool, const WEIGHTED: bool, const KEEP: bool, const SUMS: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
    ) -> (F<S>, Sums<S>) {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let parts = F::splat(simd, parts::<SIX>());
        let span = high - low;
        let step = span.max(one) / parts;
        let scale = parts / span.max(one);
        // Equal endpoints are one place.
        let last = if SIX { span.min(one) * parts } else { parts };
        let mut error = zero;
        let mut sums = Sums {
            n: zero,
            k: zero,
            kk: zero,
            v: zero,
            kv: zero,
        };
        for pixel in 0..16 {
            let x = self.x(simd, pixel);
            // Where the value lies, and the place it takes, in parts of the
            // way from `low` to `high`.
            let v = (x - low) * scale;
            let k = round(simd, v.max(zero).min(last));
            let mut apart = v - k;
            let mut w = if WEIGHTED { self.w(simd, pixel) } else { one };
            if SIX {
                // The channel's least and greatest, where they are nearer.
                let fixed = self.fixed[pixel] * scale;
                let between = apart.abs();
                if SUMS {
                    w = fixed.simd_lt(between).select(zero, w);
                }
                apart = between.min(fixed);
            }
            let mut squared = apart * apart;
            if KEEP {
                let kept = self.fixed[pixel].simd_eq(zero);
                let lost = kept & squared.simd_gt(F::splat(simd, 1e-6));
                squared = lost.select(F::splat(simd, BARRED), squared);
            }
            if WEIGHTED {
                squared *= self.w(simd, pixel);
            }
            error += squared;
            if SUMS {
                let (mut k, mut v) = (k, v);
                let mut kk = k * k;
                let mut kv = k * v;
                if WEIGHTED || SIX {
                    kk *= w;
                    kv *= w;
                    k *= w;
                    v *= w;
                    sums.n += w;
                }
                sums.k += k;
                sums.kk += kk;
                sums.v += v;
                sums.kv += kv;
            }
        }
        if SUMS && !(WEIGHTED || SIX) {
            sums.n = F::splat(simd, 16.0);
        }
        (error * (step * step), sums)
    }

    /// The endpoints that best fit the places behind `sums`, which the
    /// pair `low` and `high` gave, rounded; or that pair where every value
    /// has one place.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn solved<const SIX: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        sums: &Sums<S>,
    ) -> [F<S>; 2] {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let parts = F::splat(simd, parts::<SIX>());
        let step = (high - low).max(one) / parts;
        let divisor = sums.n * sums.kk - sums.k * sums.k;
        let one_place = divisor.simd_le(zero);
        let share = step / one_place.select(one, divisor);
        let first = (sums.kk * sums.v - sums.k * sums.kv) * share;
        let each = (sums.n * sums.kv - sums.k * sums.v) * share;
        let last = first + each * parts;
        let first = one_place.select(low, round(simd, first + low));
        let last = one_place.select(high, round(simd, last + low));
        self.proper::<SIX>(simd, first, last)
    }

    /// The best pair `plan` finds for the blocks whose values lie between
    /// `low` and `high`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn search<const SIX: bool, const WEIGHTED: bool, const KEEP: bool>(
        &self,
        simd: S,
        bounds: [F<S>; 2],
        plan: &Plan,
    ) -> Pair<S> {
        let mut best = Pair {
            low: bounds[0],
            high: bounds[1],
            error: F::splat(simd, f32::INFINITY),
        };
        for &[a, b] in plan.starts {
            let inset = [F::splat(simd, a), F::splat(simd, b)];
            let pair = self.start::<SIX>(simd, bounds, inset);
            let (error, sums) = self.error::<SIX, WEIGHTED, KEEP, true>(simd, pair);
            best.take(pair, error);
            let pair = self.solved::<SIX>(simd, pair, &sums);
            let (error, _) = self.error::<SIX, WEIGHTED, KEEP, false>(simd, pair);
            best.take(pair, error);
        }
        let Pair { low, high, .. } = best;
        for &[a, b] in plan.around {
            let (low, high) = (low + F::splat(simd, a), high + F::splat(simd, b));
            let pair = self.proper::<SIX>(simd, low, high);
            let (error, _) = self.error::<SIX, WEIGHTED, KEEP, false>(simd, pair);
            best.take(pair, error);
        }
        best
    }

    /// Each block's bytes between `low` and `high`, equal only where a
    /// block is one value `alone`, and otherwise in the mode with seven
    /// parts between them.
    ///
    /// The places are gathered three bits each into two words a block, and
    /// made codes there, eight at a time.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn eights(&self, simd: S, [low, high]: [F<S>; 2], alone: M<S>) -> [[u8; 8]; LANES] {
        // What `ROUND`'s own bits come to in a word of eight places.
        const UNITS: u32 = {
            let (mut units, mut place) = (0_u32, 0);
            while place < 8 {
                units = (units << 3).wrapping_add(ROUND.to_bits());
                place += 1;
            }
            units
        };
        let zero = F::splat(simd, 0.0);
        let parts = F::splat(simd, 7.0);
        let unit = F::splat(simd, ROUND);
        let scale = parts / (high - low).max(F::splat(simd, 1.0));
        let mut words = [u32x16::splat(simd, 0); 2];
        for pixel in (0..16).rev() {
            let v = (self.x(simd, pixel) - low) * scale;
            let k = v.max(zero).min(parts) + unit;
            let word = &mut words[pixel / 8];
            *word = (*word << 3) + k.bitcast::<u32x16<S>>();
        }
        let ones = u32x16::splat(simd, 0o11_111_111);
        for word in &mut words {
            // A place counts from the lower endpoint, the second: place 7 is
            // code 0, 0 is 1, and `k` between them is `8 - k`. That is `-k`
            // of three bits, and where it comes to 0 or 1, the other.
            let places = *word - u32x16::splat(simd, UNITS);
            let low = places & ones;
            let middle = (places >> 1) & ones;
            let high = (places >> 2) & ones;
            let upper = high ^ (middle | low);
            let middle = middle ^ low;
            let low = low ^ ones ^ (upper | middle);
            let codes = low | (middle << 1) | (upper << 2);
            *word = alone.select(u32x16::splat(simd, 0), codes);
        }
        Self::packed(simd, [high, low], words)
    }

    /// The bytes of blocks whose endpoints are `ends`, in their order, and
    /// whose codes are `words`, eight to each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn packed(simd: S, ends: [F<S>; 2], words: [u32x16<S>; 2]) -> [[u8; 8]; LANES] {
        let byte = u32x16::splat(simd, 0xFF);
        let first = ends[0].to_int::<i32x16<S>>().bitcast::<u32x16<S>>() & byte;
        let second = ends[1].to_int::<i32x16<S>>().bitcast::<u32x16<S>>() & byte;
        let front = first | (second << 8) | (words[0] << 16);
        let back = (words[0] >> 16) | (words[1] << 8);
        let (front, back) = (front.as_array(), back.as_array());
        core::array::from_fn(|lane| {
            (u64::from(back[lane]) << 32 | u64::from(front[lane])).to_le_bytes()
        })
    }

    /// Each block's bytes between `low` and `high`, in the mode with the
    /// channel's least and greatest where `six`. A block of one value
    /// `alone` has code 0 throughout, as [`Lanes::eights`] gives it, and
    /// every other block not `six` comes out as it does there.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn coded(&self, simd: S, [low, high]: [F<S>; 2], six: M<S>, alone: M<S>) -> [[u8; 8]; LANES] {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let parts = six.select(F::splat(simd, 5.0), F::splat(simd, 7.0));
        let span = high - low;
        let scale = parts / span.max(one);
        let last = span.min(one) * parts;
        let mut words = [u32x16::splat(simd, 0); 2];
        for pixel in (0..16).rev() {
            let x = self.x(simd, pixel);
            let v = (x - low) * scale;
            let k = round(simd, v.max(zero).min(last));
            let between = (v - k).abs();
            let under = (x - self.least) * scale;
            let over = (self.most - x) * scale;
            // A place from the first endpoint: the first is code 0, the
            // last 1, and those between follow.
            let place = six.select(k, parts - k);
            let mut code = place + one;
            code = place.simd_eq(zero).select(zero, code);
            code = place.simd_eq(parts).select(one, code);
            let least = six & under.simd_lt(between) & under.simd_le(over);
            let most = six & over.simd_lt(between) & over.simd_lt(under);
            code = least.select(F::splat(simd, 6.0), code);
            code = most.select(F::splat(simd, 7.0), code);
            code = alone.select(zero, code);
            let word = &mut words[pixel / 8];
            *word = (*word << 3) | code.to_int::<u32x16<S>>();
        }
        let ends = [six.select(low, high), six.select(high, low)];
        Self::packed(simd, ends, words)
    }
}

impl<S: Simd> Pair<S> {
    /// Takes `pair` in the lanes where its `error` is less.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn take(&mut self, pair: [F<S>; 2], error: F<S>) {
        let less = error.simd_lt(self.error);
        self.low = less.select(pair[0], self.low);
        self.high = less.select(pair[1], self.high);
        self.error = less.select(error, self.error);
    }
}

/// [`fit`] at one level.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const WEIGHTED: bool, const KEEP: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
) -> [[u8; 8]; LANES] {
    let lanes = Lanes::of(simd, batch, !plan.starts.is_empty());
    let zero = F::splat(simd, 0.0);
    let one = F::splat(simd, 1.0);
    let bounds = lanes.bounds::<WEIGHTED, false>(simd, [zero; 2]);
    // Where nothing counts, any block will do.
    let none = bounds[0].simd_gt(bounds[1]);
    let bounds = [none.select(zero, bounds[0]), none.select(zero, bounds[1])];
    let span = bounds[1] - bounds[0];

    // Whole numbers at most seven steps apart are exact by rule: a value
    // alone as both endpoints, two neighbours as one each, and the rest
    // between endpoints seven steps apart.
    let seven = F::splat(simd, 7.0);
    let whole = matches!(batch.source, Source::Unorm8 | Source::Snorm8);
    let ruled = if whole { span.simd_le(seven) } else { none };
    let width = span.simd_le(one).select(span, seven);
    let low = bounds[0].min(lanes.most - width);
    let rule = [low, low + width];
    let alone = ruled & span.simd_le(zero);
    if ruled.all_true() {
        return lanes.eights(simd, rule, alone);
    }

    let margin = F::splat(simd, MARGIN);
    let (mut best, six) = if plan.starts.is_empty() {
        let inset = F::splat(simd, INSET);
        let mut insets = [inset; 2];
        if KEEP {
            insets[0] = bounds[0].simd_eq(lanes.least).select(zero, inset);
            insets[1] = bounds[1].simd_eq(lanes.most).select(zero, inset);
        }
        let pair = lanes.start::<false>(simd, bounds, insets);
        let best = Pair {
            low: pair[0],
            high: pair[1],
            error: zero,
        };
        (best, alone)
    } else {
        let mut best = lanes.search::<false, WEIGHTED, KEEP>(simd, bounds, plan);
        let range = [lanes.least + margin, lanes.most - margin];
        let near = bounds[0].simd_le(range[0]) | bounds[1].simd_ge(range[1]) | span.simd_le(one);
        let near = near & !ruled;
        let mut six = alone;
        if near.any_true() {
            let inside = lanes.bounds::<WEIGHTED, true>(simd, range);
            let none = inside[0].simd_gt(inside[1]);
            let inside = [
                none.select(bounds[0], inside[0]),
                none.select(bounds[0], inside[1]),
            ];
            let other = lanes.search::<true, WEIGHTED, KEEP>(simd, inside, plan);
            let less = near & other.error.simd_lt(best.error);
            best.low = less.select(other.low, best.low);
            best.high = less.select(other.high, best.high);
            six |= less;
        }
        (best, six)
    };
    best.low = ruled.select(rule[0], best.low);
    best.high = ruled.select(rule[1], best.high);
    let six = six & !ruled;
    let pair = [best.low, best.high];
    if six.any_true() {
        lanes.coded(simd, pair, six | alone, alone)
    } else {
        lanes.eights(simd, pair, alone)
    }
}
