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
#[cfg(test)]
use fearless_simd::{Level, dispatch};
use fearless_simd::{f32x16, i32x16, i64x8, mask32x16, u32x16};

use super::values::{Source, Values};
use crate::encode::Effort;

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
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How far each start draws in the least and the greatest value, as
    /// parts of the way between them.
    starts: &'static [[f32; 2]],
    /// The steps from the best pair to the neighbours tried.
    around: &'static [[f32; 2]],
}

impl Plan {
    /// How many of a batch's blocks must be exact by rule for it to pay to
    /// gather the rest with other batches', and search them there. A search
    /// that costs little never makes up for the gathering.
    pub(crate) const fn worth_gathering(&self) -> u32 {
        match self.around.len() {
            0 => NEVER,
            1..=4 => 8,
            _ => 4,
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
    pub(super) steps: [[f32; LANES]; 16],
    /// For each pixel, every block's weight.
    pub(super) weights: [[f32; LANES]; 16],
    /// Whether any weight is not 1.
    pub(super) weighted: bool,
    pub(super) source: Source,
}

/// Sixteen blocks as fitted.
pub(crate) struct Fits {
    /// Each block's eight bytes.
    pub(crate) bytes: [[u8; 8]; LANES],
    /// Each block's squared error, on the scale of its values' source, with
    /// every value that counts counted once whatever its weight; or 0 where
    /// it was not asked for.
    pub(crate) errors: [u64; LANES],
    /// A bit a block, the lowest the first: set where it is in
    /// [`Mode::Six`](crate::rgtc::block::Mode).
    pub(crate) six: u16,
    /// A bit a block: set where the block was fitted.
    pub(crate) done: u16,
}

impl Batch {
    /// Sixteen blocks of nothing, their values to be of `source`.
    pub(crate) const fn new(source: Source) -> Self {
        Self {
            steps: [[0.0; LANES]; 16],
            weights: [[1.0; LANES]; 16],
            weighted: false,
            source,
        }
    }

    /// Puts up to sixteen `blocks` in the lanes, the first of them standing
    /// in for those there are too few of.
    pub(crate) fn put(&mut self, blocks: impl IntoIterator<Item = Values>) {
        let mut count = 0;
        self.weighted = false;
        for (lane, block) in blocks.into_iter().take(LANES).enumerate() {
            debug_assert_eq!(block.source(), self.source);
            for pixel in 0..16 {
                self.steps[pixel][lane] = block.steps(pixel);
                self.weights[pixel][lane] = f32::from(block.weight(pixel));
                self.weighted |= block.weight(pixel) != 1;
            }
            count = lane + 1;
        }
        self.fill(count);
    }

    /// Puts the first block in every lane from `count` on.
    pub(crate) fn fill(&mut self, count: usize) {
        for lane in count..LANES {
            for pixel in 0..16 {
                self.steps[pixel][lane] = self.steps[pixel][0];
                self.weights[pixel][lane] = self.weights[pixel][0];
            }
        }
    }

    /// Puts the block in `lane` of `other` in the lane `to`.
    #[inline(always)]
    pub(crate) fn take(&mut self, to: usize, other: &Self, lane: usize) {
        for pixel in 0..16 {
            self.steps[pixel][to] = other.steps[pixel][lane];
            self.weights[pixel][to] = other.weights[pixel][lane];
        }
        self.weighted |= other.weighted;
    }

    /// Up to sixteen `blocks` of one source.
    #[cfg(test)]
    pub(crate) fn of(blocks: &[Values]) -> Self {
        let mut batch = Self::new(blocks[0].source());
        batch.put(blocks.iter().copied());
        batch
    }
}

/// The eight bytes of each block of `batch`, fitted to `plan`.
#[cfg(test)]
pub(crate) fn fit(level: Level, batch: &Batch, plan: &Plan, keep: bool) -> [[u8; 8]; LANES] {
    dispatch!(level, simd => blocks(simd, batch, plan, (keep, false), NEVER)).bytes
}

/// Each block of `batch` fitted to `plan`, and with `measured`, its error.
/// With `keep`, every value that counts and is the channel's least or
/// greatest decodes to exactly that.
///
/// A value that doesn't count takes the nearest of what the others gave the
/// block, but where those are all one value: then every code is 0.
///
/// Where `least` of the blocks or more are exact by rule, those alone are
/// done, and the rest left for a batch of blocks that all need the search.
#[inline(never)]
pub(crate) fn blocks<S: Simd>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    (keep, measured): (bool, bool),
    least: u32,
) -> Fits {
    simd.vectorize(
        #[inline(always)]
        || match (batch.weighted, keep) {
            (false, false) => fitted::<_, false, false>(simd, batch, plan, measured, least),
            (false, true) => fitted::<_, false, true>(simd, batch, plan, measured, least),
            (true, false) => fitted::<_, true, false>(simd, batch, plan, measured, least),
            (true, true) => fitted::<_, true, true>(simd, batch, plan, measured, least),
        },
    )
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

    /// The least and the greatest value that counts of each block, and what
    /// the rule makes of the block.
    ///
    /// Whole numbers at most seven steps apart are exact by rule: a value
    /// alone as both endpoints, two neighbours as one each, and the rest
    /// between endpoints seven steps apart. A block of no value that counts
    /// is as one of 0.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn rule<const WEIGHTED: bool>(&self, simd: S) -> ([F<S>; 2], Rule<S>) {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let seven = F::splat(simd, 7.0);
        let bounds = self.bounds::<WEIGHTED, false>(simd, [zero; 2]);
        let none = bounds[0].simd_gt(bounds[1]);
        let bounds = [none.select(zero, bounds[0]), none.select(zero, bounds[1])];
        let span = bounds[1] - bounds[0];
        let exact = if self.batch.source.whole() {
            span.simd_le(seven)
        } else {
            none
        };
        let width = span.simd_le(one).select(span, seven);
        let low = bounds[0].min(self.most - width);
        let rule = Rule {
            exact,
            ends: [low, low + width],
            alone: exact & span.simd_le(zero),
        };
        (bounds, rule)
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

    /// Each block between `low` and `high`, equal only where a block is one
    /// value `alone`, and otherwise in the mode with seven parts between
    /// them.
    ///
    /// The places are gathered three bits each into two words a block, and
    /// made codes there, eight at a time.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn eights<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        alone: M<S>,
    ) -> Fits {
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
        let span = high - low;
        let scale = parts / span.max(F::splat(simd, 1.0));
        let mut words = [u32x16::splat(simd, 0); 2];
        let mut tally = Tally::new(simd, self.batch.source, parts);
        for pixel in (0..16).rev() {
            let x = self.x(simd, pixel);
            let over = x - low;
            let k = (over * scale).max(zero).min(parts) + unit;
            let word = &mut words[pixel / 8];
            *word = (*word << 3) + k.bitcast::<u32x16<S>>();
            if MEASURED {
                let step = (k - unit) * span;
                let mut counts = M::splat(simd, true);
                if WEIGHTED {
                    counts = self.w(simd, pixel).simd_gt(zero);
                }
                tally.add(simd, x, low * parts + step, counts);
            }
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
        Fits {
            bytes: Self::packed(simd, [high, low], words),
            errors: if MEASURED {
                tally.errors(simd)
            } else {
                [0; LANES]
            },
            six: alone.to_bitmask() as u16,
            done: u16::MAX,
        }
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

    /// Each block between `low` and `high`, in the mode with the channel's
    /// least and greatest where `six`. A block of one value `alone` has code
    /// 0 throughout, as [`Lanes::eights`] gives it, and every other block
    /// not `six` comes out as it does there.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn coded<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        six: M<S>,
        alone: M<S>,
    ) -> Fits {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let parts = six.select(F::splat(simd, 5.0), F::splat(simd, 7.0));
        let span = high - low;
        let scale = parts / span.max(one);
        let last = span.min(one) * parts;
        let mut words = [u32x16::splat(simd, 0); 2];
        let mut tally = Tally::new(simd, self.batch.source, parts);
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
            let least = six & !alone & under.simd_lt(between) & under.simd_le(over);
            let most = six & !alone & over.simd_lt(between) & over.simd_lt(under);
            code = least.select(F::splat(simd, 6.0), code);
            code = most.select(F::splat(simd, 7.0), code);
            code = alone.select(zero, code);
            let word = &mut words[pixel / 8];
            *word = (*word << 3) | code.to_int::<u32x16<S>>();
            if MEASURED {
                let mut value = low * parts + k * span;
                value = least.select(self.least * parts, value);
                value = most.select(self.most * parts, value);
                let mut counts = M::splat(simd, true);
                if WEIGHTED {
                    counts = self.w(simd, pixel).simd_gt(zero);
                }
                tally.add(simd, x, value, counts);
            }
        }
        let ends = [six.select(low, high), six.select(high, low)];
        Fits {
            bytes: Self::packed(simd, ends, words),
            errors: if MEASURED {
                tally.errors(simd)
            } else {
                [0; LANES]
            },
            six: six.to_bitmask() as u16,
            done: u16::MAX,
        }
    }
}

/// The squared errors of sixteen blocks, added up a pixel at a time in whole
/// numbers on the scale of their values' source.
struct Tally<S: Simd> {
    /// The sums where a source is of 8 bits: at most 16 times the square of
    /// 35 times 255, which an `i32` holds.
    narrow: i32x16<S>,
    /// The sums where it is of 16, the first eight blocks and the rest.
    wide: [i64x8<S>; 2],
    /// A part of an endpoint's step, on the scale.
    part: i32x16<S>,
    source: Source,
}

impl<S: Simd> Tally<S> {
    /// No error, of blocks with `parts` between their endpoints.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S, source: Source, parts: F<S>) -> Self {
        let end = source.scale().end;
        let six = parts.simd_lt(F::splat(simd, 6.0));
        Self {
            narrow: i32x16::splat(simd, 0),
            wide: [i64x8::splat(simd, 0); 2],
            part: six.select(i32x16::splat(simd, end / 5), i32x16::splat(simd, end / 7)),
            source,
        }
    }

    /// Adds the error of the values `x`, in steps of an endpoint, decoded to
    /// `value`, in parts of a step, in the lanes where one `counts`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(&mut self, simd: S, x: F<S>, value: F<S>, counts: M<S>) {
        let zero = i32x16::splat(simd, 0);
        let decoded = value.to_int::<i32x16<S>>() * self.part;
        let own = i32x16::splat(simd, self.source.scale().value);
        if self.source.whole() {
            let apart = x.to_int::<i32x16<S>>() * own - decoded;
            let apart = counts.select(apart, zero);
            self.narrow += apart * apart;
        } else {
            // The image's own number, which rounding gives back exactly.
            let back = F::splat(simd, 1.0 / self.source.per_step());
            let x = round(simd, x * back).to_int::<i32x16<S>>();
            let apart = counts.select(x * own - decoded, zero);
            let (first, rest) = apart.widening_mul(apart);
            self.wide[0] += first;
            self.wide[1] += rest;
        }
    }

    /// Each block's error.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn errors(&self, _simd: S) -> [u64; LANES] {
        if self.source.whole() {
            self.narrow.as_array().map(|error| error as u64)
        } else {
            let (first, rest) = (self.wide[0].as_array(), self.wide[1].as_array());
            core::array::from_fn(|lane| {
                let half = if lane < LANES / 2 { first } else { rest };
                half[lane % (LANES / 2)] as u64
            })
        }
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

/// [`blocks`] of a batch `WEIGHTED` or not, with `KEEP` or not.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const WEIGHTED: bool, const KEEP: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    measured: bool,
    least: u32,
) -> Fits {
    let lanes = Lanes::of(simd, batch, !plan.starts.is_empty());
    let zero = F::splat(simd, 0.0);
    let one = F::splat(simd, 1.0);
    let (bounds, rule) = lanes.rule::<WEIGHTED>(simd);
    let Rule { exact, ends, alone } = rule;
    let span = bounds[1] - bounds[0];
    let done = exact.to_bitmask() as u16;
    if done == u16::MAX || done.count_ones() >= least {
        // Their error is 0, and needs no measuring.
        return Fits {
            done,
            ..lanes.eights::<WEIGHTED, false>(simd, ends, alone)
        };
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
        let near = near & !exact;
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
    best.low = exact.select(ends[0], best.low);
    best.high = exact.select(ends[1], best.high);
    let six = six & !exact;
    let pair = [best.low, best.high];
    match (six.any_true(), measured) {
        (true, true) => lanes.coded::<WEIGHTED, true>(simd, pair, six | alone, alone),
        (true, false) => lanes.coded::<WEIGHTED, false>(simd, pair, six | alone, alone),
        (false, true) => lanes.eights::<WEIGHTED, true>(simd, pair, alone),
        (false, false) => lanes.eights::<WEIGHTED, false>(simd, pair, alone),
    }
}
