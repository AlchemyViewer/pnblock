//! Values as floats, in steps of an endpoint: how the search reads sources of
//! 16 bits, whose values fall between an endpoint's steps.

use fearless_simd::prelude::*;
use fearless_simd::{i32x16, i64x8, u32x16};

use super::{BARRED, Batch, F, Fits, How, LANES, M, Plan, ROUND, Samples, Stage, Sums};
use super::{codes, fitted, packed, parts, round};
use crate::pixels::Pixels;
use crate::rgtc::encode::read::{self, Slot};
use crate::rgtc::encode::values::{Source, Values};

/// Sixteen blocks' values as floats, aligned as the widest vectors are, and
/// first in the struct, since every pair tried reads all of them.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub(crate) struct FloatBatch {
    /// For each pixel, every block's value in steps of an endpoint.
    pub(in crate::rgtc::encode) steps: [[f32; LANES]; 16],
    /// For each pixel, every block's weight.
    pub(in crate::rgtc::encode) weights: [[f32; LANES]; 16],
    /// Whether any weight is not 1.
    pub(in crate::rgtc::encode) weighted: bool,
    source: Source,
}

impl FloatBatch {
    /// [`Batch::blocks`] by a plan that searches, or by one that doesn't:
    /// each its own function, as the search needs far more of the stack.
    #[inline(never)]
    fn fits<S: Simd, const SEARCH: bool>(
        &self,
        simd: S,
        plan: &Plan,
        how: How,
        stage: Stage<'_>,
    ) -> Fits {
        simd.vectorize(
            #[inline(always)]
            || {
                let lanes = Lanes::of(simd, self);
                let (keep, how) = (how.keep, (plan, how.measured, stage));
                match (self.weighted, keep) {
                    (false, false) => fitted::<S, _, SEARCH, false, false>(simd, lanes, how),
                    (false, true) => fitted::<S, _, SEARCH, false, true>(simd, lanes, how),
                    (true, false) => fitted::<S, _, SEARCH, true, false>(simd, lanes, how),
                    (true, true) => fitted::<S, _, SEARCH, true, true>(simd, lanes, how),
                }
            },
        )
    }
}

impl Batch for FloatBatch {
    fn new(source: Source) -> Self {
        debug_assert!(!source.whole());
        Self {
            steps: [[0.0; LANES]; 16],
            weights: [[1.0; LANES]; 16],
            weighted: false,
            source,
        }
    }

    fn put(&mut self, blocks: impl IntoIterator<Item = Values>) {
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

    fn fill(&mut self, count: usize) {
        for lane in count..LANES {
            for pixel in 0..16 {
                self.steps[pixel][lane] = self.steps[pixel][0];
                self.weights[pixel][lane] = self.weights[pixel][0];
            }
        }
    }

    #[inline(always)]
    fn take(&mut self, to: usize, other: &Self, lane: usize) {
        for pixel in 0..16 {
            self.steps[pixel][to] = other.steps[pixel][lane];
        }
        // Every value here counts as one until told otherwise.
        if other.weighted {
            for pixel in 0..16 {
                self.weights[pixel][to] = other.weights[pixel][lane];
            }
        }
        self.weighted |= other.weighted;
    }

    fn clear(&mut self) {
        if self.weighted {
            self.weights = [[1.0; LANES]; 16];
            self.weighted = false;
        }
    }

    #[inline(always)]
    fn read<S: Simd, const CHANNELS: usize>(
        simd: S,
        pixels: &Pixels<'_>,
        slots: &[Slot; CHANNELS],
        at: [usize; 2],
        batches: &mut [Self; CHANNELS],
    ) {
        read::floats(simd, pixels, slots, at, batches);
    }

    #[inline(always)]
    fn blocks<S: Simd>(&self, simd: S, plan: &Plan, how: How, stage: Stage<'_>) -> Fits {
        if plan.starts.is_empty() {
            self.fits::<S, false>(simd, plan, how, stage)
        } else {
            self.fits::<S, true>(simd, plan, how, stage)
        }
    }
}

/// The blocks' values in lanes, and the channel's range.
#[derive(Clone, Copy)]
struct Lanes<'a, S: Simd> {
    batch: &'a FloatBatch,
    /// How far each value is from the channel's least or greatest,
    /// whichever is nearer.
    fixed: [F<S>; 16],
    least: F<S>,
    most: F<S>,
}

impl<'a, S: Simd> Lanes<'a, S> {
    /// The lanes of `batch`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, batch: &'a FloatBatch) -> Self {
        let [least, most] = batch.source.scale().ends;
        Self {
            batch,
            fixed: [F::splat(simd, 0.0); 16],
            least: F::splat(simd, least as f32),
            most: F::splat(simd, most as f32),
        }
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

    /// The blocks where `pixel` counts.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn counts<const WEIGHTED: bool>(&self, simd: S, pixel: usize) -> M<S> {
        if WEIGHTED {
            self.w(simd, pixel).simd_gt(F::splat(simd, 0.0))
        } else {
            M::splat(simd, true)
        }
    }
}

impl<S: Simd> Samples<S> for Lanes<'_, S> {
    const WHOLE: bool = false;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ready(mut self, simd: S) -> Self {
        for pixel in 0..16 {
            let x = self.x(simd, pixel);
            self.fixed[pixel] = (x - self.least).min(self.most - x);
        }
        self
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn range(&self) -> [F<S>; 2] {
        [self.least, self.most]
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn maybe_striped(&self, simd: S) -> M<S> {
        let first = self.x(simd, 0);
        first.simd_eq(self.x(simd, 3)) | first.simd_eq(self.x(simd, 12))
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn striped<const WEIGHTED: bool>(&self, simd: S) -> M<S> {
        let mut across = self.counts::<WEIGHTED>(simd, 0);
        let mut down = across;
        for pixel in 1..16 {
            let x = self.x(simd, pixel);
            if pixel % 4 != 0 {
                across &= x.simd_eq(self.x(simd, pixel - 1));
            }
            if pixel >= 4 {
                down &= x.simd_eq(self.x(simd, pixel - 4));
            }
            if WEIGHTED {
                let counts = self.counts::<WEIGHTED>(simd, pixel);
                across &= counts;
                down &= counts;
            }
        }
        across | down
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn bounds<const WEIGHTED: bool, const INSIDE: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
    ) -> [F<S>; 2] {
        let far = F::splat(simd, f32::INFINITY);
        let (mut least, mut most) = (far, -far);
        for pixel in 0..16 {
            let x = self.x(simd, pixel);
            let (mut under, mut over) = (x, x);
            if WEIGHTED {
                let counts = self.counts::<WEIGHTED>(simd, pixel);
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
        let mut sums = Sums::none(simd);
        for pixel in 0..16 {
            // Where the value lies, and the place it takes, in parts of the
            // way from `low` to `high`.
            let v = (self.x(simd, pixel) - low) * scale;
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
        if SUMS {
            if !(WEIGHTED || SIX) {
                sums.n = F::splat(simd, 16.0);
            }
            sums.v *= step;
            sums.kv *= step;
        }
        (error * (step * step), sums)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn eights<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        alone: M<S>,
        [done, begun]: [u16; 2],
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
            let k = ((x - low) * scale).max(zero).min(parts) + unit;
            // The places are gathered in their words by the floats' bits.
            let word = &mut words[pixel / 8];
            *word = (*word << 3) + k.bitcast::<u32x16<S>>();
            if MEASURED {
                let value = low * parts + (k - unit) * span;
                tally.add(simd, x, value, self.counts::<WEIGHTED>(simd, pixel));
            }
        }
        for word in &mut words {
            *word = codes(simd, *word - u32x16::splat(simd, UNITS), alone);
        }
        Fits {
            halves: packed(simd, [high, low], words),
            errors: if MEASURED { tally.errors() } else { [0; LANES] },
            six: alone.to_bitmask() as u16,
            done,
            begun,
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn coded<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        six: M<S>,
        alone: M<S>,
        [done, begun]: [u16; 2],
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
                tally.add(simd, x, value, self.counts::<WEIGHTED>(simd, pixel));
            }
        }
        let ends = [six.select(low, high), six.select(high, low)];
        Fits {
            halves: packed(simd, ends, words),
            errors: if MEASURED { tally.errors() } else { [0; LANES] },
            six: six.to_bitmask() as u16,
            done,
            begun,
        }
    }
}

/// The squared errors of sixteen blocks, added up a pixel at a time in whole
/// numbers on the scale of their values' source.
struct Tally<S: Simd> {
    /// The first eight blocks' sums, and the rest's.
    sums: [i64x8<S>; 2],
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
            sums: [i64x8::splat(simd, 0); 2],
            part: six.select(i32x16::splat(simd, end / 5), i32x16::splat(simd, end / 7)),
            source,
        }
    }

    /// Adds the error of the values `x`, in steps of an endpoint, decoded to
    /// `value`, in parts of a step, in the lanes where one `counts`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(&mut self, simd: S, x: F<S>, value: F<S>, counts: M<S>) {
        let decoded = value.to_int::<i32x16<S>>() * self.part;
        // The image's own number, which rounding gives back exactly.
        let back = F::splat(simd, 1.0 / self.source.per_step());
        let own = round(simd, x * back).to_int::<i32x16<S>>();
        let own = own * i32x16::splat(simd, self.source.scale().value);
        let apart = counts.select(own - decoded, i32x16::splat(simd, 0));
        let (first, rest) = apart.widening_mul(apart);
        self.sums[0] += first;
        self.sums[1] += rest;
    }

    /// Each block's error.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn errors(&self) -> [u64; LANES] {
        let mut errors = [0; LANES];
        for (half, sums) in self.sums.iter().enumerate() {
            for (lane, &sum) in sums.as_array().iter().enumerate() {
                errors[LANES / 2 * half + lane] = sum as u64;
            }
        }
        errors
    }
}
