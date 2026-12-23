//! Values as the bytes they are: how the search reads sources of 8 bits.
//!
//! A vector of bytes holds a row of all sixteen blocks, four pixels to a
//! block's 32-bit lane. The loops take it as 16-bit numbers in two halves,
//! its first and third pixels and its second and fourth, so that nothing
//! crosses a lane. Everything a loop finds is a whole number, and exact.
//!
//! Signed values are held 127 over what they are, so that both kinds count up
//! from 0: to 255, or to 254 signed.

use fearless_simd::prelude::*;
use fearless_simd::{i16x32, i32x16, mask16x32, u8x64, u16x32, u32x16};

use super::{BARRED, Batch, F, Fits, How, LANES, M, Plan, Samples, Stage, Sums};
use super::{codes, fitted, packed, parts};
use crate::pixels::Pixels;
use crate::rgtc::encode::read::{self, Slot};
use crate::rgtc::encode::values::{Source, Values};

/// Sixteen blocks' values as bytes, aligned as the widest vectors are, and
/// first in the struct, so that no vector of them straddles two lines of the
/// cache.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub(crate) struct ByteBatch {
    /// The blocks' four rows, one block's four pixels after another's.
    pub(in crate::rgtc::encode) rows: [[u8; 4 * LANES]; 4],
    /// For each of those, 255 where it counts, and 0 where not.
    pub(in crate::rgtc::encode) counts: [[u8; 4 * LANES]; 4],
    /// Whether any doesn't count.
    pub(in crate::rgtc::encode) weighted: bool,
    source: Source,
}

impl ByteBatch {
    /// What is added to a value of `source` for its byte here.
    const fn bias(source: Source) -> i32 {
        if source.signed() { 127 } else { 0 }
    }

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

impl Batch for ByteBatch {
    fn new(source: Source) -> Self {
        debug_assert!(source.whole());
        Self {
            rows: [[0; 4 * LANES]; 4],
            counts: [[255; 4 * LANES]; 4],
            weighted: false,
            source,
        }
    }

    fn put(&mut self, blocks: impl IntoIterator<Item = Values>) {
        let bias = Self::bias(self.source);
        let mut count = 0;
        self.weighted = false;
        for (lane, block) in blocks.into_iter().take(LANES).enumerate() {
            debug_assert_eq!(block.source(), self.source);
            for pixel in 0..16 {
                debug_assert!(block.weight(pixel) <= 1, "a value counts or not");
                let at = 4 * lane + pixel % 4;
                let counts = block.weight(pixel) != 0;
                self.rows[pixel / 4][at] = (block.steps(pixel) as i32 + bias) as u8;
                self.counts[pixel / 4][at] = if counts { 255 } else { 0 };
                self.weighted |= !counts;
            }
            count = lane + 1;
        }
        self.fill(count);
    }

    fn fill(&mut self, count: usize) {
        for rows in self.rows.iter_mut().chain(&mut self.counts) {
            let (blocks, _) = rows.as_chunks_mut::<4>();
            let first = blocks[0];
            blocks[count..].fill(first);
        }
    }

    #[inline(always)]
    fn take(&mut self, to: usize, other: &Self, lane: usize) {
        for row in 0..4 {
            self.rows[row][4 * to..][..4].copy_from_slice(&other.rows[row][4 * lane..][..4]);
        }
        // Every value here counts until told otherwise.
        if other.weighted {
            for row in 0..4 {
                let counts = &other.counts[row][4 * lane..][..4];
                self.counts[row][4 * to..][..4].copy_from_slice(counts);
            }
        }
        self.weighted |= other.weighted;
    }

    fn clear(&mut self) {
        if self.weighted {
            self.counts = [[255; 4 * LANES]; 4];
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
        read::bytes(simd, pixels, slots, at, batches);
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

/// Two 16-bit numbers for each block.
type I<S> = i16x32<S>;

/// The blocks' values in halves of their rows, as the loops take them.
#[derive(Clone, Copy)]
struct Lanes<'a, S: Simd> {
    batch: &'a ByteBatch,
    /// Each row's first and third pixels, and then its second and fourth;
    /// only once [`Samples::ready`] has read them.
    halves: [I<S>; 8],
    /// How far each of those is from the channel's least or greatest,
    /// whichever is nearer.
    fixed: [I<S>; 8],
    /// The greatest value, 255, or 254 signed. The least is 0.
    top: i16,
}

/// Each of `x`, whole numbers from 0 to 65,535, as both of a block's 16-bit
/// numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn both<S: Simd>(x: F<S>) -> I<S> {
    let x = x.to_int::<u32x16<S>>();
    (x | (x << 16)).bitcast()
}

/// `mask`'s blocks, as both of a block's 16-bit numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn both_of<S: Simd>(simd: S, mask: M<S>) -> mask16x32<S> {
    let ones = mask.select(i32x16::splat(simd, -1), i32x16::splat(simd, 0));
    ones.bitcast::<I<S>>().simd_lt(I::splat(simd, 0))
}

/// The sum of each block's two 16-bit numbers, as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn added<S: Simd>(x: I<S>) -> F<S> {
    F::float_from(x.pairwise_widening_add())
}

/// A place is found by a multiplication, of how far a value is over the lower
/// endpoint by the parts to a step, which are held in this many bits after
/// the point: the most that keep the product, and the half that rounds it,
/// under 65,536.
///
/// So few bits put a value within a 64th of a part of half way between two
/// places at either of them, which costs next to nothing. Every other value
/// gets the nearest.
const PLACES: u32 = 13;

/// What [`place`] multiplies by, for endpoints `span` steps apart with `parts`
/// between them; 0 for equal ones, which are one place.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn factor<S: Simd>(simd: S, parts: F<S>, span: F<S>) -> u16x32<S> {
    let one = F::splat(simd, 1.0);
    let whole = F::splat(simd, (1 << PLACES) as f32) * parts * span.min(one);
    let factor = whole / span.max(one) + F::splat(simd, 0.5);
    both(factor).bitcast()
}

/// The place of each value `over` the lower endpoint, which is no further than
/// the other.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn place<S: Simd>(simd: S, over: I<S>, factor: u16x32<S>) -> I<S> {
    let half = u16x32::splat(simd, 1 << (PLACES - 1));
    ((over.bitcast::<u16x32<S>>() * factor + half) >> PLACES).bitcast()
}

/// The words of eight three-bit numbers that `rows` make, each row's in two
/// halves as [`Lanes::halves`] has them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn gathered<S: Simd>(simd: S, rows: &[[I<S>; 2]; 4]) -> [u32x16<S>; 2] {
    let mut words = [u32x16::splat(simd, 0); 2];
    for (y, [even, odd]) in rows.iter().enumerate() {
        // Two pixels of three bits in each 16, and then four in twelve.
        let pairs = (*even | (*odd << 3)).bitcast::<u32x16<S>>();
        let four = (pairs | (pairs >> 10)) & u32x16::splat(simd, 0xFFF);
        words[y / 2] |= four << (12 * (y % 2) as u32);
    }
    words
}

impl<'a, S: Simd> Lanes<'a, S> {
    /// The lanes of `batch`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, batch: &'a ByteBatch) -> Self {
        Self {
            batch,
            halves: [I::splat(simd, 0); 8],
            fixed: [I::splat(simd, 0); 8],
            top: if batch.source.signed() { 254 } else { 255 },
        }
    }

    /// The first and third pixels of `row`, and the second and fourth.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn split(&self, simd: S, row: usize) -> [I<S>; 2] {
        halves(u8x64::load_array_ref(simd, &self.batch.rows[row]))
    }

    /// Which of [`Lanes::split`]'s count.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn counts(&self, simd: S, row: usize) -> [mask16x32<S>; 2] {
        let [even, odd] = halves(u8x64::load_array_ref(simd, &self.batch.counts[row]));
        let zero = I::splat(simd, 0);
        [even.simd_gt(zero), odd.simd_gt(zero)]
    }

    /// The endpoints as their bytes are stored.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn stored(&self, simd: S, ends: [F<S>; 2]) -> [F<S>; 2] {
        let bias = F::splat(simd, ByteBatch::bias(self.batch.source) as f32);
        [ends[0] - bias, ends[1] - bias]
    }

    /// The errors `sums`, of squares of `parts` of a step, on the scale of
    /// the values' source, on which a step is 35.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scaled(simd: S, sums: i32x16<S>, six: M<S>) -> [u64; LANES] {
        let seventh = i32x16::splat(simd, 5 * 5);
        let fifth = i32x16::splat(simd, 7 * 7);
        let scaled = sums * six.select(fifth, seventh);
        let mut errors = [0; LANES];
        for (error, &scaled) in errors.iter_mut().zip(scaled.as_array()) {
            *error = scaled as u64;
        }
        errors
    }
}

/// The first and third bytes of each four of `row`, and the second and fourth.
#[cfg_attr(not(debug_assertions), inline(always))]
fn halves<S: Simd>(row: u8x64<S>) -> [I<S>; 2] {
    let pairs = row.bitcast::<u16x32<S>>();
    let odd = pairs >> 8;
    let even = pairs ^ (odd << 8);
    [even.bitcast(), odd.bitcast()]
}

impl<S: Simd> Samples<S> for Lanes<'_, S> {
    const WHOLE: bool = true;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ready(mut self, simd: S) -> Self {
        let top = I::splat(simd, self.top);
        for row in 0..4 {
            let [even, odd] = self.split(simd, row);
            self.halves[2 * row] = even;
            self.halves[2 * row + 1] = odd;
            self.fixed[2 * row] = even.min(top - even);
            self.fixed[2 * row + 1] = odd.min(top - odd);
        }
        self
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn range(&self) -> [F<S>; 2] {
        let simd = self.halves[0].token();
        [F::splat(simd, 0.0), F::splat(simd, f32::from(self.top))]
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn maybe_striped(&self, simd: S) -> M<S> {
        let zero = u32x16::splat(simd, 0);
        let first = u8x64::load_array_ref(simd, &self.batch.rows[0]);
        let last = u8x64::load_array_ref(simd, &self.batch.rows[3]);
        let down = (first ^ last).bitcast::<u32x16<S>>();
        uneven(first).simd_eq(zero) | down.simd_eq(zero)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn striped<const WEIGHTED: bool>(&self, simd: S) -> M<S> {
        let zero = u32x16::splat(simd, 0);
        let first = u8x64::load_array_ref(simd, &self.batch.rows[0]);
        let (mut across, mut down) = (zero, zero);
        for row in &self.batch.rows {
            let x = u8x64::load_array_ref(simd, row);
            across |= uneven(x);
            down |= (x ^ first).bitcast::<u32x16<S>>();
        }
        let mut striped = across.simd_eq(zero) | down.simd_eq(zero);
        if WEIGHTED {
            let mut out = u8x64::splat(simd, 0);
            for counts in &self.batch.counts {
                out |= !u8x64::load_array_ref(simd, counts);
            }
            striped &= out.bitcast::<u32x16<S>>().simd_eq(zero);
        }
        striped
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn bounds<const WEIGHTED: bool, const INSIDE: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
    ) -> [F<S>; 2] {
        let zero = u8x64::splat(simd, 0);
        let full = u8x64::splat(simd, 255);
        let (low, high) = (four(low), four(high));
        let (mut least, mut most) = (full, zero);
        for row in 0..4 {
            let x = u8x64::load_array_ref(simd, &self.batch.rows[row]);
            let (mut under, mut over) = (x, x);
            if WEIGHTED {
                let counts = u8x64::load_array_ref(simd, &self.batch.counts[row]);
                under |= !counts;
                over &= counts;
            }
            if INSIDE {
                let inside = x.simd_gt(low) & x.simd_lt(high);
                under = inside.select(under, full);
                over = inside.select(over, zero);
            }
            least = least.min(under);
            most = most.max(over);
        }
        // Across each block's four columns.
        least = least.min(along(least, 16));
        least = least.min(along(least, 8));
        most = most.max(along(most, 16));
        most = most.max(along(most, 8));
        let byte = u32x16::splat(simd, 0xFF);
        [
            F::float_from(least.bitcast::<u32x16<S>>() & byte),
            F::float_from(most.bitcast::<u32x16<S>>() & byte),
        ]
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn error<const SIX: bool, const WEIGHTED: bool, const KEEP: bool, const SUMS: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
    ) -> (F<S>, Sums<S>) {
        let zero = I::splat(simd, 0);
        let one = I::splat(simd, 1);
        let count = parts::<SIX>();
        let span = high - low;
        let factor = factor(simd, F::splat(simd, count), span);
        let parts = I::splat(simd, count as i16);
        let (low, span) = (both(low), both(span));
        let mut error = i32x16::splat(simd, 0);
        let mut lost = zero;
        let [mut n, mut sum_k, mut sum_kk, mut sum_v, mut sum_kv] = [zero; 5];
        for half in 0..8 {
            let v = self.halves[half] - low;
            let k = place(simd, v.max(zero).min(span), factor);
            // How far the value lies from its place, in parts of a step.
            let mut apart = v * parts - k * span;
            let mut counts = mask16x32::splat(simd, true);
            if WEIGHTED {
                counts = self.counts(simd, half / 2)[half % 2];
                apart = counts.select(apart, zero);
            }
            if SIX {
                // The channel's least and greatest, where they are nearer.
                let fixed = self.fixed[half] * parts;
                let between = apart.abs();
                if SUMS {
                    counts &= fixed.simd_ge(between);
                }
                apart = between.min(fixed);
            }
            if KEEP {
                let kept = self.fixed[half].simd_eq(zero);
                lost |= kept.select(apart, zero);
            }
            error += apart.pairwise_dot_product(apart);
            if SUMS {
                let (mut k, mut v) = (k, v);
                if WEIGHTED || SIX {
                    k = counts.select(k, zero);
                    v = counts.select(v, zero);
                    n += counts.select(one, zero);
                }
                sum_k += k;
                sum_kk += k * k;
                sum_v += v;
                sum_kv += k * v;
            }
        }
        let mut error = F::float_from(error) * F::splat(simd, 1.0 / (count * count));
        if KEEP {
            let lost = lost.bitcast::<i32x16<S>>().simd_eq(i32x16::splat(simd, 0));
            error = lost.select(error, F::splat(simd, BARRED));
        }
        let mut sums = Sums::none(simd);
        if SUMS {
            sums.n = if WEIGHTED || SIX {
                added(n)
            } else {
                F::splat(simd, 16.0)
            };
            sums.k = added(sum_k);
            sums.kk = added(sum_kk);
            sums.v = added(sum_v);
            sums.kv = added(sum_kv);
        }
        (error, sums)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn eights<const WEIGHTED: bool, const MEASURED: bool>(
        &self,
        simd: S,
        [low, high]: [F<S>; 2],
        alone: M<S>,
        [done, begun]: [u16; 2],
    ) -> Fits {
        let zero = I::splat(simd, 0);
        let seven = I::splat(simd, 7);
        let span = high - low;
        let factor = factor(simd, F::splat(simd, 7.0), span);
        let (under, over, across) = (four(low), four(high), both(span));
        let base = both(low);
        let mut rows = [[zero; 2]; 4];
        let mut error = i32x16::splat(simd, 0);
        for (row, places) in rows.iter_mut().enumerate() {
            let x = u8x64::load_array_ref(simd, &self.batch.rows[row]);
            let held = halves(x.max(under).min(over) - under);
            let k = [place(simd, held[0], factor), place(simd, held[1], factor)];
            *places = k;
            if MEASURED {
                let own = halves(x);
                let mut counts = [mask16x32::splat(simd, true); 2];
                if WEIGHTED {
                    counts = self.counts(simd, row);
                }
                for half in 0..2 {
                    let mut apart = (own[half] - base) * seven - k[half] * across;
                    if WEIGHTED {
                        apart = counts[half].select(apart, zero);
                    }
                    error += apart.pairwise_dot_product(apart);
                }
            }
        }
        let [front, back] = gathered(simd, &rows);
        let words = [codes(simd, front, alone), codes(simd, back, alone)];
        Fits {
            halves: packed(simd, self.stored(simd, [high, low]), words),
            errors: if MEASURED {
                Self::scaled(simd, error, M::splat(simd, false))
            } else {
                [0; LANES]
            },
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
        let zero = I::splat(simd, 0);
        let one = I::splat(simd, 1);
        let count = six.select(F::splat(simd, 5.0), F::splat(simd, 7.0));
        let span = high - low;
        let factor = factor(simd, count, span);
        let (parts, base, across) = (both(count), both(low), both(span));
        let top = I::splat(simd, self.top);
        let has_fixed = both_of(simd, six & !alone);
        let (up, single) = (both_of(simd, six), both_of(simd, alone));
        let mut rows = [[zero; 2]; 4];
        let mut error = i32x16::splat(simd, 0);
        for (row, coded) in rows.iter_mut().enumerate() {
            let own = self.split(simd, row);
            let mut counts = [mask16x32::splat(simd, true); 2];
            if WEIGHTED {
                counts = self.counts(simd, row);
            }
            for half in 0..2 {
                let x = own[half];
                let v = x - base;
                let k = place(simd, v.max(zero).min(across), factor);
                let mut apart = (v * parts - k * across).abs();
                let (under, over) = (x * parts, (top - x) * parts);
                // A place from the first endpoint: the first is code 0, the
                // last 1, and those between follow.
                let place = up.select(k, parts - k);
                let mut code = place + one;
                code = place.simd_eq(zero).select(zero, code);
                code = place.simd_eq(parts).select(one, code);
                let least = has_fixed & under.simd_lt(apart) & under.simd_le(over);
                let most = has_fixed & over.simd_lt(apart) & over.simd_lt(under);
                code = least.select(I::splat(simd, 6), code);
                code = most.select(I::splat(simd, 7), code);
                coded[half] = single.select(zero, code);
                if MEASURED {
                    apart = least.select(under, apart);
                    apart = most.select(over, apart);
                    if WEIGHTED {
                        apart = counts[half].select(apart, zero);
                    }
                    error += apart.pairwise_dot_product(apart);
                }
            }
        }
        let ends = [six.select(low, high), six.select(high, low)];
        Fits {
            halves: packed(simd, self.stored(simd, ends), gathered(simd, &rows)),
            errors: if MEASURED {
                Self::scaled(simd, error, six)
            } else {
                [0; LANES]
            },
            six: six.to_bitmask() as u16,
            done,
            begun,
        }
    }
}

/// Each block's four bytes of `x` moved `by` bits towards its first.
#[cfg_attr(not(debug_assertions), inline(always))]
fn along<S: Simd>(x: u8x64<S>, by: u32) -> u8x64<S> {
    (x.bitcast::<u32x16<S>>() >> by).bitcast()
}

/// 0 for each block whose four bytes of `x` are one value.
#[cfg_attr(not(debug_assertions), inline(always))]
fn uneven<S: Simd>(x: u8x64<S>) -> u32x16<S> {
    // The last has none after it, and is dropped.
    (x ^ along(x, 8)).bitcast::<u32x16<S>>() << 8
}

/// Each of `x`, whole numbers of a byte, as all four of a block's bytes in a
/// row.
#[cfg_attr(not(debug_assertions), inline(always))]
fn four<S: Simd>(x: F<S>) -> u8x64<S> {
    let x = x.to_int::<u32x16<S>>();
    let x = x | (x << 8);
    (x | (x << 16)).bitcast()
}
