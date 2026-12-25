//! The quick fit: sixteen blocks at a time, a block a lane, each to the best
//! of the four modes of one subset.
//!
//! What a lane comes to never depends on another, and nothing here is fused
//! or approximate, so a block comes out the same whatever lies beside it and
//! at every level.
//!
//! # The fit
//!
//! 1. **The line.** The values of a block lie about a line, the first
//!    eigenvector of their covariance. The ends are the outermost values along
//!    it.
//! 2. **Least squares.** Each pixel takes the nearest index between the ends,
//!    and the ends that best fit those indices follow. A plan does this once or
//!    more.
//! 3. **The mode.** Each mode has those ends in its own endpoints, drawn
//!    towards each other where it can't store them so far apart. With the
//!    indices held, the error of any ends is a sum of a few numbers that the
//!    pixels gave already. So all four modes are compared without another look
//!    at them.
//! 4. **The indices** are the nearest between the endpoints that are stored.
//!
//! # Numbers
//!
//! All of it is in single floats. A value is a whole number of sixteen bits,
//! and so is an endpoint, which a float holds with bits to spare. Values are
//! taken from their block's mean, so that the sums of their squares are as
//! exact as the block is flat.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, mask32x16, u32x16};

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

/// How much of the fit is made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How far each end of the line is drawn in, as a part of its length.
    pub(crate) inset: f32,
    /// How many times least squares is made, each from the ends of the last.
    pub(crate) rounds: usize,
    /// How many times the covariance is squared for its first eigenvector.
    pub(crate) squared: usize,
}

impl Plan {
    /// Two rounds of least squares. A third gains a hundredth of a decibel.
    pub(crate) const FASTEST: Self = Self {
        inset: 0.01,
        rounds: 2,
        squared: 3,
    };
}

/// The values of sixteen blocks, and what an error in each counts for.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Batch {
    /// By channel, pixel and block.
    pub(crate) values: [[[f32; LANES]; 16]; 3],
    /// What a squared error in each counts for, read where they are
    /// `weighted`. Zero or more, and finite.
    pub(crate) weights: [[[f32; LANES]; 16]; 3],
    /// Whether any weight is not 1.
    pub(crate) weighted: bool,
}

impl Batch {
    /// Sixteen blocks of 0.
    pub(crate) const fn new() -> Self {
        Self {
            values: [[[0.0; LANES]; 16]; 3],
            weights: [[[1.0; LANES]; 16]; 3],
            weighted: false,
        }
    }

    /// Each block fitted by `plan`, in the format that is `SIGNED` or not, with
    /// its error where it is `measured`.
    #[inline(never)]
    pub(crate) fn blocks<S: Simd, const SIGNED: bool>(
        &self,
        simd: S,
        plan: &Plan,
        measured: bool,
        fits: &mut Fits,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                if self.weighted {
                    fitted::<S, SIGNED, true>(simd, self, plan, measured, fits);
                } else {
                    fitted::<S, SIGNED, false>(simd, self, plan, measured, fits);
                }
            },
        );
    }
}

/// The blocks of a batch: each block's four words, the lowest first.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Fits {
    pub(crate) words: [[u32; LANES]; 4],
    /// Each block's squared error, as the decoder has it, every value of the
    /// pixels that count alike: the sum of its high halves and of its low ones,
    /// where the fit was asked for it.
    pub(crate) errors: [[u32; LANES]; 2],
}

impl Fits {
    pub(crate) const fn new() -> Self {
        Self {
            words: [[0; LANES]; 4],
            errors: [[0; LANES]; 2],
        }
    }

    /// The block of `lane`.
    pub(crate) fn block(&self, lane: usize) -> [u8; 16] {
        let mut block = [0; 16];
        for (bytes, words) in block.as_chunks_mut::<4>().0.iter_mut().zip(&self.words) {
            *bytes = words[lane].to_le_bytes();
        }
        block
    }

    /// The error of `lane`'s.
    pub(crate) fn error(&self, lane: usize) -> u64 {
        let [high, low] = self.errors;
        (u64::from(high[lane]) << 16) + u64::from(low[lane])
    }
}

type F<S> = f32x16<S>;
type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;

/// A number for each channel.
type Color<S> = [F<S>; 3];

/// 1.5 times 2^23: a float of that size has a unit for its last bit. A number
/// under 2^22 added to it is rounded to a whole one, of two as near the even,
/// and the sum's low bits are that number's.
const ROUND: f32 = 12_582_912.0;

/// The modes, the finest endpoints first: the block's first bits, the bits of
/// an endpoint, and those of the difference, or none.
const MODES: [(u32, u32, Option<u32>); 4] = [
    (15, 16, Some(4)),
    (11, 12, Some(8)),
    (7, 11, Some(9)),
    (3, 10, None),
];

/// `x`, a whole number, in the low bits of a word.
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole<S: Simd>(simd: S, x: F<S>) -> U<S> {
    (x + F::splat(simd, ROUND)).bitcast()
}

/// `x` rounded to a whole number, of two as near the even.
#[cfg_attr(not(debug_assertions), inline(always))]
fn rounded<S: Simd>(simd: S, x: F<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    (x + unit) - unit
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn dot<S: Simd>(a: &Color<S>, b: &Color<S>) -> F<S> {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The first eigenvector of the covariance whose sums are `m`: the squares of
/// red, green and blue, and red by green, red by blue and green by blue.
#[cfg_attr(not(debug_assertions), inline(always))]
fn axis<S: Simd>(simd: S, mut m: [F<S>; 6], squared: usize) -> Color<S> {
    let least = F::splat(simd, f32::MIN_POSITIVE);
    for _ in 0..squared {
        let size = F::splat(simd, 1.0) / (m[0] + m[1] + m[2]).max(least);
        let [rr, gg, bb] = [m[0] * size, m[1] * size, m[2] * size];
        let [rg, rb, gb] = [m[3] * size, m[4] * size, m[5] * size];
        m = [
            rr * rr + (rg * rg + rb * rb),
            gg * gg + (rg * rg + gb * gb),
            bb * bb + (rb * rb + gb * gb),
            rg * (rr + gg) + rb * gb,
            rb * (rr + bb) + rg * gb,
            gb * (gg + bb) + rg * rb,
        ];
    }
    // The longest column of what is by now nearly one vector by itself.
    let [rr, gg, bb, rg, rb, gb] = m;
    let green = gg.simd_gt(rr);
    let blue = bb.simd_gt(rr.max(gg));
    [
        blue.select(rb, green.select(rg, rr)),
        blue.select(gb, green.select(gg, rg)),
        blue.select(bb, green.select(gb, rb)),
    ]
}

/// What the ends of a line come to by the indices of the pixels.
///
/// Where every value counts alike the channels share all but the last, and
/// only the first of each three is kept.
#[derive(Clone, Copy)]
struct Sums<S: Simd> {
    /// The weights.
    count: Color<S>,
    /// How far along the line each pixel's index is, as a part of the way, and
    /// that squared, by the weights.
    far: Color<S>,
    square: Color<S>,
    /// Each channel's values by how far they are.
    by: Color<S>,
}

impl<S: Simd> Sums<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S, count: &Color<S>) -> Self {
        let zero = [F::splat(simd, 0.0); 3];
        Self {
            count: *count,
            far: zero,
            square: zero,
            by: zero,
        }
    }

    /// Adds a pixel of `color`, whose errors count by `weight`, that has the
    /// index `index`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add<const WEIGHTED: bool>(
        &mut self,
        simd: S,
        index: F<S>,
        color: &Color<S>,
        weight: &Color<S>,
    ) {
        // A whole number of 64ths.
        let far = rounded(simd, index * F::splat(simd, 64.0 / 15.0));
        let far = far * F::splat(simd, 1.0 / 64.0);
        if WEIGHTED {
            for channel in 0..3 {
                let by = far * weight[channel];
                self.far[channel] += by;
                self.square[channel] += far * by;
                self.by[channel] += by * color[channel];
            }
        } else {
            self.far[0] += far;
            self.square[0] += far * far;
            for channel in 0..3 {
                self.by[channel] += far * color[channel];
            }
        }
    }

    /// What a channel's values by how far they are, are multiplied by to be its
    /// two ends.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn factors(&self, simd: S, channel: usize) -> [F<S>; 2] {
        let (count, far) = (self.count[channel], self.far[channel]);
        let det = count * self.square[channel] - far * far;
        // Where every pixel has the same index both ends are the mean.
        let least = count * count * F::splat(simd, 1e-5);
        let over = det.simd_gt(least).select(
            F::splat(simd, 1.0) / det.max(F::splat(simd, f32::MIN_POSITIVE)),
            F::splat(simd, 0.0),
        );
        [-(far * over), (count - far) * over]
    }

    /// The ends that fit best, from the mean.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ends<const WEIGHTED: bool>(&self, simd: S) -> [Color<S>; 2] {
        let shared = self.factors(simd, 0);
        let mut ends = [[F::splat(simd, 0.0); 3]; 2];
        for channel in 0..3 {
            let [first, second] = if WEIGHTED && channel > 0 {
                self.factors(simd, channel)
            } else {
                shared
            };
            ends[0][channel] = self.by[channel] * first;
            ends[1][channel] = self.by[channel] * second;
        }
        ends
    }

    /// The error of `ends`, from the mean, less the block's own about it.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn error<const WEIGHTED: bool>(&self, simd: S, ends: &[Color<S>; 2]) -> F<S> {
        let two = F::splat(simd, 2.0);
        let mut error = F::splat(simd, 0.0);
        for channel in 0..3 {
            let own = if WEIGHTED { channel } else { 0 };
            let (a, d) = (ends[0][channel], ends[1][channel] - ends[0][channel]);
            // The sum of (a + h d - v)^2, where the values' sum is 0.
            error += a * (self.count[own] * a + two * (self.far[own] * d))
                + d * (self.square[own] * d - two * self.by[channel]);
        }
        error
    }
}

/// A mode's endpoints: as they are stored, and what they decode to, from the
/// block's mean.
#[derive(Clone, Copy)]
struct Stored<S: Simd> {
    ends: [Color<S>; 2],
    decoded: [Color<S>; 2],
}

/// The quick fit of `batch` by `plan`, in the format that is `SIGNED` or not,
/// with each block's error where it is `measured`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    measured: bool,
    fits: &mut Fits,
) {
    let pixels = Pixels::<S, WEIGHTED>::of(simd, batch);
    let mut sums = pixels.along(simd, plan);
    let mut ends = sums.ends::<WEIGHTED>(simd);
    for _ in 1..plan.rounds {
        sums = pixels.placed(simd, &Line::new::<WEIGHTED>(simd, &ends));
        ends = sums.ends::<WEIGHTED>(simd);
    }

    // The mode whose endpoints come nearest.
    let mean = &pixels.mean;
    let mut best = stored::<S, SIGNED, WEIGHTED>(simd, &sums, &ends, mean, MODES[0]);
    let mut error = sums.error::<WEIGHTED>(simd, &best.decoded);
    let mut number = U::splat(simd, MODES[0].0);
    let mut mask = U::splat(simd, 0xF);
    for mode in &MODES[1..] {
        let other = stored::<S, SIGNED, WEIGHTED>(simd, &sums, &ends, mean, *mode);
        let others = sums.error::<WEIGHTED>(simd, &other.decoded);
        let better = others.simd_lt(error);
        error = better.select(others, error);
        number = better.select(U::splat(simd, mode.0), number);
        mask = better.select(U::splat(simd, (1 << mode.2.unwrap_or(10)) - 1), mask);
        for end in 0..2 {
            best.ends[end] = picked(better, &other.ends[end], &best.ends[end]);
            best.decoded[end] = picked(better, &other.decoded[end], &best.decoded[end]);
        }
    }

    // The nearest indices, from the end by which the first pixel's is of the
    // lower half.
    let line = Line::new::<WEIGHTED>(simd, &best.decoded);
    let first = pixels.index(simd, &line, 0);
    let turned = first.simd_gt(F::splat(simd, 7.5));
    let top = F::splat(simd, 15.0);
    let [low, high] = best.ends;
    let ends = [picked(turned, &high, &low), picked(turned, &low, &high)];
    let exact = Exact::<S, SIGNED>::new(simd, number, &ends);
    let mut words = [U::splat(simd, 0); 2];
    let mut errors = [U::splat(simd, 0); 2];
    for pixel in 0..16 {
        let index = pixels.index(simd, &line, pixel);
        let index = turned.select(top - index, index);
        let bits = whole(simd, index) & U::splat(simd, 15);
        words[pixel / 8] |= bits << (4 * (pixel as u32 % 8));
        if measured {
            let mut all = [U::splat(simd, 0); 2];
            exact.add(simd, index, &batch_color(simd, batch, pixel), &mut all);
            if WEIGHTED {
                // A pixel that doesn't count has no error.
                let [r, g, b] = pixels.weight(simd, pixel);
                let counts = (r + g + b).simd_gt(F::splat(simd, 0.0));
                let none = U::splat(simd, 0);
                all = [counts.select(all[0], none), counts.select(all[1], none)];
            }
            errors[0] += all[0];
            errors[1] += all[1];
        }
    }
    if measured {
        errors[0].store_array(&mut fits.errors[0]);
        errors[1].store_array(&mut fits.errors[1]);
    }
    packed(simd, number, mask, &ends, words, fits);
}

/// The values of `pixel`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn batch_color<S: Simd>(simd: S, batch: &Batch, pixel: usize) -> Color<S> {
    [
        F::load_array_ref(simd, &batch.values[0][pixel]),
        F::load_array_ref(simd, &batch.values[1][pixel]),
        F::load_array_ref(simd, &batch.values[2][pixel]),
    ]
}

/// The pixels of a batch, from each block's mean.
#[derive(Clone, Copy)]
struct Pixels<'a, S: Simd, const WEIGHTED: bool> {
    batch: &'a Batch,
    mean: Color<S>,
    /// The weights of each channel, or the first's for all.
    count: Color<S>,
}

impl<'a, S: Simd, const WEIGHTED: bool> Pixels<'a, S, WEIGHTED> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, batch: &'a Batch) -> Self {
        let zero = F::splat(simd, 0.0);
        let mut mean = [zero; 3];
        let mut count = [F::splat(simd, 16.0); 3];
        for channel in 0..3 {
            let mut sum = zero;
            if WEIGHTED {
                count[channel] = zero;
            }
            for pixel in 0..16 {
                let value = F::load_array_ref(simd, &batch.values[channel][pixel]);
                if WEIGHTED {
                    let weight = F::load_array_ref(simd, &batch.weights[channel][pixel]);
                    count[channel] += weight;
                    sum += weight * value;
                } else {
                    sum += value;
                }
            }
            mean[channel] = if WEIGHTED {
                sum / count[channel].max(F::splat(simd, f32::MIN_POSITIVE))
            } else {
                sum * F::splat(simd, 1.0 / 16.0)
            };
        }
        Self { batch, mean, count }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn color(&self, simd: S, pixel: usize) -> Color<S> {
        let [r, g, b] = batch_color(simd, self.batch, pixel);
        [r - self.mean[0], g - self.mean[1], b - self.mean[2]]
    }

    /// The values of `pixel`, where they are weighted by `root`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn evened(&self, simd: S, root: &Color<S>, pixel: usize) -> Color<S> {
        let [r, g, b] = self.color(simd, pixel);
        if WEIGHTED {
            [r * root[0], g * root[1], b * root[2]]
        } else {
            [r, g, b]
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn weight(&self, simd: S, pixel: usize) -> Color<S> {
        if !WEIGHTED {
            return [F::splat(simd, 1.0); 3];
        }
        [
            F::load_array_ref(simd, &self.batch.weights[0][pixel]),
            F::load_array_ref(simd, &self.batch.weights[1][pixel]),
            F::load_array_ref(simd, &self.batch.weights[2][pixel]),
        ]
    }

    /// The sums by the indices between the outermost values along the line
    /// that the block lies about.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn along(&self, simd: S, plan: &Plan) -> Sums<S> {
        let zero = F::splat(simd, 0.0);
        // Where an error counts for more in one channel than in another, the
        // line has to follow the first more closely: by the root of what each
        // counts for in all, which makes them alike.
        let root = if WEIGHTED {
            let [r, g, b] = self.count;
            [r.sqrt(), g.sqrt(), b.sqrt()]
        } else {
            self.count
        };
        let mut squares = [zero; 6];
        for pixel in 0..16 {
            let [r, g, b] = self.evened(simd, &root, pixel);
            let [x, y, z] = if WEIGHTED {
                let [a, b2, c] = self.weight(simd, pixel);
                let own = a + b2 + c;
                [r * own, g * own, b * own]
            } else {
                [r, g, b]
            };
            let products = [r * x, g * y, b * z, r * y, r * z, g * z];
            for (sum, product) in squares.iter_mut().zip(products) {
                *sum += product;
            }
        }
        let axis = axis(simd, squares, plan.squared);

        let mut along = [zero; 16];
        let (mut low, mut high) = (F::splat(simd, f32::MAX), F::splat(simd, f32::MIN));
        for (pixel, along) in along.iter_mut().enumerate() {
            *along = dot(&axis, &self.evened(simd, &root, pixel));
            if WEIGHTED {
                // A pixel that doesn't count is no end of the line.
                let [r, g, b] = self.weight(simd, pixel);
                let counts = (r + g + b).simd_gt(zero);
                low = counts.select(low.min(*along), low);
                high = counts.select(high.max(*along), high);
            } else {
                low = low.min(*along);
                high = high.max(*along);
            }
        }
        let length = high - low;
        let inset = length * F::splat(simd, plan.inset);
        let scale = per_index(simd, length - (inset + inset));
        let from = low + inset;
        let mut sums = Sums::new(simd, &self.count);
        for (pixel, along) in along.iter().enumerate() {
            let index = index(simd, (*along - from) * scale);
            let weight = self.weight(simd, pixel);
            sums.add::<WEIGHTED>(simd, index, &self.color(simd, pixel), &weight);
        }
        sums
    }

    /// The sums by the nearest indices between the ends of `line`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn placed(&self, simd: S, line: &Line<S>) -> Sums<S> {
        let mut sums = Sums::new(simd, &self.count);
        for pixel in 0..16 {
            let index = self.index(simd, line, pixel);
            let weight = self.weight(simd, pixel);
            sums.add::<WEIGHTED>(simd, index, &self.color(simd, pixel), &weight);
        }
        sums
    }

    /// The nearest index for `pixel` between the ends of `line`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn index(&self, simd: S, line: &Line<S>, pixel: usize) -> F<S> {
        let color = self.color(simd, pixel);
        if WEIGHTED {
            // The weights are the pixel's own, and so is how long the line is.
            let weight = self.weight(simd, pixel);
            let mut far = F::splat(simd, 0.0);
            let mut length = far;
            for channel in 0..3 {
                let by = weight[channel] * line.by[channel];
                far += by * (color[channel] - line.start[channel]);
                length += by * line.by[channel];
            }
            index(simd, far * per_index(simd, length))
        } else {
            index(simd, dot(&line.by, &color) - line.from)
        }
    }
}

/// `better`'s channels where it is set, and `other`'s elsewhere.
#[cfg_attr(not(debug_assertions), inline(always))]
fn picked<S: Simd>(which: M<S>, better: &Color<S>, other: &Color<S>) -> Color<S> {
    [
        which.select(better[0], other[0]),
        which.select(better[1], other[1]),
        which.select(better[2], other[2]),
    ]
}

/// What a way along a line is multiplied by to be in indices, where the whole
/// is `length`; 0 where there is none.
#[cfg_attr(not(debug_assertions), inline(always))]
fn per_index<S: Simd>(simd: S, length: F<S>) -> F<S> {
    let least = F::splat(simd, f32::MIN_POSITIVE);
    let scale = F::splat(simd, 15.0) / length.max(least);
    length.simd_gt(least).select(scale, F::splat(simd, 0.0))
}

/// The index nearest to `x`, from 0 to 15.
#[cfg_attr(not(debug_assertions), inline(always))]
fn index<S: Simd>(simd: S, x: F<S>) -> F<S> {
    let x = x.max(F::splat(simd, 0.0)).min(F::splat(simd, 15.0));
    rounded(simd, x)
}

/// A line between two ends, by which a pixel has its index.
#[derive(Clone, Copy)]
struct Line<S: Simd> {
    /// From the first end to the second; and, where every value counts alike,
    /// what a color is multiplied by to be in indices, `from` too many.
    by: Color<S>,
    from: F<S>,
    start: Color<S>,
}

impl<S: Simd> Line<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new<const WEIGHTED: bool>(simd: S, ends: &[Color<S>; 2]) -> Self {
        let way = [
            ends[1][0] - ends[0][0],
            ends[1][1] - ends[0][1],
            ends[1][2] - ends[0][2],
        ];
        let start = ends[0];
        if WEIGHTED {
            let from = F::splat(simd, 0.0);
            return Self {
                by: way,
                from,
                start,
            };
        }
        let scale = per_index(simd, dot(&way, &way));
        let by = [way[0] * scale, way[1] * scale, way[2] * scale];
        Self {
            by,
            from: dot(&by, &start),
            start,
        }
    }
}

/// What the endpoints stored decode to, step for step as the decoder has it.
#[derive(Clone, Copy)]
struct Exact<S: Simd, const SIGNED: bool> {
    /// The first endpoint of each channel in 64ths and a half more, and how
    /// far the second is from it.
    first: Color<S>,
    way: Color<S>,
}

impl<S: Simd, const SIGNED: bool> Exact<S, SIGNED> {
    /// The endpoints `ends` of the modes whose first bits are `number`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S, number: U<S>, ends: &[Color<S>; 2]) -> Self {
        let mut wide = *ends;
        for mode in &MODES[1..] {
            let own = number.simd_eq(U::splat(simd, mode.0));
            for end in 0..2 {
                for channel in 0..3 {
                    let whole = unquantized::<S, SIGNED>(simd, ends[end][channel], mode.1);
                    wide[end][channel] = own.select(whole, wide[end][channel]);
                }
            }
        }
        let (half, unit) = (F::splat(simd, 32.0), F::splat(simd, 64.0));
        let [r, g, b] = wide[0];
        Self {
            first: [r * unit + half, g * unit + half, b * unit + half],
            way: [
                wide[1][0] - wide[0][0],
                wide[1][1] - wide[0][1],
                wide[1][2] - wide[0][2],
            ],
        }
    }

    /// Adds to `errors` the squared error of a pixel of `values` that has the
    /// index `index`: its high half to the first, and its low to the second.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(&self, simd: S, index: F<S>, values: &Color<S>, errors: &mut [U<S>; 2]) {
        let level = rounded(simd, index * F::splat(simd, 64.0 / 15.0));
        for channel in 0..3 {
            let between = self.first[channel] + level * self.way[channel];
            let between = (between * F::splat(simd, 1.0 / 64.0)).floor();
            let decoded = if SIGNED {
                (between * F::splat(simd, 31.0 / 32.0)).trunc()
            } else {
                (between * F::splat(simd, 31.0 / 64.0)).floor()
            };
            let apart = (decoded - values[channel]).abs();
            let apart = whole(simd, apart) & U::splat(simd, 0xFFFF);
            // Under 2^32.
            let square = apart * apart;
            errors[0] += square >> 16;
            errors[1] += square & U::splat(simd, 0xFFFF);
        }
    }
}

/// The endpoints of `mode` nearest to `ends`, from the mean `mean`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stored<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    sums: &Sums<S>,
    ends: &[Color<S>; 2],
    mean: &Color<S>,
    (_, bits, difference): (u32, u32, Option<u32>),
) -> Stored<S> {
    let mut stored = Stored {
        ends: *ends,
        decoded: *ends,
    };
    for channel in 0..3 {
        let mut pair = [
            quantized::<S, SIGNED>(simd, ends[0][channel] + mean[channel], bits),
            quantized::<S, SIGNED>(simd, ends[1][channel] + mean[channel], bits),
        ];
        if let Some(difference) = difference {
            // Never the least there is, which has no opposite: the ends may
            // have to change places.
            let most = F::splat(simd, ((1u32 << (difference - 1)) - 1) as f32);
            let apart = pair[1] - pair[0];
            let near = apart.max(-most).min(most);
            // What is too much is taken from both ends, as the indices have
            // it: the least squares' answer for ends so far apart.
            let own = if WEIGHTED { channel } else { 0 };
            let part = if WEIGHTED {
                sums.far[own] / sums.count[own].max(F::splat(simd, f32::MIN_POSITIVE))
            } else {
                sums.far[own] * F::splat(simd, 1.0 / 16.0)
            };
            let from = rounded(simd, (apart - near) * part);
            pair[0] += from;
            pair[1] = pair[0] + near;
        }
        for end in 0..2 {
            stored.ends[end][channel] = pair[end];
            stored.decoded[end][channel] =
                decoded::<S, SIGNED>(simd, pair[end], bits) - mean[channel];
        }
    }
    stored
}

/// The endpoint of `bits` bits nearest to what decodes to `value`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn quantized<S: Simd, const SIGNED: bool>(simd: S, value: F<S>, bits: u32) -> F<S> {
    let (scale, top) = if SIGNED {
        (32.0 / 31.0, ((1u32 << (bits - 1)) - 1) as f32)
    } else {
        (64.0 / 31.0, ((1u32 << bits) - 1) as f32)
    };
    let step = 1.0 / (1u32 << (16 - bits)) as f32;
    let size = if SIGNED { value.abs() } else { value };
    // To the middle of what decodes to it, and in steps.
    let steps = (size + F::splat(simd, 0.5)) * F::splat(simd, scale * step);
    let end = if bits == 16 {
        rounded(simd, steps)
    } else {
        // An endpoint stands for the middle of its step.
        steps.floor()
    };
    let end = end.max(F::splat(simd, 0.0)).min(F::splat(simd, top));
    if SIGNED { end.copysign(value) } else { end }
}

/// What `end`, an endpoint of `bits` bits, is once it has sixteen.
#[cfg_attr(not(debug_assertions), inline(always))]
fn unquantized<S: Simd, const SIGNED: bool>(simd: S, end: F<S>, bits: u32) -> F<S> {
    if bits == 16 {
        return end;
    }
    let (top, most) = if SIGNED {
        (((1u32 << (bits - 1)) - 1) as f32, 32_767.0)
    } else {
        (((1u32 << bits) - 1) as f32, 65_535.0)
    };
    let size = if SIGNED { end.abs() } else { end };
    let step = (1u32 << (16 - bits)) as f32;
    let middle = size * F::splat(simd, step) + F::splat(simd, 0.5 * step);
    let middle = size
        .simd_ge(F::splat(simd, top))
        .select(F::splat(simd, most), middle);
    let wide = size
        .simd_gt(F::splat(simd, 0.0))
        .select(middle, F::splat(simd, 0.0));
    if SIGNED { wide.copysign(end) } else { wide }
}

/// The middle of what `end`, an endpoint of `bits` bits, decodes to.
#[cfg_attr(not(debug_assertions), inline(always))]
fn decoded<S: Simd, const SIGNED: bool>(simd: S, end: F<S>, bits: u32) -> F<S> {
    let wide = unquantized::<S, SIGNED>(simd, end, bits);
    let half = F::splat(simd, 0.5);
    if SIGNED {
        let size = wide.abs() * F::splat(simd, 31.0 / 32.0) - half;
        wide.simd_eq(F::splat(simd, 0.0))
            .select(wide, size.copysign(wide))
    } else {
        wide * F::splat(simd, 31.0 / 64.0) - half
    }
}

/// Writes the blocks of the modes whose first bits are `number`: the
/// endpoints `ends`, of which the second is stored in the bits of `mask`, and
/// the indices, four bits each, in `indices`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn packed<S: Simd>(
    simd: S,
    number: U<S>,
    mask: U<S>,
    ends: &[Color<S>; 2],
    indices: [U<S>; 2],
    fits: &mut Fits,
) {
    let ten = U::splat(simd, 0x3FF);
    // Mode 3 stores the second endpoint, and the others how far it is from
    // the first.
    let plain = number.simd_eq(U::splat(simd, 3));
    let mut first = [U::splat(simd, 0); 3];
    let mut second = first;
    for channel in 0..3 {
        let (a, b) = (ends[0][channel], ends[1][channel]);
        let other = plain.select(whole(simd, b), whole(simd, b - a));
        let a = whole(simd, a) & U::splat(simd, 0xFFFF);
        first[channel] = a & ten;
        // The first endpoint's bits from the eleventh up follow the second's,
        // the highest first: of ten bits those fill the places the second
        // leaves, and what is past them is its sign.
        let mut high = U::splat(simd, 0);
        for bit in 0..6 {
            high |= ((a >> (10 + bit)) & U::splat(simd, 1)) << (9 - bit);
        }
        second[channel] = (other & mask) | (high & (mask ^ ten));
    }
    let [r, g, b] = first;
    let [s, t, u] = second;
    let [low, up] = indices;
    let words = [
        number | (r << 5) | (g << 15) | (b << 25),
        (b >> 7) | (s << 3) | (t << 13) | (u << 23),
        // The first index has three bits.
        (u >> 9) | ((low & U::splat(simd, 7)) << 1) | (low & U::splat(simd, 0xFFFF_FFF0)),
        up,
    ];
    for (to, words) in fits.words.iter_mut().zip(words) {
        words.store_array(to);
    }
}
