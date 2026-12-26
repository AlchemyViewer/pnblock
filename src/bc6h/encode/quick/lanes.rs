//! What the quick fits share: numbers of sixteen blocks at once, the pixels of
//! a batch and the sums they come to by their indices, and endpoints as they
//! are stored and decoded.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, mask32x16, u32x16};

use super::Batch;

pub(super) type F<S> = f32x16<S>;
pub(super) type U<S> = u32x16<S>;
pub(super) type M<S> = mask32x16<S>;

/// A number for each channel.
pub(super) type Color<S> = [F<S>; 3];

/// 1.5 times 2^23: a float of that size has a unit for its last bit. A number
/// under 2^22 added to it is rounded to a whole one, of two as near the even,
/// and the sum's low bits are that number's.
pub(super) const ROUND: f32 = 12_582_912.0;

/// `x`, a whole number, in the low bits of a word.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn whole<S: Simd>(simd: S, x: F<S>) -> U<S> {
    (x + F::splat(simd, ROUND)).bitcast()
}

/// `x` rounded to a whole number, of two as near the even.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn rounded<S: Simd>(simd: S, x: F<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    (x + unit) - unit
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn dot<S: Simd>(a: &Color<S>, b: &Color<S>) -> F<S> {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The first eigenvector of the covariance whose sums are `m`: the squares of
/// red, green and blue, and red by green, red by blue and green by blue.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn axis<S: Simd>(simd: S, mut m: [F<S>; 6], squared: usize) -> Color<S> {
    for _ in 0..squared {
        // Rounding can leave a covariance no squares and yet some products, so
        // both count: nothing here is over 1.
        let products = m[3].abs() + m[4].abs() + m[5].abs();
        let size = over(simd, (m[0] + m[1] + m[2]) + products);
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

/// One over `x`, or 0 where that is not above 0.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn over<S: Simd>(simd: S, x: F<S>) -> F<S> {
    per_index(simd, x, 1.0)
}

/// What the ends of a line come to by the indices of the pixels.
///
/// Where every value counts alike the channels share all but the last, and
/// only the first of each three is kept.
#[derive(Clone, Copy)]
pub(super) struct Sums<S: Simd> {
    /// The weights.
    pub(super) count: Color<S>,
    /// How far along the line each pixel's index is, as a part of the way, and
    /// that squared, by the weights.
    pub(super) far: Color<S>,
    pub(super) square: Color<S>,
    /// Each channel's values by how far they are.
    pub(super) by: Color<S>,
}

/// How much more a later layout of the indices has to gain than the best so far:
/// more than rounding makes of two that are as good. Of those the first has its
/// ends at the outermost values, which are then exact.
pub(super) const MORE: f32 = 1.0 + 1.0 / 1_048_576.0;

/// How far along a line the index `index` of up to `top` is, as a part of the
/// way: a whole number of 64ths.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn far<S: Simd>(simd: S, index: F<S>, top: f32) -> F<S> {
    rounded(simd, index * F::splat(simd, 64.0 / top)) * F::splat(simd, 1.0 / 64.0)
}

impl<S: Simd> Sums<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S, count: &Color<S>) -> Self {
        let zero = [F::splat(simd, 0.0); 3];
        Self {
            count: *count,
            far: zero,
            square: zero,
            by: zero,
        }
    }

    /// Adds a pixel of `color`, whose errors count by `weight`, that is `far`
    /// along the line.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn add<const WEIGHTED: bool>(
        &mut self,
        far: F<S>,
        color: &Color<S>,
        weight: &Color<S>,
    ) {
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
    pub(super) fn factors(&self, simd: S, channel: usize) -> [F<S>; 2] {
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
    pub(super) fn ends<const WEIGHTED: bool>(&self, simd: S) -> [Color<S>; 2] {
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

    /// How much less the error is with the ends that fit best than with both at
    /// the mean.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn gain<const WEIGHTED: bool>(&self, simd: S) -> F<S> {
        let shared = self.apart(simd, 0);
        let mut gain = F::splat(simd, 0.0);
        for channel in 0..3 {
            let apart = if WEIGHTED && channel > 0 {
                self.apart(simd, channel)
            } else {
                shared
            };
            gain += self.by[channel] * self.by[channel] * apart;
        }
        gain
    }

    /// What a channel's values by how far they are, are multiplied by to be how
    /// far apart its two ends are.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn apart(&self, simd: S, channel: usize) -> F<S> {
        let [first, second] = self.factors(simd, channel);
        second - first
    }

    /// `self` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn or<const WEIGHTED: bool>(&self, which: M<S>, other: &Self) -> Self {
        let mut sums = *other;
        for channel in 0..3 {
            if WEIGHTED || channel == 0 {
                sums.far[channel] = which.select(self.far[channel], other.far[channel]);
                sums.square[channel] = which.select(self.square[channel], other.square[channel]);
            }
            sums.by[channel] = which.select(self.by[channel], other.by[channel]);
        }
        sums
    }
}

/// The error of a line's pixels, their indices held, by how far a channel's two
/// ends are from those that fit best: `a x^2 + 2 b x y + c y^2`.
#[derive(Clone, Copy)]
pub(super) struct Form<S: Simd> {
    /// The ends that fit best.
    pub(super) ends: [Color<S>; 2],
    /// Where the first is best where a block can't hold them ([`Form::kept`]).
    starts: Color<S>,
    a: Color<S>,
    b: Color<S>,
    c: Color<S>,
    /// How far the second end is to go the other way for each step that the
    /// first is off, and how far along the pixels are, all in all.
    follows: Color<S>,
    pub(super) far: Color<S>,
}

impl<S: Simd> Form<S> {
    /// The form of `sums`, whose values are from `mean`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new<const WEIGHTED: bool>(simd: S, sums: &Sums<S>, mean: &Color<S>) -> Self {
        let ends = sums.ends::<WEIGHTED>(simd);
        let mut form = Self {
            ends,
            starts: ends[0],
            a: sums.count,
            b: sums.far,
            c: sums.square,
            follows: sums.far,
            far: sums.far,
        };
        for channel in 0..3 {
            for end in &mut form.ends {
                end[channel] += mean[channel];
            }
            if !WEIGHTED && channel > 0 {
                form.a[channel] = form.a[0];
                form.b[channel] = form.b[0];
                form.c[channel] = form.c[0];
                form.far[channel] = form.far[0];
                continue;
            }
            let (count, far, square) =
                (sums.count[channel], sums.far[channel], sums.square[channel]);
            form.b[channel] = far - square;
            form.a[channel] = (count - far) - form.b[channel];
            form.far[channel] = far * over(simd, count);
        }
        form.starts = form.ends[0];
        form.following::<WEIGHTED>(simd)
    }

    /// The form with its ends the other way around where `which` is set.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn turned<const WEIGHTED: bool>(&self, simd: S, which: M<S>) -> Self {
        let one = F::splat(simd, 1.0);
        let [r, g, b] = self.far;
        Self {
            ends: [
                picked(which, &self.ends[1], &self.ends[0]),
                picked(which, &self.ends[0], &self.ends[1]),
            ],
            starts: picked(which, &self.ends[1], &self.ends[0]),
            a: picked(which, &self.c, &self.a),
            c: picked(which, &self.a, &self.c),
            far: picked(which, &[one - r, one - g, one - b], &self.far),
            ..*self
        }
        .following::<WEIGHTED>(simd)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn following<const WEIGHTED: bool>(mut self, simd: S) -> Self {
        for channel in 0..3 {
            self.follows[channel] = if WEIGHTED || channel == 0 {
                following(simd, self.b[channel], self.c[channel], self.a[channel])
            } else {
                self.follows[0]
            };
        }
        self
    }

    /// `self` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn or(&self, which: M<S>, other: &Self) -> Self {
        Self {
            ends: [
                picked(which, &self.ends[0], &other.ends[0]),
                picked(which, &self.ends[1], &other.ends[1]),
            ],
            starts: picked(which, &self.starts, &other.starts),
            a: picked(which, &self.a, &other.a),
            b: picked(which, &self.b, &other.b),
            c: picked(which, &self.c, &other.c),
            follows: picked(which, &self.follows, &other.follows),
            far: picked(which, &self.far, &other.far),
        }
    }

    /// The best ends that a block can hold, and what they add to the error.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn kept<const SIGNED: bool>(&self, simd: S) -> ([Color<S>; 2], F<S>) {
        let mut ends = self.ends;
        let mut cost = F::splat(simd, 0.0);
        for channel in 0..3 {
            let own = self.channel(channel);
            // What the second is off by the first makes up for, as far as it
            // can, and the second for that.
            let y = within::<S, SIGNED>(simd, own.last) - own.last;
            let leads = following(simd, self.b[channel], self.a[channel], self.c[channel]);
            let first = within::<S, SIGNED>(simd, own.first - y * leads);
            let x = first - own.first;
            let last = within::<S, SIGNED>(simd, own.second(x));
            cost += own.error(x, last - own.last);
            ends[0][channel] = first;
            ends[1][channel] = last;
        }
        (ends, cost)
    }

    /// The form of ends that are to begin from those that a block can hold.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn begun<const SIGNED: bool>(mut self, simd: S) -> Self {
        if are_out::<S, SIGNED>(simd, &self.ends).any_true() {
            let form = self;
            self.starts = begun::<S, SIGNED>(simd, &form);
        }
        self
    }

    /// How much less the error is with the ends that fit best than with both at
    /// the mean.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn gain(&self, simd: S) -> F<S> {
        let mut gain = F::splat(simd, 0.0);
        for channel in 0..3 {
            let own = self.channel(channel);
            let apart = own.last - own.first;
            // What the squares of the places come to from their mean.
            let far = self.far[channel];
            gain += apart * apart * (own.c - self.count(channel) * (far * far));
        }
        gain
    }

    /// The weights of `channel`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn count(&self, channel: usize) -> F<S> {
        let b = self.b[channel];
        self.a[channel] + (b + b) + self.c[channel]
    }

    /// The form of `channel` alone.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn channel(&self, channel: usize) -> Channel<S> {
        let b = self.b[channel];
        Channel {
            first: self.ends[0][channel],
            last: self.ends[1][channel],
            start: self.starts[channel],
            a: self.a[channel],
            twice: b + b,
            c: self.c[channel],
            follows: self.follows[channel],
        }
    }
}

/// Where a color of `ends` is past what a block can hold.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn are_out<S: Simd, const SIGNED: bool>(simd: S, ends: &[Color<S>; 2]) -> M<S> {
    let [[a, b, c], [d, e, f]] = *ends;
    let least = a.min(b).min(c).min(d.min(e).min(f));
    let most = a.max(b).max(c).max(d.max(e).max(f));
    let bound = F::splat(simd, MOST);
    let low = if SIGNED { -bound } else { F::splat(simd, 0.0) };
    least.simd_lt(low) | most.simd_gt(bound)
}

/// Where the first end of `form` is best with both kept to what a block can
/// hold.
///
/// Out of line, as few blocks need it.
#[inline(never)]
fn begun<S: Simd, const SIGNED: bool>(simd: S, form: &Form<S>) -> Color<S> {
    simd.vectorize(
        #[inline(always)]
        || form.kept::<SIGNED>(simd).0[0],
    )
}

/// The largest half float, as a value.
const MOST: f32 = 31_743.0;

/// How far one end is to go the other way for each step that the other is off,
/// by the products of both and the squares of either: no more than a pixel at
/// its place could ask for.
#[cfg_attr(not(debug_assertions), inline(always))]
fn following<S: Simd>(simd: S, both: F<S>, own: F<S>, other: F<S>) -> F<S> {
    let least = (own + other) * F::splat(simd, 1e-3);
    both / own.max(least).max(F::splat(simd, f32::MIN_POSITIVE))
}

/// `value`, or the nearest to it that a block can hold.
#[cfg_attr(not(debug_assertions), inline(always))]
fn within<S: Simd, const SIGNED: bool>(simd: S, value: F<S>) -> F<S> {
    let most = F::splat(simd, MOST);
    let least = if SIGNED { -most } else { F::splat(simd, 0.0) };
    value.max(least).min(most)
}

/// What a layout of the indices has to cost for the ends that a block can't
/// hold, for each pixel, to be worth another.
pub(super) const OUT: f32 = 32.0;

/// A channel of a [`Form`].
#[derive(Clone, Copy)]
pub(super) struct Channel<S: Simd> {
    /// The ends that fit best.
    pub(super) first: F<S>,
    pub(super) last: F<S>,
    /// Where the first is to begin.
    pub(super) start: F<S>,
    a: F<S>,
    twice: F<S>,
    c: F<S>,
    follows: F<S>,
}

impl<S: Simd> Channel<S> {
    /// Where the second end is best where the first is `x` from its best.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn second(&self, x: F<S>) -> F<S> {
        self.last - x * self.follows
    }

    /// The error of two ends that are `x` and `y` from the best.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn error(&self, x: F<S>, y: F<S>) -> F<S> {
        x * (self.a * x + self.twice * y) + self.c * (y * y)
    }
}

/// The error of a block, as the decoder has it.
#[derive(Clone, Copy)]
pub(super) struct Tally<S: Simd> {
    /// By the weights.
    pub(super) by: F<S>,
    /// Every value of the pixels that count alike: about, and the exact sum's
    /// low 32 bits.
    pub(super) about: F<S>,
    pub(super) low: U<S>,
}

impl<S: Simd> Tally<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S) -> Self {
        let zero = F::splat(simd, 0.0);
        Self {
            by: zero,
            about: zero,
            low: U::splat(simd, 0),
        }
    }

    /// Adds a pixel whose values are `apart` from what they decode to.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn add<const WEIGHTED: bool>(
        &mut self,
        simd: S,
        apart: &Color<S>,
        pixels: &Pixels<'_, S, WEIGHTED>,
        pixel: usize,
    ) {
        let zero = F::splat(simd, 0.0);
        let weight = pixels.weight(simd, pixel);
        let counts = pixels.own(simd, pixel).simd_gt(zero);
        for channel in 0..3 {
            let mut apart = apart[channel];
            if WEIGHTED {
                apart = counts.select(apart, zero);
                self.by += apart * apart * weight[channel];
            }
            self.about += apart * apart;
            let apart = whole(simd, apart) & U::splat(simd, 0xFFFF);
            self.low += apart * apart;
        }
        if !WEIGHTED {
            self.by = self.about;
        }
    }

    /// `self` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn or(&self, which: M<S>, other: &Self) -> Self {
        Self {
            by: which.select(self.by, other.by),
            about: which.select(self.about, other.about),
            low: which.select(self.low, other.low),
        }
    }
}

/// The values of `pixel`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn color<S: Simd>(simd: S, batch: &Batch, pixel: usize) -> Color<S> {
    [
        F::load_array_ref(simd, &batch.values[0][pixel]),
        F::load_array_ref(simd, &batch.values[1][pixel]),
        F::load_array_ref(simd, &batch.values[2][pixel]),
    ]
}

/// The pixels of a batch.
pub(super) struct Pixels<'a, S: Simd, const WEIGHTED: bool> {
    batch: &'a Batch,
    /// Each block's mean, and its pixels from there.
    pub(super) mean: Color<S>,
    colors: [Color<S>; 16],
    /// The weights of each channel, or the first's for all.
    pub(super) count: Color<S>,
}

impl<'a, S: Simd, const WEIGHTED: bool> Pixels<'a, S, WEIGHTED> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn of(simd: S, batch: &'a Batch) -> Self {
        let zero = F::splat(simd, 0.0);
        let mut pixels = Self {
            batch,
            mean: [zero; 3],
            colors: [[zero; 3]; 16],
            count: [F::splat(simd, 16.0); 3],
        };
        let mut sum = [zero; 3];
        let mut count = sum;
        for pixel in 0..16 {
            let (color, weight) = (color(simd, batch, pixel), pixels.weight(simd, pixel));
            for channel in 0..3 {
                if WEIGHTED {
                    count[channel] += weight[channel];
                    sum[channel] += weight[channel] * color[channel];
                } else {
                    sum[channel] += color[channel];
                }
            }
        }
        for channel in 0..3 {
            pixels.mean[channel] = if WEIGHTED {
                sum[channel] / count[channel].max(F::splat(simd, f32::MIN_POSITIVE))
            } else {
                sum[channel] * F::splat(simd, 1.0 / 16.0)
            };
        }
        if WEIGHTED {
            pixels.count = count;
        }
        for pixel in 0..16 {
            let color = color(simd, batch, pixel);
            for channel in 0..3 {
                pixels.colors[pixel][channel] = color[channel] - pixels.mean[channel];
            }
        }
        pixels
    }

    /// The values of `pixel` as they are.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn values(&self, simd: S, pixel: usize) -> Color<S> {
        color(simd, self.batch, pixel)
    }

    /// The values of `pixel`, from the block's mean.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn color(&self, pixel: usize) -> Color<S> {
        self.colors[pixel]
    }

    /// The same, where they are weighted by `root`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn evened(&self, root: &Color<S>, pixel: usize) -> Color<S> {
        let [r, g, b] = self.color(pixel);
        if WEIGHTED {
            [r * root[0], g * root[1], b * root[2]]
        } else {
            [r, g, b]
        }
    }

    /// What evens the channels where an error counts for more in one than in
    /// another: the root of what each counts for in all. The line has to
    /// follow such a channel more closely, and this makes them alike.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn root(&self) -> Color<S> {
        if WEIGHTED {
            let [r, g, b] = self.count;
            [r.sqrt(), g.sqrt(), b.sqrt()]
        } else {
            self.count
        }
    }

    /// What `pixel` counts for, every channel together.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn own(&self, simd: S, pixel: usize) -> F<S> {
        if WEIGHTED {
            let [r, g, b] = self.weight(simd, pixel);
            r + g + b
        } else {
            F::splat(simd, 1.0)
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn weight(&self, simd: S, pixel: usize) -> Color<S> {
        if !WEIGHTED {
            return [F::splat(simd, 1.0); 3];
        }
        [
            F::load_array_ref(simd, &self.batch.weights[0][pixel]),
            F::load_array_ref(simd, &self.batch.weights[1][pixel]),
            F::load_array_ref(simd, &self.batch.weights[2][pixel]),
        ]
    }

    /// The squared error of `pixel`, whose values are `apart` from what they
    /// decode to, by its weights.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn squared(&self, simd: S, apart: &Color<S>, pixel: usize) -> F<S> {
        let weight = self.weight(simd, pixel);
        let mut error = F::splat(simd, 0.0);
        for channel in 0..3 {
            let square = apart[channel] * apart[channel];
            error += if WEIGHTED {
                square * weight[channel]
            } else {
                square
            };
        }
        error
    }

    /// The nearest index for `pixel` between the ends of `line`, of up to `top`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn index(&self, simd: S, line: &Line<S>, pixel: usize, top: f32) -> F<S> {
        let color = self.color(pixel);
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
            index(simd, far * per_index(simd, length, top), top)
        } else {
            index(simd, dot(&line.by, &color) - line.from, top)
        }
    }
}

/// `better`'s channels where it is set, and `other`'s elsewhere.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn picked<S: Simd>(which: M<S>, better: &Color<S>, other: &Color<S>) -> Color<S> {
    [
        which.select(better[0], other[0]),
        which.select(better[1], other[1]),
        which.select(better[2], other[2]),
    ]
}

/// What a way along a line is multiplied by to be in indices of up to `top`,
/// where the whole is `length`; 0 where there is none.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn per_index<S: Simd>(simd: S, length: F<S>, top: f32) -> F<S> {
    let least = F::splat(simd, f32::MIN_POSITIVE);
    let scale = F::splat(simd, top) / length.max(least);
    length.simd_gt(least).select(scale, F::splat(simd, 0.0))
}

/// The index nearest to `x`, from 0 to `top`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn index<S: Simd>(simd: S, x: F<S>, top: f32) -> F<S> {
    let x = x.max(F::splat(simd, 0.0)).min(F::splat(simd, top));
    rounded(simd, x)
}

/// A line between two ends, by which a pixel has its index.
#[derive(Clone, Copy)]
pub(super) struct Line<S: Simd> {
    /// From the first end to the second; and, where every value counts alike,
    /// what a color is multiplied by to be in indices, `from` too many.
    by: Color<S>,
    from: F<S>,
    start: Color<S>,
}

impl<S: Simd> Line<S> {
    /// `one` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn picked(which: M<S>, one: &Self, other: &Self) -> Self {
        Self {
            by: picked(which, &one.by, &other.by),
            from: which.select(one.from, other.from),
            start: picked(which, &one.start, &other.start),
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new<const WEIGHTED: bool>(simd: S, ends: &[Color<S>; 2], top: f32) -> Self {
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
        let scale = per_index(simd, dot(&way, &way), top);
        let by = [way[0] * scale, way[1] * scale, way[2] * scale];
        Self {
            by,
            from: dot(&by, &start),
            start,
        }
    }
}

/// Which modes are worth fitting to a block's ends, for modes taken from the
/// finest endpoints to the coarsest.
///
/// Once a mode can store the ends as they are, one that is coarser is better by
/// luck alone, which is not worth the time. And one that can't store them by far
/// ([`FAR`]) is worse than the one that can. What a lane is worth fitting to is
/// its own, and a mode that no lane is, is skipped.
#[derive(Clone, Copy)]
pub(super) struct Worth<S: Simd> {
    /// How far apart the ends are that have to be stored near each other.
    spread: F<S>,
    /// Where no mode so far could store them.
    left: M<S>,
}

/// How many times farther apart than a mode can store them two ends may be, for
/// it to be worth drawing them together.
const FAR: f32 = 3.0;

/// The same for the mode of 16 bits. The next is 16 times as coarse, which costs
/// every pixel of a block that is flat but for one.
const FAR_OF_THE_FINEST: f32 = 8.0;

impl<S: Simd> Worth<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S, spread: F<S>) -> Self {
        Self {
            spread,
            left: spread.simd_ge(F::splat(simd, 0.0)),
        }
    }

    /// Where the next mode is worth fitting, whose endpoints have `bits` bits,
    /// and whose differences `difference`, or none.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn next<const SIGNED: bool>(
        &mut self,
        simd: S,
        bits: u32,
        [most, least]: [Option<u32>; 2],
    ) -> M<S> {
        let step = (1u32 << (16 - bits)) as f32 * if SIGNED { 31.0 / 32.0 } else { 31.0 / 64.0 };
        let (Some(most), Some(least)) = (most, least) else {
            return self.left;
        };
        let most = (1u32 << (most - 1)) as f32 * step;
        let least = ((1u32 << (least - 1)) as f32 - 1.0) * step;
        let far = if bits == 16 { FAR_OF_THE_FINEST } else { FAR };
        let worth = self.left & self.spread.simd_le(F::splat(simd, far * most));
        self.left &= self.spread.simd_gt(F::splat(simd, least));
        worth
    }
}

/// A step against `slope`: up where the error falls that way, and else down.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn against<S: Simd>(simd: S, slope: F<S>) -> F<S> {
    let one = F::splat(simd, 1.0);
    slope.simd_lt(F::splat(simd, 0.0)).select(one, -one)
}

/// The least and the greatest endpoint of a mode in which two are `step` apart
/// of sixteen bits.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn range<S: Simd, const SIGNED: bool>(simd: S, step: F<S>) -> (F<S>, F<S>) {
    let all = F::splat(simd, if SIGNED { 32_768.0 } else { 65_536.0 });
    let top = all / step - F::splat(simd, 1.0);
    (if SIGNED { -top } else { F::splat(simd, 0.0) }, top)
}

/// A line between two endpoints, as the decoder has it.
#[derive(Clone, Copy)]
pub(super) struct Between<S: Simd> {
    /// The middle of what each end decodes to, from the block's mean.
    decoded: [Color<S>; 2],
    /// The first end in 64ths and a half more, and how far the second is from
    /// it.
    start: Color<S>,
    way: Color<S>,
}

impl<S: Simd> Between<S> {
    /// The line between `ends`, each of which stands for `step` of sixteen
    /// bits, in blocks whose mean is `mean`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new<const SIGNED: bool>(
        simd: S,
        mean: &Color<S>,
        ends: &[Color<S>],
        step: F<S>,
    ) -> Self {
        let zero = [F::splat(simd, 0.0); 3];
        let mut line = Self {
            decoded: [zero; 2],
            start: zero,
            way: zero,
        };
        for channel in 0..3 {
            line.set::<SIGNED>(simd, mean, ends, step, channel);
        }
        line
    }

    /// Takes `channel` from `ends`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn set<const SIGNED: bool>(
        &mut self,
        simd: S,
        mean: &Color<S>,
        ends: &[Color<S>],
        step: F<S>,
        channel: usize,
    ) {
        let first = unquantized::<S, SIGNED>(simd, ends[0][channel], step);
        let second = unquantized::<S, SIGNED>(simd, ends[1][channel], step);
        // Of sixteen bits, each.
        self.decoded[0][channel] = decoded::<S, SIGNED>(simd, first, 16) - mean[channel];
        self.decoded[1][channel] = decoded::<S, SIGNED>(simd, second, 16) - mean[channel];
        self.start[channel] = first * F::splat(simd, 64.0) + F::splat(simd, 32.0);
        self.way[channel] = second - first;
    }

    /// `one` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn picked(which: M<S>, one: &Self, other: &Self) -> Self {
        Self {
            decoded: [
                picked(which, &one.decoded[0], &other.decoded[0]),
                picked(which, &one.decoded[1], &other.decoded[1]),
            ],
            start: picked(which, &one.start, &other.start),
            way: picked(which, &one.way, &other.way),
        }
    }

    /// The line to have the indices by, of up to `top`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn line<const WEIGHTED: bool>(&self, simd: S, top: f32) -> Line<S> {
        Line::new::<WEIGHTED>(simd, &self.decoded, top)
    }

    /// About how far `color`, from the block's mean, is from what the index
    /// `index`, of up to `top`, decodes to: all but the decoder's rounding.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn about(&self, simd: S, index: F<S>, top: f32, color: &Color<S>) -> Color<S> {
        let far = far(simd, index, top);
        let mut off = *color;
        for channel in 0..3 {
            let [first, second] = [self.decoded[0][channel], self.decoded[1][channel]];
            off[channel] = first + far * (second - first) - color[channel];
        }
        off
    }

    /// How far `values` are from what the index `index`, of up to `top`,
    /// decodes to.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn apart<const SIGNED: bool>(
        &self,
        simd: S,
        index: F<S>,
        top: f32,
        values: &Color<S>,
    ) -> Color<S> {
        let level = rounded(simd, index * F::splat(simd, 64.0 / top));
        let mut off = *values;
        for channel in 0..3 {
            let between = self.start[channel] + level * self.way[channel];
            off[channel] = apart::<S, SIGNED>(simd, between, values[channel]);
        }
        off
    }
}

/// How far `value` is from what the decoder makes of `between`, a way between
/// two endpoints in 64ths and a half more.
#[cfg_attr(not(debug_assertions), inline(always))]
fn apart<S: Simd, const SIGNED: bool>(simd: S, between: F<S>, value: F<S>) -> F<S> {
    let between = (between * F::splat(simd, 1.0 / 64.0)).floor();
    let decoded = if SIGNED {
        (between * F::splat(simd, 31.0 / 32.0)).trunc()
    } else {
        (between * F::splat(simd, 31.0 / 64.0)).floor()
    };
    (decoded - value).abs()
}

/// The endpoint of `bits` bits nearest to what decodes to `value`; or next to 0
/// the one below, as an endpoint of 0 stands for 0 and not for the middle of its
/// step.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn quantized<S: Simd, const SIGNED: bool>(simd: S, value: F<S>, bits: u32) -> F<S> {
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

/// What `end`, an endpoint of which each stands for `step` of sixteen bits, is
/// once it has as many itself.
#[cfg_attr(not(debug_assertions), inline(always))]
fn unquantized<S: Simd, const SIGNED: bool>(simd: S, end: F<S>, step: F<S>) -> F<S> {
    let most = if SIGNED { 32_767.0 } else { 65_535.0 };
    let size = if SIGNED { end.abs() } else { end };
    let start = size * step;
    let middle = start + F::splat(simd, 0.5) * step;
    // The last stands for the most there is.
    let last = F::splat(simd, most + 1.0) - step;
    let middle = start.simd_ge(last).select(F::splat(simd, most), middle);
    let wide = size
        .simd_gt(F::splat(simd, 0.0))
        .select(middle, F::splat(simd, 0.0));
    // Of sixteen bits it has them already.
    let wide = step.simd_gt(F::splat(simd, 1.0)).select(wide, size);
    if SIGNED { wide.copysign(end) } else { wide }
}

/// The middle of what `end`, an endpoint of `bits` bits, decodes to.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn decoded<S: Simd, const SIGNED: bool>(simd: S, end: F<S>, bits: u32) -> F<S> {
    let scale = if SIGNED { 31.0 / 32.0 } else { 31.0 / 64.0 };
    let size = if SIGNED { end.abs() } else { end };
    let step = (1u32 << (16 - bits)) as f32 * scale;
    let zero = F::splat(simd, 0.0);
    // As [`unquantized`] has it, all of it scaled already, and exact.
    let value = if bits == 16 {
        size * F::splat(simd, scale) - F::splat(simd, 0.5)
    } else {
        let (top, most) = if SIGNED {
            ((1u32 << (bits - 1)) - 1, 32_767.0)
        } else {
            ((1u32 << bits) - 1, 65_535.0)
        };
        let middle = size * F::splat(simd, step) + F::splat(simd, 0.5 * step - 0.5);
        size.simd_ge(F::splat(simd, top as f32))
            .select(F::splat(simd, most * scale - 0.5), middle)
    };
    if SIGNED {
        size.simd_eq(zero).select(end, value.copysign(end))
    } else if bits == 16 {
        value
    } else {
        size.simd_eq(zero).select(F::splat(simd, -0.5), value)
    }
}

/// The endpoint of `bits` bits on the other side of `value` from `end`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn beside<S: Simd, const SIGNED: bool>(
    simd: S,
    end: F<S>,
    value: F<S>,
    bits: u32,
) -> F<S> {
    let one = F::splat(simd, 1.0);
    let up = value.simd_gt(decoded::<S, SIGNED>(simd, end, bits));
    let other = end + up.select(one, -one);
    let bits = if SIGNED { bits - 1 } else { bits };
    let top = F::splat(simd, ((1u32 << bits) - 1) as f32);
    let least = if SIGNED { -top } else { F::splat(simd, 0.0) };
    other.max(least).min(top)
}
