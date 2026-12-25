//! What the fits ask of a batch's colours, a block a lane: their bounds and
//! sums, what least squares makes of the places they take, and how far a pair
//! of endpoints is off them ([`Lanes`]).

use fearless_simd::prelude::*;
use fearless_simd::{u8x16, u8x64, u32x16};

use super::batch::{Batch, Halves, halves};
use super::error::{Error, Weights};
use super::line::{Ends, Line, both, nearest, packed_places, parts};
use super::{F, I, M, W};

/// A batch's colours in vectors, and how the channels weigh.
#[derive(Clone, Copy)]
pub(super) struct Lanes<'a, S: Simd, H> {
    batch: &'a Batch,
    pub(super) halves: H,
    /// What a unit of squared error counts for in each channel.
    pub(super) weights: [F<S>; 3],
}

/// How many of each block's pixels count, and each channel's sum over them.
pub(super) struct Totals<S: Simd> {
    pub(super) n: F<S>,
    pub(super) sums: [F<S>; 3],
}

/// What least squares needs of the places of a block's pixels: the sums of
/// the places, of their squares, and of each channel's values times them.
#[derive(Clone, Copy)]
pub(super) struct Sums<S: Simd> {
    k: F<S>,
    kk: F<S>,
    kx: [F<S>; 3],
}

/// The sum of each block's two 16-bit numbers, as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn added<S: Simd>(x: I<S>) -> F<S> {
    F::float_from(x.pairwise_widening_add())
}

/// Each block's four bytes of `x` moved `by` bits towards its first.
#[cfg_attr(not(debug_assertions), inline(always))]
fn along<S: Simd>(x: u8x64<S>, by: u32) -> u8x64<S> {
    (x.bitcast::<u32x16<S>>() >> by).bitcast()
}

/// What a pair of endpoints comes to: its error, exact, and the places its
/// pixels take, as [`Line::words`] gives them.
#[derive(Clone, Copy)]
pub(super) struct Measured<S: Simd> {
    pub(super) error: Error<S>,
    pub(super) words: u32x16<S>,
}

impl<'a, S: Simd, H: Halves<S>> Lanes<'a, S, H> {
    /// The lanes of `batch`, whose `halves` those are, by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn of(simd: S, batch: &'a Batch, halves: H, weights: [u32; 3]) -> Self {
        Self {
            batch,
            halves,
            weights: [
                F::splat(simd, weights[0] as f32),
                F::splat(simd, weights[1] as f32),
                F::splat(simd, weights[2] as f32),
            ],
        }
    }

    /// All ones for the pixels in the `half` that count, and 0 for the rest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn counts(&self, simd: S, half: usize) -> I<S> {
        let row = u8x64::load_array_ref(simd, &self.batch.counts[half / 2]).bitcast::<I<S>>();
        // The byte wanted, to the top, and down again with its sign.
        if half.is_multiple_of(2) {
            (row << 8) >> 8
        } else {
            row >> 8
        }
    }

    /// The totals of the pixels that count.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn totals<const WEIGHTED: bool>(&self, simd: S) -> Totals<S> {
        let zero = I::splat(simd, 0);
        let mut sums = [zero; 3];
        for (channel, sum) in sums.iter_mut().enumerate() {
            for half in 0..8 {
                let mut x = self.halves.half(simd, channel, half);
                if WEIGHTED {
                    x &= self.counts(simd, half);
                }
                *sum += x;
            }
        }
        let mut n = F::splat(simd, 16.0);
        if WEIGHTED {
            let mut counted = zero;
            for half in 0..8 {
                counted -= self.counts(simd, half);
            }
            n = added(counted);
        }
        Totals {
            n,
            sums: [added(sums[0]), added(sums[1]), added(sums[2])],
        }
    }

    /// The channels that fall as green rises, by the signs of the channels'
    /// covariances about the middle of the box between `bounds`. Half of the
    /// pixels say so nearly as well as all: every other one, like the black
    /// fields of a chessboard. A block with pixels that don't count is asked
    /// for all of its pixels, as a cut-out may have those on just the black
    /// fields; one without isn't, whatever blocks are beside it.
    ///
    /// The signs of three pairs of channels are one more than it takes, and
    /// can contradict each other: a channel that is as good as flat goes with
    /// either of the others by chance. The pair that varies together the
    /// least then has no say. Nor has a channel that `weights` don't count.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn falling<const WEIGHTED: bool>(
        &self,
        simd: S,
        bounds: &[[W<S>; 2]; 3],
        weights: [u32; 3],
    ) -> [M<S>; 3] {
        // Twice how far each colour is from there, which is a whole number.
        let middle = [
            both(simd, bounds[0][0] + bounds[0][1]),
            both(simd, bounds[1][0] + bounds[1][1]),
            both(simd, bounds[2][0] + bounds[2][1]),
        ];
        let black = self.together::<WEIGHTED>(simd, [0, 3, 4, 7], &middle);
        let [mut red_green, mut green_blue, mut blue_red] = black;
        if WEIGHTED {
            let white = self.together::<true>(simd, [1, 2, 5, 6], &middle);
            let some = self.some_uncounted(simd);
            red_green += white[0] & some;
            green_blue += white[1] & some;
            blue_red += white[2] & some;
        }
        let zero = W::splat(simd, 0);
        if weights[0] == 0 {
            (red_green, blue_red) = (zero, zero);
        }
        if weights[1] == 0 {
            (red_green, green_blue) = (zero, zero);
        }
        if weights[2] == 0 {
            (green_blue, blue_red) = (zero, zero);
        }
        let red = red_green.simd_lt(zero);
        let blue = green_blue.simd_lt(zero);
        let odd = red ^ blue ^ blue_red.simd_lt(zero);
        // How much each pair varies together, whichever way.
        let red_green = red_green.max(zero - red_green);
        let green_blue = green_blue.max(zero - green_blue);
        let blue_red = blue_red.max(zero - blue_red);
        let red_by_blue = red_green.simd_le(green_blue) & red_green.simd_lt(blue_red);
        let blue_by_red = green_blue.simd_lt(red_green) & green_blue.simd_lt(blue_red);
        [
            red ^ (odd & red_by_blue),
            // Green, by which the others go.
            zero.simd_lt(zero),
            blue ^ (odd & blue_by_red),
        ]
    }

    /// How red and green, green and blue, and blue and red vary together over
    /// the pixels of `halves` that count, each colour taken from `middle`,
    /// twice the middle of the block's box.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn together<const WEIGHTED: bool>(
        &self,
        simd: S,
        halves: [usize; 4],
        middle: &[I<S>; 3],
    ) -> [W<S>; 3] {
        let [mut red_green, mut green_blue, mut blue_red] = [W::splat(simd, 0); 3];
        for half in halves {
            let [red, green, blue] = [
                self.halves.half(simd, 0, half),
                self.halves.half(simd, 1, half),
                self.halves.half(simd, 2, half),
            ];
            let red = (red + red) - middle[0];
            let mut green = (green + green) - middle[1];
            let mut blue = (blue + blue) - middle[2];
            if WEIGHTED {
                let counts = self.counts(simd, half);
                green &= counts;
                blue &= counts;
            }
            red_green += red.pairwise_dot_product(green);
            green_blue += green.pairwise_dot_product(blue);
            blue_red += red.pairwise_dot_product(blue);
        }
        [red_green, green_blue, blue_red]
    }

    /// All ones for the blocks with a pixel that doesn't count, and 0 for the
    /// rest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn some_uncounted(&self, simd: S) -> W<S> {
        let [first, second, third, last] = &self.batch.counts;
        let rows = (u8x64::load_array_ref(simd, first) & u8x64::load_array_ref(simd, second))
            & (u8x64::load_array_ref(simd, third) & u8x64::load_array_ref(simd, last));
        let (none, all) = (W::splat(simd, 0), W::splat(simd, -1));
        rows.bitcast::<W<S>>().simd_eq(all).select(none, all)
    }

    /// What least squares needs of the places between each of `ends`.
    ///
    /// For one pair of endpoints this is a long chain of steps, each waiting
    /// for the last. Several side by side wait together, and so take less
    /// time than one after another.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn placed<const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &self,
        simd: S,
        ends: &[Ends<S>; N],
    ) -> [Sums<S>; N] {
        let lines = self.lines::<HALF, N>(simd, ends);
        let zero = I::splat(simd, 0);
        let mut sum_k = [zero; N];
        let mut sum_kk = [zero; N];
        let mut sum_kx = [[zero; 3]; N];
        for half in 0..8 {
            for n in 0..N {
                let mut k = lines[n].places(simd, self.halves, half);
                if WEIGHTED {
                    k &= self.counts(simd, half);
                }
                sum_k[n] += k;
                sum_kk[n] += k * k;
                for (channel, sum) in sum_kx[n].iter_mut().enumerate() {
                    *sum += k * self.halves.half(simd, channel, half);
                }
            }
        }
        let none = F::splat(simd, 0.0);
        let mut sums = [Sums {
            k: none,
            kk: none,
            kx: [none; 3],
        }; N];
        for n in 0..N {
            sums[n].k = added(sum_k[n]);
            sums[n].kk = added(sum_kk[n]);
            for channel in 0..3 {
                sums[n].kx[channel] = added(sum_kx[n][channel]);
            }
        }
        sums
    }

    /// The line between each of `ends`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn lines<const HALF: bool, const N: usize>(
        &self,
        simd: S,
        ends: &[Ends<S>; N],
    ) -> [Line<S>; N] {
        let parts = F::splat(simd, parts::<HALF>());
        let mut lines = [Line::new(simd, &ends[0], &self.weights, parts); N];
        for n in 1..N {
            lines[n] = Line::new(simd, &ends[n], &self.weights, parts);
        }
        lines
    }

    /// The endpoints that best fit the places behind `sums`: the first
    /// rounded, and the second to suit it. With `SCORE`, also what that error
    /// is, less the block's own spread about its average. And where every
    /// pixel has one place, which no line fits.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn solved<const HALF: bool, const SCORE: bool>(
        &self,
        simd: S,
        totals: &Totals<S>,
        sums: &Sums<S>,
    ) -> (Ends<S>, F<S>, M<S>) {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let count = F::splat(simd, parts::<HALF>());
        let n = totals.n;
        let divisor = n * sums.kk - sums.k * sums.k;
        let one_place = divisor.simd_le(zero);
        let share = one / one_place.select(one, divisor);
        // What moving each end off its best costs, and both: the sums of the
        // squares of the parts of the way to it, times the square of `count`.
        let last = sums.kk;
        let cross = count * sums.k - sums.kk;
        let first = count * (count * n - sums.k) - cross;
        let suits = cross / one_place.select(one, last);
        let mut ends = [[zero; 2]; 3];
        let mut score = zero;
        for channel in 0..3 {
            let (x, kx) = (totals.sums[channel], sums.kx[channel]);
            let rise = (n * kx - sums.k * x) * share;
            let a = (sums.kk * x - sums.k * kx) * share;
            let b = a + rise * count;
            let from = nearest(simd, channel, a);
            let p = from - a;
            let to = nearest(simd, channel, b - suits * p);
            ends[channel] = [from, to];
            if SCORE {
                let q = to - b;
                let part = 1.0 / parts::<HALF>();
                let cost = first * p * p + (last * q + (cross + cross) * p) * q;
                let gain = rise * rise * divisor / n;
                let cost = cost * F::splat(simd, part * part) - gain;
                score += self.weights[channel] * cost;
            }
        }
        (ends, score, one_place)
    }

    /// The weighted squared error between each of `ends`, exact, and the places
    /// it is of.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn measured<const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &self,
        simd: S,
        ends: &[Ends<S>; N],
        weights: &Weights,
    ) -> [Measured<S>; N] {
        const BLOCKS: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        let lines = self.lines::<HALF, N>(simd, ends);
        let blocks = u8x64::block_splat(u8x16::load_array_ref(simd, &BLOCKS));
        let mut palettes = [[blocks; 3]; N];
        for n in 0..N {
            for channel in 0..3 {
                palettes[n][channel] = palette::<S, HALF>(simd, ends[n][channel]);
            }
        }
        let zero = W::splat(simd, 0);
        let mut sums = [[zero; 3]; N];
        let mut measured = [Measured {
            error: Error::none(simd),
            words: u32x16::splat(simd, 0),
        }; N];
        for row in 0..4 {
            for n in 0..N {
                let even = lines[n].places(simd, self.halves, 2 * row);
                let odd = lines[n].places(simd, self.halves, 2 * row + 1);
                measured[n].words |= packed_places(simd, even, odd) << (8 * row as u32);
                let places = (even | (odd << 8)).bitcast::<u8x64<S>>() | blocks;
                for channel in 0..3 {
                    let values = palettes[n][channel].swizzle_dyn_within_blocks(places);
                    for (half, &value) in halves(simd, values).iter().enumerate() {
                        let x = self.halves.half(simd, channel, 2 * row + half);
                        let mut off = x - value;
                        if WEIGHTED {
                            off &= self.counts(simd, 2 * row + half);
                        }
                        sums[n][channel] += off.pairwise_dot_product(off);
                    }
                }
            }
        }
        for n in 0..N {
            measured[n].error = Error::of(simd, &sums[n], weights);
        }
        measured
    }
}

/// Each block's values of a channel between the ends `a` and `b`, by place, a
/// byte each: [`exact`](crate::s3tc::palette::exact), in lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn palette<S: Simd, const HALF: bool>(simd: S, [a, b]: [F<S>; 2]) -> u8x64<S> {
    let (a, b) = (a.to_int::<W<S>>(), b.to_int::<W<S>>());
    let sum = a + b + W::splat(simd, 1);
    let values = if HALF {
        a | ((sum >> 1) << 8) | (b << 16)
    } else {
        // A third, of numbers up to 766, in the third byte of the product.
        let third = W::splat(simd, 21_846);
        let near = (((sum + a) * third) >> 8) & W::splat(simd, 0xFF00);
        let far = ((sum + b) * third) & W::splat(simd, 0xFF_0000);
        (a | near) | (far | (b << 24))
    };
    values.bitcast()
}

/// The least and the greatest value of each channel, of the pixels of `batch`
/// that count. Where none does, the first is the greater.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn bounds<S: Simd, const WEIGHTED: bool>(simd: S, batch: &Batch) -> [[W<S>; 2]; 3] {
    let byte = u32x16::splat(simd, 0xFF);
    let mut bounds = [[W::splat(simd, 0); 2]; 3];
    for channel in 0..3 {
        let (mut least, mut most) = (u8x64::splat(simd, 255), u8x64::splat(simd, 0));
        for row in 0..4 {
            let x = u8x64::load_array_ref(simd, &batch.rows[channel][row]);
            let (mut under, mut over) = (x, x);
            if WEIGHTED {
                let counts = u8x64::load_array_ref(simd, &batch.counts[row]);
                under |= !counts;
                over &= counts;
            }
            least = least.min(under);
            most = most.max(over);
        }
        // Across each block's four columns.
        least = least.min(along(least, 16));
        least = least.min(along(least, 8));
        most = most.max(along(most, 16));
        most = most.max(along(most, 8));
        bounds[channel] = [
            (least.bitcast::<u32x16<S>>() & byte).bitcast(),
            (most.bitcast::<u32x16<S>>() & byte).bitcast(),
        ];
    }
    bounds
}

/// The blocks of `batch` that can't have four colours, its transparent
/// pixels, and those of more colours than one, between `bounds`, in the
/// channels that have one of `weights`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn kinds<S: Simd, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    bounds: &[[W<S>; 2]; 3],
    weights: [u32; 3],
) -> (M<S>, u32x16<S>, M<S>) {
    let zero = u32x16::splat(simd, 0);
    let mut apart = M::splat(simd, false);
    for channel in 0..3 {
        if weights[channel] != 0 {
            let [low, high] = bounds[channel];
            apart |= high.simd_gt(low);
        }
    }
    if WEIGHTED {
        let clear = u32x16::load_array_ref(simd, &batch.clear);
        (clear.simd_gt(zero), clear, apart)
    } else {
        (M::splat(simd, false), zero, apart)
    }
}
