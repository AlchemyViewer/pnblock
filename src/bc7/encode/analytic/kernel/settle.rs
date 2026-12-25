//! Settle: what alpha's ends must keep where its extremes are held (the
//! pins), and the price of a pixel at 0 or 255 whose alpha decodes
//! otherwise.

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

use super::{F, I, M, U};

use crate::bc7::block::PBits;
use crate::bc7::encode::fit::planes::Shape;
use crate::bptc;

use super::super::UNLIMITED;
use super::layout::{SETTING_COUNTS, SETTINGS};
use super::place::words_of;
use super::round::beside;
use super::{Ends, First, Fits, Planes, bit, decode, level_weight, widen};

pub(in crate::bc7::encode::analytic) mod lean;

/// The pixels at 0 or 255 of sixteen planes that a price is put on, a lane
/// a plane ([`Tuning::extreme_price`](super::super::Tuning::extreme_price)): which channel of each plane is
/// alpha, each pixel's alpha, and the lanes where the pixel is in the
/// plane's subset and its alpha is 0 or 255, nowhere for a plane without
/// alpha, those two where they were written; how the planes are stored, and
/// the price.
pub(in crate::bc7::encode::analytic) struct Priced<'a, S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) alpha: [M<S>; N],
    pub(in crate::bc7::encode::analytic) value: &'a [I<S>; 16],
    pub(in crate::bc7::encode::analytic) at: &'a [M<S>; 16],
    pub(in crate::bc7::encode::analytic) any: u16,
    pub(in crate::bc7::encode::analytic) shape: Shape,
    pub(in crate::bc7::encode::analytic) price: u32,
}

/// The extremes of the planes whose pixels are `x`, those each keeps
/// `keep`, whose alpha `pins` says, stored as `shape`, at a price of
/// `price`: each pixel's alpha and the lanes where it is at 0 or 255
/// written in `value` and `at`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn extremes_of<'a, S: Simd, const N: usize>(
    simd: S,
    (x, keep): (&[[F<S>; 16]; N], &[M<S>; 16]),
    (pins, shape, price): (&Pins<S, N>, Shape, u32),
    (value, at): (&'a mut [I<S>; 16], &'a mut [M<S>; 16]),
) -> Priced<'a, S, N> {
    let zero = I::splat(simd, 0);
    let mut has = M::from_bitmask(simd, 0);
    for &alpha in &pins.alpha {
        has |= alpha;
    }
    let mut any = 0;
    for pixel in 0..16 {
        let mut alpha = zero;
        for (k, &lanes) in pins.alpha.iter().enumerate() {
            alpha = lanes.select(x[k][pixel].to_int::<I<S>>(), alpha);
        }
        value[pixel] = alpha;
        let extreme = alpha.simd_eq(zero) | alpha.simd_eq(I::splat(simd, 255));
        at[pixel] = has & keep[pixel] & extreme;
        any |= u16::from(at[pixel].to_bitmask() != 0) << pixel;
    }
    Priced {
        alpha: pins.alpha,
        value,
        at,
        any,
        shape,
        price,
    }
}

impl<S: Simd, const N: usize> Priced<'_, S, N> {
    /// How many of the pixels at 0 or 255 decode to something else in each
    /// lane of `fitted`: alpha's ends as stored widened, over their P-bits
    /// where the planes have them, as the decoder widens them.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn lost(&self, fitted: &Fits<'_, S, N>) -> U<S> {
        let simd = fitted.errors.simd;
        let shape = self.shape;
        let mut wide = [U::splat(simd, 0); 2];
        for (end, wide) in wide.iter_mut().enumerate() {
            let mut stored = U::splat(simd, 0);
            for (k, &alpha) in self.alpha.iter().enumerate() {
                stored = alpha.select(fitted.stored[end][k], stored);
            }
            *wide = if shape.p == PBits::None {
                widen(stored, u32::from(shape.bits))
            } else {
                widen(stored << 1 | fitted.p[end], u32::from(shape.bits) + 1)
            };
        }
        let low = wide[0].cast_signed();
        let span = wide[1].cast_signed() - low;
        let mut lost = U::splat(simd, 0);
        let mut rest = self.any;
        while rest != 0 {
            let pixel = (rest.trailing_zeros() & 15) as usize;
            rest &= rest - 1;
            let w = level_weight(fitted.indices[pixel].cast_signed(), shape.index_bits);
            let decoded = decode(low, span, w);
            let other = self.at[pixel] & decoded.simd_ne(self.value[pixel]);
            lost += other.select(U::splat(simd, 1), U::splat(simd, 0));
        }
        lost
    }
}

/// What a unit of squared error counts for in each channel of each pixel of
/// sixteen planes, a lane a plane.
pub(super) trait Weights<S: Simd, const N: usize> {
    /// The channels' weights at the pixel `pixel`.
    fn at(&self, pixel: usize) -> [I<S>; N];
}

/// The same at every pixel, as a metric has them.
impl<S: Simd, const N: usize> Weights<S, N> for [I<S>; N] {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn at(&self, _pixel: usize) -> [I<S>; N] {
        *self
    }
}

/// Each pixel at 0 or 255 of `extremes` whose alpha decodes otherwise with
/// `ends` and `indices`, moved to the first level of least error of those
/// that keep its alpha, where that error is at most its own and the price,
/// each channel's by its weight in `weights`, the planes' pixels `x`, or at
/// any cost at a price of [`UNLIMITED`]: both fits' step, a lane a plane. A
/// pixel's levels are tried only where some lane's alpha decodes otherwise,
/// and only those that keep some such lane's alpha. Gives each channel's
/// change in squared error, unweighted, in each lane, or nothing where no
/// pixel moves. A pixel's error by the weights is held in 32 bits: the
/// weights sum to at most 2^15.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn priced<S: Simd, const N: usize>(
    simd: S,
    (x, weights): (&[[F<S>; 16]; N], &impl Weights<S, N>),
    ends: &Ends<S, N>,
    extremes: &Priced<'_, S, N>,
    indices: &mut [U<S>; 16],
) -> Option<[I<S>; N]> {
    let index_bits = extremes.shape.index_bits;
    let zero = I::splat(simd, 0);
    let (mut low, mut span) = ([zero; N], [zero; N]);
    let (mut alpha_low, mut alpha_high) = (zero, zero);
    for k in 0..N {
        low[k] = ends.wide[0][k].to_int::<I<S>>();
        let high = ends.wide[1][k].to_int::<I<S>>();
        span[k] = high - low[k];
        alpha_low = extremes.alpha[k].select(low[k], alpha_low);
        alpha_high = extremes.alpha[k].select(high, alpha_high);
    }
    let alpha_span = alpha_high - alpha_low;
    let unlimited = extremes.price == UNLIMITED;
    let price = I::splat(simd, if unlimited { 0 } else { extremes.price as i32 });
    let mut changes = [zero; N];
    let mut moved_any = false;
    let mut rest = extremes.any;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        // The lanes whose pixel's alpha decodes otherwise at its level.
        let level = indices[pixel].cast_signed();
        let w = level_weight(level, index_bits);
        let value = extremes.value[pixel];
        let lost = extremes.at[pixel] & decode(alpha_low, alpha_span, w).simd_ne(value);
        if lost.to_bitmask() == 0 {
            continue;
        }
        let mut xs = [zero; N];
        for (xs, x) in xs.iter_mut().zip(x) {
            *xs = x[pixel].to_int::<I<S>>();
        }
        let wi = &weights.at(pixel);
        let (current, now) = cost_at((&low, &span), wi, &xs, w);
        // Of the levels that keep alpha, the first of the least error. What
        // alpha decodes to moves one way from either end, so the levels that
        // keep it are a run from an end that does: up from the first, and
        // down from the second where the first does not; each run walked
        // while some lane's keeps it, of two alike the lower kept.
        let levels = bptc::weights(index_bits);
        let most = I::splat(simd, i32::MAX);
        let up = lost & alpha_low.simd_eq(value);
        let down = lost & alpha_high.simd_eq(value) & !up;
        let (mut least, mut kept, mut squares) = (most, zero, now);
        for (run, mut live) in [up, down].into_iter().enumerate() {
            for step in 0..levels.len() {
                let other = if run == 0 {
                    step
                } else {
                    levels.len() - 1 - step
                };
                let w = I::splat(simd, i32::from(levels[other]));
                live &= decode(alpha_low, alpha_span, w).simd_eq(value);
                if live.to_bitmask() == 0 {
                    break;
                }
                let (error, off) = cost_at((&low, &span), wi, &xs, w);
                let under = if run == 0 {
                    error.simd_lt(least)
                } else {
                    error.simd_le(least)
                };
                let take = live & under;
                least = take.select(error, least);
                kept = take.select(I::splat(simd, other as i32), kept);
                for (squares, &off) in squares.iter_mut().zip(&off) {
                    *squares = take.select(off, *squares);
                }
            }
        }
        let within = if unlimited {
            lost
        } else {
            least.simd_le(current + price)
        };
        let moved = lost & least.simd_lt(most) & within;
        moved_any |= moved.to_bitmask() != 0;
        indices[pixel] = moved.select(kept.cast_unsigned(), indices[pixel]);
        for ((changes, &squares), &now) in changes.iter_mut().zip(&squares).zip(&now) {
            *changes += moved.select(squares - now, zero);
        }
    }
    moved_any.then_some(changes)
}

/// A pixel's squared error at the weight `w`, each channel's by its weight
/// `wi`, its values `x` and the ends as they widen, the first and the step
/// to the second; and each channel's squared error alone.
#[cfg_attr(not(debug_assertions), inline(always))]
fn cost_at<S: Simd, const N: usize>(
    (low, span): (&[I<S>; N], &[I<S>; N]),
    wi: &[I<S>; N],
    x: &[I<S>; N],
    w: I<S>,
) -> (I<S>, [I<S>; N]) {
    let mut cost = I::splat(w.simd, 0);
    let mut squares = [cost; N];
    for k in 0..N {
        let off = decode(low[k], span[k], w) - x[k];
        squares[k] = off * off;
        cost += wi[k] * squares[k];
    }
    (cost, squares)
}

/// A plane's pins as a code: alpha's place among its `at`th channel (4 for
/// none) in the low two bits, then whether the pixels `mask` hold 255,
/// whether they hold 0 and whether any other alpha, of a block whose alpha
/// is 255 at the pixels `high` and 0 at those `low`, with the top bit set;
/// nothing where it has no pins ([`pins_of`]).
pub(in crate::bc7::encode::analytic) const fn code_of(
    at: u8,
    mask: u16,
    high: u16,
    low: u16,
) -> u8 {
    if at > 3 {
        return 0;
    }
    let (high, low) = (high & mask, low & mask);
    if high == 0 && low == 0 {
        return 0;
    }
    let other = mask & !(high | low) != 0;
    0x80 | at | ((high != 0) as u8) << 2 | ((low != 0) as u8) << 3 | (other as u8) << 4
}

/// What alpha's ends must keep in sixteen planes, a lane a plane, as
/// exact extremes ask ([`Keep`](super::super::quick::Keep)): which channel of each plane is alpha,
/// and for each end the lanes where it is pinned and those where to 255.
pub(in crate::bc7::encode::analytic) struct Pins<S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) alpha: [M<S>; N],
    pub(in crate::bc7::encode::analytic) pinned: [M<S>; 2],
    pub(in crate::bc7::encode::analytic) high: [M<S>; 2],
    pub(in crate::bc7::encode::analytic) pinned_bits: [u16; 2],
    pub(in crate::bc7::encode::analytic) high_bits: [u16; 2],
    /// What a pinned end is, as stored and as it widens.
    pub(in crate::bc7::encode::analytic) code: [U<S>; 2],
    pub(in crate::bc7::encode::analytic) wide: [U<S>; 2],
}

impl<S: Simd, const N: usize> Pins<S, N> {
    /// The pins of sixteen planes whose alpha is each lane's channel of
    /// `alpha`, whose subsets hold 255, 0 and any other alpha where `holds`
    /// says, in that order, of the real endpoints `targets`, stored as
    /// `shape`.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(
        simd: S,
        alpha: [M<S>; N],
        [at_high, at_low, other]: [M<S>; 3],
        targets: &[[F<S>; N]; 2],
        shape: Shape,
    ) -> Self {
        // Which end is the higher in alpha, by the real endpoints.
        let mut second = M::from_bitmask(simd, 0);
        for k in 0..N {
            second |= alpha[k] & targets[0][k].simd_le(targets[1][k]);
        }
        // Both ends pinned to the one extreme where every pixel is at it;
        // else the higher end to 255 where the subset holds it, the other to
        // 0.
        let one = !other & (at_high ^ at_low);
        let (rest, first) = (!one, !second);
        let pinned = [
            one | (rest & ((at_high & first) | (at_low & second))),
            one | (rest & ((at_high & second) | (at_low & first))),
        ];
        let high = [
            (one & at_high) | (rest & at_high & first),
            (one & at_high) | (rest & at_high & second),
        ];
        let zero = U::splat(simd, 0);
        let most = U::splat(simd, (1 << shape.bits) - 1);
        let top = U::splat(simd, 255);
        Self {
            alpha,
            pinned,
            high,
            pinned_bits: [pinned[0].to_bitmask() as u16, pinned[1].to_bitmask() as u16],
            high_bits: [high[0].to_bitmask() as u16, high[1].to_bitmask() as u16],
            code: [high[0].select(most, zero), high[1].select(most, zero)],
            wide: [high[0].select(top, zero), high[1].select(top, zero)],
        }
    }

    /// The codes beside the end `end`'s real value in channel `k`,
    /// `values`, made its pin where the end is pinned there and its P-bit
    /// reaches the pin, `reach`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn apply(
        &self,
        values: &mut [U<S>; 4],
        end: usize,
        k: usize,
        reach: M<S>,
    ) {
        let take = self.alpha[k] & self.pinned[end] & reach;
        values[0] = take.select(self.code[end], values[0]);
        values[1] = take.select(self.wide[end], values[1]);
        values[2] = take.select(self.code[end], values[2]);
        values[3] = take.select(self.wide[end], values[3]);
    }

    /// The lanes where the P-bit of the end `end`, set where `ones`,
    /// reaches what the end is pinned to: 255 is the greatest value stored
    /// over a P-bit of 1 and 0 the least over 0. Without P-bits, every.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn reach(
        &self,
        end: usize,
        ones: M<S>,
        paired: bool,
    ) -> M<S> {
        if paired {
            (ones & self.high[end]) | (!ones & !self.high[end])
        } else {
            ones | !ones
        }
    }

    /// The lanes where the setting of the P-bits `setting` cannot reach
    /// what is pinned, a bit each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn dead(&self, setting: [u8; 2], paired: bool) -> u16 {
        let mut dead = 0;
        if paired {
            for end in 0..2 {
                let wrong = if setting[end] == 1 {
                    !self.high_bits[end]
                } else {
                    self.high_bits[end]
                };
                dead |= self.pinned_bits[end] & wrong;
            }
        }
        dead
    }
}

/// The fit of planes of one value in their channels, and the lanes where
/// no setting and index keeps alpha as pinned, a bit each.
pub(in crate::bc7::encode::analytic) struct OneValue<'a, S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) fitted: Fits<'a, S, N>,
    pub(in crate::bc7::encode::analytic) unreached: u16,
}

/// The fit of the planes `planes` whose pixels are each of one value in
/// their channels of some weight (a channel of none taken at its mean), of
/// the settings of the P-bits of row `KIND`, stored as
/// `shape`, with alpha's ends as `pins` say: [`Plane::fit_along`](super::super::quick::Plane::fit_along)'s fit of
/// a plane without an axis, a lane a plane. Each setting and each index of
/// the lower half is tried, every pixel at that index, and each channel
/// takes the pair of the two codes beside its value under each end's P-bit
/// that decodes nearest it, the first of those as near, alpha only where it
/// decodes exactly where pinned; the first of the least error is kept. The
/// indices are written in `indices`.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn one_value<
    'a,
    S: Simd,
    const N: usize,
    const KIND: usize,
>(
    simd: S,
    planes: &Planes<'_, S, N>,
    first: &First<S, N>,
    (pins, shape): (Option<&Pins<S, N>>, Shape),
    indices: &'a mut [U<S>; 16],
) -> OneValue<'a, S, N> {
    // Each channel's mean as the quick fit rounds it, `(2 sum + n) / 2n` and
    // its floor, a whole number exact in a float: the value itself where the
    // channel has one, and the rounded mean of a channel of no weight, whose
    // values may differ.
    let two = F::splat(simd, 2.0);
    let mut value = [I::splat(simd, 0); N];
    for (value, &sum) in value.iter_mut().zip(&first.sum) {
        let mean = (two * sum + first.n) / (two * first.n);
        *value = mean.floor().to_int::<I<S>>();
    }
    let kept = kept_of::<S, N, KIND>(simd, &value, &planes.wi, (pins, shape));
    // Every pixel at the index kept, each as far from the value as any.
    for index in indices.iter_mut() {
        *index = kept.level;
    }
    let count = first.n.to_int::<I<S>>();
    OneValue {
        unreached: kept.least.simd_eq(I::splat(simd, i32::MAX)).to_bitmask() as u16,
        fitted: Fits {
            stored: kept.stored,
            p: kept.p,
            indices,
            errors: (count * kept.least).cast_unsigned(),
        },
    }
}

/// The ends [`one_value`] keeps, a lane a plane: their error by the
/// channels' weights, `i32::MAX` where no setting reaches the values,
/// their codes and P-bits, and the level they are read at.
pub(super) struct Kept<S: Simd, const N: usize> {
    pub(super) least: I<S>,
    pub(super) stored: [[U<S>; N]; 2],
    pub(super) p: [U<S>; 2],
    pub(super) level: U<S>,
}

/// The ends nearest the value `value` of each channel of sixteen planes,
/// stored as `shape`, of each setting of the P-bits of row `KIND` and each
/// level of the lower half, by the channels' weights `wi`: the first of the
/// least error. Alpha must decode exactly where `pins` has it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn kept_of<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    value: &[I<S>; N],
    wi: &[I<S>; N],
    (pins, shape): (Option<&Pins<S, N>>, Shape),
) -> Kept<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let levels = bptc::weights(shape.index_bits);
    let zero = I::splat(simd, 0);
    let most = I::splat(simd, i32::MAX);
    let none = M::from_bitmask(simd, 0);
    let codes = codes_beside(simd, value, shape);
    let exact = match pins {
        Some(pins) => pins.alpha,
        None => [none; N],
    };
    let mut least = most;
    let mut stored = [[U::splat(simd, 0); N]; 2];
    let mut p_bits = [U::splat(simd, 0); 2];
    let mut level_kept = U::splat(simd, 0);
    for setting in settings {
        let (p0, p1) = (usize::from(setting[0] & 1), usize::from(setting[1] & 1));
        for (level, &w) in levels[..levels.len() / 2].iter().enumerate() {
            let w = I::splat(simd, i32::from(w));
            let mut total = zero;
            let mut dead = none;
            let mut pair = [[U::splat(simd, 0); N]; 2];
            for k in 0..N {
                let (low, high) = (&codes[p0][k], &codes[p1][k]);
                let mut nearest = most;
                let (mut under, mut over) = (low[0], high[0]);
                for (l, h) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (e0, e1) = (low[2 * l + 1].cast_signed(), high[2 * h + 1].cast_signed());
                    let decoded = decode(e0, e1 - e0, w);
                    let difference = (decoded - value[k]).abs();
                    let allowed = !exact[k] | difference.simd_eq(zero);
                    let better = allowed & difference.simd_lt(nearest);
                    nearest = better.select(difference, nearest);
                    under = better.select(low[2 * l], under);
                    over = better.select(high[2 * h], over);
                }
                dead |= nearest.simd_eq(most);
                total += wi[k] * (nearest * nearest);
                pair[0][k] = under;
                pair[1][k] = over;
            }
            let total = dead.select(most, total);
            let take = total.simd_lt(least);
            least = take.select(total, least);
            for (stored, pair) in stored.iter_mut().zip(&pair) {
                for (stored, &pair) in stored.iter_mut().zip(pair) {
                    *stored = take.select(pair, *stored);
                }
            }
            for (end, p) in p_bits.iter_mut().enumerate() {
                *p = take.select(U::splat(simd, u32::from(setting[end])), *p);
            }
            level_kept = take.select(U::splat(simd, level as u32), level_kept);
        }
    }
    Kept {
        least,
        stored,
        p: p_bits,
        level: level_kept,
    }
}

/// The codes beside the value `value` of each channel over each P-bit, stored
/// as `shape` ([`beside`]).
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn codes_beside<S: Simd, const N: usize>(
    simd: S,
    value: &[I<S>; N],
    shape: Shape,
) -> [[[U<S>; 4]; N]; 2] {
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let mut codes = [[[U::splat(simd, 0); 4]; N]; 2];
    for (bit, codes) in codes.iter_mut().enumerate() {
        let p = U::splat(simd, bit as u32);
        for (codes, &value) in codes.iter_mut().zip(value) {
            *codes = beside(value.cast_unsigned(), precision, paired, p);
        }
    }
    codes
}

/// The pins of sixteen planes, a lane a plane, each lane's as its code in
/// `codes` says ([`code_of`]); the planes' real endpoints `targets`, stored
/// as `shape`. Nothing where no plane has any.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn pins_of<S: Simd, const N: usize>(
    simd: S,
    codes: &[u8; 16],
    targets: &[[F<S>; N]; 2],
    shape: Shape,
) -> Option<Pins<S, N>> {
    let mut any = 0;
    for &code in codes {
        any |= code;
    }
    if any == 0 {
        return None;
    }
    // Each plane's alpha among its channels, and whether its subset holds
    // 255, 0, and any other alpha ([`code_of`]).
    let codes = words_of(u8x16::from_slice(simd, codes));
    let (has, place) = (bit(simd, codes, 7), codes & U::splat(simd, 3));
    let mut alpha = [M::from_bitmask(simd, 0); N];
    for (k, alpha) in alpha.iter_mut().enumerate() {
        *alpha = has & place.simd_eq(U::splat(simd, k as u32));
    }
    let holds = [
        bit(simd, codes, 2),
        bit(simd, codes, 3),
        bit(simd, codes, 4),
    ];
    Some(Pins::of(simd, alpha, holds, targets, shape))
}
