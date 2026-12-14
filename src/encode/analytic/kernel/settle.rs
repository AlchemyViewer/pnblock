//! Settle: what alpha's ends must keep where its extremes are held (the
//! pins), and the price of a pixel at 0 or 255 whose alpha decodes
//! otherwise.

use fearless_simd::prelude::*;
use fearless_simd::{i32x16, mask32x16, u32x16};

use crate::block::PBits;
use crate::tables;

use super::super::lean::Shape;
use super::{Ends, Fits, Planes, decode, level_weight, widen};

type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;
type I<S> = i32x16<S>;

/// The pixels at 0 or 255 of sixteen planes that a price is put on, a lane
/// a plane ([`Tuning::extreme_price`](super::super::Tuning::extreme_price)): which channel of each plane is
/// alpha, each pixel's alpha, and the lanes where the pixel is in the
/// plane's subset and its alpha is 0 or 255, nowhere for a plane without
/// alpha; how the planes are stored, and the price.
pub(in crate::encode::analytic) struct Priced<S: Simd, const N: usize> {
    pub(in crate::encode::analytic) alpha: [M<S>; N],
    pub(in crate::encode::analytic) value: [I<S>; 16],
    pub(in crate::encode::analytic) at: [M<S>; 16],
    pub(in crate::encode::analytic) any: u16,
    pub(in crate::encode::analytic) shape: Shape,
    pub(in crate::encode::analytic) price: u32,
}

/// The extremes of the planes `planes`, whose alpha `pins` says, stored as
/// `shape`, at a price of `price`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn extremes_of<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<S, N>,
    pins: &Pins<S, N>,
    shape: Shape,
    price: u32,
) -> Priced<S, N> {
    let zero = I::splat(simd, 0);
    let mut has = M::from_bitmask(simd, 0);
    for &alpha in &pins.alpha {
        has |= alpha;
    }
    let mut value = [zero; 16];
    let mut at = [has; 16];
    let mut any = 0;
    for pixel in 0..16 {
        let mut alpha = zero;
        for (k, &lanes) in pins.alpha.iter().enumerate() {
            alpha = lanes.select(planes.x[k][pixel].to_int::<I<S>>(), alpha);
        }
        value[pixel] = alpha;
        let extreme = alpha.simd_eq(zero) | alpha.simd_eq(I::splat(simd, 255));
        at[pixel] = has & planes.keep[pixel] & extreme;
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

impl<S: Simd, const N: usize> Priced<S, N> {
    /// How many of the pixels at 0 or 255 decode to something else in each
    /// lane of `fitted`: alpha's ends as stored widened, over their P-bits
    /// where the planes have them, as the decoder widens them.
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn lost(&self, fitted: &Fits<S, N>) -> U<S> {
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
        let mut lost = U::splat(simd, 0);
        let mut rest = self.any;
        while rest != 0 {
            let pixel = (rest.trailing_zeros() & 15) as usize;
            rest &= rest - 1;
            let w = level_weight(fitted.indices[pixel].cast_signed(), shape.index_bits);
            let decoded = decode(wide[0].cast_signed(), wide[1].cast_signed(), w);
            let other = self.at[pixel] & decoded.simd_ne(self.value[pixel]);
            lost += other.select(U::splat(simd, 1), U::splat(simd, 0));
        }
        lost
    }
}

/// Each pixel at 0 or 255 of `extremes` whose alpha decodes otherwise with
/// `ends` and `indices`, moved to the first level of least error of those
/// that keep its alpha, where that error is at most its own and the price,
/// each channel's by its weight; and `errors` changed by what each move
/// changes: [`Plane`](super::super::quick::Plane)'s own step, a lane a plane. A pixel's levels are
/// tried only where some lane's alpha decodes otherwise, and only those
/// that keep some such lane's alpha.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn priced<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<S, N>,
    ends: &Ends<S, N>,
    extremes: &Priced<S, N>,
    indices: &mut [U<S>; 16],
    errors: &mut U<S>,
) {
    let index_bits = extremes.shape.index_bits;
    let zero = I::splat(simd, 0);
    let (mut low, mut high) = ([zero; N], [zero; N]);
    let (mut alpha_low, mut alpha_high) = (zero, zero);
    for k in 0..N {
        low[k] = ends.wide[0][k].cast_signed();
        high[k] = ends.wide[1][k].cast_signed();
        alpha_low = extremes.alpha[k].select(low[k], alpha_low);
        alpha_high = extremes.alpha[k].select(high[k], alpha_high);
    }
    let price = I::splat(simd, extremes.price as i32);
    let mut rest = extremes.any;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        // The lanes whose pixel's alpha decodes otherwise at its level.
        let level = indices[pixel].cast_signed();
        let w = level_weight(level, index_bits);
        let value = extremes.value[pixel];
        let lost = extremes.at[pixel] & decode(alpha_low, alpha_high, w).simd_ne(value);
        if lost.to_bitmask() == 0 {
            continue;
        }
        let mut x = [zero; N];
        for (x, planes) in x.iter_mut().zip(&planes.x) {
            *x = planes[pixel].to_int::<I<S>>();
        }
        let current = error_at(planes, (&low, &high), &x, w);
        // Of the levels that keep alpha, the first of the least error. What
        // alpha decodes to moves one way from either end, so the levels that
        // keep it are a run from an end that does: up from the first, and
        // down from the second where the first does not; each run walked
        // while some lane's keeps it, of two alike the lower kept.
        let levels = tables::weights(index_bits);
        let most = I::splat(simd, i32::MAX);
        let up = lost & alpha_low.simd_eq(value);
        let down = lost & alpha_high.simd_eq(value) & !up;
        let (mut least, mut kept) = (most, zero);
        for (run, mut live) in [up, down].into_iter().enumerate() {
            for step in 0..levels.len() {
                let other = if run == 0 {
                    step
                } else {
                    levels.len() - 1 - step
                };
                let w = I::splat(simd, i32::from(levels[other]));
                live &= decode(alpha_low, alpha_high, w).simd_eq(value);
                if live.to_bitmask() == 0 {
                    break;
                }
                let error = error_at(planes, (&low, &high), &x, w);
                let under = if run == 0 {
                    error.simd_lt(least)
                } else {
                    error.simd_le(least)
                };
                let take = live & under;
                least = take.select(error, least);
                kept = take.select(I::splat(simd, other as i32), kept);
            }
        }
        let moved = lost & least.simd_lt(most) & least.simd_le(current + price);
        indices[pixel] = moved.select(kept.cast_unsigned(), indices[pixel]);
        *errors = moved.select(
            (*errors + least.cast_unsigned()) - current.cast_unsigned(),
            *errors,
        );
    }
}

/// A pixel's squared error at the weight `w`, each channel's by its
/// weight, its values `x` and the planes' ends `ends` as they widen.
#[cfg_attr(not(debug_assertions), inline(always))]
fn error_at<S: Simd, const N: usize>(
    planes: &Planes<S, N>,
    (low, high): (&[I<S>; N], &[I<S>; N]),
    x: &[I<S>; N],
    w: I<S>,
) -> I<S> {
    let mut error = I::splat(w.simd, 0);
    for k in 0..N {
        let off = decode(low[k], high[k], w) - x[k];
        error += planes.wi[k] * (off * off);
    }
    error
}

/// What alpha's ends must keep in sixteen planes, a lane a plane, as
/// exact extremes ask ([`Keep`](super::super::quick::Keep)): which channel of each plane is alpha,
/// and for each end the lanes where it is pinned and those where to 255.
pub(in crate::encode::analytic) struct Pins<S: Simd, const N: usize> {
    pub(in crate::encode::analytic) alpha: [M<S>; N],
    pub(in crate::encode::analytic) pinned: [M<S>; 2],
    pub(in crate::encode::analytic) high: [M<S>; 2],
    pub(in crate::encode::analytic) pinned_bits: [u16; 2],
    pub(in crate::encode::analytic) high_bits: [u16; 2],
    /// What a pinned end is, as stored and as it widens.
    pub(in crate::encode::analytic) code: [U<S>; 2],
    pub(in crate::encode::analytic) wide: [U<S>; 2],
}

impl<S: Simd, const N: usize> Pins<S, N> {
    /// The codes beside the end `end`'s real value in channel `k`,
    /// `values`, made its pin where the end is pinned there and its P-bit
    /// reaches the pin, `reach`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn apply(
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
    pub(in crate::encode::analytic) fn reach(&self, end: usize, ones: M<S>, paired: bool) -> M<S> {
        if paired {
            (ones & self.high[end]) | (!ones & !self.high[end])
        } else {
            ones | !ones
        }
    }

    /// The lanes where the setting of the P-bits `setting` cannot reach
    /// what is pinned, a bit each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn dead(&self, setting: [u8; 2], paired: bool) -> u16 {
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
