//! The lean fit's price of alpha's extremes: whole numbers in 32-bit
//! floats and integers, a pixel's error checked in every lane at once, and
//! in 64 bits a lane at a time where a metric's weights pass 32.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, mask32x16, u8x16, u32x16};

type F<S> = f32x16<S>;
type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;
type I<S> = i32x16<S>;

use crate::tables;

use super::super::{LANES, bit, level_weight};

/// The pixels at 0 or 255 of sixteen planes, a lane a plane: each lane's
/// that its plane fits, those of them at 255, and every lane's together, a
/// bit each.
#[derive(Clone, Copy)]
pub(in crate::encode::analytic) struct Extremes<S: Simd> {
    pub(in crate::encode::analytic) lanes: U<S>,
    pub(in crate::encode::analytic) high: U<S>,
    pub(in crate::encode::analytic) any: u16,
}

/// The lean fit's `priced` a lane a plane: each pixel of `extremes` whose alpha,
/// the channel of each lane's bit in `alpha`, decodes to something else
/// with `ends` and `indices`, moved to the first level of least error of
/// those that keep its alpha, where that error is at most its own and the
/// price, each channel's by its weight `w`. `extremes` gives each lane's
/// pixels at 0 or 255 that it fits, those of them at 255, and every lane's
/// together, a bit each; `x` the planes' pixels. Gives each channel's
/// change in squared error, unweighted, in each lane, or nothing where no
/// pixel decodes otherwise; `price` is with `index_bits`.
///
/// First each pixel's level is checked in every lane at once, and then
/// only the pixels some lane loses are tried at the levels that keep
/// their alpha: two passes, the second rare, so that the first holds few
/// values.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn priced<S: Simd, const N: usize>(
    simd: S,
    (x, extremes): (&[[F<S>; 16]; N], &Extremes<S>),
    (ends, w): (&[[F<S>; N]; 2], &[F<S>; N]),
    alpha: U<S>,
    (index_bits, price): (u8, u32),
    indices: &mut [U<S>; 16],
) -> Option<[I<S>; N]> {
    let zero = I::splat(simd, 0);
    let none = U::splat(simd, 0);
    let Extremes {
        lanes: extremes,
        high: highs,
        any,
    } = *extremes;
    let mut lanes = [alpha.simd_ne(none); N];
    let (mut alpha_low, mut alpha_high) = (zero, zero);
    for k in 0..N {
        lanes[k] = (alpha & U::splat(simd, 1 << k)).simd_ne(none);
        alpha_low = lanes[k].select(ends[0][k].to_int::<I<S>>(), alpha_low);
        alpha_high = lanes[k].select(ends[1][k].to_int::<I<S>>(), alpha_high);
    }
    let alpha_span = alpha_high - alpha_low;
    // The lanes whose pixel's alpha decodes otherwise at its level, a bit
    // each, and the pixels some lane loses.
    let mut lost = [0u16; 16];
    let mut losing = 0u16;
    let mut rest = any;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        let at = bit(simd, extremes, pixel);
        let value = bit(simd, highs, pixel).select(I::splat(simd, 255), zero);
        let w_now = level_weight(indices[pixel].cast_signed(), index_bits);
        let decoded = decode(alpha_low, alpha_span, w_now);
        let lanes = (at & decoded.simd_ne(value)).to_bitmask() as u16;
        lost[pixel] = lanes;
        losing |= u16::from(lanes != 0) << pixel;
    }
    if losing == 0 {
        return None;
    }
    let (mut low, mut span, mut wi) = ([zero; N], [zero; N], [zero; N]);
    for k in 0..N {
        low[k] = ends[0][k].to_int::<I<S>>();
        span[k] = ends[1][k].to_int::<I<S>>() - low[k];
        wi[k] = w[k].to_int::<I<S>>();
    }
    let levels = tables::weights(index_bits);
    let price = I::splat(simd, price as i32);
    let most = I::splat(simd, i32::MAX);
    let mut changes = [zero; N];
    let mut rest = losing;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        let lost = M::from_bitmask(simd, u64::from(lost[pixel]));
        let value = bit(simd, highs, pixel).select(I::splat(simd, 255), zero);
        let w_now = level_weight(indices[pixel].cast_signed(), index_bits);
        let mut xs = [zero; N];
        for (xs, x) in xs.iter_mut().zip(x) {
            *xs = x[pixel].to_int::<I<S>>();
        }
        let (current, now) = cost_at((&low, &span), &wi, &xs, w_now);
        // Of the levels that keep alpha, the first of the least error. What
        // alpha decodes to moves one way from either end, so the levels that
        // keep it are a run from an end that does: up from the first, and
        // down from the second where the first does not; each run walked
        // while some lane's keeps it, of two alike the lower kept.
        let up = lost & alpha_low.simd_eq(value);
        let down = lost & alpha_high.simd_eq(value) & !up;
        let (mut least, mut kept, mut squares) = (most, zero, now);
        for (run, mut live) in [up, down].into_iter().enumerate() {
            for step in 0..levels.len() {
                let level = if run == 0 {
                    step
                } else {
                    levels.len() - 1 - step
                };
                let w = I::splat(simd, i32::from(levels[level]));
                live &= decode(alpha_low, alpha_span, w).simd_eq(value);
                if live.to_bitmask() == 0 {
                    break;
                }
                let (cost, off) = cost_at((&low, &span), &wi, &xs, w);
                let under = if run == 0 {
                    cost.simd_lt(least)
                } else {
                    cost.simd_le(least)
                };
                let take = live & under;
                least = take.select(cost, least);
                kept = take.select(I::splat(simd, level as i32), kept);
                for (squares, &off) in squares.iter_mut().zip(&off) {
                    *squares = take.select(off, *squares);
                }
            }
        }
        let moved = lost & least.simd_lt(most) & least.simd_le(current + price);
        indices[pixel] = moved.select(kept.cast_unsigned(), indices[pixel]);
        for ((changes, &squares), &now) in changes.iter_mut().zip(&squares).zip(&now) {
            *changes += moved.select(squares - now, zero);
        }
    }
    Some(changes)
}

/// [`priced`] a lane at a time, each pixel's error in 64 bits, as
/// the lean fit's `priced` makes it: for weights whose sum is past what the
/// lanes' 32 bits hold.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn priced_alone<S: Simd, const N: usize>(
    simd: S,
    (x, extremes): (&[[F<S>; 16]; N], &Extremes<S>),
    (ends, w): (&[[F<S>; N]; 2], &[F<S>; N]),
    alpha: U<S>,
    (index_bits, price): (u8, u32),
    indices: &mut [U<S>; 16],
) -> Option<[I<S>; N]> {
    let mut values = [[[0u32; LANES]; 16]; N];
    let mut low = [[0i32; LANES]; N];
    let mut high = [[0i32; LANES]; N];
    let mut weight = [[0u32; LANES]; N];
    for k in 0..N {
        for (values, &x) in values[k].iter_mut().zip(&x[k]) {
            *values = x.to_int::<U<S>>().into();
        }
        low[k] = ends[0][k].to_int::<I<S>>().into();
        high[k] = ends[1][k].to_int::<I<S>>().into();
        weight[k] = w[k].to_int::<U<S>>().into();
    }
    let mut levels = [[0u32; LANES]; 16];
    for (levels, &index) in levels.iter_mut().zip(indices.iter()) {
        *levels = index.into();
    }
    let lanes: [u32; LANES] = extremes.lanes.into();
    let highs: [u32; LANES] = extremes.high.into();
    let alphas: [u32; LANES] = alpha.into();
    let weights = tables::weights(index_bits);
    let decode =
        |w: i32, k: usize, lane: usize| ((64 - w) * low[k][lane] + w * high[k][lane] + 32) >> 6;
    let mut changes = [[0i32; LANES]; N];
    let mut moved = false;
    for lane in 0..LANES {
        let at = (alphas[lane].trailing_zeros() as usize).min(N - 1);
        let mut rest = lanes[lane] & 0xFFFF;
        while rest != 0 {
            let pixel = (rest.trailing_zeros() & 15) as usize;
            rest &= rest - 1;
            let value = if highs[lane] >> pixel & 1 != 0 {
                255
            } else {
                0
            };
            let index = levels[pixel][lane] as usize;
            let (mut current, mut kept) = (0u64, false);
            let mut best: Option<(usize, u64)> = None;
            for (level, &w) in weights.iter().enumerate() {
                let (mut cost, mut exact) = (0u64, true);
                for k in 0..N {
                    let decoded = decode(i32::from(w), k, lane);
                    exact &= k != at || decoded == value;
                    let off = u64::from(decoded.abs_diff(values[k][pixel][lane] as i32));
                    cost += u64::from(weight[k][lane]) * off * off;
                }
                if level == index {
                    (current, kept) = (cost, exact);
                }
                if exact && best.is_none_or(|(_, least)| cost < least) {
                    best = Some((level, cost));
                }
            }
            if let Some((level, cost)) = best
                && !kept
                && cost <= current + u64::from(price)
            {
                levels[pixel][lane] = level as u32;
                moved = true;
                for (k, changes) in changes.iter_mut().enumerate() {
                    let x = values[k][pixel][lane] as i32;
                    let new = decode(i32::from(weights[level]), k, lane) - x;
                    let old = decode(i32::from(weights[index]), k, lane) - x;
                    changes[lane] += new * new - old * old;
                }
            }
        }
    }
    if !moved {
        return None;
    }
    for (index, levels) in indices.iter_mut().zip(&levels) {
        *index = U::from_slice(simd, levels);
    }
    let mut out = [I::splat(simd, 0); N];
    for (out, changes) in out.iter_mut().zip(&changes) {
        *out = I::from_slice(simd, changes);
    }
    Some(out)
}

/// A pixel's squared error at the weight `w`, each channel's by its weight
/// `wi`, its values `x` and the ends as they widen, the first and the step
/// to the second; and each channel's squared error alone.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn cost_at<S: Simd, const N: usize>(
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

/// The value decoded at the weight `w` between the ends as they widen, the
/// first `low` and the step to the second `span`: the format's
/// interpolation, `(64 - w) low + w high + 32` over 64 and its floor, which
/// is `low` and the floor of `w span + 32` over 64.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn decode<S: Simd>(low: I<S>, span: I<S>, w: I<S>) -> I<S> {
    low + ((w * span + I::splat(low.simd, 32)) >> 6)
}

/// What alpha's ends must keep, a plane's worth: [`super::Pins`] for one
/// lane, its place among the plane's channels at `at`, 4 for none.
#[derive(Clone, Copy, Debug)]
pub(in crate::encode::analytic) struct Pins {
    pub(in crate::encode::analytic) at: u32,
    pub(in crate::encode::analytic) high: bool,
    pub(in crate::encode::analytic) low: bool,
    pub(in crate::encode::analytic) every: bool,
    /// The pixels at 255, and those at 0 or 255, a bit each.
    pub(in crate::encode::analytic) at_high: u16,
    pub(in crate::encode::analytic) extremes: u16,
}

impl Pins {
    pub(in crate::encode::analytic) const NONE: Self = Self {
        at: 4,
        high: false,
        low: false,
        every: false,
        at_high: 0,
        extremes: 0,
    };

    /// The pins of a plane over the pixels `present` whose alpha is
    /// `alpha`, alpha its `at`th channel: [`super::pins_of`].
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn of<S: Simd>(
        simd: S,
        alpha: &[u8; 16],
        present: u16,
        at: u32,
    ) -> Self {
        let alpha = u8x16::from_slice(simd, alpha);
        let at_high = alpha.simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16;
        let at_low = alpha.simd_eq(u8x16::splat(simd, 0)).to_bitmask() as u16;
        let (at_high, at_low) = (at_high & present, at_low & present);
        let (high, low) = (at_high != 0, at_low != 0);
        if !high && !low {
            return Self::NONE;
        }
        let other = present & !(at_high | at_low) != 0;
        Self {
            at,
            high,
            low,
            every: !other && high != low,
            at_high,
            extremes: at_high | at_low,
        }
    }
}
