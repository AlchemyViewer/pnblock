//! The lean fit's pins and price of alpha's extremes: made in vectors from
//! each plane's pixels at 0 and 255, and where a metric's weights pass what
//! 32 bits hold, the price in 64 bits, a lane at a time.

use fearless_simd::prelude::*;

use super::super::super::UNLIMITED;
use super::super::{F, I, LANES, M, U, bit};
use super::{Pins, Priced};

use crate::bc7::encode::fit::planes::Shape;
use crate::bc7::encode::scalar::interpolate;
use crate::bptc;

/// The pixels of sixteen planes, a lane a plane, whose alpha is 255 and
/// those whose alpha is 0, a bit each, of the pixels each plane fits, and
/// nothing in a plane without alpha or whose alpha has no weight; whether
/// each plane fits a pixel at neither; and every plane's pixels at either,
/// a bit each. What the lean fit's pins and price of alpha's extremes are
/// made of.
#[derive(Clone, Copy)]
pub(in crate::bc7::encode::analytic) struct Extremes<S: Simd> {
    pub(in crate::bc7::encode::analytic) high: U<S>,
    pub(in crate::bc7::encode::analytic) low: U<S>,
    pub(in crate::bc7::encode::analytic) other: M<S>,
    pub(in crate::bc7::encode::analytic) any: u16,
}

/// [`super::pins_of`] of the planes whose pixels at 0 and 255 are
/// `extremes`, alpha their channel of `alpha`'s bit, their real endpoints
/// `targets`, stored as `shape`: the same pins, made in every lane at once
/// in place of a lane at a time. Nothing where no plane has any.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn pins_in<S: Simd, const N: usize>(
    simd: S,
    extremes: &Extremes<S>,
    alpha: U<S>,
    targets: &[[F<S>; N]; 2],
    shape: Shape,
) -> Option<Pins<S, N>> {
    if extremes.any == 0 {
        return None;
    }
    let zero = U::splat(simd, 0);
    let at_high = extremes.high.simd_ne(zero);
    let at_low = extremes.low.simd_ne(zero);
    let has = at_high | at_low;
    // Each plane's alpha among its channels, and which end is the higher in
    // alpha, by the real endpoints.
    let none = M::from_bitmask(simd, 0);
    let mut alpha_lanes = [none; N];
    let mut second_high = none;
    for k in 0..N {
        alpha_lanes[k] = has & bit(simd, alpha, k);
        second_high |= alpha_lanes[k] & targets[0][k].simd_le(targets[1][k]);
    }
    // Both ends pinned to the one extreme where every pixel is at it; else
    // the higher end to 255 where the subset holds it, the other to 0.
    let one = !extremes.other & (at_high ^ at_low);
    let rest = !one;
    let first = !second_high;
    let pinned = [
        one | (rest & ((at_high & first) | (at_low & second_high))),
        one | (rest & ((at_high & second_high) | (at_low & first))),
    ];
    let high = [
        (one & at_high) | (rest & at_high & first),
        (one & at_high) | (rest & at_high & second_high),
    ];
    let most = (1u32 << shape.bits) - 1;
    Some(Pins {
        alpha: alpha_lanes,
        pinned,
        high,
        pinned_bits: [pinned[0].to_bitmask() as u16, pinned[1].to_bitmask() as u16],
        high_bits: [high[0].to_bitmask() as u16, high[1].to_bitmask() as u16],
        code: [
            high[0].select(U::splat(simd, most), zero),
            high[1].select(U::splat(simd, most), zero),
        ],
        wide: [
            high[0].select(U::splat(simd, 255), zero),
            high[1].select(U::splat(simd, 255), zero),
        ],
    })
}

/// [`super::extremes_of`] of the planes whose pixels at 0 and 255 are
/// `extremes`, whose pins are `pins`, stored as `shape`, at a price of
/// `price`: each pixel's lanes at either, and its alpha there, read from the
/// bits in place of the pixels, and written in `at` and `value`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn priced_of<'a, S: Simd, const N: usize>(
    simd: S,
    extremes: &Extremes<S>,
    (pins, shape, price): (&Pins<S, N>, Shape, u32),
    (value, at): (&'a mut [I<S>; 16], &'a mut [M<S>; 16]),
) -> Priced<'a, S, N> {
    let zero = I::splat(simd, 0);
    let top = I::splat(simd, 255);
    let either = extremes.high | extremes.low;
    for pixel in 0..16 {
        at[pixel] = bit(simd, either, pixel);
        value[pixel] = bit(simd, extremes.high, pixel).select(top, zero);
    }
    Priced {
        alpha: pins.alpha,
        value,
        at,
        any: extremes.any,
        shape,
        price,
    }
}

/// [`super::priced`] a lane at a time, each pixel's error in 64 bits, as
/// the lean fit's `priced` makes it: for weights whose sum is past what the
/// lanes' 32 bits hold.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn priced_alone<S: Simd, const N: usize>(
    simd: S,
    (x, extremes): (&[[F<S>; 16]; N], &Priced<'_, S, N>),
    (ends, w): (&[[F<S>; N]; 2], &[F<S>; N]),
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
    // Each lane's pixels at a price and those of them at 255, a bit each,
    // and its alpha's place among its channels.
    let (mut lanes, mut highs, mut alphas) = ([0u32; LANES], [0u32; LANES], [0u32; LANES]);
    for pixel in 0..16 {
        let at = extremes.at[pixel].to_bitmask();
        let value: [i32; LANES] = extremes.value[pixel].into();
        for lane in 0..LANES {
            if at >> lane & 1 != 0 {
                lanes[lane] |= 1 << pixel;
                highs[lane] |= u32::from(value[lane] == 255) << pixel;
            }
        }
    }
    for (k, alpha) in extremes.alpha.iter().enumerate() {
        let bits = alpha.to_bitmask();
        for (lane, alphas) in alphas.iter_mut().enumerate() {
            *alphas |= ((bits >> lane & 1) as u32) << k;
        }
    }
    let (index_bits, price) = (extremes.shape.index_bits, extremes.price);
    let weights = bptc::weights(index_bits);
    let decode = |w: i32, k: usize, lane: usize| interpolate(low[k][lane], high[k][lane], w);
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
                && (price == UNLIMITED || cost <= current + u64::from(price))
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
