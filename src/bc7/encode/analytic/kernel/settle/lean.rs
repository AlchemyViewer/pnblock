//! The lean fit's price of alpha's extremes where a metric's weights pass
//! what 32 bits hold: in 64 bits, a lane at a time.

use fearless_simd::prelude::*;

use super::super::super::UNLIMITED;
use super::super::{F, I, LANES, U};
use super::Priced;

use crate::bc7::encode::scalar::interpolate;
use crate::bptc;

/// [`super::priced`] a lane at a time, each pixel's error in 64 bits, as
/// the lean fit's `priced` makes it: for weights whose sum is past what the
/// lanes' 32 bits hold.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn priced_alone<S: Simd, const N: usize>(
    simd: S,
    (x, extremes): (&[[F<S>; 16]; N], &Priced<S, N>),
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
