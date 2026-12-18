//! The quick fit's stages for planes whose pixels each count by scales
//! of their own: colour by how much of it can show
//! ([`Visible`](crate::bc7::encode::visible::Visible)), a colour scale and an
//! alpha scale a pixel, in 32nds.
//!
//! A pixel's error is its colour channels' squared error times its colour
//! scale and its alpha's times its alpha scale. The stages are the quick
//! fit's ([`fit_quick`](super::fit_quick)), each with the scales:
//!
//! - **Assign:** the subset's scatter with each pixel weighed by the sum of
//!   its channels' scales, the axis from it as the quick fit finds one, and
//!   the levels spread over the places of the pixels that count;
//! - **Solve:** the least squares of each channel with the scales of its
//!   kind, colour or alpha: `n`, `W1`, `W2`, the sums and `w x` taken with
//!   them;
//! - **Round:** each channel's form from its own kind's sums, and a
//!   setting's forms summed each over its `n^2`, which puts them in one
//!   measure;
//! - **Index:** each pixel's level along the line and the nearer of it and
//!   the next, by its own weights: on a plane of colour alone, or of alpha
//!   alone, the scale is common to the pixel's channels and the level is
//!   the unscaled one; on a plane of colour and alpha, colour by its scale
//!   but no less than 1 and alpha by its own. The error is by the scales.
//! - **Settle:** the price of a pixel at 0 or 255, each channel's change
//!   by the pixel's own scales.
//!
//! A kind of channel whose scales are all nothing in a plane, colour that
//! never shows, is fitted as though each were 1 and counts nothing.
//!
//! The sums of scales are whole numbers under 2^24, exact: a scale is at
//! most 32, so `sum s t x` is at most `16 * 32 * 64 * 255`. What is made of
//! them is not: `n` is a sum of scales up to 512, and `n W2 - W1^2`, `Q`
//! and the scatter pass 2^24. Those products are taken as two operations,
//! never fused, in a fixed order, so every instruction set makes the same
//! floats. Index and the price are whole numbers in 32 bits: a pixel's
//! weights sum to at most 128, a projection times 128 is under 2^31, and
//! sixteen pixels' error under 2^28.

use fearless_simd::prelude::*;

use crate::bc7::block::PBits;
use crate::bptc;

use super::super::{Tuning, UNLIMITED, price_in};
use super::assign::{axis, under};
use super::index::levels_at;
use super::layout::{SETTING_COUNTS, SETTINGS, Shape};
use super::round::{Candidates, about, beside, ends_of, least_form, least_pair};
use super::settle::{Pins, Priced, extremes_of, pins_of};
use super::solve::clamp;
use super::{Ends, F, Fits, I, M, Pack, Planes, U, decode, level_weight, pick};

/// Each pixel's scales of sixteen planes, a lane a plane: its colour
/// scale and its alpha scale, whole numbers in floats, nothing for a pixel
/// the plane does not fit; and for each of the planes' channels, the lanes
/// where it is alpha.
#[derive(Clone, Copy)]
pub(in crate::bc7::encode::analytic) struct Scales<S: Simd, const N: usize> {
    pub(in crate::bc7::encode::analytic) color: [F<S>; 16],
    pub(in crate::bc7::encode::analytic) alpha: [F<S>; 16],
    pub(in crate::bc7::encode::analytic) is_alpha: [M<S>; N],
}

impl<S: Simd, const N: usize> Scales<S, N> {
    /// The scale of the channel `k` of the pixel `pixel`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn at(&self, k: usize, pixel: usize) -> F<S> {
        pick(self.is_alpha[k], self.alpha[pixel], self.color[pixel])
    }

    /// The lanes whose plane holds alpha and colour both.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mixed(&self) -> M<S> {
        let simd = self.color[0].simd;
        let none = M::from_bitmask(simd, 0);
        if N == 1 {
            return none;
        }
        let (mut alpha, mut color) = (none, none);
        for &is_alpha in &self.is_alpha {
            alpha |= is_alpha;
            color |= !is_alpha;
        }
        alpha & color
    }

    /// The scales the fit is made with, of the pixels `keep` holds: each
    /// kind's as they are, but where a kind's are all nothing in a lane,
    /// colour that never shows, each 1.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn fitted(&self, keep: &[M<S>; 16]) -> Self {
        let simd = self.color[0].simd;
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let (mut color, mut alpha) = (zero, zero);
        for (pixel, &keep) in keep.iter().enumerate() {
            color += pick(keep, self.color[pixel], zero);
            alpha += pick(keep, self.alpha[pixel], zero);
        }
        let (no_color, no_alpha) = (color.simd_eq(zero), alpha.simd_eq(zero));
        let mut fitted = *self;
        for (pixel, &keep) in keep.iter().enumerate() {
            let ones = pick(keep, one, zero);
            fitted.color[pixel] = pick(no_color, ones, pick(keep, self.color[pixel], zero));
            fitted.alpha[pixel] = pick(no_alpha, ones, pick(keep, self.alpha[pixel], zero));
        }
        fitted
    }
}

/// What the first assignment of sixteen Scaled planes gives, a lane a
/// plane: each channel's sum of its scales, `n`, its sums of them times
/// the pixels, of the assignment's weights and of their squares, `Q`, and
/// its real endpoints; and the lanes whose plane has no axis, a bit each.
pub(in crate::bc7::encode::analytic) struct First<S: Simd, const N: usize> {
    n: [F<S>; N],
    sum: [F<S>; N],
    w1: [F<S>; N],
    w2: [F<S>; N],
    q: [F<S>; N],
    pub(in crate::bc7::encode::analytic) targets: [[F<S>; N]; 2],
    flat: u16,
}

/// The first assignment of the Scaled planes `planes`, of `index_bits`-bit
/// indices, with the scales `scales` (as fitted): each pixel's weight,
/// that of the level it is assigned, and the lanes with no axis.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn spread<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    scales: &Scales<S, N>,
    index_bits: u8,
    tuning: &Tuning,
) -> ([F<S>; 16], u16) {
    let (omega, scatter) = scatter_of(simd, planes, scales);
    let ones = [F::splat(simd, 1.0); N];
    let (axis, flat) = axis::<S, N>(&scatter, &ones, tuning.fit_turns);
    let weight = weights_along(simd, planes, (&omega, &axis), index_bits, tuning);
    (weight, flat)
}

/// Each pixel's weight for the axis of the Scaled planes `planes`, the sum
/// of its channels' scales `scales`, and the planes' scatter matrix by
/// those weights times their sum, for [`spread`].
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn scatter_of<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    scales: &Scales<S, N>,
) -> ([F<S>; 16], [[F<S>; N]; N]) {
    let zero = F::splat(simd, 0.0);
    let x = planes.x;
    // Each pixel's weight for the axis, the sum of its channels' scales,
    // nothing outside the subset: whole numbers.
    let mut omega = [zero; 16];
    for (pixel, omega) in omega.iter_mut().enumerate() {
        let mut total = scales.at(0, pixel);
        for k in 1..N {
            total += scales.at(k, pixel);
        }
        *omega = pick(planes.keep[pixel], total, zero);
    }
    // Each channel's value at the first pixel that counts, which the sums
    // are taken about: the scatter is the same about any point, and a plane
    // nearly of one value keeps sums that are small and exact, and with them
    // its axis, where about nothing they pass 2^24 and its trace rounds to
    // nothing or under.
    let mut origin = [zero; N];
    for pixel in (0..16).rev() {
        let counts = omega[pixel].simd_gt(zero);
        for k in 0..N {
            origin[k] = pick(counts, x[k][pixel], origin[k]);
        }
    }
    // The weighed sums about it: `W`, each channel's `sum w x`, each two's
    // `sum w x x'`, the last in the pixels' order, not exact past 2^24.
    let mut total = omega[0];
    for &omega in &omega[1..] {
        total += omega;
    }
    let mut apart = [[zero; 16]; N];
    for k in 0..N {
        for pixel in 0..16 {
            apart[k][pixel] = x[k][pixel] - origin[k];
        }
    }
    let mut sum = [zero; N];
    let mut products = [[zero; N]; N];
    for c in 0..N {
        let mut weighed = [zero; 16];
        for (pixel, weighed) in weighed.iter_mut().enumerate() {
            *weighed = omega[pixel] * apart[c][pixel];
        }
        let mut s = weighed[0];
        for &w in &weighed[1..] {
            s += w;
        }
        sum[c] = s;
        for d in c..N {
            let mut p = weighed[0] * apart[d][0];
            for pixel in 1..16 {
                p += weighed[pixel] * apart[d][pixel];
            }
            products[c][d] = p;
            products[d][c] = p;
        }
    }
    // The scatter matrix times `W`, each product apart.
    let mut s = products;
    for c in 0..N {
        for d in 0..N {
            let whole = total * products[c][d];
            let means = sum[c] * sum[d];
            s[c][d] = whole - means;
        }
    }
    (omega, s)
}

/// Each pixel's weight, that of the level it is assigned, along the axis
/// `axis` of the planes `planes`, of `index_bits`-bit indices, between the
/// least and greatest places of the pixels whose weight `omega` counts, as
/// the tuning `tuning` insets them, for [`spread`].
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn weights_along<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    (omega, axis): (&[F<S>; 16], &[F<S>; N]),
    index_bits: u8,
    tuning: &Tuning,
) -> [F<S>; 16] {
    let zero = F::splat(simd, 0.0);
    let x = planes.x;
    // Each pixel's place along the axis, and the least and greatest of
    // those of the pixels that count.
    let mut at = [zero; 16];
    let mut low = F::splat(simd, f32::INFINITY);
    let mut high = F::splat(simd, f32::NEG_INFINITY);
    for (pixel, at) in at.iter_mut().enumerate() {
        let mut place = zero;
        for k in 0..N {
            place += axis[k] * x[k][pixel];
        }
        *at = place;
        let counts = omega[pixel].simd_gt(zero);
        low = low.min(pick(counts, place, F::splat(simd, f32::INFINITY)));
        high = high.max(pick(counts, place, F::splat(simd, f32::NEG_INFINITY)));
    }
    let span = high - low;
    let [inset_low, inset_high] = tuning.insets[0];
    let from = low + F::splat(simd, inset_low) * span;
    let to = high - F::splat(simd, inset_high) * span;
    let reach = to - from;
    let levels = bptc::weights(index_bits);
    let mut weight = [zero; 16];
    if index_bits == 2 {
        for pair in levels.windows(2) {
            let middle = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
            let step = F::splat(simd, f32::from(pair[1] - pair[0]));
            for (weight, &at) in weight.iter_mut().zip(&at) {
                *weight += pick(at.simd_gt(middle), step, zero);
            }
        }
    } else {
        let mut middles = [zero; 15];
        for (middle, pair) in middles.iter_mut().zip(levels.windows(2)) {
            *middle = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
        }
        for (weight, &at) in weight.iter_mut().zip(&at) {
            let count = if index_bits == 3 {
                under::<S, 7>(simd, at, &middles)
            } else {
                under::<S, 15>(simd, at, &middles)
            };
            *weight = level_weight(count, index_bits).to_float::<F<S>>();
        }
    }
    weight
}

/// The real endpoints of least squares that the first assignment's
/// weights `weight` give the Scaled planes `planes`, each channel with the
/// scales of its kind `scales` (as fitted): the mean and a step from it
/// along the line, each held within 0 and 255.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn solve<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    scales: &Scales<S, N>,
    (weight, flat): ([F<S>; 16], u16),
) -> First<S, N> {
    let zero = F::splat(simd, 0.0);
    let x = planes.x;
    // Each kind's sums of its scales, of them by the weights and by their
    // squares: whole numbers under 2^24, exact.
    let mut kinds = [[zero; 3]; 2];
    for pixel in 0..16 {
        for (kind, scale) in [scales.color[pixel], scales.alpha[pixel]]
            .into_iter()
            .enumerate()
        {
            let t = scale * weight[pixel];
            kinds[kind][0] += scale;
            kinds[kind][1] += t;
            kinds[kind][2] += t * weight[pixel];
        }
    }
    let mut first = First {
        n: [zero; N],
        sum: [zero; N],
        w1: [zero; N],
        w2: [zero; N],
        q: [zero; N],
        targets: [[zero; N]; 2],
        flat,
    };
    for k in 0..N {
        let alpha = scales.is_alpha[k];
        let n = pick(alpha, kinds[1][0], kinds[0][0]);
        let w1 = pick(alpha, kinds[1][1], kinds[0][1]);
        let w2 = pick(alpha, kinds[1][2], kinds[0][2]);
        // The channel's sums of its scales times its pixels and times the
        // weights too: whole numbers under 2^24.
        let (mut sum, mut wx) = (zero, zero);
        for pixel in 0..16 {
            let sx = scales.at(k, pixel) * x[k][pixel];
            sum += sx;
            wx += sx * weight[pixel];
        }
        // `n W2 - W1^2` and `Q = n wx - s W1`, each product apart.
        let divisor = n * w2 - w1 * w1;
        let q = n * wx - sum * w1;
        let one_level = divisor.simd_eq(zero);
        let over = F::splat(simd, 1.0) / (n * divisor);
        let rest = F::splat(simd, 64.0) * n - w1;
        let mean = sum / n;
        let low = mean - (q * w1) * over;
        let high = mean + (q * rest) * over;
        first.targets[0][k] = clamp(pick(one_level, mean, low));
        first.targets[1][k] = clamp(pick(one_level, mean, high));
        (
            first.n[k],
            first.sum[k],
            first.w1[k],
            first.w2[k],
            first.q[k],
        ) = (n, sum, w1, w2, q);
    }
    first
}

/// Each setting of the P-bits of row `KIND` rounded, as
/// [`round::each_setting`](super::round::each_setting) rounds them, each
/// channel's form from its own kind's sums, and each setting's forms
/// summed each over its `n^2`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn each_setting<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    first: &First<S, N>,
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Candidates<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let alone = settings.len() == 1;
    let rows = if alone { 1 } else { 2 };
    let row_bits = if alone {
        [u32::from(settings[0][0]); 2]
    } else {
        [0, 1]
    };
    let ones = [M::from_bitmask(simd, 0), M::from_bitmask(simd, 0xFFFF)];
    let mut values = [[U::splat(simd, 0); N]; 2];
    for (values, targets) in values.iter_mut().zip(&first.targets) {
        for (value, &target) in values.iter_mut().zip(targets) {
            *value = target.to_int::<I<S>>().cast_unsigned();
        }
    }
    let zero = F::splat(simd, 0.0);
    let mut uppers = [[[0u16; 2]; N]; 4];
    let mut totals = [zero; 4];
    for k in 0..N {
        let (n, w1, w2) = (first.n[k], first.w1[k], first.w2[k]);
        let a = w2;
        let twice_b = F::splat(simd, 2.0) * (F::splat(simd, 64.0) * w1 - w2);
        let g = F::splat(simd, 4096.0) * n - F::splat(simd, 128.0) * w1 + w2;
        let q = F::splat(simd, 128.0) * first.q[k];
        let sum = first.sum[k];
        let measure = F::splat(simd, 1.0) / (n * n);
        let turn_lanes = first.targets[0][k].simd_gt(first.targets[1][k]);
        let turned = turn_lanes.to_bitmask() as u16;
        let mut t0 = [[zero; 2]; 2];
        let mut t1 = [[zero; 2]; 2];
        let mut cross = [[zero; 2]; 2];
        let mut e1 = [[zero; 2]; 2];
        for row in 0..rows {
            let p = U::splat(simd, row_bits[row]);
            let mut low = beside(values[0][k], precision, paired, p);
            let mut high = beside(values[1][k], precision, paired, p);
            if let Some(pins) = pins {
                let row_ones = ones[(row_bits[row] & 1) as usize];
                pins.apply(&mut low, 0, k, pins.reach(0, row_ones, paired));
                pins.apply(&mut high, 1, k, pins.reach(1, row_ones, paired));
            }
            let e0 = [about(n, low[1], sum), about(n, low[3], sum)];
            e1[row] = [about(n, high[1], sum), about(n, high[3], sum)];
            for l in 0..2 {
                t0[row][l] = e0[l] * (g * e0[l] + q);
                cross[row][l] = twice_b * e0[l];
                t1[row][l] = e1[row][l] * (a * e1[row][l] - q);
            }
        }
        for (s, setting) in settings.iter().enumerate() {
            let (r0, r1) = if alone {
                (0, 0)
            } else {
                (usize::from(setting[0] & 1), usize::from(setting[1] & 1))
            };
            let mut forms = [[zero; 2]; 2];
            for (l, forms) in forms.iter_mut().enumerate() {
                for (h, form) in forms.iter_mut().enumerate() {
                    *form = t0[r0][l] + cross[r0][l] * e1[r1][h] + t1[r1][h];
                }
            }
            let (least, l, h) = least_pair(&forms, turn_lanes, turned);
            uppers[s][k] = [l, h];
            if !alone {
                totals[s] += measure * least;
            }
        }
    }
    Candidates {
        values,
        uppers,
        totals,
    }
}

/// The last indices of the Scaled planes `planes` against their endpoints
/// `ends`, of `index_bits` bits, and the error of each subset's pixels by
/// the scales `scales`: the quick fit's corrected indices, each pixel's
/// projection and the comparison of its two levels by its own weights,
/// which are 1 on a plane of one kind of channel, and on a plane of both
/// its colour scale, but no less than 1, and its alpha scale.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn corrected<S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    ends: &Ends<S, N>,
    index_bits: u8,
) -> ([U<S>; 16], U<S>) {
    let line = line_of(simd, scales, ends, index_bits);
    let mut indices = [U::splat(simd, 0); 16];
    let mut total = I::splat(simd, 0);
    for (pixel, index) in indices.iter_mut().enumerate() {
        let weights = weights_at(simd, scales, line.mixed, pixel);
        let place = turned_at(simd, planes, &line, &weights.0, pixel);
        let levels = levels_at(simd, (place.turned, place.past), &place.points, index_bits);
        let (nearer, error) = nearer_at(simd, planes, &line, levels, &weights, (pixel, index_bits));
        *index = nearer;
        total += error;
    }
    (indices, total.cast_unsigned())
}

/// The line between the ends of Scaled planes as they widen, a lane a
/// plane, for [`corrected`]: each channel's first end and the step to the
/// second; the factors of the line's length that are the points of the
/// lower half's levels and the midpoints between them, `count` of them;
/// and the lanes whose plane holds colour and alpha both.
struct Line<S: Simd, const N: usize> {
    from: [I<S>; N],
    span: [I<S>; N],
    factors: [i32; 15],
    count: usize,
    mixed: M<S>,
}

/// The line between the ends `ends` of the planes the scales `scales` are
/// of, of `index_bits`-bit indices.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn line_of<S: Simd, const N: usize>(
    simd: S,
    scales: &Scales<S, N>,
    ends: &Ends<S, N>,
    index_bits: u8,
) -> Line<S, N> {
    let levels = bptc::weights(index_bits);
    let half = levels.len() / 2 - 1;
    let zero = I::splat(simd, 0);
    let mixed = scales.mixed();
    let mut from = [zero; N];
    let mut span = [zero; N];
    for k in 0..N {
        from[k] = ends.wide[0][k].to_int::<I<S>>();
        span[k] = ends.wide[1][k].to_int::<I<S>>() - from[k];
    }
    // The points of the levels and the midpoints between them, a factor of
    // the line's length each.
    let mut factors = [0i32; 15];
    let mut count = 0;
    for level in 0..=half {
        factors[count] = 2 * i32::from(levels[level]);
        count += 1;
        if level < half {
            factors[count] = i32::from(levels[level] + levels[level + 1]);
            count += 1;
        }
    }
    Line {
        from,
        span,
        factors,
        count,
        mixed,
    }
}

/// The weights of the pixel `pixel` for its level, by `chooser`, and for
/// its error, by `counted`: each channel's scale, which for the level is 1
/// unless its plane holds colour and alpha both (`mixed`), and there is
/// no less than 1 for colour.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn weights_at<S: Simd, const N: usize>(
    simd: S,
    scales: &Scales<S, N>,
    mixed: M<S>,
    pixel: usize,
) -> ([I<S>; N], [I<S>; N]) {
    let zero = I::splat(simd, 0);
    let one = I::splat(simd, 1);
    let mut chooser = [zero; N];
    let mut counted = [zero; N];
    for k in 0..N {
        let scale = scales.at(k, pixel);
        let own = pick(scales.is_alpha[k], scale, scale.max(F::splat(simd, 1.0)));
        chooser[k] = mixed.select(own.to_int::<I<S>>(), one);
        counted[k] = scale.to_int::<I<S>>();
    }
    (chooser, counted)
}

/// A pixel's projection on the line, times 128, turned about the middle
/// where it is past it, and where it was; and the points of the lower
/// half's levels on the line as the pixel's weights measure it.
struct Projection<S: Simd> {
    turned: I<S>,
    past: M<S>,
    points: [I<S>; 15],
}

/// The projection of the pixel `pixel` from the line's first end, by the
/// weights `chooser`, and the points of the levels, for [`corrected`].
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn turned_at<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    line: &Line<S, N>,
    chooser: &[I<S>; N],
    pixel: usize,
) -> Projection<S> {
    let zero = I::splat(simd, 0);
    let one = I::splat(simd, 1);
    let mut length = zero;
    let mut place = zero;
    for k in 0..N {
        let x = planes.x[k][pixel].to_int::<I<S>>();
        length += chooser[k] * (line.span[k] * line.span[k]);
        place += chooser[k] * (line.span[k] * (x - line.from[k]));
    }
    let mut points = [zero; 15];
    for (point, &factor) in points.iter_mut().zip(&line.factors[..line.count]) {
        *point = length * factor;
    }
    let (middle, wide) = (length << 6, (length << 7) + one);
    let scaled = place << 7;
    let past = scaled.simd_gt(middle);
    Projection {
        turned: past.select(wide - scaled, scaled),
        past,
        points,
    }
}

/// Of the levels `level` and `other` of the pixel `pixel`, the one that
/// decodes nearer by the weights `chooser`, the lower of two as near: its
/// index, and its error by the weights `counted`, where the pixel counts.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn nearer_at<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    line: &Line<S, N>,
    (level, other): (I<S>, I<S>),
    (chooser, counted): &([I<S>; N], [I<S>; N]),
    (pixel, index_bits): (usize, u8),
) -> (U<S>, I<S>) {
    let zero = I::splat(simd, 0);
    let near = level_weight(level, index_bits);
    let far = level_weight(other, index_bits);
    let (mut least, mut error) = (zero, zero);
    let (mut least_counted, mut error_counted) = (zero, zero);
    for k in 0..N {
        let x = planes.x[k][pixel].to_int::<I<S>>();
        let a = decode(line.from[k], line.span[k], near) - x;
        let b = decode(line.from[k], line.span[k], far) - x;
        let (a, b) = (a * a, b * b);
        least += chooser[k] * a;
        error += chooser[k] * b;
        least_counted += counted[k] * a;
        error_counted += counted[k] * b;
    }
    let take = error.simd_lt(least) | (error.simd_eq(least) & other.simd_lt(level));
    let keep = planes.keep[pixel];
    (
        keep.select(take.select(other, level), zero).cast_unsigned(),
        keep.select(take.select(error_counted, least_counted), zero),
    )
}

/// A pixel's squared error at the weight `w`, each channel's by its scale
/// `scale`, its values `x` and the ends as they widen, the first and the
/// step to the second.
#[cfg_attr(not(debug_assertions), inline(always))]
fn cost_at<S: Simd, const N: usize>(
    (low, span): (&[I<S>; N], &[I<S>; N]),
    scale: &[I<S>; N],
    x: &[I<S>; N],
    w: I<S>,
) -> I<S> {
    let mut cost = I::splat(w.simd, 0);
    for k in 0..N {
        let off = decode(low[k], span[k], w) - x[k];
        cost += scale[k] * (off * off);
    }
    cost
}

/// Each pixel at 0 or 255 of `extremes` whose alpha decodes otherwise with
/// `ends` and `indices`, moved to the first level of least error of those
/// that keep its alpha, where that error is at most its own and the price,
/// or wherever one keeps it at a price no error reaches, each channel's by
/// the pixel's scales: the quick fit's step
/// ([`settle::priced`](super::settle::priced)) with the scales. Gives the
/// change in each lane's error, or nothing where no pixel moves.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn priced<S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    ends: &Ends<S, N>,
    extremes: &Priced<'_, S, N>,
    indices: &mut [U<S>; 16],
) -> Option<I<S>> {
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
    let mut changes = zero;
    let mut moved_any = false;
    let mut rest = extremes.any;
    while rest != 0 {
        let pixel = (rest.trailing_zeros() & 15) as usize;
        rest &= rest - 1;
        let level = indices[pixel].cast_signed();
        let w = level_weight(level, index_bits);
        let value = extremes.value[pixel];
        let lost = extremes.at[pixel] & decode(alpha_low, alpha_span, w).simd_ne(value);
        if lost.to_bitmask() == 0 {
            continue;
        }
        let mut xs = [zero; N];
        let mut scale = [zero; N];
        for k in 0..N {
            xs[k] = planes.x[k][pixel].to_int::<I<S>>();
            scale[k] = scales.at(k, pixel).to_int::<I<S>>();
        }
        let current = cost_at((&low, &span), &scale, &xs, w);
        let levels = bptc::weights(index_bits);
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
                live &= decode(alpha_low, alpha_span, w).simd_eq(value);
                if live.to_bitmask() == 0 {
                    break;
                }
                let error = cost_at((&low, &span), &scale, &xs, w);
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
        let within = if unlimited {
            lost
        } else {
            least.simd_le(current + price)
        };
        let moved = lost & least.simd_lt(most) & within;
        moved_any |= moved.to_bitmask() != 0;
        indices[pixel] = moved.select(kept.cast_unsigned(), indices[pixel]);
        changes += moved.select(least - current, zero);
    }
    moved_any.then_some(changes)
}

/// The fit of Scaled planes whose pixels are each of one value in their
/// channels, or that the scatter takes for such: as
/// [`settle::one_value`](super::settle::one_value) chooses, each channel's
/// squared error at the value found with the scales as fitted, `first`, by
/// the sum of its scales as counted, `scales`. The error kept is each
/// pixel's against its own values as the plane decodes, so that a plane
/// only nearly of one value is counted as it decodes.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn one_value<'a, S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    first: &First<S, N>,
    (pins, shape): (Option<&Pins<S, N>>, Shape),
    indices: &'a mut [U<S>; 16],
) -> (Fits<'a, S, N>, u16) {
    let values = values_of(simd, (planes, scales), first, (pins, shape));
    let kept = kept_of::<S, N, KIND>(simd, &values, shape.index_bits);
    *indices = [kept.level; 16];
    let errors = errors_of(simd, (planes, scales), &kept.decoded);
    let unreached = kept.least.simd_eq(I::splat(simd, i32::MAX));
    let best = Fits {
        stored: kept.stored,
        p: kept.p,
        indices,
        errors: unreached.select(kept.least, errors).cast_unsigned(),
    };
    (best, unreached.to_bitmask() as u16)
}

/// What [`one_value`] fits Scaled planes to, a lane a plane: each
/// channel's value, its scales summed as counted, the codes beside the
/// value over each P-bit ([`beside`]), and the lanes where it must decode
/// exactly.
struct Values<S: Simd, const N: usize> {
    value: [I<S>; N],
    counted: [I<S>; N],
    codes: [[[U<S>; 4]; N]; 2],
    exact: [M<S>; N],
}

/// The values the planes are fitted to, the means of the first
/// assignment `first`, with the scales `scales` as counted, the codes
/// beside them in `shape`, and where `pins` holds alpha's ends exact.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn values_of<S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    first: &First<S, N>,
    (pins, shape): (Option<&Pins<S, N>>, Shape),
) -> Values<S, N> {
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let zero = I::splat(simd, 0);
    let none = M::from_bitmask(simd, 0);
    let mut value = [zero; N];
    let mut counted = [zero; N];
    let mut codes = [[[U::splat(simd, 0); 4]; N]; 2];
    let mut exact = [none; N];
    for k in 0..N {
        value[k] = (first.sum[k] / first.n[k]).to_int::<I<S>>();
        let mut total = F::splat(simd, 0.0);
        for (pixel, &keep) in planes.keep.iter().enumerate() {
            total += pick(keep, scales.at(k, pixel), F::splat(simd, 0.0));
        }
        counted[k] = total.to_int::<I<S>>();
        for (bit, codes) in codes.iter_mut().enumerate() {
            codes[k] = beside(
                value[k].cast_unsigned(),
                precision,
                paired,
                U::splat(simd, bit as u32),
            );
        }
        if let Some(pins) = pins {
            exact[k] = pins.alpha[k];
        }
    }
    Values {
        value,
        counted,
        codes,
        exact,
    }
}

/// The ends [`one_value`] keeps, a lane a plane: their error by the
/// scales, `i32::MAX` where no setting reaches the values, their codes and
/// P-bits, the level they are read at, and what each channel decodes to.
struct Kept<S: Simd, const N: usize> {
    least: I<S>,
    stored: [[U<S>; N]; 2],
    p: [U<S>; 2],
    level: U<S>,
    decoded: [I<S>; N],
}

/// The ends nearest the values `values`, of each setting of the P-bits of
/// row `KIND` and each level of the lower half of `index_bits`-bit indices,
/// by the scales as counted: the first of the least error.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn kept_of<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    values: &Values<S, N>,
    index_bits: u8,
) -> Kept<S, N> {
    let Values {
        value,
        counted,
        codes,
        exact,
    } = values;
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let levels = bptc::weights(index_bits);
    let zero = I::splat(simd, 0);
    let most = I::splat(simd, i32::MAX);
    let none = M::from_bitmask(simd, 0);
    let mut least = most;
    let mut stored = [[U::splat(simd, 0); N]; 2];
    let mut p_bits = [U::splat(simd, 0); 2];
    let mut level_kept = U::splat(simd, 0);
    // What each channel decodes to as kept.
    let mut decoded_kept = [zero; N];
    for setting in settings {
        let (p0, p1) = (usize::from(setting[0] & 1), usize::from(setting[1] & 1));
        for (level, &w) in levels[..levels.len() / 2].iter().enumerate() {
            let w = I::splat(simd, i32::from(w));
            let mut total = zero;
            let mut dead = none;
            let mut pair = [[U::splat(simd, 0); N]; 2];
            let mut decodes = [zero; N];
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
                    decodes[k] = better.select(decoded, decodes[k]);
                }
                dead |= nearest.simd_eq(most);
                total += counted[k] * (nearest * nearest);
                pair[0][k] = under;
                pair[1][k] = over;
            }
            let total = dead.select(most, total);
            let take = total.simd_lt(least);
            least = take.select(total, least);
            for (kept, &decoded) in decoded_kept.iter_mut().zip(&decodes) {
                *kept = take.select(decoded, *kept);
            }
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
        decoded: decoded_kept,
    }
}

/// Each pixel's error against its own values, the planes decoding to
/// `decoded`, by its scales: whole numbers, sixteen pixels' under 2^28.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn errors_of<S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    decoded: &[I<S>; N],
) -> I<S> {
    let zero = I::splat(simd, 0);
    let mut errors = zero;
    for (pixel, &keep) in planes.keep.iter().enumerate() {
        let mut error = zero;
        for (k, &decoded) in decoded.iter().enumerate() {
            let off = decoded - planes.x[k][pixel].to_int::<I<S>>();
            error += scales.at(k, pixel).to_int::<I<S>>() * (off * off);
        }
        errors += keep.select(error, zero);
    }
    errors
}

/// The endpoints of the Scaled planes, whose first assignment is `first`,
/// rounded with alpha's ends as `pins` say, stored as `shape`, and their
/// last indices and error by the scales, at a price on `extremes`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn finish<'a, S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    first: &First<S, N>,
    (pins, shape): (Option<&Pins<S, N>>, Shape),
    extremes: Option<&Priced<'_, S, N>>,
    indices: &'a mut [U<S>; 16],
) -> Fits<'a, S, N> {
    let candidates = each_setting::<S, N, KIND>(simd, first, pins, shape);
    let chosen = least_form::<S, N, KIND>(simd, &candidates, pins, shape);
    let ends = ends_of::<S, N, KIND>(simd, &candidates, &chosen, pins, shape);
    indexed::<S, N>(simd, (planes, scales), (&ends, shape), extremes, indices)
}

/// The Scaled planes' last indices against the endpoints `ends`, stored
/// as `shape`, and their error by the scales, at a price on `extremes`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn indexed<'a, S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    (ends, shape): (&Ends<S, N>, Shape),
    extremes: Option<&Priced<'_, S, N>>,
    indices: &'a mut [U<S>; 16],
) -> Fits<'a, S, N> {
    let mut errors;
    (*indices, errors) = corrected::<S, N>(simd, (planes, scales), ends, shape.index_bits);
    if let Some(extremes) = extremes
        && let Some(change) = priced::<S, N>(simd, (planes, scales), ends, extremes, indices)
    {
        errors = (errors.cast_signed() + change).cast_unsigned();
    }
    Fits {
        stored: ends.stored,
        p: ends.p,
        indices,
        errors,
    }
}

/// The sixteen Scaled planes `planes`, the first `count` of them, each
/// pixel counted by `scales`, stored as `shape` and of the settings of the
/// P-bits of row `KIND`, fitted as the quick fit fits them under
/// `tuning`, the stages taken with the scales, alpha's ends held as each
/// lane's code in `pins` says: [`fit_quick`](super::fit_quick) for planes of whole
/// blocks, their error in the scales' 32nds and the price read in them.
/// The planes go to `out`. The lanes whose plane is of one value and which
/// no setting and index fit as pinned, a bit each, to be fitted alone.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn fit<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    (codes, count): (&[u8; 16], usize),
    shape: Shape,
    tuning: &Tuning,
    out: &mut impl for<'f> Pack<Fits<'f, S, N>>,
) -> u32 {
    // Room of the fit's own for its arrays: Scaled planes are only ever
    // measured.
    let mut indices = [[U::splat(simd, 0); 16]; 6];
    let [
        fitted_indices,
        free_indices,
        unscaled_indices,
        unscaled_free,
        one_indices,
        one_free,
    ] = &mut indices;
    let (mut value, mut extreme) = ([I::splat(simd, 0); 16], [M::from_bitmask(simd, 0); 16]);
    let fitted_scales = scales.fitted(planes.keep);
    let assigned = spread::<S, N>(simd, planes, &fitted_scales, shape.index_bits, tuning);
    let first = solve::<S, N>(simd, planes, &fitted_scales, assigned);
    let pins = pins_of::<S, N>(simd, codes, &first.targets, shape);
    // The price in the scales' 32nds.
    let price = price_in(tuning.price_of(), 5);
    let extremes = match &pins {
        Some(pins) if price != 0 => Some(extremes_of::<S, N>(
            simd,
            (planes.x, planes.keep),
            (pins, shape, price),
            (&mut value, &mut extreme),
        )),
        _ => None,
    };
    let extremes = extremes.as_ref();
    let both = (planes, scales);
    let mut fitted = finish::<S, N, KIND>(
        simd,
        both,
        &first,
        (pins.as_ref(), shape),
        extremes,
        fitted_indices,
    );
    // Pinned, and free where the pinned fit's error is over the free one's
    // by more than the margin: none under exact extremes, which pin always.
    let margin = tuning.margin_of();
    if margin != 0 && pins.is_some() {
        let free = finish::<S, N, KIND>(simd, both, &first, (None, shape), extremes, free_indices);
        fitted.keep_free(&free, margin, extremes);
    }
    // The ends the quick fit finds without the scales, indexed and
    // counted by them: kept in each lane where they cost less. The scales
    // move the estimates the rounding chooses ends by, and where colour
    // counts little, an end is moved off colour that the unscaled ends keep
    // exact for a gain in alpha that the indices do not find.
    let fzero = F::splat(simd, 0.0);
    let (mut kept, mut at, mut weight) = ([[fzero; 16]; N], [fzero; 16], [fzero; 16]);
    let unscaled = {
        let assigned = super::assign::spread::<S, N>(
            simd,
            planes,
            (shape.index_bits, tuning, false),
            &mut kept,
            (&mut at, &mut weight),
        );
        let first = super::solve::quick::<S, N>(simd, planes, &assigned);
        let pins = pins_of::<S, N>(simd, codes, &first.targets, shape);
        let ends = super::round::round::<S, N, KIND>(simd, &first, &planes.w, pins.as_ref(), shape);
        let mut unscaled = indexed::<S, N>(simd, both, (&ends, shape), extremes, unscaled_indices);
        if margin != 0 && pins.is_some() {
            let ends = super::round::round::<S, N, KIND>(simd, &first, &planes.w, None, shape);
            let free = indexed::<S, N>(simd, both, (&ends, shape), extremes, unscaled_free);
            unscaled.keep_free(&free, margin, extremes);
        }
        unscaled
    };
    fitted.keep_free(&unscaled, 1, extremes);
    let lanes = (1u32 << count) - 1;
    let flat = u32::from(first.flat) & lanes;
    let mut alone = 0;
    if flat != 0 {
        let (mut one, unreached) =
            one_value::<S, N, KIND>(simd, both, &first, (pins.as_ref(), shape), one_indices);
        alone |= u32::from(unreached) & flat;
        if margin != 0 && pins.is_some() {
            let (free, _) = one_value::<S, N, KIND>(simd, both, &first, (None, shape), one_free);
            one.keep_free(&free, margin, extremes);
        }
        fitted.take(&one, flat as u16);
    }
    out.pack(&fitted);
    alone
}
