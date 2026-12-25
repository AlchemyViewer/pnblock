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
//!   but no less than 1 and alpha by its own.
//! - **Settle:** the price of a pixel at 0 or 255, by the pixel's own
//!   scales.
//!
//! A step whose numbers differ only in what a pixel or a channel counts for
//! is the quick fit's own, given these. The error is counted last, of the
//! planes as they decode, by the scales.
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
use crate::bc7::encode::fit::planes::Shape;
use crate::bptc;

use super::super::{Tuning, price_in};
use super::assign::under;
use super::index::{levels_at, line_of, nearer_at, turned_at};
use super::outline::axis;
use super::round::{Candidates, Form, ends_of, least_form};
use super::settle::{OneValue, Pins, Priced, Weights, extremes_of, kept_of, pins_of, priced};
use super::solve::clamp;
use super::{Ends, F, Fits, I, M, Pack, Planes, U, decode, level_weight, pick, widen};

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
    fn of(&self, k: usize, pixel: usize) -> F<S> {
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

impl<S: Simd, const N: usize> Weights<S, N> for Scales<S, N> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn at(&self, pixel: usize) -> [I<S>; N] {
        let mut scales = [I::splat(self.color[0].simd, 0); N];
        for (k, scale) in scales.iter_mut().enumerate() {
            *scale = self.of(k, pixel).to_int::<I<S>>();
        }
        scales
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
    let weight = weights_along(simd, planes, (&omega, &axis), index_bits);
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
        let mut total = scales.of(0, pixel);
        for k in 1..N {
            total += scales.of(k, pixel);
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
/// least and greatest places of the pixels whose weight `omega` counts, for
/// [`spread`].
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn weights_along<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    (omega, axis): (&[F<S>; 16], &[F<S>; N]),
    index_bits: u8,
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
    let (from, reach) = (low, high - low);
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
            let sx = scales.of(k, pixel) * x[k][pixel];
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

/// Each setting of the P-bits of row `KIND` rounded, as the quick fit rounds
/// them ([`Candidates::round`]), each channel's form from its own kind's
/// sums, and each setting's forms summed each over its `n^2`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn each_setting<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    first: &First<S, N>,
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Candidates<S, N> {
    let mut candidates = Candidates::new(simd, &first.targets);
    for k in 0..N {
        let n = first.n[k];
        let form = Form::of(n, first.w1[k], first.w2[k]).channel(first.sum[k], first.q[k]);
        let measure = F::splat(simd, 1.0) / (n * n);
        candidates.round::<KIND>(simd, k, (&form, measure), &first.targets, pins, shape);
    }
    candidates
}

/// The last indices of the Scaled planes `planes` against their endpoints
/// `ends`, of `index_bits` bits, written in `indices`: the quick fit's
/// corrected indices, each pixel's line, projection and comparison of two
/// levels by its own weights, which are 1 on a plane of one kind of channel,
/// and on a plane of both its colour scale in `scales`, but no less than 1,
/// and its alpha scale.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn corrected<S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    ends: &Ends<S, N>,
    index_bits: u8,
    indices: &mut [U<S>; 16],
) {
    let mixed = scales.mixed();
    let one = I::splat(simd, 1);
    for (pixel, index) in indices.iter_mut().enumerate() {
        let mut wi = scales.at(pixel);
        for (wi, &is_alpha) in wi.iter_mut().zip(&scales.is_alpha) {
            let own = is_alpha.select(*wi, (*wi).max(one));
            *wi = mixed.select(own, one);
        }
        let weighed = (planes.x, &wi);
        let line = line_of(simd, &wi, ends, (index_bits, false));
        let turned = turned_at(simd, weighed, &line, (pixel, false));
        let levels = levels_at(simd, turned, &line.points, index_bits);
        let (nearer, _) = nearer_at(simd, weighed, &line, levels, (pixel, index_bits, false));
        *index = planes.keep[pixel]
            .select(nearer, I::splat(simd, 0))
            .cast_unsigned();
    }
}

/// The error of the Scaled planes `planes` with the ends `stored` over the
/// P-bits `p`, stored as `shape`, and the indices `indices`: each pixel's as
/// it decodes, by its scales `scales`, whole numbers, sixteen pixels' under
/// 2^28.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn errors_of<S: Simd, const N: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    (stored, p): (&[[U<S>; N]; 2], &[U<S>; 2]),
    shape: Shape,
    indices: &[U<S>; 16],
) -> U<S> {
    let zero = I::splat(simd, 0);
    let mut wide = [[zero; N]; 2];
    for ((wide, stored), &p) in wide.iter_mut().zip(stored).zip(p) {
        for (wide, &stored) in wide.iter_mut().zip(stored) {
            *wide = if shape.p == PBits::None {
                widen(stored, u32::from(shape.bits))
            } else {
                widen(stored << 1 | p, u32::from(shape.bits) + 1)
            }
            .cast_signed();
        }
    }
    let [low, high] = wide;
    let mut errors = zero;
    for (pixel, &index) in indices.iter().enumerate() {
        let w = level_weight(index.cast_signed(), shape.index_bits);
        let scale = scales.at(pixel);
        let mut error = zero;
        for k in 0..N {
            let x = planes.x[k][pixel].to_int::<I<S>>();
            let off = decode(low[k], high[k] - low[k], w) - x;
            error += scale[k] * (off * off);
        }
        errors += planes.keep[pixel].select(error, zero);
    }
    errors.cast_unsigned()
}

/// The fit of Scaled planes whose pixels are each of one value in their
/// channels, or that the scatter takes for such: as
/// [`settle::one_value`](super::settle::one_value) chooses, each channel's
/// squared error at the value found with the scales as fitted, `first`, by
/// the sum of its scales as counted, `scales`. The error kept is each
/// pixel's against its own values as the plane decodes, so that a plane
/// only nearly of one value is counted as it decodes.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn one_value<'a, S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (planes, scales): (&Planes<'_, S, N>, &Scales<S, N>),
    first: &First<S, N>,
    (pins, shape): (Option<&Pins<S, N>>, Shape),
    indices: &'a mut [U<S>; 16],
) -> OneValue<'a, S, N> {
    let zero = I::splat(simd, 0);
    let (mut value, mut counted) = ([zero; N], [zero; N]);
    for (k, value) in value.iter_mut().enumerate() {
        *value = (first.sum[k] / first.n[k]).to_int::<I<S>>();
    }
    for (pixel, &keep) in planes.keep.iter().enumerate() {
        for (counted, scale) in counted.iter_mut().zip(scales.at(pixel)) {
            *counted += keep.select(scale, zero);
        }
    }
    let kept = kept_of::<S, N, KIND>(simd, &value, &counted, (pins, shape));
    *indices = [kept.level; 16];
    let ends = (&kept.stored, &kept.p);
    let errors = errors_of(simd, (planes, scales), ends, shape, indices);
    let unreached = kept.least.simd_eq(I::splat(simd, i32::MAX));
    OneValue {
        unreached: unreached.to_bitmask() as u16,
        fitted: Fits {
            stored: kept.stored,
            p: kept.p,
            indices,
            errors: unreached.select(kept.least.cast_unsigned(), errors),
        },
    }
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
    corrected::<S, N>(simd, (planes, scales), ends, shape.index_bits, indices);
    if let Some(extremes) = extremes {
        priced::<S, N>(simd, (planes.x, scales), ends, extremes, indices);
    }
    let errors = errors_of(
        simd,
        (planes, scales),
        (&ends.stored, &ends.p),
        shape,
        indices,
    );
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
    // Pinned, and free where the pinned fit's error and the price of what it
    // loses are over the free one's.
    let free_too = tuning.tries_free() && pins.is_some();
    if free_too {
        let free = finish::<S, N, KIND>(simd, both, &first, (None, shape), extremes, free_indices);
        fitted.keep_free(&free, extremes);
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
        if free_too {
            let ends = super::round::round::<S, N, KIND>(simd, &first, &planes.w, None, shape);
            let free = indexed::<S, N>(simd, both, (&ends, shape), extremes, unscaled_free);
            unscaled.keep_free(&free, extremes);
        }
        unscaled
    };
    fitted.keep_free(&unscaled, extremes);
    let lanes = (1u32 << count) - 1;
    let flat = u32::from(first.flat) & lanes;
    let mut alone = 0;
    if flat != 0 {
        let mut one =
            one_value::<S, N, KIND>(simd, both, &first, (pins.as_ref(), shape), one_indices);
        alone |= u32::from(one.unreached) & flat;
        if free_too {
            let free = one_value::<S, N, KIND>(simd, both, &first, (None, shape), one_free);
            one.fitted.keep_free(&free.fitted, extremes);
        }
        fitted.take(&one.fitted, flat as u16);
    }
    out.pack(&fitted);
    alone
}
