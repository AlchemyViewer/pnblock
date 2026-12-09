//! The analytical efforts' fit with planes in vector lanes: the quick fit
//! of the planes of a batch's choices, sixteen planes at a time.
//!
//! The quick fit takes a plane at a time ([`Plane::fit_along`]): under
//! [`Tuning::FAST`] and [`Tuning::DEFAULT`], one first assignment, solved
//! once, rounded by the form, and its indices corrected.
//! Its steps are short sums over a plane's sixteen pixels and long chains
//! of scalar arithmetic, each waiting on the last. Here a lane is a plane
//! instead. The planes of a batch's choices are binned by how they are
//! stored, their count of channels, bits, P-bits and index bits, and each
//! bin's are fitted sixteen at a time, every lane taking the operations the
//! quick fit takes for its plane, on the same numbers in the same order:
//!
//! - the subset's sums, its scatter matrix, its axis and each pixel's place
//!   along it, in 32-bit floats;
//! - the first assignment, its sums and the real endpoints they give, the
//!   sums whole numbers under 2^24, in 32-bit floats;
//! - the endpoints' rounding by the form, in 64-bit floats: a form's terms
//!   are whole numbers under 2^44, and a setting's forms summed by the
//!   channels' weights, which sum to at most [`LANE_WEIGHT`], are under
//!   2^50, all of which a 64-bit float holds exactly;
//! - the last indices and their error, in 32-bit whole numbers, as the
//!   quick fit corrects them sixteen pixels at a time.
//!
//! Each plane leaves its share of its block's 128 bits: its endpoints, its
//! P-bits and its subset's indices in their places, the plane's two ends
//! changed about where its anchor's index has its top bit set.
//!
//! A plane whose pixels are all one value in its channels has no axis: it
//! takes one index, each setting of the P-bits and each index of the lower
//! half tried, as [`Plane::fit_along`] fits it, in lanes too. Where alpha's
//! ends are pinned and a tuning's margin asks, a plane is fitted pinned and
//! free and the free fit kept where the pinned one's error is over it by
//! more than the margin; or, at a price on alpha's extremes
//! ([`Tuning::extreme_price`]), where the pinned one's error and the price
//! of the pixels at 0 or 255 it loses are over the free one's.
//!
//! At a price, after the last indices, each pixel at 0 or 255 whose alpha
//! decodes otherwise is moved to the first level of least error of those
//! that keep it, where that costs no more than the price: each pixel's
//! level checked in every lane at once, and only for the pixels some lane
//! loses, only the levels that keep it, a run from an end.

use core::ops::{Add, Mul, Sub};

use fearless_simd::prelude::*;
use fearless_simd::{f64x8, i32x16, mask64x8, u8x16, u64x8};

use crate::block::{Mode, PBits};
use crate::tables;

use super::super::super::lean::Shape;
use super::super::super::lean::lanes::{PLANS, Spec};
use super::super::super::quick::{
    Fitted, Keep, LANE_WEIGHT, Plane, SETTING_COUNTS, SETTINGS, WEIGHT_MAGIC,
};
use super::super::super::stats::Stats;
use super::super::super::{Extremes, Tuning};
use super::{F, LANES, M, U, Work, bit, lanes, pick, turn};

type I<S> = i32x16<S>;
type D<S> = f64x8<S>;

/// One plane to fit: of which block, which plane of the block's choice,
/// from which of its channels, over which of its pixels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Job {
    /// The block, in its batch.
    pub(super) block: u8,
    /// The plane among its choice's.
    pub(super) at: u8,
    /// The choice's bits, and whether the block's alpha is held, as
    /// [`PLANS`] is laid out: twice the bits, and one more where held.
    pub(super) plan: u16,
    /// The block's channel each of the plane's channels is, two bits each,
    /// the first lowest.
    pub(super) channels: u8,
    /// The pixels of the plane's subset, a bit each.
    pub(super) mask: u16,
    /// What alpha's ends must keep ([`Keep`]), where the plane has alpha
    /// and its subset holds 0 or 255: alpha's place among the plane's
    /// channels in the low two bits, then whether the subset holds 255, 0,
    /// and any other alpha, and the top bit set. Nothing otherwise.
    pub(super) pins: u8,
}

impl Job {
    /// A plane of nothing, to fill a batch's places.
    pub(super) const NONE: Self = Self {
        block: 0,
        at: 0,
        plan: 0,
        channels: 0,
        mask: 0,
        pins: 0,
    };

    /// What alpha's ends must keep in a plane whose alpha is its `at`th
    /// channel (4 for none), over the pixels `mask`, of a block whose alpha
    /// is 255 at the pixels `high` and 0 at those `low`: [`Job::pins`].
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) const fn pins_of(at: u8, mask: u16, high: u16, low: u16) -> u8 {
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

    /// The block's channel the plane's `k`th channel is.
    #[cfg_attr(not(debug_assertions), inline(always))]
    const fn channel(&self, k: usize) -> usize {
        (self.channels >> (2 * (k & 3)) & 3) as usize
    }

    /// The plane's place in its choice's plan.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn spec(&self) -> &'static Spec {
        let plan = &PLANS[usize::from(self.plan >> 1) & 511][usize::from(self.plan & 1)];
        &plan.specs[usize::from(self.at) % 3]
    }
}

/// The row of the quick fit's settings of the P-bits that a plane stored as
/// `shape` takes: a P-bit an end, one a subset, none, or both held at 1.
pub(super) const fn settings_of(shape: &Shape) -> usize {
    match shape.p {
        PBits::None => 2,
        _ if shape.held => 3,
        PBits::Endpoint => 0,
        PBits::Subset => 1,
    }
}

/// Whether the lanes fit `tuning` as [`Plane::fit_along`] does: one first
/// assignment over the pixels' own span, solved once, its indices corrected
/// and nothing refitted; alpha's ends pinned, with a margin of at most 15,
/// so that a margin's product with an error stays within 32 bits, as does
/// an error and the price of sixteen pixels.
const fn fits(tuning: &Tuning) -> bool {
    tuning.insets[0][0] == 0.0
        && tuning.insets[0][1] == 0.0
        && tuning.inset_count == 1
        && tuning.refits == 0
        && tuning.corrected
        && !tuning.exact_indices
        && !tuning.packed
        && matches!(tuning.extremes, Extremes::Ends)
        && tuning.pin_margin <= 15
        && tuning.extreme_price <= 1 << 20
}

const _: () = assert!(
    fits(&Tuning::FAST) && fits(&Tuning::DEFAULT),
    "the efforts' fits the lanes'"
);

/// [`fit`] as a function of its own, made for `simd`'s instruction set, so
/// that a batch's frame holds no group's values and each group's frame only
/// its own. Inlined into the batch, every kind's group fit was kept side by
/// side in some optimised builds, in frames of up to a megabyte, past a
/// main thread's stack.
#[expect(
    clippy::too_many_arguments,
    reason = "the planes, where they are kept, and how they are stored, weighed and fitted"
)]
#[inline(never)]
pub(super) fn group<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    work: &mut Work,
    stats: &mut Stats,
    at: usize,
    count: usize,
    shape: Shape,
    weights: &[u32; 4],
    tuning: &Tuning,
) {
    simd.vectorize(
        #[inline(always)]
        || fit::<S, N, KIND>(simd, work, stats, at, count, shape, weights, tuning),
    );
}

/// Fits the `count` planes of `work` at `at` in the planes' order, all of
/// `N` channels stored as `shape` and of the settings of the P-bits of row
/// `KIND`, under `tuning`: [`Plane::fit_along`] in every lane. Each plane's
/// share of its block and its error are kept in `work` in the same order;
/// a plane fitted alone has its block's statistics made in `stats`.
#[expect(
    clippy::too_many_arguments,
    reason = "the planes, where they are kept, and how they are stored, weighed and fitted"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fit<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    work: &mut Work,
    stats: &mut Stats,
    at: usize,
    count: usize,
    shape: Shape,
    weights: &[u32; 4],
    tuning: &Tuning,
) {
    debug_assert_eq!(settings_of(&shape), KIND, "the kind's settings");
    debug_assert!(
        weights.iter().sum::<u32>() <= LANE_WEIGHT,
        "weights whose numbers fit the lanes"
    );
    debug_assert!(fits(tuning), "a tuning the lanes fit");
    let mut jobs = [work.jobs[usize::from(work.order[at])]; LANES];
    for (job, &plane) in jobs.iter_mut().zip(&work.order[at..at + count]) {
        *job = work.jobs[usize::from(plane)];
    }
    let unit = weights.iter().all(|&weight| weight == 1);
    let planes = load::<S, N>(simd, work, &jobs, weights);
    let first = first::<S, N>(simd, &planes, shape.index_bits, tuning);
    let pins = pins_of::<S, N>(simd, &jobs, &first.targets, shape);
    // The pixels at 0 or 255 of the planes alpha's ends are pinned in,
    // where they have a price; a plane with any has pins.
    let price = tuning.extreme_price;
    let extremes = match &pins {
        Some(pins) if price != 0 => Some(extremes_of::<S, N>(simd, &planes, pins, shape, price)),
        _ => None,
    };
    let extremes = extremes.as_ref();
    let mut fitted = solve::<S, N, KIND>(
        simd,
        &planes,
        &first,
        pins.as_ref(),
        (shape, unit),
        extremes,
    );
    // Pinned, and free where the pinned fit's error is over the free one's
    // by more than the margin, or at a price, its error and the price of
    // what it loses over the free one's.
    let margin = tuning.pin_margin;
    if margin != 0 && pins.is_some() {
        let free = solve::<S, N, KIND>(simd, &planes, &first, None, (shape, unit), extremes);
        fitted.keep_free(&free, margin, extremes);
    }
    let lanes = (1u32 << count) - 1;
    let flat = u32::from(first.flat) & lanes;
    let mut alone = 0;
    if flat != 0 {
        let mut one = one_value::<S, N, KIND>(simd, &planes, &first, pins.as_ref(), shape);
        alone = u32::from(one.unreached) & flat;
        if margin != 0 && pins.is_some() {
            let free = one_value::<S, N, KIND>(simd, &planes, &first, None, shape);
            one.fitted.keep_free(&free.fitted, margin, extremes);
        }
        fitted.take(&one.fitted, flat as u16);
    }
    pack::<S, N>(simd, work, at, &jobs, &fitted, shape);
    // A plane of one value where no setting and index keeps alpha as
    // pinned: fitted alone.
    while alone != 0 {
        let lane = (alone.trailing_zeros() & 15) as usize;
        alone &= alone - 1;
        let job = &jobs[lane];
        let block = usize::from(job.block);
        stats.set(
            &work.x[block],
            work.texels[block].mask,
            &work.moments[block],
        );
        let fitted = plane_of(stats, job, shape, weights).fit_along(tuning, None);
        let bits = share_of(job.spec(), &fitted, shape);
        work.low[at + lane] = bits as u64;
        work.high[at + lane] = (bits >> 64) as u64;
        // Sixteen pixels' squared error by weights that sum to at most
        // `LANE_WEIGHT`: under 2^28.
        work.errors[at + lane] = fitted.error as u32;
    }
    #[cfg(debug_assertions)]
    for (lane, job) in jobs.iter().enumerate().take(count) {
        check(work, job, at + lane, shape, weights, tuning);
    }
}

/// The planes as fitted, a lane a plane: each end's channels as stored and
/// each end's P-bit, each pixel's index, and the error.
struct Fits<S: Simd, const N: usize> {
    stored: [[U<S>; N]; 2],
    p: [U<S>; 2],
    indices: [U<S>; 16],
    errors: U<S>,
}

impl<S: Simd, const N: usize> Fits<S, N> {
    /// Takes `other`'s fit of each lane of `lanes`, a bit each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn take(&mut self, other: &Self, lanes: u16) {
        let simd = other.errors.simd;
        let lanes = M::from_bitmask(simd, u64::from(lanes));
        self.take_where(other, lanes);
    }

    /// Takes `other`'s fit of each lane of `lanes`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn take_where(&mut self, other: &Self, lanes: M<S>) {
        for (stored, other) in self.stored.iter_mut().zip(&other.stored) {
            for (stored, &other) in stored.iter_mut().zip(other) {
                *stored = lanes.select(other, *stored);
            }
        }
        for (p, &other) in self.p.iter_mut().zip(&other.p) {
            *p = lanes.select(other, *p);
        }
        for (index, &other) in self.indices.iter_mut().zip(&other.indices) {
            *index = lanes.select(other, *index);
        }
        self.errors = lanes.select(other.errors, self.errors);
    }

    /// Takes the free fit `free` of each lane whose error is over `margin`
    /// times the free one's: both whole numbers under 2^28, and the
    /// margin at most 15. At a price on `extremes`, in place of that, of
    /// each lane whose error and the price of the pixels at 0 or 255 it
    /// loses are over the free one's: under 2^28 and 2^24.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn keep_free(&mut self, free: &Self, margin: u32, extremes: Option<&Priced<S, N>>) {
        let simd = free.errors.simd;
        let over = match extremes {
            Some(extremes) => {
                let price = U::splat(simd, extremes.price);
                let pinned = self.errors + price * extremes.lost(self);
                pinned.simd_gt(free.errors + price * extremes.lost(free))
            }
            None => self.errors.simd_gt(free.errors * U::splat(simd, margin)),
        };
        self.take_where(free, over);
    }
}

/// The pixels at 0 or 255 of sixteen planes that a price is put on, a lane
/// a plane ([`Tuning::extreme_price`]): which channel of each plane is
/// alpha, each pixel's alpha, and the lanes where the pixel is in the
/// plane's subset and its alpha is 0 or 255, nowhere for a plane without
/// alpha; how the planes are stored, and the price.
struct Priced<S: Simd, const N: usize> {
    alpha: [M<S>; N],
    value: [I<S>; 16],
    at: [M<S>; 16],
    any: u16,
    shape: Shape,
    price: u32,
}

/// The extremes of the planes `planes`, whose alpha `pins` says, stored as
/// `shape`, at a price of `price`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn extremes_of<S: Simd, const N: usize>(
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
    fn lost(&self, fitted: &Fits<S, N>) -> U<S> {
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

/// The format's weight of each lane's level `level` of `index_bits` bits:
/// [`tables::weights`], by the rounding the corrected indices take it by.
#[cfg_attr(not(debug_assertions), inline(always))]
fn level_weight<S: Simd>(level: I<S>, index_bits: u8) -> I<S> {
    let simd = level.simd;
    let top = I::splat(simd, (1 << index_bits) - 1);
    let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
    (((level << 7) + top) * magic) >> 16
}

/// The value decoded at the weight `w` between the ends `low` and `high`
/// as they widen: the format's interpolation.
#[cfg_attr(not(debug_assertions), inline(always))]
fn decode<S: Simd>(low: I<S>, high: I<S>, w: I<S>) -> I<S> {
    let simd = low.simd;
    ((I::splat(simd, 64) - w) * low + w * high + I::splat(simd, 32)) >> 6
}

/// Each pixel at 0 or 255 of `extremes` whose alpha decodes otherwise with
/// `ends` and `indices`, moved to the first level of least error of those
/// that keep its alpha, where that error is at most its own and the price,
/// each channel's by its weight; and `errors` changed by what each move
/// changes: [`Plane`]'s own step, a lane a plane. A pixel's levels are
/// tried only where some lane's alpha decodes otherwise, and only those
/// that keep some such lane's alpha.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn priced<S: Simd, const N: usize>(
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

/// The endpoints of the planes `planes`, whose first assignment is `first`,
/// rounded with alpha's ends as `pins` say, stored as `shape`, and their
/// last indices and error, `unit` where every weight is 1: [`round`] and
/// [`corrected`], and at a price on `extremes`, [`priced`].
#[cfg_attr(not(debug_assertions), inline(always))]
fn solve<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    planes: &Planes<S, N>,
    first: &First<S, N>,
    pins: Option<&Pins<S, N>>,
    (shape, unit): (Shape, bool),
    extremes: Option<&Priced<S, N>>,
) -> Fits<S, N> {
    let ends = round::<S, N, KIND>(simd, first, &planes.w, pins, shape);
    let (mut indices, mut errors) = corrected::<S, N>(simd, planes, &ends, shape.index_bits, unit);
    if let Some(extremes) = extremes {
        priced::<S, N>(simd, planes, &ends, extremes, &mut indices, &mut errors);
    }
    Fits {
        stored: ends.stored,
        p: ends.p,
        indices,
        errors,
    }
}

/// The fit of planes of one value in their channels, and the lanes where
/// no setting and index keeps alpha as pinned, a bit each.
struct OneValue<S: Simd, const N: usize> {
    fitted: Fits<S, N>,
    unreached: u16,
}

/// The fit of the planes `planes` whose pixels are each of one value in
/// their channels, of the settings of the P-bits of row `KIND`, stored as
/// `shape`, with alpha's ends as `pins` say: [`Plane::fit_along`]'s fit of
/// a plane without an axis, a lane a plane. Each setting and each index of
/// the lower half is tried, every pixel at that index, and each channel
/// takes the pair of the two codes beside its value under each end's P-bit
/// that decodes nearest it, the first of those as near, alpha only where it
/// decodes exactly where pinned; the first of the least error is kept.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn one_value<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    planes: &Planes<S, N>,
    first: &First<S, N>,
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> OneValue<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let levels = tables::weights(shape.index_bits);
    let zero = I::splat(simd, 0);
    let most = I::splat(simd, i32::MAX);
    let none = M::from_bitmask(simd, 0);
    // Each channel's one value, its sum over the count exactly; the codes
    // beside it over each P-bit; and where alpha must decode exactly.
    let mut value = [zero; N];
    let mut codes = [[[U::splat(simd, 0); 4]; N]; 2];
    let mut exact = [none; N];
    for k in 0..N {
        value[k] = (first.sum[k] / first.n).to_int::<I<S>>();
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
    let mut least = most;
    let mut best = Fits {
        stored: [[U::splat(simd, 0); N]; 2],
        p: [U::splat(simd, 0); 2],
        indices: [U::splat(simd, 0); 16],
        errors: U::splat(simd, 0),
    };
    let mut level_kept = U::splat(simd, 0);
    for setting in settings {
        let (p0, p1) = (usize::from(setting[0] & 1), usize::from(setting[1] & 1));
        for (level, &w) in levels[..levels.len() / 2].iter().enumerate() {
            let (w0, w1) = (
                I::splat(simd, 64 - i32::from(w)),
                I::splat(simd, i32::from(w)),
            );
            let mut total = zero;
            let mut dead = none;
            let mut pair = [[U::splat(simd, 0); N]; 2];
            for k in 0..N {
                let (low, high) = (&codes[p0][k], &codes[p1][k]);
                let mut nearest = most;
                let (mut under, mut over) = (low[0], high[0]);
                for (l, h) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (e0, e1) = (low[2 * l + 1].cast_signed(), high[2 * h + 1].cast_signed());
                    let decoded = (w0 * e0 + w1 * e1 + I::splat(simd, 32)) >> 6;
                    let difference = (decoded - value[k]).abs();
                    let allowed = !exact[k] | difference.simd_eq(zero);
                    let better = allowed & difference.simd_lt(nearest);
                    nearest = better.select(difference, nearest);
                    under = better.select(low[2 * l], under);
                    over = better.select(high[2 * h], over);
                }
                dead |= nearest.simd_eq(most);
                total += planes.wi[k] * (nearest * nearest);
                pair[0][k] = under;
                pair[1][k] = over;
            }
            let total = dead.select(most, total);
            let take = total.simd_lt(least);
            least = take.select(total, least);
            for (stored, pair) in best.stored.iter_mut().zip(&pair) {
                for (stored, &pair) in stored.iter_mut().zip(pair) {
                    *stored = take.select(pair, *stored);
                }
            }
            for (end, p) in best.p.iter_mut().enumerate() {
                *p = take.select(U::splat(simd, u32::from(setting[end])), *p);
            }
            level_kept = take.select(U::splat(simd, level as u32), level_kept);
        }
    }
    // Every pixel at the index kept, each as far from the value as any.
    best.indices = [level_kept; 16];
    let count = first.n.to_int::<I<S>>();
    best.errors = (count * least).cast_unsigned();
    OneValue {
        unreached: least.simd_eq(most).to_bitmask() as u16,
        fitted: best,
    }
}

/// The quick fit's plane for `job`, of the block whose statistics are
/// `stats`, stored as `shape`.
fn plane_of<'a>(stats: &'a Stats, job: &Job, shape: Shape, weights: &[u32; 4]) -> Plane<'a> {
    let count = usize::from(job.spec().count);
    let mut channels = [0; 4];
    for (k, channel) in channels.iter_mut().enumerate().take(count) {
        *channel = job.channel(k);
    }
    Plane {
        stats,
        mask: job.mask,
        channels,
        count,
        weight: *weights,
        bits: shape.bits,
        p: shape.p,
        p_one: shape.held && shape.p != PBits::None,
        index_bits: shape.index_bits,
        keep: Keep::NONE,
    }
}

/// The share of its block's bits of the plane `fitted` at `spec`, stored as
/// `shape`: its endpoints, P-bits and subset's indices in their places, the
/// two ends changed about where the anchor's index has its top bit set,
/// and every index of the subset turned about with them, which decodes the
/// same.
fn share_of(spec: &Spec, fitted: &Fitted, shape: Shape) -> u128 {
    let top = 1u8 << (shape.index_bits - 1);
    let turn = fitted.indices[usize::from(spec.anchor & 15)] & top != 0;
    let flip = if turn { 2 * top - 1 } else { 0 };
    let (first, second) = if turn { (1, 0) } else { (0, 1) };
    let mut bits = 0u128;
    for (k, ends) in spec.ends.iter().enumerate().take(usize::from(spec.count)) {
        bits |= u128::from(fitted.stored[first][k]) << ends[0];
        bits |= u128::from(fitted.stored[second][k]) << ends[1];
    }
    if shape.p != PBits::None {
        bits |= u128::from(fitted.p[first]) << spec.p_at[0];
        bits |= u128::from(fitted.p[second]) << spec.p_at[1];
    }
    let mut offset = u32::from(spec.index_at);
    for (pixel, &index) in fitted.indices.iter().enumerate() {
        if spec.mask >> pixel & 1 != 0 {
            bits |= u128::from(index ^ flip) << offset;
        }
        offset += u32::from(shape.index_bits) - u32::from(spec.anchors >> pixel & 1);
    }
    bits
}

/// Holds the share and error kept for the plane `job` at `at` to the quick
/// fit's of it, a plane at a time.
#[cfg(debug_assertions)]
fn check(work: &Work, job: &Job, at: usize, shape: Shape, weights: &[u32; 4], tuning: &Tuning) {
    let stats = Stats::of(&work.texels[usize::from(job.block)]);
    let fitted = plane_of(&stats, job, shape, weights).fit_along(tuning, None);
    let bits = share_of(job.spec(), &fitted, shape);
    assert_eq!(
        (work.low[at], work.high[at], u64::from(work.errors[at])),
        (bits as u64, (bits >> 64) as u64, fitted.error),
        "the plane as fitted alone: {job:?}, {shape:?}, {fitted:?}"
    );
}

/// Sixteen planes' pixels and weights, a lane a plane.
struct Planes<S: Simd, const N: usize> {
    /// Each channel's sixteen pixels, as floats.
    x: [[F<S>; 16]; N],
    /// The pixels of each plane's subset, a bit each.
    mask: U<S>,
    /// For each pixel, the lanes whose subset holds it.
    keep: [M<S>; 16],
    /// Each channel's weight, as a float and as a whole number.
    w: [F<S>; N],
    wi: [I<S>; N],
}

/// The pixels and weights of the planes `jobs`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn load<S: Simd, const N: usize>(
    simd: S,
    work: &Work,
    jobs: &[Job; LANES],
    weights: &[u32; 4],
) -> Planes<S, N> {
    let mut x = [[F::splat(simd, 0.0); 16]; N];
    for (k, x) in x.iter_mut().enumerate() {
        let mut rows = [&work.x[0][0]; LANES];
        for (row, job) in rows.iter_mut().zip(jobs) {
            *row = &work.x[usize::from(job.block)][job.channel(k)];
        }
        *x = lanes(simd, rows);
    }
    let mut masks = [0u32; LANES];
    for (mask, job) in masks.iter_mut().zip(jobs) {
        *mask = u32::from(job.mask);
    }
    let mask = U::from_slice(simd, &masks);
    let mut keep = [M::from_bitmask(simd, 0); 16];
    for (pixel, keep) in keep.iter_mut().enumerate() {
        *keep = bit(simd, mask, pixel);
    }
    // Each channel's weight, a lane each: all the same where every weight
    // is 1, as most metrics have them.
    let mut wv = [F::splat(simd, 1.0); N];
    let mut wiv = [I::splat(simd, 1); N];
    if weights.iter().any(|&weight| weight != 1) {
        let mut w = [[0f32; LANES]; N];
        let mut wi = [[0i32; LANES]; N];
        for (lane, job) in jobs.iter().enumerate() {
            for k in 0..N {
                let weight = weights[job.channel(k)];
                w[k][lane] = weight as f32;
                wi[k][lane] = weight as i32;
            }
        }
        for k in 0..N {
            wv[k] = F::from_slice(simd, &w[k]);
            wiv[k] = I::from_slice(simd, &wi[k]);
        }
    }
    Planes {
        x,
        mask,
        keep,
        w: wv,
        wi: wiv,
    }
}

/// What the first assignment gives sixteen planes, a lane a plane: the
/// count of each subset's pixels, each channel's sum over them, the sums of
/// the assignment's weights and of their squares, each channel's `Q`, and
/// the real endpoints; and the lanes whose plane has no axis, a bit each.
struct First<S: Simd, const N: usize> {
    n: F<S>,
    sum: [F<S>; N],
    w1: F<S>,
    w2: F<S>,
    q: [F<S>; N],
    targets: [[F<S>; N]; 2],
    flat: u16,
}

/// The first assignment of the planes `planes` of `index_bits`-bit indices,
/// and the real endpoints of least squares it gives: the quick fit's axis,
/// span, spread and sums, and its targets.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn first<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<S, N>,
    index_bits: u8,
    tuning: &Tuning,
) -> First<S, N> {
    let zero = F::splat(simd, 0.0);
    let (x, keep, w) = (&planes.x, &planes.keep, &planes.w);
    let n = planes.mask.count_ones().to_float::<F<S>>();
    // The subset's sums: whole numbers under 2^24, exact in any order.
    let mut kept = *x;
    for (pixel, keep) in keep.iter().enumerate() {
        for kept in &mut kept {
            kept[pixel] = pick(*keep, kept[pixel], zero);
        }
    }
    let mut sum = [zero; N];
    let mut products = [[zero; N]; N];
    for c in 0..N {
        let mut total = kept[c][0];
        for &x in &kept[c][1..] {
            total += x;
        }
        sum[c] = total;
        for d in c..N {
            let mut total = kept[c][0] * kept[d][0];
            for pixel in 1..16 {
                total += kept[c][pixel] * kept[d][pixel];
            }
            products[c][d] = total;
            products[d][c] = total;
        }
    }
    // The scatter matrix times the count: whole numbers under 2^24, exact.
    let mut s = products;
    for c in 0..N {
        for d in 0..N {
            s[c][d] = n * products[c][d] - sum[c] * sum[d];
        }
    }
    let (axis, flat) = axis::<S, N>(&s, w, tuning.fit_turns);
    // Each pixel's place along the axis, from nothing in the channels'
    // order, and the least and greatest of the subset's.
    let mut scale = [zero; N];
    for k in 0..N {
        scale[k] = w[k] * axis[k];
    }
    let mut at = [zero; 16];
    let mut low = F::splat(simd, f32::INFINITY);
    let mut high = F::splat(simd, f32::NEG_INFINITY);
    for (pixel, at) in at.iter_mut().enumerate() {
        let mut place = zero;
        for k in 0..N {
            place += scale[k] * x[k][pixel];
        }
        *at = place;
        low = low.min(pick(keep[pixel], place, F::splat(simd, f32::INFINITY)));
        high = high.max(pick(keep[pixel], place, F::splat(simd, f32::NEG_INFINITY)));
    }
    // The levels spread over the span drawn in by the tuning's insets, and
    // each pixel's weight that of the level it is nearest: the count of
    // the midpoints under it, which rise with the levels, the span being
    // at or above nothing, so that each midpoint passed adds the step
    // between the levels either side of it.
    let span = high - low;
    let [inset_low, inset_high] = tuning.insets[0];
    let from = low + F::splat(simd, inset_low) * span;
    let to = high - F::splat(simd, inset_high) * span;
    let reach = to - from;
    let levels = tables::weights(index_bits);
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
        // Of more levels, the count found by halves, and its weight by the
        // format's rounding.
        let mut middles = [zero; 15];
        for (middle, pair) in middles.iter_mut().zip(levels.windows(2)) {
            *middle = from + reach * F::splat(simd, f32::from(pair[0] + pair[1]) / 128.0);
        }
        let top = I::splat(simd, levels.len() as i32 - 1);
        let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
        for (weight, &at) in weight.iter_mut().zip(&at) {
            let count = if index_bits == 3 {
                under::<S, 7>(simd, at, &middles)
            } else {
                under::<S, 15>(simd, at, &middles)
            };
            *weight = ((((count << 7) + top) * magic) >> 16).to_float::<F<S>>();
        }
    }
    // The assignment's sums, `W1`, `W2` and each channel's `w * x`, over
    // the subset: whole numbers under 2^24.
    let (mut w1, mut w2) = (zero, zero);
    let mut wx = [zero; N];
    for (pixel, &weight) in weight.iter().enumerate() {
        let weight = pick(keep[pixel], weight, zero);
        w1 += weight;
        w2 += weight * weight;
        for k in 0..N {
            wx[k] += weight * x[k][pixel];
        }
    }
    // Each channel's `Q`, `n * wx - s * W1`, and the real endpoints: the
    // mean, and a step from it along the line where the assignment has
    // more than one level.
    let mut q = [zero; N];
    let divisor = n * w2 - w1 * w1;
    let one_level = divisor.simd_eq(zero);
    let over = F::splat(simd, 1.0) / (n * divisor);
    let rest = F::splat(simd, 64.0) * n - w1;
    let mut targets = [[zero; N]; 2];
    for k in 0..N {
        q[k] = n * wx[k] - sum[k] * w1;
        let mean = sum[k] / n;
        let low = mean - (q[k] * w1) * over;
        let high = mean + (q[k] * rest) * over;
        targets[0][k] = clamp(pick(one_level, mean, low));
        targets[1][k] = clamp(pick(one_level, mean, high));
    }
    First {
        n,
        sum,
        w1,
        w2,
        q,
        targets,
        flat,
    }
}

/// The quick fit's axis of the scatter matrices `s` of `N` channels weighed
/// by `w`, a lane a plane, by `turns` multiplications: the same floats by the
/// same operations in the same order. With it the lanes whose trace is
/// not above nothing, a bit each, whose axis is none.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn axis<S: Simd, const N: usize>(s: &[[F<S>; N]; N], w: &[F<S>; N], turns: u8) -> ([F<S>; N], u16) {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    // The trace, and the channel whose row, each entry by its channel's
    // weight, is greatest in sum by its own: a mask a channel, the first
    // where none is above nothing.
    let mut trace = zero;
    let mut first = [M::from_bitmask(simd, 0); N];
    first[0] = M::from_bitmask(simd, 0xFFFF);
    let mut most = zero;
    for i in 0..N {
        trace += w[i] * s[i][i];
        let mut total = w[0] * s[i][0].abs();
        for k in 1..N {
            total += w[k] * s[i][k].abs();
        }
        let total = w[i] * total;
        let more = total.simd_gt(most);
        most = pick(more, total, most);
        for (k, first) in first.iter_mut().enumerate() {
            *first = if k == i {
                *first | more
            } else {
                *first & !more
            };
        }
    }
    let flat = !trace.simd_gt(zero).to_bitmask() as u16;
    let scale = F::splat(simd, 1.0) / trace;
    let mut m = *s;
    for row in &mut m {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut axis = [zero; N];
    for (i, axis) in axis.iter_mut().enumerate() {
        let mut entry = m[i][0];
        for k in 1..N {
            entry = pick(first[k], m[i][k], entry);
        }
        *axis = entry;
    }
    for _ in 0..turns {
        let mut scaled = [zero; N];
        for k in 0..N {
            scaled[k] = w[k] * axis[k];
        }
        for (i, axis) in axis.iter_mut().enumerate() {
            let mut total = m[i][0] * scaled[0];
            for k in 1..N {
                total += m[i][k] * scaled[k];
            }
            *axis = total;
        }
    }
    (axis, flat)
}

/// How many of the `T` floats `sorted`, each at or above the one before
/// it in every lane, lie under `x`, a lane each: by halves, each step
/// keeping the upper or the lower half of those left as `x` is over their
/// middle or not. `T` is one less than a power of two.
#[cfg_attr(not(debug_assertions), inline(always))]
fn under<S: Simd, const T: usize>(simd: S, x: F<S>, sorted: &[F<S>; 15]) -> I<S> {
    let zero = I::splat(simd, 0);
    let mut left = *sorted;
    let mut count = zero;
    let mut span = T;
    while span > 0 {
        let half = span / 2;
        let past = x.simd_gt(left[half]);
        count += past.select(I::splat(simd, half as i32 + 1), zero);
        for at in 0..half {
            left[at] = pick(past, left[half + 1 + at], left[at]);
        }
        span = half;
    }
    count
}

/// [`under`] for whole numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn under_whole<S: Simd, const T: usize>(simd: S, x: I<S>, sorted: &[I<S>; 15]) -> I<S> {
    let zero = I::splat(simd, 0);
    let mut left = *sorted;
    let mut count = zero;
    let mut span = T;
    while span > 0 {
        let half = span / 2;
        let past = x.simd_gt(left[half]);
        count += past.select(I::splat(simd, half as i32 + 1), zero);
        for at in 0..half {
            left[at] = past.select(left[half + 1 + at], left[at]);
        }
        span = half;
    }
    count
}

/// `x` held within 0 and 255, as `f32::clamp` holds it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn clamp<S: Simd>(x: F<S>) -> F<S> {
    let simd = x.simd;
    let low = x.simd_lt(F::splat(simd, 0.0));
    let high = x.simd_gt(F::splat(simd, 255.0));
    pick(
        low,
        F::splat(simd, 0.0),
        pick(high, F::splat(simd, 255.0), x),
    )
}

/// Sixteen numbers in 64-bit floats, eight lanes a vector, the lanes in
/// order.
#[derive(Clone, Copy)]
struct Wide<S: Simd>([D<S>; 2]);

/// A mask of sixteen lanes of 64 bits, eight a vector.
#[derive(Clone, Copy)]
struct Twin<S: Simd>([mask64x8<S>; 2]);

impl<S: Simd> Wide<S> {
    /// The sixteen lanes of `x`, exactly.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(x: F<S>) -> Self {
        let (low, high) = x.widen();
        Self([low, high])
    }

    /// `x` in every lane.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn splat(simd: S, x: f64) -> Self {
        Self([D::splat(simd, x); 2])
    }

    /// Whether each lane is under `other`'s.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn under(self, other: Self) -> Twin<S> {
        Twin([self.0[0].simd_lt(other.0[0]), self.0[1].simd_lt(other.0[1])])
    }
}

impl<S: Simd> Add for Wide<S> {
    type Output = Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(self, rhs: Self) -> Self {
        Self([self.0[0] + rhs.0[0], self.0[1] + rhs.0[1]])
    }
}

impl<S: Simd> Sub for Wide<S> {
    type Output = Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sub(self, rhs: Self) -> Self {
        Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]])
    }
}

impl<S: Simd> Mul for Wide<S> {
    type Output = Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn mul(self, rhs: Self) -> Self {
        Self([self.0[0] * rhs.0[0], self.0[1] * rhs.0[1]])
    }
}

impl<S: Simd> Twin<S> {
    /// The lanes of the bits `bits`, the lowest the first.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, bits: u16) -> Self {
        Self([
            mask64x8::from_bitmask(simd, u64::from(bits & 0xFF)),
            mask64x8::from_bitmask(simd, u64::from(bits >> 8)),
        ])
    }

    /// A bit a lane, the first lowest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn bits(self) -> u16 {
        (self.0[0].to_bitmask() | self.0[1].to_bitmask() << 8) as u16
    }

    /// `a` where set, `b` otherwise.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn select(self, a: Wide<S>, b: Wide<S>) -> Wide<S> {
        Wide([
            self.0[0].select(a.0[0], b.0[0]),
            self.0[1].select(a.0[1], b.0[1]),
        ])
    }
}

/// Of the four pairs of an end's two values and the other's, scored by
/// their forms `forms[l][h]`, the least and which pair, as the quick fit
/// picks: the pair farthest apart first, so that it is kept where another
/// is as good, then both lower, both upper and the pair nearest together,
/// a later one kept only where its form is less. `turn` says the first
/// real end lies above the second, as a mask and a bit a lane. The pair
/// kept is the lanes that take each end's upper value, a bit a lane.
#[cfg_attr(not(debug_assertions), inline(always))]
fn least_pair<S: Simd>(
    forms: &[[Wide<S>; 2]; 2],
    turn: Twin<S>,
    turned: u16,
) -> (Wide<S>, u16, u16) {
    let apart = turn.select(forms[1][0], forms[0][1]);
    let near = turn.select(forms[0][1], forms[1][0]);
    let mut least = apart;
    let mut better = [0u16; 3];
    for (better, form) in better.iter_mut().zip([forms[0][0], forms[1][1], near]) {
        let under = form.under(least);
        least = under.select(form, least);
        *better = under.bits();
    }
    // The last that was better: both lower, both upper, or the pair
    // nearest together; or the pair farthest apart.
    let [lower, upper, nearest] = better;
    let both_upper = upper & !nearest;
    let farthest = !(lower | upper | nearest);
    let first = both_upper | (!turned & nearest) | (turned & farthest);
    let second = both_upper | (!turned & farthest) | (turned & nearest);
    (least, first, second)
}

/// What alpha's ends must keep in sixteen planes, a lane a plane, as
/// exact extremes ask ([`Keep`]): which channel of each plane is alpha,
/// and for each end the lanes where it is pinned and those where to 255.
struct Pins<S: Simd, const N: usize> {
    alpha: [M<S>; N],
    pinned: [M<S>; 2],
    high: [M<S>; 2],
    pinned_bits: [u16; 2],
    high_bits: [u16; 2],
    /// What a pinned end is, as stored and as it widens.
    code: [U<S>; 2],
    wide: [U<S>; 2],
}

/// The pins of the planes `jobs`, whose real endpoints are `targets`,
/// stored as `shape`: nothing where no plane has any.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pins_of<S: Simd, const N: usize>(
    simd: S,
    jobs: &[Job; LANES],
    targets: &[[F<S>; N]; 2],
    shape: Shape,
) -> Option<Pins<S, N>> {
    let mut any = 0;
    for job in jobs {
        any |= job.pins;
    }
    if any == 0 {
        return None;
    }
    // Each plane's alpha among its channels, and whether its subset holds
    // 255, 0, and any other alpha.
    let mut alpha = [0u16; N];
    let mut holds = [(false, false, false); LANES];
    for (lane, job) in jobs.iter().enumerate() {
        let pins = job.pins;
        if pins == 0 {
            continue;
        }
        alpha[usize::from(pins & 3) % N] |= 1 << lane;
        holds[lane] = (pins >> 2 & 1 != 0, pins >> 3 & 1 != 0, pins >> 4 & 1 != 0);
    }
    // Which end is the higher in alpha, by the real endpoints.
    let mut alpha_lanes = [M::from_bitmask(simd, 0); N];
    let mut second_high = M::from_bitmask(simd, 0);
    for k in 0..N {
        alpha_lanes[k] = M::from_bitmask(simd, u64::from(alpha[k]));
        second_high |= alpha_lanes[k] & targets[0][k].simd_le(targets[1][k]);
    }
    let second_high = second_high.to_bitmask() as u16;
    // The higher end pinned to 255 where the subset holds it, the other
    // to 0; both to the one extreme where every pixel is at it.
    let (mut pinned, mut high) = ([0u16; 2], [0u16; 2]);
    for (lane, &(at_high, at_low, other)) in holds.iter().enumerate() {
        let bit = 1u16 << lane;
        if !other && at_high != at_low {
            pinned = [pinned[0] | bit, pinned[1] | bit];
            if at_high {
                high = [high[0] | bit, high[1] | bit];
            }
            continue;
        }
        let up = usize::from(second_high & bit != 0);
        if at_high {
            pinned[up] |= bit;
            high[up] |= bit;
        }
        if at_low {
            pinned[up ^ 1] |= bit;
        }
    }
    let most = (1u32 << shape.bits) - 1;
    let high_lanes = [
        M::from_bitmask(simd, u64::from(high[0])),
        M::from_bitmask(simd, u64::from(high[1])),
    ];
    let zero = U::splat(simd, 0);
    Some(Pins {
        alpha: alpha_lanes,
        pinned: [
            M::from_bitmask(simd, u64::from(pinned[0])),
            M::from_bitmask(simd, u64::from(pinned[1])),
        ],
        high: high_lanes,
        pinned_bits: pinned,
        high_bits: high,
        code: [
            high_lanes[0].select(U::splat(simd, most), zero),
            high_lanes[1].select(U::splat(simd, most), zero),
        ],
        wide: [
            high_lanes[0].select(U::splat(simd, 255), zero),
            high_lanes[1].select(U::splat(simd, 255), zero),
        ],
    })
}

impl<S: Simd, const N: usize> Pins<S, N> {
    /// The codes beside the end `end`'s real value in channel `k`,
    /// `values`, made its pin where the end is pinned there and its P-bit
    /// reaches the pin, `reach`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn apply(&self, values: &mut [U<S>; 4], end: usize, k: usize, reach: M<S>) {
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
    fn reach(&self, end: usize, ones: M<S>, paired: bool) -> M<S> {
        if paired {
            (ones & self.high[end]) | (!ones & !self.high[end])
        } else {
            ones | !ones
        }
    }

    /// The lanes where the setting of the P-bits `setting` cannot reach
    /// what is pinned, a bit each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn dead(&self, setting: [u8; 2], paired: bool) -> u16 {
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

/// Endpoints as rounded, a lane a plane: each end's channels as stored and
/// as they widen, and each end's P-bit.
struct Ends<S: Simd, const N: usize> {
    stored: [[U<S>; N]; 2],
    wide: [[U<S>; N]; 2],
    p: [U<S>; 2],
}

/// `code` of `precision` bits as the decoder widens it to eight.
#[cfg_attr(not(debug_assertions), inline(always))]
fn widen<S: Simd>(code: U<S>, precision: u32) -> U<S> {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// The codes beside `value` of `precision` bits over the P-bits `p` where
/// `paired`, a lane a plane: `[under, under widened, over, over widened]`
/// as the quick fit's table holds them, made by the same rule.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn beside<S: Simd>(value: U<S>, precision: u8, paired: bool, p: U<S>) -> [U<S>; 4] {
    let simd = value.simd;
    let precision = u32::from(precision);
    let step = if paired { 2 } else { 1 };
    let mut code = value >> (8 - precision);
    if paired {
        code = code - ((code ^ p) & U::splat(simd, 1));
    }
    // Signed whole numbers as patterns of 32 bits: a code under nothing,
    // with its top bit set, is on its way to being replaced.
    let sign = U::splat(simd, 1 << 31);
    let negative = (code & sign).simd_ne(U::splat(simd, 0));
    let past = widen(code, precision).simd_gt(value) & !negative;
    code = past.select(code - U::splat(simd, step), code);
    let most = (1u32 << precision) - 1;
    let none = (code & sign).simd_ne(U::splat(simd, 0));
    let next = code + U::splat(simd, step);
    let fits = next.simd_le(U::splat(simd, most));
    let over = none.select(p, fits.select(next, code));
    let code = none.select(p, code);
    let shift = u32::from(paired);
    [
        code >> shift,
        widen(code, precision),
        over >> shift,
        widen(over, precision),
    ]
}

/// Whether each lane of `x` outside `flat`, a bit a lane, is a whole
/// number of magnitude under `2^bits`.
#[expect(
    clippy::float_cmp,
    reason = "a whole number is equal to itself made whole, exactly"
)]
fn whole_under<S: Simd>(x: Wide<S>, bits: u32, flat: u16) -> bool {
    let bound = (1u64 << bits) as f64;
    let mut every = true;
    for (half, x) in x.0.iter().enumerate() {
        let values: [f64; 8] = (*x).into();
        for (at, &value) in values.iter().enumerate() {
            let outside = flat >> (8 * half + at) & 1 == 0;
            every &=
                !outside || (value < bound && value > -bound && value == (value as i64) as f64);
        }
    }
    every
}

/// `n * wide - sum`: an end's value in a channel, `wide` as it widens, in
/// the form's measure, `n` times it less the channel's sum.
#[cfg_attr(not(debug_assertions), inline(always))]
fn about<S: Simd>(n: F<S>, wide: U<S>, sum: F<S>) -> Wide<S> {
    Wide::of(n * wide.cast_signed().to_float::<F<S>>() - sum)
}

/// The endpoints of the planes whose first assignment is `first`, their
/// channels weighed by `w`, stored as `shape`, with alpha's ends as `pins`
/// say: [`Plane::fit_along`]'s rounding of the real endpoints by the form
/// under each setting of the P-bits of row `KIND`, the setting of least
/// form kept, the first of those as good.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn round<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    first: &First<S, N>,
    w: &[F<S>; N],
    pins: Option<&Pins<S, N>>,
    shape: Shape,
) -> Ends<S, N> {
    let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    // The P-bit of each row of codes beside a value the settings read: the
    // one setting's, or each.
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
    // The form's factors: `a`, `2 * b` and `g`, whole numbers.
    let (n, w1, w2) = (first.n, first.w1, first.w2);
    let a = Wide::of(w2);
    let twice_b = Wide::of(F::splat(simd, 2.0) * (F::splat(simd, 64.0) * w1 - w2));
    let g = Wide::of(F::splat(simd, 4096.0) * n - F::splat(simd, 128.0) * w1 + w2);
    let zero = Wide::splat(simd, 0.0);
    // For each setting and channel, the lanes that take each end's upper
    // value, and each setting's forms summed by the channels' weights.
    let mut uppers = [[[0u16; 2]; N]; 4];
    let mut totals = [zero; 4];
    // Each end's codes in each channel, kept where there is one setting.
    let mut kept = [[[U::splat(simd, 0); 4]; 2]; N];
    for k in 0..N {
        let q = Wide::of(F::splat(simd, 128.0) * first.q[k]);
        let sum = first.sum[k];
        let turn_lanes = first.targets[0][k].simd_gt(first.targets[1][k]);
        let turned = turn_lanes.to_bitmask() as u16;
        let turn = Twin::of(simd, turned);
        // Under each row's P-bit, each end's two values in the form's
        // measure, and each end's own terms, `g * e0^2 + q * e0` and
        // `a * e1^2 - q * e1`, and the factor of the term of both.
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
            if alone {
                kept[k] = [low, high];
            }
            for l in 0..2 {
                t0[row][l] = e0[l] * (g * e0[l] + q);
                cross[row][l] = twice_b * e0[l];
                t1[row][l] = e1[row][l] * (a * e1[row][l] - q);
                debug_assert!(
                    whole_under(t0[row][l], 44, first.flat)
                        && whole_under(t1[row][l], 44, first.flat)
                        && whole_under(cross[row][l] * e1[row][l], 44, first.flat),
                    "a form's terms whole numbers a float holds"
                );
            }
        }
        let weight = Wide::of(w[k]);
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
            let (least, l, h) = least_pair(&forms, turn, turned);
            uppers[s][k] = [l, h];
            if !alone {
                totals[s] = totals[s] + weight * least;
                debug_assert!(
                    whole_under(totals[s], 50, first.flat),
                    "a setting's forms by the weights whole numbers a float holds"
                );
            }
        }
    }
    // The setting of least form, the first of those as good; one that
    // cannot reach what is pinned is none.
    let mut chosen = [0u16; 4];
    if alone {
        chosen[0] = u16::MAX;
    } else {
        let mut best = Wide::splat(simd, f64::INFINITY);
        for (s, setting) in settings.iter().enumerate() {
            let mut total = totals[s];
            if let Some(pins) = pins {
                let dead = pins.dead(*setting, paired);
                if dead != 0 {
                    total = Twin::of(simd, dead).select(Wide::splat(simd, f64::INFINITY), total);
                }
            }
            let better = total.under(best);
            best = better.select(total, best);
            let bits = better.bits();
            for chosen in &mut chosen[..s] {
                *chosen &= !bits;
            }
            chosen[s] = bits;
        }
    }
    let mut p_bits = [0u16; 2];
    for (s, setting) in settings.iter().enumerate() {
        for end in 0..2 {
            if setting[end] == 1 {
                p_bits[end] |= chosen[s];
            }
        }
    }
    let p_ones = [
        M::from_bitmask(simd, u64::from(p_bits[0])),
        M::from_bitmask(simd, u64::from(p_bits[1])),
    ];
    let p = [
        p_ones[0].select(U::splat(simd, 1), U::splat(simd, 0)),
        p_ones[1].select(U::splat(simd, 1), U::splat(simd, 0)),
    ];
    // Each end's values under its P-bit as kept, and the pair kept.
    let mut stored = [[U::splat(simd, 0); N]; 2];
    let mut wide = [[U::splat(simd, 0); N]; 2];
    for k in 0..N {
        for end in 0..2 {
            let mut upper = 0;
            for s in 0..settings.len() {
                upper |= chosen[s] & uppers[s][k][end];
            }
            let near = if alone {
                kept[k][end]
            } else {
                let mut near = beside(values[end][k], precision, paired, p[end]);
                if let Some(pins) = pins {
                    pins.apply(&mut near, end, k, pins.reach(end, p_ones[end], paired));
                }
                near
            };
            let upper = M::from_bitmask(simd, u64::from(upper));
            stored[end][k] = upper.select(near[2], near[0]);
            wide[end][k] = upper.select(near[3], near[1]);
        }
    }
    Ends { stored, wide, p }
}

/// The last indices of the planes `planes` against their endpoints `ends`,
/// of `index_bits` bits, and the error of each subset's pixels as they
/// then decode, each channel's by its weight (none where `unit`): the
/// quick fit's corrected indices, each pixel's level along the line and
/// whichever of that and the next on the side of its projection decodes
/// nearer, the lower of two as near.
///
/// Every number is a whole number within 32 bits where the channels'
/// weights sum to at most [`LANE_WEIGHT`]: a projection times 128 is at
/// most `128 * 255 * 255^2`, under 2^31.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn corrected<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<S, N>,
    ends: &Ends<S, N>,
    index_bits: u8,
    unit: bool,
) -> ([U<S>; 16], U<S>) {
    let levels = tables::weights(index_bits);
    let top = levels.len() as i32 - 1;
    let half = levels.len() / 2 - 1;
    let zero = I::splat(simd, 0);
    let one = I::splat(simd, 1);
    // Each channel's first endpoint, the step to the second, and the
    // line's squared length.
    let mut from = [zero; N];
    let mut span = [zero; N];
    let mut length = zero;
    for k in 0..N {
        from[k] = ends.wide[0][k].cast_signed();
        span[k] = ends.wide[1][k].cast_signed() - from[k];
        let square = span[k] * span[k];
        length += if unit { square } else { planes.wi[k] * square };
    }
    // Each pixel's projection from the first endpoint.
    let mut place = [zero; 16];
    for k in 0..N {
        for (place, &x) in place.iter_mut().zip(&planes.x[k]) {
            let term = span[k] * (x.to_int::<I<S>>() - from[k]);
            *place += if unit { term } else { planes.wi[k] * term };
        }
    }
    // The lower half's points of the levels, `2 * w * L` each, and the
    // midpoints between them, `(w + w') * L`.
    let mut points = [zero; 15];
    let mut count = 0;
    for level in 0..=half {
        points[count] = length * (2 * i32::from(levels[level]));
        count += 1;
        if level < half {
            points[count] = length * i32::from(levels[level] + levels[level + 1]);
            count += 1;
        }
    }
    debug_assert_eq!(
        count,
        levels.len() - 1,
        "a point or a midpoint a level but the last"
    );
    let (middle, wide) = (length << 6, (length << 7) + one);
    let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
    let topv = I::splat(simd, top);
    let mut indices = [U::splat(simd, 0); 16];
    let mut total = zero;
    for (pixel, &place) in place.iter().enumerate() {
        // Turned about the middle where past it, and counted against the
        // points: the level, and the side of it the projection is on.
        let scaled = place << 7;
        let past = scaled.simd_gt(middle);
        let turned = past.select(wide - scaled, scaled);
        let passed = match index_bits {
            2 => under_whole::<S, 3>(simd, turned, &points),
            3 => under_whole::<S, 7>(simd, turned, &points),
            _ => under_whole::<S, 15>(simd, turned, &points),
        };
        let folded = passed >> 1;
        let odd = (passed & one).simd_ne(zero);
        let beyond = odd ^ past;
        let level = past.select(topv - folded, folded);
        let other = beyond.select((level + one).min(topv), (level - one).max(zero));
        // Each one's weight by the format's rounding, and its error as it
        // decodes.
        let near = (((level << 7) + topv) * magic) >> 16;
        let far = (((other << 7) + topv) * magic) >> 16;
        let half_step = I::splat(simd, 32);
        let (mut least, mut error) = (zero, zero);
        for k in 0..N {
            let x = planes.x[k][pixel].to_int::<I<S>>();
            let a = from[k] + ((near * span[k] + half_step) >> 6) - x;
            let b = from[k] + ((far * span[k] + half_step) >> 6) - x;
            if unit {
                least += a * a;
                error += b * b;
            } else {
                least += planes.wi[k] * (a * a);
                error += planes.wi[k] * (b * b);
            }
        }
        let take = error.simd_lt(least) | (error.simd_eq(least) & other.simd_lt(level));
        let keep = planes.keep[pixel];
        indices[pixel] = keep.select(take.select(other, level), zero).cast_unsigned();
        total += keep.select(take.select(error, least), zero);
    }
    (indices, total.cast_unsigned())
}

/// What a batch's passes over its blocks read of a choice's plan.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    /// The block's bits that are no plane's.
    pub(super) header: u128,
    /// How many planes.
    pub(super) count: u8,
    /// Whether the mode stores no alpha, which then decodes to 255.
    pub(super) opaque: bool,
    /// Each plane's kind, its channels as [`Job::channels`] holds them,
    /// alpha's place among its channels (4 for none), and its subset.
    pub(super) kinds: [u8; 3],
    pub(super) channels: [u8; 3],
    pub(super) alpha: [u8; 3],
    pub(super) masks: [u16; 3],
}

/// The layout of the plan of each choice, by its bits and whether its
/// alpha is held, as [`PLANS`] is laid out: twice the bits, and one more
/// where held.
pub(super) static LAYOUTS: [Layout; 1024] = {
    let none = Layout {
        header: 0,
        count: 0,
        opaque: false,
        kinds: [0; 3],
        channels: [0; 3],
        alpha: [4; 3],
        masks: [0; 3],
    };
    let mut layouts = [none; 1024];
    let mut at = 0;
    while at < 1024 {
        let plan = &PLANS[at >> 1][at & 1];
        let layout = &mut layouts[at];
        layout.header = plan.header;
        layout.count = plan.count;
        if let Some(mode) = Mode::new((at >> 1 & 7) as u8) {
            layout.opaque = mode.info().alpha_bits == 0;
        }
        let mut index = 0;
        while index < plan.count as usize && index < 3 {
            let spec = &plan.specs[index];
            layout.kinds[index] = spec.kind;
            layout.masks[index] = spec.mask;
            let mut k = 0;
            while k < spec.count as usize && k < 4 {
                layout.channels[index] |= (spec.channels[k] & 3) << (2 * k);
                if spec.channels[k] == 3 {
                    layout.alpha[index] = k as u8;
                }
                k += 1;
            }
            index += 1;
        }
        at += 1;
    }
    layouts
};

/// Where each plane of each choice puts its fields in the block's bits, a
/// row of sixteen bytes a plane, for a group's rows to be turned into
/// lanes: each channel's first end, the first end's P-bit, the first
/// index, the anchor, and the subset's pixels and the anchors' (low byte
/// first), a byte each. A channel's second end follows its first, as an
/// end's P-bit follows the other's where each has its own.
static PLACES: [[[u8; 16]; 3]; 1024] = {
    let mut places = [[[0; 16]; 3]; 1024];
    let mut at = 0;
    while at < 1024 {
        let plan = &PLANS[at >> 1][at & 1];
        let mut index = 0;
        while index < plan.count as usize && index < 3 {
            let spec = &plan.specs[index];
            let row = &mut places[at][index];
            let mut k = 0;
            while k < spec.count as usize && k < 4 {
                row[k] = spec.ends[k][0];
                k += 1;
            }
            row[4] = spec.p_at[0];
            row[5] = spec.index_at;
            row[6] = spec.anchor;
            row[8] = spec.mask as u8;
            row[9] = (spec.mask >> 8) as u8;
            row[10] = spec.anchors as u8;
            row[11] = (spec.anchors >> 8) as u8;
            index += 1;
        }
        at += 1;
    }
    places
};

/// The sixteen bytes of `bytes` as whole numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn words_of<S: Simd>(bytes: u8x16<S>) -> U<S> {
    let (low, high) = bytes.widen();
    let (a, b) = low.widen();
    let (c, d) = high.widen();
    a.combine(b).combine(c.combine(d))
}

/// Puts `value` at the bit `at` of a 128-bit number a lane, eight lanes a
/// vector, its low 64 bits in `low` and its high 64 in `high`: what does
/// not reach the high half shifted out of it, and the shift of each half
/// held under 64, which every instruction set takes alike.
#[cfg_attr(not(debug_assertions), inline(always))]
fn place<S: Simd>(simd: S, halves: (&mut u64x8<S>, &mut u64x8<S>), value: u64x8<S>, at: u64x8<S>) {
    let (low, high) = halves;
    let most = u64x8::splat(simd, 63);
    let below = at.simd_lt(u64x8::splat(simd, 64));
    let zero = u64x8::splat(simd, 0);
    *low |= below.select(simd.shlv_u64x8(value, at & most), zero);
    let up = simd.shrv_u64x8(value >> 1, (most - at) & most);
    let over = simd.shlv_u64x8(value, (at - u64x8::splat(simd, 64)) & most);
    *high |= below.select(up, over);
}

/// [`place`] for sixteen lanes, each half of `value` and `at`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn place_wide<S: Simd>(
    simd: S,
    low: &mut [u64x8<S>; 2],
    high: &mut [u64x8<S>; 2],
    value: [u64x8<S>; 2],
    at: [u64x8<S>; 2],
) {
    for half in 0..2 {
        place(
            simd,
            (&mut low[half], &mut high[half]),
            value[half],
            at[half],
        );
    }
}

/// [`place`] for sixteen lanes of values and places within 32 bits.
#[cfg_attr(not(debug_assertions), inline(always))]
fn place_words<S: Simd>(
    simd: S,
    low: &mut [u64x8<S>; 2],
    high: &mut [u64x8<S>; 2],
    value: U<S>,
    at: U<S>,
) {
    let (value_low, value_high) = value.widen();
    let (at_low, at_high) = at.widen();
    place_wide(simd, low, high, [value_low, value_high], [at_low, at_high]);
}

/// Keeps the shares of their blocks' bits of the planes `jobs`, those at
/// `at` in the planes' order, as `fitted`, stored as `shape`: as
/// [`share_of`] makes each, in lanes, the places of each plane's fields
/// turned from [`PLACES`]. Sixteen are kept whatever the count, those past
/// the group's end to be written again.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pack<S: Simd, const N: usize>(
    simd: S,
    work: &mut Work,
    at: usize,
    jobs: &[Job; LANES],
    fitted: &Fits<S, N>,
    shape: Shape,
) {
    let (indices, errors) = (&fitted.indices, fitted.errors);
    let mut rows = [u8x16::splat(simd, 0); 16];
    for (row, job) in rows.iter_mut().zip(jobs) {
        let places = &PLACES[usize::from(job.plan) & 1023][usize::from(job.at) % 3];
        *row = u8x16::from_slice(simd, places);
    }
    let places = turn(simd, rows);
    let anchor = words_of(places[6]);
    let subset = words_of(places[8]) | words_of(places[9]) << 8;
    let anchors = words_of(places[10]) | words_of(places[11]) << 8;
    // Each lane's anchor's index: the first pixel's, but for a subset after
    // the first, which is anchored further on.
    let top = 1u32 << (shape.index_bits - 1);
    let farthest = anchor.reduce_max() as usize;
    let mut at_anchor = indices[0];
    for (pixel, &index) in indices.iter().enumerate().take(farthest + 1).skip(1) {
        let here = anchor.simd_eq(U::splat(simd, pixel as u32));
        at_anchor = here.select(index, at_anchor);
    }
    let turn = (at_anchor & U::splat(simd, top)).simd_ne(U::splat(simd, 0));
    let flip = turn.select(U::splat(simd, 2 * top - 1), U::splat(simd, 0));
    // The subset's indices, each pixel's after those before it, an
    // anchor's a bit short: the first eight pixels' and the last eight's.
    let width = U::splat(simd, u32::from(shape.index_bits));
    let (mut first_eight, mut last_eight) = (U::splat(simd, 0), U::splat(simd, 0));
    let mut offset = U::splat(simd, 0);
    let mut middle = offset;
    for (pixel, &index) in indices.iter().enumerate() {
        let value = bit(simd, subset, pixel).select(index ^ flip, U::splat(simd, 0));
        if pixel < 8 {
            first_eight |= simd.shlv_u32x16(value, offset);
        } else {
            last_eight |= simd.shlv_u32x16(value, offset - middle);
        }
        offset = offset + width - ((anchors >> pixel as u32) & U::splat(simd, 1));
        if pixel == 7 {
            middle = offset;
        }
    }
    // Each field in its place: each channel's two ends, the first the one
    // the anchor's index leaves first, the two P-bits likewise, and the
    // indices.
    let zero = u64x8::splat(simd, 0);
    let (mut low, mut high) = ([zero; 2], [zero; 2]);
    for k in 0..N {
        let (a, b) = (fitted.stored[0][k], fitted.stored[1][k]);
        let pair = turn.select(b, a) | turn.select(a, b) << u32::from(shape.bits);
        place_words(simd, &mut low, &mut high, pair, words_of(places[k]));
    }
    if shape.p != PBits::None {
        // An end's P-bit apiece, or one the subset's.
        let next = u32::from(shape.p == PBits::Endpoint);
        let (a, b) = (fitted.p[0], fitted.p[1]);
        let pair = turn.select(b, a) | turn.select(a, b) << next;
        place_words(simd, &mut low, &mut high, pair, words_of(places[4]));
    }
    let (first_low, first_high) = first_eight.widen();
    let (last_low, last_high) = last_eight.widen();
    let (middle_low, middle_high) = middle.widen();
    let set = [
        first_low | simd.shlv_u64x8(last_low, middle_low),
        first_high | simd.shlv_u64x8(last_high, middle_high),
    ];
    let (index_low, index_high) = words_of(places[5]).widen();
    place_wide(simd, &mut low, &mut high, set, [index_low, index_high]);
    for half in 0..2 {
        let from = at + 8 * half;
        low[half].store_slice(&mut work.low[from..from + 8]);
        high[half].store_slice(&mut work.high[from..from + 8]);
    }
    errors.store_slice(&mut work.errors[at..at + LANES]);
}
