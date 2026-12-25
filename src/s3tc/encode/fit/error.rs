//! The error of a block by the channels' weights, in whole numbers:
//! [`Error`], a block a lane.

use fearless_simd::prelude::*;
use fearless_simd::u32x16;

use super::{LANES, M, W};
use crate::s3tc::encode::colors::Colors;

/// How many of a heavy weight's bits, the lowest, an error's low part is by.
const PART: u32 = 8;

/// The channels' weights, as errors are counted by them.
#[derive(Clone, Copy)]
pub(super) struct Weights {
    /// The weights, or of heavy ones, the lowest bits, [`PART`] of them.
    low: [u32; 3],
    /// The bits over those, where a block's error by the weights may not fit
    /// 32 bits.
    high: Option<[u32; 3]>,
}

impl Weights {
    pub(super) fn of(weights: [u32; 3]) -> Self {
        if Colors::light(weights) {
            return Self {
                low: weights,
                high: None,
            };
        }
        Self {
            low: weights.map(|weight| weight & ((1 << PART) - 1)),
            high: Some(weights.map(|weight| weight >> PART)),
        }
    }
}

/// The error of a block a lane, exact.
///
/// By light weights `low` is all of it. By heavy ones it is `low`, under
/// 2^[`PART`], and `high` times that, so that neither is over 32 bits.
#[derive(Clone, Copy)]
pub(super) struct Error<S: Simd> {
    low: W<S>,
    high: W<S>,
}

impl<S: Simd> Error<S> {
    /// No error.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn none(simd: S) -> Self {
        let zero = W::splat(simd, 0);
        Self {
            low: zero,
            high: zero,
        }
    }

    /// The error `all`, by `weights` and in 32 bits.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn small(simd: S, all: W<S>, weights: &Weights) -> Self {
        let mut error = Self::none(simd);
        error.low = all;
        error.carried(simd, weights)
    }

    /// What the squared errors of the channels, `sums`, come to by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn of(simd: S, sums: &[W<S>; 3], weights: &Weights) -> Self {
        // A sum is of sixteen squares, 20 bits, and eight more and two for
        // the three of them still fit.
        let mut error = Self::none(simd);
        for channel in 0..3 {
            error.low += sums[channel] * W::splat(simd, weights.low[channel] as i32);
        }
        if let Some(high) = weights.high {
            for channel in 0..3 {
                error.high += sums[channel] * W::splat(simd, high[channel] as i32);
            }
        }
        error.carried(simd, weights)
    }

    /// The same error, by heavy weights with all of `low` that is over its
    /// bits in `high`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn carried(mut self, simd: S, weights: &Weights) -> Self {
        if weights.high.is_some() {
            self.high += self.low >> PART;
            self.low &= W::splat(simd, (1 << PART) - 1);
        }
        self
    }

    /// Where this is less than `other`, both by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn under(&self, other: &Self, weights: &Weights) -> M<S> {
        let low = self.low.simd_lt(other.low);
        if weights.high.is_some() {
            self.high.simd_lt(other.high) | (self.high.simd_eq(other.high) & low)
        } else {
            low
        }
    }

    /// This in the lanes of `which`, and `other` in the rest, both by
    /// `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn or(&self, which: M<S>, other: &Self, weights: &Weights) -> Self {
        let mut error = *other;
        error.low = which.select(self.low, other.low);
        if weights.high.is_some() {
            error.high = which.select(self.high, other.high);
        }
        error
    }

    /// The errors as numbers, by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn numbers(&self, weights: &Weights) -> [u64; LANES] {
        let mut low = [0; LANES];
        self.low.bitcast::<u32x16<S>>().store_array(&mut low);
        let mut errors = low.map(u64::from);
        if weights.high.is_some() {
            let mut high = [0; LANES];
            self.high.bitcast::<u32x16<S>>().store_array(&mut high);
            for (error, high) in errors.iter_mut().zip(high) {
                *error += u64::from(high) << PART;
            }
        }
        errors
    }
}
