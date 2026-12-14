//! The fit kernel: sixteen planes of one shape in a vector's lanes, a lane
//! a plane, fitted by stages.
//!
//! A plane is a block's subset in some of its channels, stored as its mode
//! stores it. Planes of one shape (their count of channels, bits, P-bits
//! and index bits) are fitted together, each lane taking the operations a
//! plane fitted alone takes, on the same numbers in the same order, so the
//! blocks are those of a plane at a time at every instruction set. A fit is
//! made of stages, each taken in the form an effort asks:
//!
//! - **Assign**: each pixel's first level;
//! - **Solve**: the endpoints of least squares for those levels;
//! - **Round**: the endpoints as stored, under each setting of the P-bits;
//! - **Index**: each pixel's last level against them;
//! - **Settle**: what alpha's ends must keep, and the price of a pixel at 0
//!   or 255 whose alpha decodes otherwise.
//!
//! Loading a bin's planes into the lanes and packing each plane's fields
//! into its block stay with the caller, whose batches differ.

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, mask32x16, u32x16};

use super::quick::WEIGHT_MAGIC;
use settle::Priced;

pub(in crate::encode::analytic) mod assign;
pub(in crate::encode::analytic) mod index;
pub(in crate::encode::analytic) mod round;
pub(in crate::encode::analytic) mod settle;
pub(in crate::encode::analytic) mod solve;

type F<S> = f32x16<S>;
type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;
type I<S> = i32x16<S>;

/// `a` where `take`, `b` otherwise.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn pick<S: Simd>(take: M<S>, a: F<S>, b: F<S>) -> F<S> {
    take.select(a, b)
}

/// The planes as fitted, a lane a plane: each end's channels as stored and
/// each end's P-bit, each pixel's index, and the error.
pub(in crate::encode::analytic) struct Fits<S: Simd, const N: usize> {
    pub(in crate::encode::analytic) stored: [[U<S>; N]; 2],
    pub(in crate::encode::analytic) p: [U<S>; 2],
    pub(in crate::encode::analytic) indices: [U<S>; 16],
    pub(in crate::encode::analytic) errors: U<S>,
}

impl<S: Simd, const N: usize> Fits<S, N> {
    /// Takes `other`'s fit of each lane of `lanes`, a bit each.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn take(&mut self, other: &Self, lanes: u16) {
        let simd = other.errors.simd;
        let lanes = M::from_bitmask(simd, u64::from(lanes));
        self.take_where(other, lanes);
    }

    /// Takes `other`'s fit of each lane of `lanes`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::encode::analytic) fn take_where(&mut self, other: &Self, lanes: M<S>) {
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
    pub(in crate::encode::analytic) fn keep_free(
        &mut self,
        free: &Self,
        margin: u32,
        extremes: Option<&Priced<S, N>>,
    ) {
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

/// The format's weight of each lane's level `level` of `index_bits` bits:
/// [`tables::weights`](crate::tables::weights), by the rounding the corrected indices take it by.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn level_weight<S: Simd>(level: I<S>, index_bits: u8) -> I<S> {
    let simd = level.simd;
    let top = I::splat(simd, (1 << index_bits) - 1);
    let magic = I::splat(simd, WEIGHT_MAGIC[usize::from(index_bits - 2) % 3]);
    (((level << 7) + top) * magic) >> 16
}

/// The value decoded at the weight `w` between the ends `low` and `high`
/// as they widen: the format's interpolation.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn decode<S: Simd>(low: I<S>, high: I<S>, w: I<S>) -> I<S> {
    let simd = low.simd;
    ((I::splat(simd, 64) - w) * low + w * high + I::splat(simd, 32)) >> 6
}

/// Sixteen planes' pixels and weights, a lane a plane.
pub(in crate::encode::analytic) struct Planes<S: Simd, const N: usize> {
    /// Each channel's sixteen pixels, as floats.
    pub(in crate::encode::analytic) x: [[F<S>; 16]; N],
    /// The pixels of each plane's subset, a bit each.
    pub(in crate::encode::analytic) mask: U<S>,
    /// For each pixel, the lanes whose subset holds it.
    pub(in crate::encode::analytic) keep: [M<S>; 16],
    /// Each channel's weight, as a float and as a whole number.
    pub(in crate::encode::analytic) w: [F<S>; N],
    pub(in crate::encode::analytic) wi: [I<S>; N],
}

/// Endpoints as rounded, a lane a plane: each end's channels as stored and
/// as they widen, and each end's P-bit.
pub(in crate::encode::analytic) struct Ends<S: Simd, const N: usize> {
    pub(in crate::encode::analytic) stored: [[U<S>; N]; 2],
    pub(in crate::encode::analytic) wide: [[U<S>; N]; 2],
    pub(in crate::encode::analytic) p: [U<S>; 2],
}

/// `code` of `precision` bits as the decoder widens it to eight.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::encode::analytic) fn widen<S: Simd>(code: U<S>, precision: u32) -> U<S> {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// What the first assignment gives sixteen planes, a lane a plane: the
/// count of each subset's pixels, each channel's sum over them, the sums of
/// the assignment's weights and of their squares, each channel's `Q`, and
/// the real endpoints; and the lanes whose plane has no axis, a bit each.
pub(in crate::encode::analytic) struct First<S: Simd, const N: usize> {
    pub(in crate::encode::analytic) n: F<S>,
    pub(in crate::encode::analytic) sum: [F<S>; N],
    pub(in crate::encode::analytic) w1: F<S>,
    pub(in crate::encode::analytic) w2: F<S>,
    pub(in crate::encode::analytic) q: [F<S>; N],
    pub(in crate::encode::analytic) targets: [[F<S>; N]; 2],
    pub(in crate::encode::analytic) flat: u16,
}
