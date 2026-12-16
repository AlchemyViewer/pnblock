//! The format's arithmetic on one value, as the encoder's scalar code
//! takes it: a code widened to eight bits ([`widen`]), and the value at a
//! weight between two ends ([`interpolate`]). The analytical encoder's
//! kernel takes the same in its lanes, sixteen values at a time
//! (`analytic::kernel`'s `widen`, `decode` and `level_weight`).

use core::ops::{Add, Mul, Shr, Sub};

/// `code` of `precision` bits, 4 to 8, as the decoder widens it to eight:
/// the bits at the top, and the top bits again in what is left.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn widen(code: u32, precision: u8) -> u32 {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// The value at the weight `w`, of 64, between the ends `low` and `high`,
/// as the format interpolates it: `((64 - w) low + w high + 32) >> 6`, in
/// the whole numbers the caller counts in.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn interpolate<T>(low: T, high: T, w: T) -> T
where
    T: Copy + From<u8> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Shr<u32, Output = T>,
{
    ((T::from(64) - w) * low + w * high + T::from(32)) >> 6
}
