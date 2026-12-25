//! Steps in vector code that more than one format's fast decoder takes.

use fearless_simd::prelude::*;
use fearless_simd::{u8x16, u8x64, u16x16, u64x2};

/// A block of eight bytes in the low half of a vector of sixteen, and
/// again in the high half.
#[inline(always)]
pub(crate) fn block8<S: Simd>(simd: S, bytes: &[u8; 8]) -> u8x16<S> {
    u64x2::splat(simd, u64::from_le_bytes(*bytes)).bitcast()
}

/// Four rows of sixteen bytes, each a vector.
#[inline(always)]
pub(crate) fn split_rows<S: Simd>(rows: u8x64<S>) -> [u8x16<S>; 4] {
    let (top, bottom) = rows.split();
    let ((row0, row1), (row2, row3)) = (top.split(), bottom.split());
    [row0, row1, row2, row3]
}

/// The high half of each lane of `x` times the same lane of `by`.
#[inline(always)]
pub(crate) fn high_product<S: Simd>(x: u16x16<S>, by: u16x16<S>) -> u16x16<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if x.simd.level().as_sse4_2().is_some() {
        return x86::high_product(x, by);
    }
    let (low, high) = x.widening_mul(by);
    (low >> 16).narrow(high >> 16)
}

/// The product's high halves by x86's own instruction. Each function is
/// for a token whose level has it: the caller has asked the token.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::{__m128i, __m256i, _mm_mulhi_epu16, _mm256_mulhi_epu16};
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{__m128i, __m256i, _mm_mulhi_epu16, _mm256_mulhi_epu16};

    use fearless_simd::prelude::*;
    use fearless_simd::{u16x8, u16x16};

    fearless_simd::kernel!(
        #[inline(always)]
        fn high_256(token: Avx2, x: __m256i, by: __m256i) -> __m256i {
            let _ = token;
            _mm256_mulhi_epu16(x, by)
        }
    );

    fearless_simd::kernel!(
        #[inline(always)]
        fn high_128(token: Sse4_2, x: __m128i, by: __m128i) -> __m128i {
            let _ = token;
            _mm_mulhi_epu16(x, by)
        }
    );

    /// [`high_product`](super::high_product), for a token that has SSE4.2.
    #[inline(always)]
    pub(super) fn high_product<S: Simd>(x: u16x16<S>, by: u16x16<S>) -> u16x16<S> {
        let simd = x.simd;
        if let Some(token) = simd.level().as_avx2() {
            return high_256(token, x.into(), by.into()).simd_into(simd);
        }
        let Some(token) = simd.level().as_sse4_2() else {
            unreachable!("the caller found SSE4.2");
        };
        let ((x0, x1), (by0, by1)) = (x.split(), by.split());
        let low: u16x8<S> = high_128(token, x0.into(), by0.into()).simd_into(simd);
        let high: u16x8<S> = high_128(token, x1.into(), by1.into()).simd_into(simd);
        low.combine(high)
    }
}
