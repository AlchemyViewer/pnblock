//! The channels of a row of blocks' pixels, read in vectors: each of 64
//! pixels, a block's four side by side.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{mask32x8, u8x16, u8x32, u8x64, u32x8};

/// The byte `at` of each of the 64 pixels of `row`, of four bytes each.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn of_fours<S: Simd>(simd: S, row: &[u8], at: u8) -> u8x64<S> {
    if within_sixteens(simd) {
        picked(simd, row, at)
    } else {
        unzipped(simd, row, at)
    }
}

/// Whether `simd` is a level of x86's that has the shuffle of bytes, but only
/// within each sixteen: SSE4.2 or AVX2. Every other byte of two vectors is
/// then three shuffles or more. It is one at AVX-512, and on Arm and in
/// WebAssembly.
#[inline(always)]
fn within_sixteens<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let level = simd.level();
        level.as_sse4_2().is_some() && level.as_avx512().is_none()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = simd;
        false
    }
}

/// [`of_fours`], every other byte twice.
#[cfg_attr(not(debug_assertions), inline(always))]
fn unzipped<S: Simd>(simd: S, row: &[u8], at: u8) -> u8x64<S> {
    let chunks = row.as_chunks::<64>().0;
    let a = u8x64::load_array_ref(simd, &chunks[0]);
    let b = u8x64::load_array_ref(simd, &chunks[1]);
    let c = u8x64::load_array_ref(simd, &chunks[2]);
    let d = u8x64::load_array_ref(simd, &chunks[3]);
    let (half, later) = if at.is_multiple_of(2) {
        (a.unzip_low(b), c.unzip_low(d))
    } else {
        (a.unzip_high(b), c.unzip_high(d))
    };
    if at < 2 {
        half.unzip_low(later)
    } else {
        half.unzip_high(later)
    }
}

/// For each byte of a pixel, where a block's four of them are in the sixteen
/// bytes of its row, four times over.
const REPEATED: [[u8; 16]; 4] = {
    let mut from = [[0; 16]; 4];
    let mut n = 0;
    while n < 64 {
        from[n / 16][n % 16] = (n / 16 + 4 * (n % 4)) as u8;
        n += 1;
    }
    from
};

/// [`of_fours`] by shuffles within sixteen bytes: one makes each word of a
/// block's row the four bytes wanted, so that blends, which cost next to
/// nothing, then gather eight blocks' into one vector.
#[cfg_attr(not(debug_assertions), inline(always))]
fn picked<S: Simd>(simd: S, row: &[u8], at: u8) -> u8x64<S> {
    let from = u8x16::load_array_ref(simd, &REPEATED[usize::from(at & 3)]);
    let from = u8x32::block_splat(from);
    let second = mask32x8::simd_from(simd, [0, -1, 0, -1, 0, -1, 0, -1]);
    let later = mask32x8::simd_from(simd, [0, 0, -1, -1, 0, 0, -1, -1]);
    let mut halves = [u32x8::splat(simd, 0); 2];
    for (half, row) in halves.iter_mut().zip(row.as_chunks::<128>().0) {
        let mut words = [u32x8::splat(simd, 0); 4];
        for (words, two) in words.iter_mut().zip(row.as_chunks::<32>().0) {
            let bytes = u8x32::load_array_ref(simd, two);
            *words = bytes.swizzle_dyn_within_blocks(from).bitcast();
        }
        let [a, b, c, d] = words;
        // Every other block, from the first and from the second.
        let blocks = later.select(second.select(d, c), second.select(b, a));
        let (even, odd) = blocks.split();
        let (first, last) = even.interleave(odd);
        *half = first.combine(last);
    }
    let [first, last] = halves;
    first.combine(last).bitcast()
}
