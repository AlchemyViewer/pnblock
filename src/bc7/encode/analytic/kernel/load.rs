//! Load: the bytes of sixteen blocks into a vector's lanes, a lane a
//! block, for the batches that bin them.

use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u8x64;
use fearless_simd::{f32x4, u8x16, u32x4};

use super::{BATCH, F, LANES, U};

/// Sixteen rows of sixteen bytes turned: the `p`th of the result holds the
/// `p`th byte of each row, in the rows' order. Four rounds, each zipping
/// every row with the one eight on, which turns the place of a byte, as
/// eight bits of row and column, one bit to the left.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn turn<S: Simd>(
    simd: S,
    rows: [u8x16<S>; 16],
) -> [u8x16<S>; 16] {
    let mut a = rows;
    for _ in 0..4 {
        let mut b = a;
        for k in 0..8 {
            b[2 * k] = simd.zip_low_u8x16(a[k], a[k + 8]);
            b[2 * k + 1] = simd.zip_high_u8x16(a[k], a[k + 8]);
        }
        a = b;
    }
    a
}

/// The sixteen bytes of each of `rows`, one row a lane, as a vector a byte.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn lanes<S: Simd>(
    simd: S,
    rows: [&[u8; 16]; 16],
) -> [F<S>; 16] {
    let mut loaded = [u8x16::splat(simd, 0); 16];
    for (loaded, row) in loaded.iter_mut().zip(rows) {
        *loaded = u8x16::from_slice(simd, row);
    }
    let turned = turn(simd, loaded);
    let mut out = [F::splat(simd, 0.0); 16];
    for (out, bytes) in out.iter_mut().zip(turned) {
        *out = floats_of(bytes);
    }
    out
}

/// The sixteen bytes of `bytes` as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn floats_of<S: Simd>(bytes: u8x16<S>) -> F<S> {
    let (low, high) = bytes.widen();
    let (a, b) = low.widen();
    let (c, d) = high.widen();
    quarter(a)
        .combine(quarter(b))
        .combine(quarter(c).combine(quarter(d)))
}

/// Four whole numbers under 2^31 as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn quarter<S: Simd>(v: u32x4<S>) -> f32x4<S> {
    v.cast_signed().to_float::<f32x4<S>>()
}

/// The sixteen bytes `x` as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn floats<S: Simd>(simd: S, x: &[u8; 16]) -> F<S> {
    floats_of(u8x16::from_slice(simd, x))
}

/// A lane for each of `values`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn vector<S: Simd>(simd: S, values: &[f32; LANES]) -> F<S> {
    F::from_slice(simd, values)
}

/// The sixteen blocks of `group` (the first repeated past its end), as a
/// vector a pixel of each of the first `C` channels, and each block's
/// pixels as a mask and as their count: `blocks` each block's channels,
/// `present` the pixels the image has of each.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn gather<S: Simd, const C: usize>(
    simd: S,
    (blocks, present): (&[[[u8; 16]; 4]; BATCH], &[u16; BATCH]),
    group: &[u8],
) -> ([[F<S>; 16]; C], U<S>, F<S>) {
    // Lane by lane: a fill and a copy of the group's length would be two
    // calls to set and copy memory, for sixteen bytes.
    let mut ids = [0u8; LANES];
    for (lane, id) in ids.iter_mut().enumerate() {
        *id = *group.get(lane).unwrap_or(&group[0]);
    }
    let mut x = [[F::splat(simd, 0.0); 16]; C];
    for (channel, x) in x.iter_mut().enumerate() {
        let mut rows = [&blocks[0][0]; LANES];
        for (row, &at) in rows.iter_mut().zip(&ids) {
            *row = &blocks[usize::from(at)][channel];
        }
        *x = lanes(simd, rows);
    }
    let mut masks = [0u32; LANES];
    let mut counts = [0f32; LANES];
    for lane in 0..LANES {
        let mask = present[usize::from(ids[lane])];
        masks[lane] = u32::from(mask);
        counts[lane] = mask.count_ones() as f32;
    }
    (x, U::from_slice(simd, &masks), vector(simd, &counts))
}

/// The entries of `column` the bytes `indices` pick out, a lane each: by
/// one shuffle, which AVX-512 has as an instruction.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn entries<S: Simd>(
    simd: S,
    column: &[f32; 32],
    indices: u8x64<S>,
) -> F<S> {
    let low = F::from_slice(simd, &column[..16]).bitcast::<u8x64<S>>();
    let high = F::from_slice(simd, &column[16..]).bitcast::<u8x64<S>>();
    simd.concat_swizzle_dyn_u8x64(low, high, indices).bitcast()
}
