//! The alpha of BC2 and BC3, which their blocks hold apart from the colours,
//! in their first eight bytes.
//!
//! BC2's is each pixel's nearest value of sixteen, by rule. BC3's is a block of
//! BC4, and [BC4's encoder](crate::rgtc) makes it at the same effort.

mod errors;
#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, u8x64, u16x32, u32x16};

use super::Settings;
use crate::encode::color::texels::Texels;
use crate::encode::plane;
use crate::format::Format;
use crate::pixels::{PixelFormat, Pixels};
use crate::rgtc;
use crate::s3tc::block::Explicit;
pub(super) use errors::errors;

/// Encodes the alpha of `pixels`, a row of blocks, into the first half of
/// each of `blocks`, in the settings' format; or does nothing of a format whose
/// blocks are all colour.
pub(super) fn encode<const BYTES: usize>(
    level: Level,
    settings: &Settings,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; BYTES]],
) {
    let effort = settings.effort();
    match settings.format() {
        Format::Bc2 => explicit(level, pixels, blocks),
        Format::Bc3 => {
            let exact = settings.exact_extremes();
            rgtc::encode::alpha(level, pixels, blocks, effort, exact);
        }
        _ => {}
    }
}

/// BC2's alpha of [`encode`].
fn explicit<const BYTES: usize>(level: Level, pixels: &Pixels<'_>, blocks: &mut [[u8; BYTES]]) {
    if pixels.format == PixelFormat::Rgb8 {
        for block in blocks {
            *half(block) = [0xFF; 8];
        }
        return;
    }
    let (runs, rest) = blocks.as_chunks_mut::<LANES>();
    let whole = if pixels.height < 4 {
        0
    } else {
        pixels.width as usize / (4 * LANES)
    };
    dispatch!(level, simd => together(simd, pixels, &mut runs[..whole]));
    let left = runs[whole..].as_flattened_mut().iter_mut().chain(rest);
    for (n, block) in left.enumerate() {
        let left = 4 * (whole * LANES + n);
        let texels = Texels::cut(pixels, left, 0);
        // Past the image's edge, the last pixel it has: a texture made of whole
        // blocks is then no clearer there.
        let (width, height) = (pixels.width as usize - left, pixels.height as usize);
        let alphas = core::array::from_fn(|pixel| {
            let (x, y) = ((pixel % 4).min(width - 1), (pixel / 4).min(height - 1));
            nearest(texels.rgba[4 * y + x][3])
        });
        *half(block) = Explicit(alphas).pack();
    }
}

/// The half of a block that holds its alpha.
#[inline(always)]
fn half<const BYTES: usize>(block: &mut [u8; BYTES]) -> &mut [u8; 8] {
    &mut block.as_chunks_mut::<8>().0[0]
}

/// The blocks fitted at once.
const LANES: usize = 16;

/// The alphas of the pixels of sixteen blocks, as [the reader](super::read)
/// leaves them: aligned as the widest vectors are.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(super) struct Alphas {
    /// The blocks' four rows, one block's four pixels after another's; 0 for
    /// the pixels the image lacks.
    pub(super) rows: [[u8; 4 * LANES]; 4],
    /// How many of the image's own are 0, where the colour of some pixels is
    /// left out.
    pub(super) clear: u32,
}

impl Alphas {
    /// Those of opaque blocks, as pixels without an alpha are.
    pub(super) const fn new() -> Self {
        Self {
            rows: [[255; 4 * LANES]; 4],
            clear: 0,
        }
    }
}

/// BC2's alpha of `runs` of sixteen blocks, all of whose pixels the image
/// has, the first of them at its left.
#[inline(always)]
fn together<S: Simd, const BYTES: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    runs: &mut [[[u8; BYTES]; LANES]],
) {
    for (n, run) in runs.iter_mut().enumerate() {
        let mut rows = [u32x16::splat(simd, 0); 4];
        for (y, row) in rows.iter_mut().enumerate() {
            let from = y * pixels.stride + 16 * LANES * n;
            *row = quantized(simd, &pixels.data[from..][..16 * LANES]);
        }
        let first = rows[0] | (rows[1] << 16);
        let second = rows[2] | (rows[3] << 16);
        let (start, rest) = first.interleave(second);
        let mut halves = [[0; 4 * LANES]; 2];
        start.bitcast::<u8x64<S>>().store_array(&mut halves[0]);
        rest.bitcast::<u8x64<S>>().store_array(&mut halves[1]);
        for (block, own) in run.iter_mut().zip(halves.as_flattened().as_chunks().0) {
            *half(block) = *own;
        }
    }
}

/// The alphas of the 64 pixels of `row`, each the [`nearest`] of sixteen: a
/// block's four in the low bits of its lane, the first the lowest.
#[inline(always)]
fn quantized<S: Simd>(simd: S, row: &[u8]) -> u32x16<S> {
    // The last of a pixel's bytes, of RGBA and of BGRA.
    const ALPHA: u8 = 3;
    let pairs = plane::of_fours(simd, row, ALPHA).bitcast::<u16x32<S>>();
    // A 17th, of numbers up to 263, is the product's high bits.
    let (half, part) = (u16x32::splat(simd, 8), u16x32::splat(simd, 241));
    let even = (((pairs & u16x32::splat(simd, 0xFF)) + half) * part) >> 12;
    let odd = (((pairs >> 8) + half) * part) >> 12;
    let bytes = (even | (odd << 4)).bitcast::<u32x16<S>>();
    (bytes | (bytes >> 8)) & u32x16::splat(simd, 0xFFFF)
}

/// The alpha of sixteen that decodes nearest to `alpha`, as 17 times itself.
const fn nearest(alpha: u8) -> u8 {
    ((alpha as u16 + 8) / 17) as u8
}

/// The blocks of BC3 whose alpha is in each mode, each at its place in a
/// [`Report`](super::Report).
pub(super) fn modes<const BYTES: usize>(blocks: &[[u8; BYTES]]) -> [u64; 2] {
    let six = blocks.iter().filter(|block| block[0] <= block[1]).count();
    let mut modes = [0; 2];
    modes[rgtc::Mode::Eight as usize] = (blocks.len() - six) as u64;
    modes[rgtc::Mode::Six as usize] = six as u64;
    modes
}
