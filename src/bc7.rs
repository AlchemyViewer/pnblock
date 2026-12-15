//! BC7, the BPTC chapter's format of RGBA8 blocks: its tables, a block's
//! fields, its decoders, and its encoder.

pub mod block;
pub(crate) mod choice;
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod reference;
pub(crate) mod tables;

use crate::pixels::PixelFormat;

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows are `stride` bytes apart, as
/// `pixels` orders a pixel's bytes: with the fast decoder at `level`, or
/// with the reference where there is none. The caller has checked the
/// sizes, and that `pixels` is RGBA8 or BGRA8.
pub(crate) fn image(
    level: Option<fearless_simd::Level>,
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    pixels: PixelFormat,
) {
    match level {
        Some(level) => fast::image(level, blocks, width, height, out, stride, pixels),
        None => reference::image(blocks, width, height, out, stride, pixels),
    }
}
