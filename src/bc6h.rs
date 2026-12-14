//! BC6H, the BPTC chapter's format of RGB half floats, unsigned and
//! signed: its tables, a block's fields, and its decoders.
//!
//! BC6H is exact by its specification, in integer steps, so every
//! [`Profile`](crate::Profile) decodes it the same way.

pub(crate) mod fast;
pub(crate) mod fields;
pub(crate) mod reference;
pub(crate) mod tables;

use crate::pixels::PixelFormat;

/// Decodes `blocks`, rows of them from the top, of the signed format where
/// `signed` is set, into the `width` by `height` pixels of `out`, whose
/// rows are `stride` bytes apart, as `pixels` lays a pixel out: with the
/// fast decoder at `level`, or with the reference where there is none.
/// The caller has checked the sizes, and that `pixels` is
/// [`PixelFormat::Rgba16f`] or [`PixelFormat::Rgba32f`].
#[expect(clippy::too_many_arguments, reason = "an image and its format")]
pub(crate) fn image(
    level: Option<fearless_simd::Level>,
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    signed: bool,
    pixels: PixelFormat,
) {
    match level {
        Some(level) => fast::image(level, blocks, width, height, out, stride, signed, pixels),
        None => reference::image(blocks, width, height, out, stride, signed, pixels),
    }
}
