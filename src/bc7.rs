//! BC7, the BPTC chapter's format of RGBA8 blocks: one block's fields,
//! [`Block`], and how a block is coded, [`Choice`].
//!
//! [`Block::parse`] reads a block's fields from its sixteen bytes and
//! [`Block::pack`] writes them back; [`Block::decode`] is the
//! specification's decoder for one block. A [`Choice`] is a mode, and the
//! mode's partition or its rotation and index selection: what an
//! [`Encoder`](crate::Encoder) decides for each block, and what
//! [`Encoder::encode_as`](crate::Encoder::encode_as) is told. Whole images
//! of BC7 decode with [`decode`](crate::decode) as
//! [`Format::Bc7`](crate::Format::Bc7).
//!
//! A format's block types live in a module named for it, as BC7's do here.

pub(crate) mod block;
pub(crate) mod choice;
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod reference;
pub(crate) mod tables;

pub use block::{Block, Mode, PBits, PackError};
pub use choice::Choice;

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
