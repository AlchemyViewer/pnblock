//! BC7, the BPTC chapter's format of RGBA8 blocks: the encoder,
//! [`Encoder`], one block's fields, [`Block`], and how a block is coded,
//! [`Choice`].
//!
//! An [`Encoder`] is made from [`Settings`] and turns pixels into rows of
//! blocks, and its [`Report`] holds what an encode did. [`Rdo`] says how
//! an encode trades error for a smaller size after a compressor, and a
//! [`Scratch`] keeps an encode's working memory from one call to the next.
//! [`Block::parse`] reads a block's fields from its sixteen bytes and
//! [`Block::pack`] writes them back; [`Block::decode`] is the
//! specification's decoder for one block. A [`Choice`] is a mode, and the
//! mode's partition or its rotation and index selection: what an
//! [`Encoder`] decides for each block, and what [`Encoder::encode_as`] is
//! told. Whole images of BC7 decode with [`decode`](crate::decode) as
//! [`Format::Bc7`](crate::Format::Bc7).
//!
//! A format's own types live in a module named for it, as BC7's do here.
//! What applies to more than one format stays at the crate's root: the
//! [`Effort`](crate::Effort) and the [`Metric`](crate::Metric) an encode
//! takes, the [`Pixels`](crate::Pixels) it reads, the
//! [`Level`](crate::Level) it runs at and the [`Error`](crate::Error)
//! that refuses it.

pub(crate) mod block;
pub(crate) mod choice;
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod reference;
pub(crate) mod tables;

pub use block::{Block, Mode, PBits, PackError};
pub use choice::Choice;
pub use encode::{Encoder, Rdo, Report, Scratch, Settings};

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
