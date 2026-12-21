//! BC7: the encoder, and types for reading and writing single blocks.
//!
//! BC7 stores RGBA pixels, 8 bits per channel, in 16-byte blocks of 4×4
//! pixels. This module holds everything that belongs to BC7 alone:
//!
//! - [`Encoder`] turns pixels into BC7 blocks. It's made from
//!   [`Settings`], and each encode returns a [`Report`] of what it did.
//!   [`Encoder::job`] starts an encode with options, a [`Job`]: a scratch
//!   to work in, the row of blocks above a band, or the choices to code
//!   each block as.
//! - `Rdo`, with the `unstable-rdo` feature, says how an encode trades a
//!   little quality for a smaller size after compression.
//! - [`Scratch`] keeps an encoder's working memory from one encode to the
//!   next.
//! - [`Block`] holds one block's fields. [`Block::parse`] reads them from
//!   16 bytes, [`Block::pack`] writes them back, and [`Block::decode`]
//!   decodes the block by the specification's steps.
//! - [`Choice`] is how a block is coded: its mode, and the mode's
//!   partition, or its rotation and index selection. An [`Encoder`] makes
//!   that choice for each block, and [`Job::choices`] takes the choices you
//!   give it.
//!
//! To decode whole images of BC7, use [`decode`](crate::decode) with
//! [`Format::Bc7`](crate::Format::Bc7).
//!
//! Each format's own types live in a module named after it, as BC7's do
//! here. Types that apply to more than one format live at the crate root:
//! the [`Effort`](crate::Effort) and [`Metric`](crate::Metric) an encode
//! takes, the [`Pixels`](crate::Pixels) it reads, the
//! [`Level`](crate::Level) it runs at, and the [`Error`](crate::Error) it
//! can return.

pub(crate) mod block;
pub(crate) mod choice;
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod reference;
pub(crate) mod tables;

pub use block::{Block, Mode, PBits, PackError};
pub use choice::Choice;
#[cfg(feature = "unstable-rdo")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
pub use encode::Rdo;
pub use encode::{AlphaCounts, Encoder, Job, Report, Scratch, Settings};

use crate::pixels::PixelFormat;
use crate::profile::Profile;

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows are `stride` bytes apart, as
/// `pixels` orders a pixel's bytes: with the fast decoder at `level`, or
/// with the reference where there is none. `profile` says only the alpha
/// of a reserved block. The caller has checked the sizes, that neither is
/// 0, and that `pixels` is RGBA8 or BGRA8.
#[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
pub(crate) fn image(
    level: Option<fearless_simd::Level>,
    profile: Profile,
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
    if profile == Profile::Apple {
        opaque_reserved(blocks, width, height, out, stride);
    }
}

/// Gives the pixels of each reserved block, whose first byte is 0, an alpha
/// of 255, in an image [`image`] has decoded: both decoders leave them at
/// zeros, which the BPTC chapter allows as well as this. A pass of its own,
/// over a byte a block, costs the decoders nothing where it isn't wanted.
/// Alpha is a pixel's last byte in RGBA8 and in BGRA8.
fn opaque_reserved(
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
) {
    for (down, row) in blocks.chunks_exact(width.div_ceil(4)).enumerate() {
        for (across, block) in row.iter().enumerate() {
            if block[0] != 0 {
                continue;
            }
            for y in 4 * down..(4 * down + 4).min(height) {
                for x in 4 * across..(4 * across + 4).min(width) {
                    out[y * stride + 4 * x + 3] = 255;
                }
            }
        }
    }
}
