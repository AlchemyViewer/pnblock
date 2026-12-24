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
//! To encode an image and choose nothing but an effort, use
//! [`pnblock::encode`](fn@crate::encode) or `pnblock::encode_to_vec`.
//!
//! Each family of formats has its own types in a module of its own, as
//! BC7's do here, BC4's and BC5's in [`rgtc`](crate::rgtc), and BC1's in
//! [`s3tc`](crate::s3tc). Types that
//! apply to every format live at the crate root:
//! the [`Effort`](crate::Effort) and [`Metric`](crate::Metric) an encode
//! takes, the [`Pixels`](crate::Pixels) it reads, the
//! [`Level`](crate::Level) it runs at, and the [`Error`](crate::Error) it
//! can return.
//!
//! # How each effort works
//!
//! Every effort but [`Reference`] codes 16 blocks at a time, in SIMD code.
//! Each block's error is measured for the [`Report`].
//!
//! ## `Fastest`
//!
//! [`Fastest`] estimates the best way to code each block from a few
//! statistics of its pixels, and fits the block once. For an opaque block, it
//! estimates the error of:
//!
//! - mode 6;
//! - modes 5 and 4 with each rotation, and mode 4 with both index
//!   selections;
//! - where mode 6's estimate isn't low, modes 1 and 3, each with one
//!   partition: the one closest to splitting the pixels into those on
//!   either side of the block's mean colour, along the direction in which
//!   the colours vary most.
//!
//! For a block with alpha, it estimates mode 6, modes 5 and 4 without a
//! rotation (so alpha keeps its own channel), and mode 7 with a partition
//! found the same way. It fits the two it estimates best, and keeps the
//! one with less error.
//!
//! To fit a subset, it gives each pixel an index by where the pixel falls
//! along that direction, solves once for the endpoints by least squares,
//! and rounds each endpoint to the nearest value the block can store. Each
//! pixel's index then takes one multiplication and a rounding.
//!
//! ## `Faster`
//!
//! [`Faster`] works as [`Fastest`] does, but estimates more ways to code each
//! block and fits more of them:
//!
//! - It estimates partitions wherever mode 6's estimated error is more than
//!   a quarter of what [`Fastest`] counts as low.
//! - Where nothing before them has a low estimate, it estimates modes 0 and
//!   2, each with one partition, found by splitting the block twice.
//! - A block with alpha fits the three ways it estimates best. An opaque
//!   block also fits its second best, where that one's estimate is close to
//!   the first's.
//! - In modes 6 and 1, each pixel takes the nearest index along the line
//!   between the endpoints, then the index next to it wherever that decodes
//!   closer.
//!
//! ## `Fast`
//!
//! [`Fast`] predicts each mode's error, with one partition into two subsets,
//! and fits the best by least squares directly, with no search. Where a
//! second way comes close, it fits that too. A block with alpha is fitted the
//! three ways predicted best, whose order is less sure there; a way that
//! gains little over the rest isn't taken where it makes the colours that
//! show worse. One whose pixels take two colours at most is also fitted in
//! mode 4, which often holds such a block exactly.
//!
//! ## `Default`
//!
//! [`Default`] predicts the few best ways to code each block and fits each as
//! [`Fast`] does. Its predictions cover every partition into two subsets,
//! where [`Fast`]'s cover one. Both cover every partition into three, for the
//! opaque blocks that nothing else is predicted to code well. A block with
//! alpha of two colours at most is fitted in mode 4 as well, as at [`Fast`].
//!
//! ## `Reference`
//!
//! [`Reference`] takes milliseconds per block. It tries every mode the
//! block's alpha allows, every partition, and every rotation and index
//! selection. It fits each by least squares; by every way of giving the
//! pixels indices in their order along the line, where a subset has few
//! pixels; and by searching the stored endpoints until no step lowers the
//! error. It judges every block by its error as it decodes.
//!
//! # Weights and the error reported
//!
//! The efforts scale the weights of [`Metric::Weights`] to
//! [`Metric::Uniform`]'s error before they compare it with their own limits:
//! they divide the weights by their greatest common divisor, then by the
//! power of two nearest the mean weight of red, green and blue (counting only
//! those above 0, or alpha where none is). The error in the [`Report`] is in
//! the weights' own units.
//!
//! With a weight of 0 on alpha, the encoder doesn't look at the pixels' alpha:
//! it makes the blocks that the image would have without any. A block then
//! decodes to an alpha of 255, or a little under it in the modes that store
//! alpha, where that gives the colours the low bit that keeping it at 255
//! would cost them.
//!
//! There are two exceptions. A block of one colour throughout, alpha too, keeps
//! its alpha. And the settings that ask about alpha still read it:
//! [`Settings::with_alpha_counts`] counts the pixels by it, and
//! [`Settings::with_clear_color_ignored`] leaves the colour of pixels whose
//! alpha is 0 out of the threshold. So with that one, an escalation or RDO can
//! make other blocks than for the image without its alpha.
//!
//! Under [`Metric::Perceptual`], the error is in 32nds of
//! [`Metric::Uniform`]'s unit, by the effort's own weights. [`Reference`]
//! weighs as [`Default`] does.
//!
//! # Heavy weights
//!
//! Divide the weights of [`Metric::Weights`] by their greatest common
//! divisor. Where they then sum past 255, or red, green or blue is 0, some
//! features are slower or off:
//!
//! - [`Fast`] and [`Default`] need red, green and blue above 0 and a sum of
//!   255 or less to run in their SIMD code. Other weights, such as
//!   `[0, 1, 1, 1]` or `[299, 587, 114, 1000]`, send them to code that encodes
//!   one block at a time: the same blocks, more slowly. Alpha may be 0, as in
//!   `[1, 1, 1, 0]`.
//! - RDO (`Settings::with_rdo`, with the `unstable-rdo` feature) needs a sum
//!   of 255 or less. With more, it leaves every block as the effort made it.
//!
//! To keep both, scale the weights down until they sum to 255 or less, as
//! `[30, 59, 11, 100]` does for `[299, 587, 114, 1000]`. The blocks change a
//! little, since the ratios round.
//!
//! [`Fastest`]: crate::Effort::Fastest
//! [`Faster`]: crate::Effort::Faster
//! [`Fast`]: crate::Effort::Fast
//! [`Default`]: crate::Effort::Default
//! [`Reference`]: crate::Effort::Reference
//! [`Metric::Uniform`]: crate::Metric::Uniform
//! [`Metric::Weights`]: crate::Metric::Weights
//! [`Metric::Perceptual`]: crate::Metric::Perceptual

pub(crate) mod block;
pub(crate) mod choice;
#[cfg(feature = "encode")]
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod reference;
pub(crate) mod tables;

#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
pub use crate::encode::color::AlphaCounts;
pub use block::{Block, Mode, PBits, PackError};
pub use choice::Choice;
#[cfg(feature = "unstable-rdo")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
pub use encode::Rdo;
#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
pub use encode::{Encoder, Job, Report, Scratch, Settings};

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
