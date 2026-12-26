//! BC6H: its encoder.
//!
//! BC6H holds the red, green and blue of HDR images in blocks of 16 bytes,
//! each 4×4 pixels, as half floats. It has no alpha. It suits skies, reflection
//! probes, lightmaps and emissive colour. It comes unsigned, from 0 to 65,504,
//! and signed, from -65,504 to 65,504.
//!
//! Use the unsigned format where you can: it is a little more precise, and a
//! signed block with numbers on both sides of 0 comes out poorly. If you know
//! the least your data can be, subtract it, encode the result as unsigned, and
//! add it again in the shader.
//!
//! - [`Settings`] picks the format and the effort.
//! - [`Encoder`] encodes with them, and each encode returns a [`Report`] of
//!   how closely the blocks match the pixels.
//! - `Job`, with the `parallel` feature, spreads an encode over a thread
//!   pool.
//!
#![cfg_attr(all(feature = "std", feature = "encode"), doc = "```")]
#![cfg_attr(not(all(feature = "std", feature = "encode")), doc = "```ignore")]
//! use pnblock::bc6h::{Encoder, Settings};
//! use pnblock::{Effort, Error, PixelFormat, Pixels};
//!
//! /// Compresses a sky, four half floats a pixel.
//! fn compress_sky(sky: &[u8], width: u32, height: u32) -> Result<Vec<u8>, Error> {
//!     let pixels = Pixels::packed(sky, width, height, PixelFormat::Rgba16f);
//!     let encoder = Encoder::new(Settings::bc6h(Effort::Fastest));
//!     let (blocks, report) = encoder.encode_to_vec(pixels)?;
//!     println!("{:.1} dB", report.psnr());
//!     Ok(blocks)
//! }
//! # assert_eq!(compress_sky(&[0; 8 * 8 * 8], 8, 8)?.len(), 4 * 16);
//! # Ok::<(), Error>(())
//! ```
//!
//! [`encode`](fn@crate::encode) does the same in one call, without a report.
//!
//! To decode images of BC6H, use [`decode`](fn@crate::decode). It is exact by its
//! specification, in integer steps, so every [`Profile`](crate::Profile)
//! decodes it the same way.
//!
//! # How each effort works
//!
//! A block of BC6H is one line between two colours, or two lines, each for some
//! of its pixels, in one of fourteen modes. Every pixel picks a place along its
//! line. A mode with finer colours has them closer together.
//!
//! What counts as error is the difference in steps of a half float. From one
//! half float to the next is about a thousandth of the value, so an error in a
//! dark pixel counts as much as one as large beside it in a bright one. Only
//! next to black, under 0.00006, are the steps larger beside the value.
//!
//! - [`Fastest`] codes 16 blocks at a time, in SIMD code, each as one line. It
//!   takes the line that the block's colours lie nearest to, and lays the
//!   places along it out in two ways. From the better it solves twice for the
//!   ends that best fit the places the pixels have, and picks the mode whose
//!   ends come nearest to those.
//! - [`Faster`] codes each block as two lines as well, and keeps the better of
//!   the two blocks. Of the 32 ways to share the pixels between two lines it
//!   takes the two that leave them nearest to the lines. It lays the places
//!   out in more ways, six for each of two lines.
//! - [`Fast`] takes the best four of the 32 ways.
//! - [`Default`] takes the best six. In the modes whose colours are coarse it
//!   tries the first end of each line from either side of where it would be.
//!   Then it moves the ends of the best block of each kind a step at a time,
//!   wherever that brings the block nearer to the pixels.
//! - [`Reference`] tries every mode, and every way there is to share the pixels
//!   between two lines, but for those that look no better than the best so
//!   far. It takes about 0.15 s a block, and is only good for measuring.
//!
//! [`Fastest`]: crate::Effort::Fastest
//! [`Faster`]: crate::Effort::Faster
//! [`Fast`]: crate::Effort::Fast
//! [`Default`]: crate::Effort::Default
//! [`Reference`]: crate::Effort::Reference

#[cfg(feature = "encode")]
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod fields;
pub(crate) mod palette;
pub(crate) mod reference;
pub(crate) mod tables;

use crate::decode::Image;

#[cfg(feature = "encode")]
pub use encode::{Encoder, Job, Report, Settings};

/// Decodes `image`, of BC6H, at `level` or by the reference
/// ([`Image::decode_by`]).
pub(crate) fn image(level: Option<fearless_simd::Level>, image: &mut Image<'_>) {
    image.decode_by(level, fast::image, reference::image);
}
