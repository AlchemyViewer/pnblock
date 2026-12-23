//! BC1: its encoder.
//!
//! BC1 holds colour in blocks of 8 bytes, each 4×4 pixels: an eighth of the
//! size of RGBA8, and half that of BC7. It comes without alpha, and with one
//! bit of it, where a pixel is either opaque or fully transparent. It suits
//! colour textures where size matters more than the last of the quality. It is
//! also known as DXT1, and as S3TC, the name this module takes from the family
//! it shares with BC2 and BC3. pnblock decodes those two and doesn't encode
//! them yet.
//!
//! To encode an image and choose nothing but an effort, use
//! [`pnblock::encode`](crate::encode) or
//! [`pnblock::encode_to_vec`](crate::encode_to_vec). This module is for the
//! rest:
//!
//! - [`Settings`] picks the format, the effort, what counts as error, and
//!   which pixels are transparent.
//! - [`Encoder`] encodes with them, and each encode returns a [`Report`] of
//!   how closely the blocks match the pixels.
//! - `Job`, with the `parallel` feature, spreads an encode over a thread
//!   pool.
//!
#![cfg_attr(feature = "std", doc = "```")]
#![cfg_attr(not(feature = "std"), doc = "```ignore")]
//! use pnblock::s3tc::{Encoder, Settings};
//! use pnblock::{Effort, Error, Metric, PixelFormat, Pixels};
//!
//! /// Compresses a colour texture, or a cut-out such as leaves.
//! fn compress(rgba: &[u8], width: u32, height: u32, cutout: bool) -> Result<Vec<u8>, Error> {
//!     let pixels = Pixels::packed(rgba, width, height, PixelFormat::Rgba8);
//!
//!     let settings = if cutout {
//!         Settings::bc1_alpha(Effort::Default)
//!     } else {
//!         Settings::bc1(Effort::Default)
//!     };
//!     let encoder = Encoder::new(settings.with_metric(Metric::Perceptual));
//!     let (blocks, report) = encoder.encode_to_vec(pixels)?;
//!     println!("{:.1} dB", report.psnr());
//!     Ok(blocks)
//! }
//! # let blocks = compress(&[255, 90, 0, 255].repeat(8 * 8), 8, 8, false)?;
//! # assert_eq!(blocks.len(), 4 * 8);
//! # assert_eq!(compress(&[255, 90, 0, 0].repeat(8 * 8), 8, 8, true)?.len(), 4 * 8);
//! # Ok::<(), Error>(())
//! ```
//!
//! To decode images of BC1, BC2 and BC3, use [`decode`](crate::decode).
//!
//! # How each effort works
//!
//! A block of BC1 is two colours, its endpoints, in 16 bits each, and a choice
//! for each pixel among four: the endpoints and two colours between them, or
//! the endpoints, the colour halfway, and black ([`Mode`]). What an effort
//! decides is the endpoints, and which of the two it is.
//!
//! Every effort but [`Reference`] codes 16 blocks at a time, in SIMD code. A
//! block of one colour is looked up in a table, at every effort: a colour the
//! endpoints can't hold is often nearer between two others.
//!
//! - [`Fastest`] takes a line through the block's colours, from corner to
//!   corner of the box around them, and draws its ends in by a 16th.
//! - [`Faster`] also solves for the endpoints that best fit the choices those
//!   made, by least squares, then does so again from those, and tries the
//!   block's average colour.
//! - [`Fast`] starts from two lines, tries three colours as well as four, and
//!   then moves one end of the best line outwards at a time, solving again
//!   after each.
//! - [`Default`] starts from six lines, and moves each end both ways.
//! - [`Reference`] finds the best block there is, by a search of every pair of
//!   endpoints that can't be ruled out. It takes 0.1 to 1.3 ms per block on
//!   average, by the kind of texture. A block of noise can end the search
//!   early, with the best block found so far.
//!
//! Against [`Reference`], over 27 colour maps of materials, [`Default`] loses
//! 0.13 dB of PSNR in the mean, [`Fast`] 0.27, [`Faster`] 0.65 and
//! [`Fastest`] 2.2.
//!
//! [`Fastest`]: crate::Effort::Fastest
//! [`Faster`]: crate::Effort::Faster
//! [`Fast`]: crate::Effort::Fast
//! [`Default`]: crate::Effort::Default
//! [`Reference`]: crate::Effort::Reference

pub(crate) mod block;
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod palette;
pub(crate) mod reference;

use crate::decode::Profiled;

pub use block::Mode;
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use encode::Job;
pub use encode::{Encoder, Report, Settings};

/// The family's decoders, which [`Profiled::image`] chooses between.
pub(crate) const DECODERS: Profiled = Profiled {
    fast: fast::image,
    reference: reference::image,
    runs: crate::level::shuffles,
};
