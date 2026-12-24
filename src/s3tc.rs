//! BC1, BC2 and BC3: their encoder.
//!
//! The three share one way to hold colour, in blocks of 4×4 pixels, and differ
//! in their alpha. The family is also known as S3TC, the name this module
//! takes, or DXT.
//!
//! | Format | Size | Alpha | Also known as |
//! |---|---|---|---|
//! | BC1 | 4 bits a pixel | None, or each pixel opaque or transparent | DXT1 |
//! | BC2 | 8 bits a pixel | 16 steps | DXT3 |
//! | BC3 | 8 bits a pixel | Smooth | DXT5 |
//!
//! BC1 is an eighth of the size of RGBA8, and half that of BC7. It suits colour
//! textures where size matters more than the last of the quality, and cut-outs.
//! BC3 suits soft transparency where BC7 can't be used: BC7 is the same size,
//! and closer. BC2 is for files and programs that need it.
//!
//! To encode an image and choose nothing but an effort, use
//! [`pnblock::encode`](crate::encode) or
//! [`pnblock::encode_to_vec`](crate::encode_to_vec). This module is for the
//! rest:
//!
//! - [`Settings`] picks the format, the effort, what counts as error, and
//!   what becomes of alpha.
//! - [`Encoder`] encodes with them, and each encode returns a [`Report`] of
//!   how closely the blocks match the pixels.
//! - `Job`, with the `parallel` feature, spreads an encode over a thread
//!   pool.
//!
#![cfg_attr(all(feature = "std", feature = "encode"), doc = "```")]
#![cfg_attr(not(all(feature = "std", feature = "encode")), doc = "```ignore")]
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
//! # BC2 and BC3
//!
//! A block of either is two halves, coded apart: its alpha, and a block of
//! BC1's colours. So neither takes room from the other. An image's alpha
//! changes its colours only with [`Settings::with_clear_color_ignored`], which
//! leaves out the colour of pixels whose alpha is 0.
//!
//! - **BC2's alpha** is each pixel's nearest value of 16, at every effort.
//! - **BC3's alpha** is a block of BC4, the same that
//!   [`rgtc::Encoder`](crate::rgtc::Encoder) writes for a channel at the same
//!   effort. [`Settings::with_exact_extremes`] keeps every 0 and 255 exact.
//! - **The colours** always have four to choose from, where BC1 has three as
//!   well for some blocks. A texture that mixes black with other colours can
//!   come out closer as BC1, with [`Settings::with_black`].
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
//! [`Fastest`] 2.3.
//!
//! [`Fastest`]: crate::Effort::Fastest
//! [`Faster`]: crate::Effort::Faster
//! [`Fast`]: crate::Effort::Fast
//! [`Default`]: crate::Effort::Default
//! [`Reference`]: crate::Effort::Reference

#[cfg(feature = "encode")]
pub(crate) mod block;
#[cfg(feature = "encode")]
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod palette;
pub(crate) mod reference;

use crate::profile::Profiled;

#[cfg(feature = "encode")]
pub use block::Mode;
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use encode::Job;
#[cfg(feature = "encode")]
pub use encode::{Encoder, Report, Settings};

/// The family's decoders, which [`Profiled::image`] chooses between.
pub(crate) const DECODERS: Profiled = Profiled {
    fast: fast::image,
    reference: reference::image,
    runs: crate::level::shuffles,
};
