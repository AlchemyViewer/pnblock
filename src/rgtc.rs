//! BC4 and BC5: the encoder of both.
//!
//! BC4 holds one channel in blocks of 8 bytes, and BC5 two channels in blocks
//! of 16, each block 4×4 pixels. Both come unsigned, from 0 to 1, and signed,
//! from -1 to 1. BC4 suits roughness, occlusion, masks and heights, and BC5
//! the X and Y of a normal map. The two are also known as ATI1 and ATI2, as
//! 3Dc, and as RGTC, the name this module takes: they share one encoder,
//! since a block of BC5 is two blocks of BC4 side by side.
//!
//! To encode an image and choose nothing but an effort, use
//! [`pnblock::encode`](crate::encode) or
//! [`pnblock::encode_to_vec`](crate::encode_to_vec). This module is for the
//! rest:
//!
//! - [`Settings`] picks the format, the effort, which channel BC4 reads from
//!   a colour image, and whether the format's least and greatest values are
//!   kept exact.
//! - [`Encoder`] encodes with them, and each encode returns a [`Report`] of
//!   how closely the blocks match the pixels.
//! - `Job`, with the `parallel` feature, spreads an encode over a thread
//!   pool.
//!
#![cfg_attr(all(feature = "std", feature = "encode"), doc = "```")]
#![cfg_attr(not(all(feature = "std", feature = "encode")), doc = "```ignore")]
//! use pnblock::rgtc::{Channel, Encoder, Settings};
//! use pnblock::{Effort, Error, PixelFormat, Pixels};
//!
//! /// Compresses the roughness of a glTF map, which is its green channel.
//! fn compress_roughness(orm: &[u8], width: u32, height: u32) -> Result<Vec<u8>, Error> {
//!     let pixels = Pixels::packed(orm, width, height, PixelFormat::Rgba8);
//!
//!     let settings = Settings::bc4(Effort::Default).with_channel(Channel::Green);
//!     let (blocks, report) = Encoder::new(settings).encode_to_vec(pixels)?;
//!     println!("{:.1} dB", report.psnr());
//!     Ok(blocks)
//! }
//! # let blocks = compress_roughness(&[255, 90, 0, 255].repeat(8 * 8), 8, 8)?;
//! # assert_eq!(blocks.len(), 4 * 8);
//! # Ok::<(), Error>(())
//! ```
//!
//! To decode images of BC4 and BC5, use [`decode`](crate::decode).
//!
//! # How each effort works
//!
//! A block of one channel is two endpoints and a choice for each pixel among
//! eight values: the endpoints and six values between them, or the endpoints,
//! four values between them, and the least and greatest value the format has
//! ([`Mode`]). Every effort gives each pixel the nearest value its block has,
//! so what an effort decides is the endpoints. At every effort but
//! [`Reference`], an 8-bit value all but half way between two of them may get
//! either, which on average adds less than a hundredth of a percent to the
//! error.
//!
//! Every effort but [`Reference`] codes 16 blocks at a time, in SIMD code. At
//! every effort, a block of 8-bit values within seven steps of each other is
//! exact, by a rule: endpoints seven steps apart have every whole number
//! between them. In 8-bit material maps, that is about half of all blocks.
//!
//! - [`Fastest`] takes the block's least and greatest values, each drawn in
//!   by a 45th of the way between them, unless it is the least or greatest the
//!   format has. A block that holds one of those is tried in the second mode
//!   too. A block whose rows, or columns, are each a single value, as in a
//!   straight gradient, is also tried with endpoints well outside its values:
//!   four values evenly apart then come out almost exact.
//! - [`Faster`] also solves for the endpoints that best fit the choices those
//!   made, by least squares, and keeps the better pair. It tries the second
//!   mode where a block only comes near the format's least or greatest value.
//! - [`Fast`] then tries the four pairs with one endpoint a step away. In the
//!   second mode, where all but one of a block's values are close to the
//!   format's least or greatest, it also tries an endpoint among the close
//!   ones.
//! - [`Default`] starts from four pairs, one of them with an endpoint outside
//!   the block's values, and tries all eight pairs a step away from the best.
//! - [`Reference`] tries every pair of endpoints in both modes, so its blocks
//!   are the best there are. It takes up to about 0.3 ms per block.
//!
//! Against [`Reference`], over the maps of 17 materials, [`Default`] loses
//! 0.07 to 0.18 dB of PSNR in the mean of each kind of map, [`Fast`] 0.3 to
//! 0.5, [`Faster`] about 0.8 and [`Fastest`] 1.2 to 1.5.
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
pub use encode::{Channel, Encoder, Report, Settings};

/// The family's decoders, which [`Profiled::image`] chooses between.
pub(crate) const DECODERS: Profiled = Profiled {
    fast: fast::image,
    reference: reference::image,
    runs: crate::level::vectors,
};
