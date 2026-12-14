//! BC7 texture blocks: the format's tables, one block's fields, an exact
//! decoder, and an encoder.
//!
//! BC7 (BPTC in OpenGL's name for it) stores each 4x4 block of an RGBA8
//! image in sixteen bytes, in one of eight modes. The format here is
//! written from the appendix of `ARB_texture_compression_bptc` and from the
//! BPTC chapter of the Khronos Data Format Specification, and from nothing
//! else. Decoding is exact by those specifications, so a block has one
//! right answer, and every path through this crate gives it: the same
//! bytes at every instruction set and on every platform.
//!
//! - [`decode`] and [`Decoder`] turn rows of blocks of a [`Format`] into
//!   pixels of a [`PixelFormat`], at any width and height: the blocks at
//!   the right and bottom edges are cut to the image. So far BC1 to BC5
//!   and BC7 decode, each to the pixel formats [`Format::pixel_formats`]
//!   lists; a format not yet decoded is named, and refused with
//!   [`Error::Format`] until its decoder joins them.
//!   [`Format::blocks_len`] and [`PixelFormat::len`] size a caller's
//!   buffers by the sums a decode checks. [`Decoder::new`] is the fast
//!   decoder, vector code through `fearless_simd` for the instruction set
//!   it finds, and [`Decoder::reference`] the specification's, one field
//!   at a time.
//!   Where a format's specification leaves the rounding open, a decoder
//!   follows a [`Profile`]'s arithmetic.
//! - [`Encoder`] turns pixels into rows of blocks: RGBA8, BGRA8 or RGB8
//!   ([`Pixels`]) at any width and height. What decides how a block is
//!   coded makes a [`Choice`] (a mode, and its partition, or its rotation
//!   and index selection), and one fitter obeys it:
//!   [`Encoder::encode`] decides for itself and
//!   [`Encoder::encode_as`] is told. The [`Report`] holds the error of
//!   every block written as it decodes. Of the
//!   [`Effort`]s, [`Effort::Fastest`] and [`Effort::Faster`] estimate each
//!   block's choice from a few closed forms of its statistics and fit it
//!   once, in vector code, sixteen blocks at a time; [`Effort::Fast`] and [`Effort::Default`] predict
//!   each block's choice from its statistics and fit it in closed form, one
//!   choice or the best of a few; [`Effort::Reference`] fits every choice
//!   a block allows as well as scalar code can, at milliseconds a block,
//!   and is what the others are measured against. [`Encoder::at`] holds
//!   an encoder to an instruction set, which changes how fast it runs and
//!   nothing it writes. [`Encoder::encode_with`] keeps the vector code's
//!   working memory in a [`Scratch`] from one encode to the next, for
//!   callers that encode small images or a band of rows at a time.
//! - [`block::Block`] holds a block's fields, with
//!   [`parse`](block::Block::parse) and [`pack`](block::Block::pack)
//!   between them and the sixteen bytes.
//!
//! ```
//! use pnblock::block::{Block, Mode};
//! use pnblock::{Format, PixelFormat, PixelsMut};
//!
//! // A block of mode 6 whose two endpoints are one colour: seven bits a
//! // channel over a P-bit, here 1.
//! let mut block = Block::new(Mode::new(6).unwrap());
//! block.endpoints[0] = [[100, 50, 25, 127]; 2];
//! block.p_bits[0] = [1, 1];
//! let bytes = block.pack()?;
//!
//! let mut pixels = [0u8; 4 * 4 * 4];
//! let out = PixelsMut::new(&mut pixels, 4 * 4, PixelFormat::Rgba8);
//! pnblock::decode(Format::Bc7, &bytes, 4, 4, out)?;
//! assert_eq!(pixels[..4], [201, 101, 51, 255]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! An encode: a block of one colour is coded by rule and comes back
//! exactly, at every effort.
//!
//! ```
//! use pnblock::{Effort, Encoder, Format, PixelFormat, Pixels, PixelsMut, Settings};
//!
//! let pixels = [200u8, 100, 50, 255].repeat(16);
//! let encoder = Encoder::new(&Settings::new(Effort::Default));
//! let mut block = [0u8; 16];
//! let report = encoder.encode(Pixels::rgba8(&pixels, 4, 4, 16), &mut block)?;
//! assert_eq!(report.error(), 0);
//!
//! let mut decoded = [0u8; 64];
//! let out = PixelsMut::new(&mut decoded, 16, PixelFormat::Rgba8);
//! pnblock::decode(Format::Bc7, &block, 4, 4, out)?;
//! assert_eq!(decoded[..], pixels[..]);
//! # Ok::<(), pnblock::Error>(())
//! ```
//!
//! # Features
//!
//! `std`, on by default, finds the machine's instruction sets when a
//! [`Decoder`] is made and when an [`Encoder`] encodes. Without it the
//! crate is `no_std` and cannot ask the machine, so both have what the
//! build's target has: build for the instruction set that is wanted. The
//! encoder writes the same bytes with it and without.
//!
//! `unstable-measure` exposes hooks into the analytical encoder (its
//! predictions, its quick fit and its constants) for this repository's
//! own tools, outside semantic versioning.
//!
//! The crate has no `unsafe` code, starts no threads and allocates nothing.
#![doc = include_str!("guide.md")]
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// The kernels reinterpret vectors of bytes as vectors of wider lanes, and
// back, in the order of a little-endian target's memory. No big-endian
// target is tested, so none is built for rather than one that gives wrong
// results.
#[cfg(target_endian = "big")]
compile_error!("pnblock builds for little-endian targets only");

#[cfg(any(feature = "std", test))]
extern crate std;

mod bc7;
mod choice;
mod decode;
mod encode;
mod error;
mod format;
mod level;
mod pixels;
mod profile;
mod rgtc;
mod s3tc;

pub use bc7::block;
pub(crate) use bc7::{fast, reference, tables};
#[doc(inline)]
pub use choice::Choice;
#[doc(inline)]
pub use decode::{Decoder, decode};
#[cfg(feature = "unstable-measure")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub use encode::measure;
#[cfg(any(feature = "unstable-measure", test))]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub use encode::metrics;
#[doc(inline)]
pub use encode::{Effort, Encoder, Metric, Rdo, Report, Scratch, Settings};
#[doc(inline)]
pub use error::Error;
#[doc(inline)]
pub use format::Format;
#[doc(inline)]
pub use level::Level;
#[doc(inline)]
pub use pixels::{PixelFormat, Pixels, PixelsMut};
#[doc(inline)]
pub use profile::Profile;

/// The example in `README.md`, compiled and run with the doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
