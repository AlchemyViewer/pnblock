//! BC7 texture blocks: the format's tables, one block's fields, and an
//! exact decoder.
//!
//! BC7 (BPTC in OpenGL's name for it) stores each 4x4 block of an RGBA8
//! image in sixteen bytes, in one of eight modes. The format here is
//! written from the appendix of `ARB_texture_compression_bptc` and from the
//! BPTC chapter of the Khronos Data Format Specification, and from nothing
//! else. Decoding is exact by those specifications, so a block has one
//! right answer, and every path through this crate gives it: the same
//! bytes at every instruction set and on every platform.
//!
//! - [`decode`] and [`Decoder`] turn rows of blocks into pixels, RGBA8 or
//!   BGRA8, at any width and height: the blocks at the right and bottom
//!   edges are cut to the image. [`Decoder::new`] is the fast decoder,
//!   vector code through `fearless_simd` for the instruction set it finds,
//!   and [`Decoder::reference`] the specification's, one field at a time.
//! - [`block::Block`] holds a block's fields, with
//!   [`parse`](block::Block::parse) and [`pack`](block::Block::pack)
//!   between them and the sixteen bytes.
//!
//! ```
//! use pnblock::block::{Block, Mode};
//! use pnblock::{PixelFormat, PixelsMut};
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
//! pnblock::decode(&bytes, 4, 4, out)?;
//! assert_eq!(pixels[..4], [201, 101, 51, 255]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Features
//!
//! `std`, on by default, finds the machine's instruction sets when a
//! [`Decoder`] is made. Without it the crate is `no_std` and cannot ask
//! the machine, so a decoder has what the build's target has: build for
//! the instruction set that is wanted.
//!
//! The crate has no `unsafe` code, starts no threads and allocates nothing.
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

pub mod block;
mod decode;
mod error;
mod fast;
mod pixels;
mod reference;
mod tables;

#[doc(inline)]
pub use decode::{Decoder, Level, decode};
#[doc(inline)]
pub use error::Error;
#[doc(inline)]
pub use pixels::{PixelFormat, PixelsMut};

/// The example in `README.md`, compiled and run with the doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
