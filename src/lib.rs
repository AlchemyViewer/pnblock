//! Texture blocks in the BC formats: decoders for BC1 to BC7, and an
//! encoder for BC7, with BC7's tables and one block's fields.
//!
//! Each format here stores an image in blocks of four pixels by four
//! ([`Format::block_size`]), eight or sixteen bytes a block
//! ([`Format::block_bytes`]). BC1 holds colour with a bit of alpha or
//! none, and BC2 and BC3 colour with four bits of alpha a pixel or a
//! channel of it; BC4 and BC5 hold one channel or two, unsigned or signed;
//! BC6H RGB in half floats, unsigned or signed; and BC7 RGBA, a byte a
//! channel, in one of eight modes. The formats are written from the S3TC,
//! RGTC and BPTC chapters of the Khronos Data Format Specification and
//! from the OpenGL extensions that define them, and the vendor
//! [`Profile`]s from the values graphics processors decode.
//!
//! BC6H and BC7 are exact by their specifications, so a block has one
//! right answer, and every decoder here gives it. BC1 to BC5's give real
//! numbers, which decoders and graphics processors each round their own
//! way: a decoder here follows a [`Profile`]'s arithmetic, exact values
//! rounded once by default ([below](#how-the-default-profile-rounds)).
//! Under every profile, every path through the crate gives the same bytes,
//! at every instruction set and on every platform.
//!
//! - [`decode`] and [`Decoder`] turn rows of blocks of a [`Format`] into
//!   pixels of a [`PixelFormat`] ([`PixelsMut`]), at any width and height:
//!   the blocks at the right and bottom edges are cut to the image. Each
//!   format decodes to the pixel formats [`Format::pixel_formats`] lists
//!   ([below](#decoding)), and any other pixel format is refused with
//!   [`Error::Format`]. [`Format::blocks_len`] and [`PixelFormat::len`]
//!   size a caller's buffers by the sums a decode checks.
//!   [`Decoder::new`] is the fast decoder, vector code through
//!   `fearless_simd` for the instruction set it finds, and
//!   [`Decoder::reference`] the specification's, one field at a time.
//!   [`Decoder::with_profile`] sets whose arithmetic BC1 to BC5 follow.
//! - [`bc7::Encoder`] turns pixels into rows of BC7 blocks: RGBA8, BGRA8 or
//!   RGB8 ([`Pixels`]) at any width and height, as its
//!   [`Settings`](bc7::Settings) say. What decides how a block is coded
//!   makes a [`bc7::Choice`] (a mode, and its partition, or its rotation
//!   and index selection), and one fitter obeys it:
//!   [`Encoder::encode`](bc7::Encoder::encode) decides for itself and
//!   [`Encoder::encode_as`](bc7::Encoder::encode_as) is told. The
//!   [`Report`](bc7::Report) holds the error of every block written as it
//!   decodes. Of the
//!   [`Effort`]s, [`Effort::Fastest`] and [`Effort::Faster`] estimate each
//!   block's choice from a few closed forms of its statistics and fit it
//!   once, in vector code, sixteen blocks at a time; [`Effort::Fast`] and [`Effort::Default`] predict
//!   each block's choice from its statistics and fit it in closed form, one
//!   choice or the best of a few; [`Effort::Reference`] fits every choice
//!   a block allows as well as scalar code can, at milliseconds a block,
//!   and is what the others are measured against.
//!   [`Encoder::at`](bc7::Encoder::at) holds an encoder to an instruction
//!   set, which changes how fast it runs and nothing it writes.
//!   [`Encoder::encode_with`](bc7::Encoder::encode_with) keeps the vector
//!   code's working memory in a [`Scratch`](bc7::Scratch) from one encode to
//!   the next, for callers that encode small images or a band of rows at a
//!   time, or on a thread whose stack is small.
//! - [`bc7::Block`] holds a BC7 block's fields, with
//!   [`parse`](bc7::Block::parse) and [`pack`](bc7::Block::pack)
//!   between them and the sixteen bytes.
//!
//! ```
//! use pnblock::bc7::{Block, Mode};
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
//! let out = PixelsMut::new(&mut pixels, 4, 4, 4 * 4, PixelFormat::Rgba8);
//! pnblock::decode(Format::Bc7, &bytes, out)?;
//! assert_eq!(pixels[..4], [201, 101, 51, 255]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! An encode: a block of one colour is coded by rule and comes back
//! exactly, at every effort.
//!
//! ```
//! use pnblock::bc7::{Encoder, Settings};
//! use pnblock::{Effort, Format, PixelFormat, Pixels, PixelsMut};
//!
//! let pixels = [200u8, 100, 50, 255].repeat(16);
//! let encoder = Encoder::new(Settings::new(Effort::Default));
//! let mut block = [0u8; 16];
//! let report = encoder.encode(Pixels::rgba8(&pixels, 4, 4, 16), &mut block)?;
//! assert_eq!(report.error(), 0);
//!
//! let mut decoded = [0u8; 64];
//! let out = PixelsMut::new(&mut decoded, 4, 4, 16, PixelFormat::Rgba8);
//! pnblock::decode(Format::Bc7, &block, out)?;
//! assert_eq!(decoded[..], pixels[..]);
//! # Ok::<(), pnblock::Error>(())
//! ```
//!
//! # Decoding
//!
//! | [`Format`] | Bytes a block | Decodes to | [`full_pixel_format`](Format::full_pixel_format) |
//! |---|---|---|---|
//! | [`Bc1Rgb`](Format::Bc1Rgb), [`Bc1Rgba`](Format::Bc1Rgba) | 8 | [`Rgba8`](PixelFormat::Rgba8), [`Bgra8`](PixelFormat::Bgra8) | `Rgba8` |
//! | [`Bc2`](Format::Bc2), [`Bc3`](Format::Bc3) | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
//! | [`Bc4Unorm`](Format::Bc4Unorm) | 8 | [`R8`](PixelFormat::R8), [`R16`](PixelFormat::R16), [`R32f`](PixelFormat::R32f); `Rgba8` and `Bgra8` as (R, 0, 0, 1) | `R16` |
//! | [`Bc4Snorm`](Format::Bc4Snorm) | 8 | `R8`, `R16`, `R32f` | `R16` |
//! | [`Bc5Unorm`](Format::Bc5Unorm) | 16 | [`Rg8`](PixelFormat::Rg8), [`Rg16`](PixelFormat::Rg16), [`Rg32f`](PixelFormat::Rg32f); `Rgba8` and `Bgra8` as (R, G, 0, 1) | `Rg16` |
//! | [`Bc5Snorm`](Format::Bc5Snorm) | 16 | `Rg8`, `Rg16`, `Rg32f` | `Rg16` |
//! | [`Bc6hUfloat`](Format::Bc6hUfloat), [`Bc6hSfloat`](Format::Bc6hSfloat) | 16 | [`Rgba16f`](PixelFormat::Rgba16f), [`Rgba32f`](PixelFormat::Rgba32f), alpha 1.0 | `Rgba16f` |
//! | [`Bc7`](Format::Bc7) | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
//!
//! [`Format::full_pixel_format`] is the one that keeps all a decode with
//! the default profile gives. The signed formats write `R8`, `Rg8`, `R16`
//! and `Rg16` in two's complement, from -127 to 127 or from -32,767 to
//! 32,767: -1.0 is never written as -128 or -32,768. Values wider than a byte are
//! little-endian, and no alignment is asked of a buffer. Where a BC1
//! block has three colours and black, the black is opaque in
//! [`Format::Bc1Rgb`] and transparent, (0, 0, 0, 0), in
//! [`Format::Bc1Rgba`]; BC2's and BC3's colours always have four.
//!
//! A caller sizes its buffers by the sums a decode checks, so buffers
//! sized by them always pass: [`Format::blocks_len`] gives an image's
//! blocks, one for each block's width of pixels across and each block's
//! height down ([`Format::block_size`]), both rounded up;
//! [`PixelFormat::row_bytes`] the least stride; and
//! [`PixelFormat::len`] the pixels at a stride, the last row taking only
//! its pixels. Each is `None` where the size is more than a `usize`
//! holds. [`Format::pixel_formats`] lists the pixel formats a format
//! decodes to, and [`Format::decodes_to`] asks of one.
//!
//! ```
//! use pnblock::{Decoder, Format, PixelFormat, PixelsMut, Profile};
//!
//! // An image of 10 by 6 pixels in BC5 blocks, three across and two
//! // down: each channel's endpoints 255 and 0, and every code 0, the
//! // first endpoint.
//! let format = Format::Bc5Unorm;
//! let (width, height) = (10, 6);
//! let blocks = [255u8, 0, 0, 0, 0, 0, 0, 0].repeat(2 * 3 * 2);
//! assert_eq!(format.blocks_len(width, height), Some(blocks.len()));
//!
//! // To the pixel format that keeps all the default profile gives, two
//! // bytes a channel, the rows packed.
//! let pixels = format.full_pixel_format();
//! assert_eq!(pixels, PixelFormat::Rg16);
//! let stride = pixels.row_bytes(width).unwrap();
//! let mut rg16 = vec![0u8; pixels.len(width, height, stride).unwrap()];
//! let out = PixelsMut::new(&mut rg16, width, height, stride, pixels);
//! pnblock::decode(format, &blocks, out)?;
//! assert!(rg16.iter().all(|&byte| byte == 255));
//!
//! // To floats as AMD's graphics processors read them back, the rows
//! // 96 bytes apart: a row of pixels takes 80.
//! let pixels = PixelFormat::Rg32f;
//! assert!(format.decodes_to(pixels));
//! let stride = 96;
//! let mut rg32f = vec![0u8; pixels.len(width, height, stride).unwrap()];
//! let out = PixelsMut::new(&mut rg32f, width, height, stride, pixels);
//! let decoder = Decoder::new().with_profile(Profile::Amd);
//! decoder.decode(format, &blocks, out)?;
//! assert_eq!(rg32f[..4], 1.0f32.to_le_bytes());
//! # Ok::<(), pnblock::Error>(())
//! ```
//!
//! Blocks carry no mark of their format, so it comes from the file that
//! holds them. [`Format::from_vk_format`] reads a KTX2 file's `vkFormat`,
//! [`Format::from_dxgi_format`] a DDS file's `DXGI_FORMAT`, and
//! [`Format::from_dds_four_cc`] an older DDS file's FourCC; each has its
//! inverse for writing. The first two also give the value's
//! [`Transfer`], whether the container calls the values sRGB, which a
//! decode does not change: the curve is the caller's to apply.
//!
//! ## How the default profile rounds
//!
//! [`Profile::Exact`], the default, gives each value of BC1 to BC5 as the
//! exact one the formats' rules give, rounded once to the output's
//! precision:
//!
//! - **BC1 to BC3's colours.** Each endpoint's five- and six-bit fields
//!   widen to eight bits by repeating their top bits below them, as
//!   graphics processors widen them. The colours between are the exact
//!   thirds and midpoint of those eight-bit endpoints `a` and `b`, rounded
//!   to nearest, halves up: `(2a + b + 1) / 3` and `(a + b + 1) / 2`.
//! - **BC2's alpha** is its four bits times 17.
//! - **BC3's alpha, BC4 and BC5** are the exact sevenths and fifths of the
//!   way between their endpoints, rounded to nearest at the output's
//!   precision: to eight or sixteen bits as a share of 255 or 65,535, or
//!   of 127 or 32,767 where signed, and to the nearest float in `R32f` and
//!   `Rg32f`. No value lies halfway between two integers, every
//!   denominator being odd.
//! - **A signed endpoint of -128** is read as -127, both being -1.0,
//!   before the endpoints are compared to choose between six values
//!   between them and four.
//! - **BC6H and BC7** are exact by their specifications, in integer steps,
//!   but for the sign of zero: a signed BC6H value that scales to zero is
//!   +0, as graphics hardware gives it, where the steps taken word for
//!   word give -0. BC6H's `Rgba32f` holds each half float's exact value. A
//!   BC6H block of a reserved mode decodes to (0, 0, 0, 1), and a BC7
//!   block of one to zeros in every channel.
//!
//! The other profiles give what a vendor's graphics processors give, each
//! at its hardware's precision: [`Profile`] says how each was checked.
//!
//! ## The same bytes everywhere
//!
//! Under each profile, every decoder gives the same bytes for the same
//! blocks: the fast decoder at every instruction set ([`Level`]), with
//! `std` and without, on every platform, and the reference decoder. The
//! tests hold the fast decoder to the reference at every level the
//! machine has, under every profile, over every pair of endpoints of BC1
//! to BC5 with every code and over random blocks of every format.
//!
//! # Features
//!
//! `std`, on by default, finds the machine's instruction sets when a
//! [`Decoder`] is made and when an [`Encoder`](bc7::Encoder) encodes, and
//! boxes a [`Scratch`](bc7::Scratch) ([`Scratch::boxed`](bc7::Scratch::boxed)).
//! Without it the crate is `no_std` and cannot ask the machine, so both
//! have what the build's target has: build for the instruction set that
//! is wanted. The encoder writes the same bytes with it and without.
//!
//! `unstable-measure` exposes hooks into the encoder (the analytical
//! efforts' predictions, fits and constants, the pass for size's model,
//! and encodes under other measures of error, in `measure` and
//! `metrics`) for this repository's own tools, outside semantic
//! versioning: they may change or go in any release.
//!
//! The crate has no `unsafe` code, starts no threads and allocates nothing
//! but the box [`Scratch::boxed`](bc7::Scratch::boxed) makes.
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

mod bc6h;
pub mod bc7;
mod bptc;
mod decode;
mod error;
mod format;
mod level;
mod pixels;
mod profile;
mod rgtc;
mod s3tc;

#[cfg(feature = "unstable-measure")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub use bc7::encode::measure;
#[cfg(any(feature = "unstable-measure", test))]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub use bc7::encode::metrics;
#[doc(inline)]
pub use bc7::encode::{Effort, Metric};
#[doc(inline)]
pub use decode::{Decoder, decode};
#[doc(inline)]
pub use error::Error;
#[doc(inline)]
pub use format::{Format, Transfer};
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
