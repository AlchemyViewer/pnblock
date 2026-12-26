//! Fast, exact decoders and encoders for every BC texture format, BC1 to BC7.
//!
//! The BC formats (also known as DXT, S3TC, RGTC and BPTC) store an image
//! in blocks of 4×4 pixels ([`Format::block_size`]), each 8 or 16 bytes
//! ([`Format::block_bytes`]):
//!
//! | Format | What it holds |
//! |---|---|
//! | BC1 | Colour, with 1-bit alpha or none |
//! | BC2 | Colour, with 4 bits of alpha for each pixel |
//! | BC3 | Colour, with an alpha channel coded like BC4 |
//! | BC4, BC5 | One or two channels, unsigned or signed |
//! | BC6H | HDR RGB as half floats, unsigned or signed |
//! | BC7 | RGBA, 8 bits per channel, in one of eight modes |
//!
//! BC6H and BC7 are exact by their specifications: every block has one
//! right answer, and every decoder here gives it. The BC1 to BC5
//! specifications leave the rounding to each decoder, so a [`Profile`]
//! chooses it: exact values rounded once (the default, described
//! [below](#how-the-default-profile-rounds)), or what a GPU vendor's
//! hardware gives. Whatever the profile, every path through the crate
//! gives the same bytes, at every instruction set and on every platform.
//!
//! The formats are implemented from the S3TC, RGTC and BPTC chapters of
//! the Khronos Data Format Specification and the OpenGL extensions that
//! define them. The vendor profiles come from the values GPUs decode. The
//! crate has no `unsafe` code and starts no threads. It allocates nothing
//! except the buffers of `encode_to_vec`, the box
//! [`Scratch::boxed`](bc7::Scratch::boxed) makes, and the little an encode
//! needs to share its work when you spread it over a thread pool.
//!
//! # Where to start
//!
//! - **Decoding.** [`decode`](fn@decode) turns blocks of a [`Format`] into
//!   pixels of a [`PixelFormat`], written through a [`PixelsMut`]. For more
//!   control, make a [`Decoder`]: [`Decoder::new`] is the fast SIMD decoder,
//!   [`Decoder::reference`] follows the specification one field at a time, and
//!   [`Decoder::with_profile`] sets the rounding for BC1 to BC5. See
//!   [Decoding](#decoding).
//! - **Encoding.** [`encode`](fn@encode) and `encode_to_vec` turn
//!   [`Pixels`] into blocks of any format, at an [`Effort`]. For
//!   more control, use a format's own encoder: [`s3tc::Encoder`] for BC1,
//!   BC2 and BC3, [`rgtc::Encoder`] for BC4 and BC5, [`bc6h::Encoder`] for
//!   BC6H, and [`bc7::Encoder`] for BC7. See
//!   [Encoding](#encoding), and the
//!   [guide for viewers and games](#for-viewers-and-games) for help
//!   choosing BC7's settings.
//! - **Single blocks.** [`bc7::Block`] holds one BC7 block's fields, with
//!   [`parse`](bc7::Block::parse) and [`pack`](bc7::Block::pack) to
//!   convert to and from its 16 bytes. See
//!   [Single BC7 blocks](#single-bc7-blocks).
//!
//! # Decoding
//!
//! Each format decodes to the pixel formats in this table, which
//! [`Format::pixel_formats`] also lists. Any other pixel format is refused
//! with [`Error::Format`] before anything is written.
//!
//! | [`Format`] | Bytes per block | Decodes to | [`full_pixel_format`](Format::full_pixel_format) |
//! |---|---|---|---|
//! | [`Bc1Rgb`](Format::Bc1Rgb), [`Bc1Rgba`](Format::Bc1Rgba) | 8 | [`Rgba8`](PixelFormat::Rgba8), [`Bgra8`](PixelFormat::Bgra8) | `Rgba8` |
//! | [`Bc2`](Format::Bc2), [`Bc3`](Format::Bc3) | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
//! | [`Bc4Unorm`](Format::Bc4Unorm) | 8 | [`R8`](PixelFormat::R8), [`R16`](PixelFormat::R16), [`R32f`](PixelFormat::R32f); `Rgba8` and `Bgra8` as (R, 0, 0, 255) | `R16` |
//! | [`Bc4Snorm`](Format::Bc4Snorm) | 8 | `R8`, `R16`, `R32f` | `R16` |
//! | [`Bc5Unorm`](Format::Bc5Unorm) | 16 | [`Rg8`](PixelFormat::Rg8), [`Rg16`](PixelFormat::Rg16), [`Rg32f`](PixelFormat::Rg32f); `Rgba8` and `Bgra8` as (R, G, 0, 255) | `Rg16` |
//! | [`Bc5Snorm`](Format::Bc5Snorm) | 16 | `Rg8`, `Rg16`, `Rg32f` | `Rg16` |
//! | [`Bc6hUfloat`](Format::Bc6hUfloat), [`Bc6hSfloat`](Format::Bc6hSfloat) | 16 | [`Rgba16f`](PixelFormat::Rgba16f), [`Rgba32f`](PixelFormat::Rgba32f), with alpha 1.0 | `Rgba16f` |
//! | [`Bc7`](Format::Bc7) | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
//!
//! A few details worth knowing:
//!
//! - [`Format::full_pixel_format`] keeps all the detail the blocks have. For
//!   BC4 and BC5 it rounds each value to 16 bits.
//! - The signed formats write `R8`, `Rg8`, `R16` and `Rg16` in two's
//!   complement, from -127 to 127 or from -32,767 to 32,767. -1.0 is never
//!   written as -128 or -32,768.
//! - Values wider than a byte are little-endian, and buffers need no
//!   particular alignment.
//! - Where a BC1 block has three colours and black, the black is opaque in
//!   [`Format::Bc1Rgb`] and transparent, (0, 0, 0, 0), in
//!   [`Format::Bc1Rgba`]. BC2's and BC3's colours always have four.
//! - Images can be any width and height. Blocks at the right and bottom
//!   edges are cropped to the image.
//!
//! ## Sizing buffers
//!
//! The sums a decode checks are public, so buffers sized with them always
//! pass:
//!
//! - [`Format::blocks_len`] gives the length of an image's blocks: one
//!   block for each tile of [`Format::block_size`] pixels, with the width
//!   and height rounded up to whole blocks.
//! - [`PixelFormat::row_bytes`] gives the smallest row stride.
//! - [`PixelFormat::len`] gives the length of the pixels at a given
//!   stride, where the last row needs only its own pixels.
//!
//! Each returns `None` when the size doesn't fit in a `usize`.
//! [`Format::decodes_to`] asks whether a format decodes to a given pixel
//! format.
//!
//! ```
//! use pnblock::{Decoder, Format, PixelFormat, PixelsMut, Profile};
//!
//! // A 10×6 image in BC5 takes 3 blocks across and 2 down. In every
//! // block, each channel has endpoints 255 and 0, and every pixel picks
//! // the first.
//! let format = Format::Bc5Unorm;
//! let (width, height) = (10, 6);
//! let blocks = [255u8, 0, 0, 0, 0, 0, 0, 0].repeat(2 * 3 * 2);
//! assert_eq!(format.blocks_len(width, height), Some(blocks.len()));
//!
//! // Decode to the pixel format that keeps all the detail the blocks have:
//! // two bytes per channel, with the rows tightly packed.
//! let pixels = format.full_pixel_format();
//! assert_eq!(pixels, PixelFormat::Rg16);
//! let stride = pixels.row_bytes(width).unwrap();
//! let mut rg16 = vec![0u8; pixels.len(width, height, stride).unwrap()];
//! let out = PixelsMut::new(&mut rg16, width, height, stride, pixels);
//! pnblock::decode(format, &blocks, out)?;
//! assert!(rg16.iter().all(|&byte| byte == 255));
//!
//! // Decode to floats, as AMD's GPUs read them back, with rows 96 bytes
//! // apart. A row of pixels takes 80.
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
//! ## Formats from files
//!
//! Blocks don't record their own format, so it has to come from the file
//! that holds them. [`Format::from_vk_format`] reads a KTX2 file's
//! `vkFormat`, [`Format::from_dxgi_format`] a DDS file's `DXGI_FORMAT`,
//! and [`Format::from_dds_four_cc`] an older DDS file's FourCC. Each has
//! an inverse for writing. The first two also give the format's
//! [`Transfer`], which says whether the file marks the values as sRGB.
//! Decoding never applies the sRGB curve: that's left to you.
//!
//! ## How the default profile rounds
//!
//! [`Profile::Exact`], the default, gives each value of BC1 to BC5 exactly
//! as the formats' rules define it, rounded once to the output's
//! precision:
//!
//! - **BC1 to BC3's colours.** Each endpoint's 5- and 6-bit fields widen
//!   to 8 bits by repeating their top bits below them, as GPUs do. The
//!   colours in between are the exact thirds and midpoint of those 8-bit
//!   endpoints `a` and `b`, rounded to nearest with halves rounding up:
//!   `(2a + b + 1) / 3` and `(a + b + 1) / 2`.
//! - **BC2's alpha** is its 4 bits times 17.
//! - **BC3's alpha, BC4 and BC5** are the exact sevenths and fifths of the
//!   way between their endpoints, rounded to nearest at the output's
//!   precision. That means 8 or 16 bits as a fraction of 255 or 65,535
//!   (127 or 32,767 when signed), or the nearest float in `R32f` and
//!   `Rg32f`. No value ever lies exactly halfway between two integers,
//!   because every denominator is odd.
//! - **A signed endpoint of -128** is read as -127, since both mean -1.0,
//!   before the endpoints are compared to choose between six values
//!   between them and four.
//! - **BC6H and BC7** are exact by their specifications, in integer steps,
//!   apart from the sign of zero: a signed BC6H value that scales to zero
//!   is +0, as GPUs give it, where following the steps word for word
//!   would give -0. BC6H's `Rgba32f` output holds each half float's exact
//!   value. A BC6H block in a reserved mode decodes to (0, 0, 0, 1), and a
//!   BC7 block in the reserved mode to zeros in every channel
//!   ([`Profile::Apple`] alone gives it an alpha of 255).
//!
//! The other profiles reproduce a GPU vendor's hardware, each at its own
//! precision. [`Profile`] describes how each one was checked.
//!
//! ## The same bytes everywhere
//!
//! Under each profile, every decoder gives the same bytes for the same
//! blocks: the fast decoder at every instruction set ([`Level`]), with
//! `std` and without, on every platform, and the reference decoder too.
//! The tests hold the fast decoder to the reference at every level the
//! machine has, under every profile, over every pair of endpoints of BC1
//! to BC5 with every code, and over random blocks of every format.
//!
//! # Encoding
//!
//! One call encodes an image to any format:
//!
//! | [`Format`] | Good for | Encodes from |
//! |---|---|---|
//! | [`Bc1Rgb`](Format::Bc1Rgb) | Opaque colour, at half the size of BC7 | [`Rgba8`](PixelFormat::Rgba8), [`Bgra8`](PixelFormat::Bgra8), [`Rgb8`](PixelFormat::Rgb8) |
//! | [`Bc1Rgba`](Format::Bc1Rgba) | Cut-outs, whose pixels are opaque or transparent | `Rgba8`, `Bgra8`, `Rgb8` |
//! | [`Bc2`](Format::Bc2) | Colour with 16 steps of alpha, for programs that need it | `Rgba8`, `Bgra8`, `Rgb8` |
//! | [`Bc3`](Format::Bc3) | Colour with smooth alpha, where BC7 can't be used | `Rgba8`, `Bgra8`, `Rgb8` |
//! | [`Bc4Unorm`](Format::Bc4Unorm) | Roughness, metalness, occlusion, masks, heights | [`R8`](PixelFormat::R8), [`R16`](PixelFormat::R16); the red of `Rgba8`, `Bgra8` or `Rgb8` |
//! | [`Bc4Snorm`](Format::Bc4Snorm) | Heights and offsets from -1 to 1 | `R8`, `R16`, signed |
//! | [`Bc5Unorm`](Format::Bc5Unorm) | Normal maps | [`Rg8`](PixelFormat::Rg8), [`Rg16`](PixelFormat::Rg16); the red and green of `Rgba8`, `Bgra8` or `Rgb8` |
//! | [`Bc5Snorm`](Format::Bc5Snorm) | Normal maps stored from -1 to 1 | `Rg8`, `Rg16`, signed |
//! | [`Bc6hUfloat`](Format::Bc6hUfloat) | HDR colour: skies, reflections, lightmaps, emissive colour | [`Rgba16f`](PixelFormat::Rgba16f), [`Rgba32f`](PixelFormat::Rgba32f) |
//! | [`Bc6hSfloat`](Format::Bc6hSfloat) | HDR values that go below 0 | `Rgba16f`, `Rgba32f` |
//! | [`Bc7`](Format::Bc7) | Colour, with or without alpha | `Rgba8`, `Bgra8`, `Rgb8` |
//!
#![cfg_attr(feature = "encode", doc = "```")]
#![cfg_attr(not(feature = "encode"), doc = "```ignore")]
//! use pnblock::{Effort, Format, PixelFormat, Pixels};
//!
//! // A roughness map of 10×6 pixels, one byte each: 3 blocks by 2.
//! let grey: Vec<u8> = (0..10 * 6).map(|i| 100 + i).collect();
//! let pixels = Pixels::packed(&grey, 10, 6, PixelFormat::R8);
//! let mut blocks = [0; 3 * 2 * 8];
//! pnblock::encode(Format::Bc4Unorm, Effort::Default, pixels, &mut blocks)?;
//! # Ok::<(), pnblock::Error>(())
//! ```
//!
//! Images can be any width and height. The same pixels make the same blocks
//! on every machine and at every instruction set, with the same version of
//! pnblock and the same settings; a later release may write different,
//! better blocks.
//!
//! The [`Effort`] trades speed for quality. [`Effort::Fastest`] and
//! [`Effort::Faster`] suit textures as they stream in, [`Effort::Fast`] and
//! [`Effort::Default`] those encoded once and kept, and
//! [`Effort::Reference`] is the yardstick the others are measured against.
//! How each one works, and how near it comes to the best blocks there are,
//! is in the docs of [`s3tc`](s3tc#how-each-effort-works),
//! [`rgtc`](rgtc#how-each-effort-works), [`bc6h`](bc6h#how-each-effort-works)
//! and [`bc7`](bc7#how-each-effort-works).
//!
//! ## BC1, BC2 and BC3
//!
//! [`s3tc::Encoder`] encodes all three, and BC1 without alpha or with. Its
//! [`Settings`](s3tc::Settings) start from the format, and choose what counts
//! as error, what becomes of alpha, and whether blocks too far from their
//! pixels are encoded again. Each encode returns a
//! [`Report`](s3tc::Report), with the PSNR.
//!
//! ## BC4 and BC5
//!
//! [`rgtc::Encoder`] encodes both. Its [`Settings`](rgtc::Settings) start
//! from the format, and choose the channel BC4 reads from a colour image,
//! and whether the least and greatest values are kept exact. Each encode
//! returns a [`Report`](rgtc::Report), with the PSNR.
//!
//! ## BC6H
//!
//! [`bc6h::Encoder`] encodes HDR images, unsigned or signed, from half floats
//! or single floats. Its [`Settings`](bc6h::Settings) are the format and the
//! effort. A number the format can't hold is changed first, as the encoder's
//! docs say: NaN becomes 0, and infinity the largest half float. Alpha isn't
//! read. Each encode returns a [`Report`](bc6h::Report), with the PSNR.
//!
//! ## BC7
//!
//! A [`bc7::Encoder`] is made from [`Settings`](bc7::Settings), and each
//! encode returns a [`Report`](bc7::Report) with the error of the blocks it
//! wrote, as they decode.
//!
//! The [guide](#for-viewers-and-games) below has timings and quality figures
//! for each effort.
//!
//! The way a block is coded (its mode, and the mode's partition, or its
//! rotation and index selection) is a [`bc7::Choice`].
//! [`Encoder::encode`](bc7::Encoder::encode) makes that choice for each
//! block itself, and [`Job::choices`](bc7::Job::choices) takes the choices
//! you give it. Both fit the blocks the same way.
//!
//! A few more tools:
//!
//! - [`Encoder::at`](bc7::Encoder::at) pins an encoder to one instruction
//!   set. That changes how fast it runs, but never what it writes.
//! - [`Encoder::job`](bc7::Encoder::job) starts an encode with options, a
//!   [`bc7::Job`]. [`Job::scratch`](bc7::Job::scratch) keeps the encoder's
//!   working memory in a [`Scratch`](bc7::Scratch) between encodes, which
//!   helps when you encode small images or a band of rows at a time, or
//!   encode on a thread with a small stack.
//!   [`Job::below`](bc7::Job::below) encodes a band of rows below the
//!   blocks above it, and [`Job::choices`](bc7::Job::choices) codes each
//!   block as you choose. With the `parallel` feature, `Job::parallel`
//!   and `Job::parallel_in` spread an encode over a rayon thread pool.
//!
//! A block of one colour is coded by rule, and decodes to exactly that
//! colour at every effort:
//!
#![cfg_attr(feature = "encode", doc = "```")]
#![cfg_attr(not(feature = "encode"), doc = "```ignore")]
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
//! ## Single BC7 blocks
//!
//! [`bc7::Block`] holds a BC7 block's fields. [`Block::parse`](bc7::Block::parse)
//! reads them from 16 bytes, and [`Block::pack`](bc7::Block::pack) writes
//! them back:
//!
//! ```
//! use pnblock::bc7::{Block, Mode};
//! use pnblock::{Format, PixelFormat, PixelsMut};
//!
//! // A mode 6 block whose two endpoints are the same colour: 7 bits per
//! // channel, plus a P-bit for each endpoint, here both 1.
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
//! # Features
//!
//! - **`std`** (on by default) detects the CPU's instruction sets when a
//!   [`Decoder`] is made and when an encoder encodes, and provides
//!   `encode_to_vec` and [`Scratch::boxed`](bc7::Scratch::boxed). Without it, the
//!   crate is `no_std` and can't ask the CPU, so both use the instruction
//!   sets the build's target enables: build for the instruction set you
//!   want. The encoders write the same bytes either way.
//! - **`encode`** (on by default) adds the encoders: [`encode`](fn@encode),
//!   [`s3tc`], [`rgtc`], [`bc6h`] and the encoder in [`bc7`], with the types
//!   they take.
//!   They are most of the crate and most of its build time, so if you only
//!   decode, leave them out, with `default-features = false` and the `std`
//!   feature. [`bc7::Block`] and the types of its fields stay.
//! - **`parallel`** adds `Job::parallel` and `Job::parallel_in`, which
//!   spread an encode over a rayon thread pool, with the same blocks and
//!   report as on one thread: the pool your thread is in, rayon's global
//!   pool, or one you name. It turns on `std` and `encode`, and adds rayon
//!   to your dependencies, re-exported as `pnblock::rayon` for building a
//!   pool. Nothing is threaded unless you call one of them.
//! - **`unstable-rdo`** adds RDO to the BC7 encoder: `Settings::with_rdo`,
//!   `bc7::Rdo` and `Report::rewritten`. RDO chooses blocks that compress
//!   smaller, for blocks kept in a compressed cache
//!   ([a disk cache](#a-disk-cache)). It's still being tuned, so the
//!   feature isn't covered by semantic versioning: the blocks RDO writes,
//!   and its API, may change, or go, in any release.
//! - **`unstable-measure`** exposes hooks into the encoder for this
//!   repository's own tools: the analytical efforts' predictions, fits and
//!   constants, the RDO model, and encodes under other measures of error,
//!   in `measure` and `metrics`. It turns on `unstable-rdo`. The feature
//!   and its hooks aren't covered by semantic versioning: they may change,
//!   or go, in any release. It also needs
//!   `RUSTFLAGS="--cfg pnblock_unstable"`, which a crate that depends on
//!   pnblock can't set for you. Without it, the build stops with an error.
// The guide is about encoding, and its examples encode.
#![cfg_attr(feature = "encode", doc = include_str!("guide.md"))]
// The guide's figures for RDO, after its section on a disk cache, in the
// docs of a build that has RDO, as docs.rs's does.
#![cfg_attr(feature = "unstable-rdo", doc = include_str!("guide-rdo.md"))]
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(
    not(all(feature = "std", feature = "encode")),
    allow(
        rustdoc::broken_intra_doc_links,
        rustdoc::private_intra_doc_links,
        reason = "the docs link to what `std` and `encode` add, and are published with both"
    )
)]

// The kernels reinterpret vectors of bytes as vectors of wider lanes, and
// back, in the order of a little-endian target's memory. No big-endian
// target is tested, so none is built for rather than one that gives wrong
// results.
#[cfg(target_endian = "big")]
compile_error!("pnblock builds for little-endian targets only");

// The measuring hooks change the encoder's code and the size of its
// working memory, and may change or go in any release. A crate anywhere in
// a build's dependencies can turn their feature on; only the build's own
// flags can set the cfg as well.
#[cfg(all(feature = "unstable-measure", not(pnblock_unstable)))]
compile_error!(
    "pnblock's `unstable-measure` feature also needs `--cfg pnblock_unstable` in RUSTFLAGS: \
     the feature and its hooks may change, or go, in any release"
);

#[cfg(any(feature = "std", test))]
extern crate std;

#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
pub mod bc6h;
#[cfg(not(feature = "encode"))]
mod bc6h;
pub mod bc7;
mod bptc;
mod decode;
#[cfg(feature = "encode")]
mod encode;
mod error;
mod format;
mod level;
mod pixels;
mod profile;
#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
pub mod rgtc;
#[cfg(not(feature = "encode"))]
mod rgtc;
#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
pub mod s3tc;
#[cfg(not(feature = "encode"))]
mod s3tc;
#[cfg(test)]
mod testing;
mod walk;

#[cfg(feature = "unstable-measure")]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub use bc7::encode::measure;
#[cfg(any(feature = "unstable-measure", all(test, feature = "encode")))]
#[cfg_attr(docsrs, doc(cfg(feature = "unstable-measure")))]
pub use bc7::encode::metrics;
#[doc(inline)]
pub use decode::{Decoder, decode};
#[cfg(all(feature = "std", feature = "encode"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "std", feature = "encode"))))]
#[doc(inline)]
pub use encode::encode_to_vec;
#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
#[doc(inline)]
pub use encode::{Effort, Metric, encode};
#[doc(inline)]
pub use error::Error;
#[doc(inline)]
pub use format::{Format, Transfer};
#[doc(inline)]
pub use level::Level;
#[cfg(feature = "encode")]
#[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
#[doc(inline)]
pub use pixels::Pixels;
#[doc(inline)]
pub use pixels::{PixelFormat, PixelsMut};
#[doc(inline)]
pub use profile::Profile;
/// The rayon crate that [`Job::parallel_in`](bc7::Job::parallel_in) takes
/// a pool from. Build your pool with it, and you need no rayon dependency
/// of your own.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use rayon;

/// The examples in `README.md`, compiled and run with the doctests: those of
/// a build with `std` and the encoders, as the README's are.
#[cfg(all(doctest, feature = "std", feature = "encode"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
