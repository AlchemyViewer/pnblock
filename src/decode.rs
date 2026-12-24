//! Decoding an image: [`Decoder`] checks that the blocks' format decodes
//! to the pixel format asked for, and the sizes a caller gives, and hands
//! the blocks to their format's fast decoder or to its reference.

#[cfg(test)]
mod tests;
pub(crate) mod walk;

use core::fmt;

use crate::bc6h;
use crate::bc7;
use crate::error::Error;
use crate::format::Format;
#[cfg(all(test, feature = "encode"))]
pub(crate) use crate::level::every_level;
pub(crate) use crate::level::{Level, best, named};
use crate::pixels::{PixelFormat, PixelsMut};
use crate::profile::Profile;
use crate::rgtc;
use crate::s3tc;

/// Decodes images of blocks, with the implementation and rounding you
/// choose.
///
/// A `Decoder` is small and `Copy`. Make one once, and use it for any
/// number of images:
///
/// - [`Decoder::new`] is the fast SIMD decoder, and [`Decoder::at`] pins
///   it to one instruction set.
/// - [`Decoder::reference`] follows the specification one field at a time,
///   and is much slower.
/// - [`Decoder::with_profile`] sets how BC1 to BC5 round.
///
/// Every decoder with the same [`Profile`] gives the same pixels for the
/// same blocks, the fast decoder at every instruction set and the
/// reference decoder alike. A decode starts no threads and allocates
/// nothing.
///
/// Separate rows of blocks decode independently, so if you want to use
/// threads, give each one a band of the image. Split the image at whole
/// rows of blocks, so that every band but the last is a multiple of the
/// block's height ([`Format::block_size`]): 4 rows of pixels for every
/// format here. Each band's blocks are then a slice of the image's blocks,
/// and [`Format::blocks_len`] gives its length.
#[derive(Clone, Copy)]
pub struct Decoder {
    path: Path,
    profile: Profile,
}

#[derive(Clone, Copy)]
enum Path {
    Reference,
    Fast(fearless_simd::Level),
}

impl Decoder {
    /// Creates the fast decoder, using the best instruction set the CPU
    /// supports.
    ///
    /// Without the `std` feature the crate can't ask the CPU, so it uses
    /// the instruction sets the build's target enables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            path: Path::Fast(best()),
            profile: Profile::Exact,
        }
    }

    /// Creates the fast decoder pinned to `level`, or `None` if the CPU
    /// doesn't support it.
    ///
    /// [`Level::available`] lists the levels the CPU supports. A build
    /// whose target already enables a level (one built for x86-64-v3 has
    /// [`Level::Avx2`], for example) contains no code for lower levels, so
    /// a decoder pinned to a lower level runs the target's code instead.
    #[must_use]
    pub fn at(level: Level) -> Option<Self> {
        let path = Path::Fast(level.within(best())?);
        Some(Self {
            path,
            profile: Profile::Exact,
        })
    }

    /// Creates the reference decoder, which follows the specification one
    /// field at a time.
    ///
    /// It's many times slower than the fast decoder, which is tested
    /// against it.
    #[must_use]
    pub fn reference() -> Self {
        Self {
            path: Path::Reference,
            profile: Profile::Exact,
        }
    }

    /// Returns this decoder, rounding as `profile` does.
    ///
    /// Decoders start with [`Profile::Exact`]. The implementation that
    /// decodes stays the same.
    #[must_use]
    pub fn with_profile(self, profile: Profile) -> Self {
        Self { profile, ..self }
    }

    /// Returns the profile whose rounding the decoder follows.
    #[must_use]
    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// Returns the instruction set the decoder's SIMD code runs on.
    ///
    /// `None` means it is none of [`Level`]'s.
    ///
    /// The reference decoder has no SIMD code, so it is `None`. The fast
    /// decoder is `None` on a CPU with none of [`Level`]'s instruction sets,
    /// such as an x86 or x86-64 CPU without SSE4.2, and in a build without
    /// `std` whose target has none of them, such as an x86-64 build for the
    /// default target. There, BC1 to BC3 and BC7 decode with the reference
    /// decoder's code, at its speed. BC4 to BC6H do too on a CPU without
    /// SIMD, but on x86 they run their SIMD code with SSE2. The pixels are the
    /// same either way.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        let Path::Fast(token) = self.path else {
            return None;
        };
        named(token)
    }

    /// Decodes `blocks` of `format` into `out`, at `out`'s width and
    /// height.
    ///
    /// `blocks` holds the image's blocks in rows from the top, each
    /// [`Format::block_bytes`] long: one block for each tile of
    /// [`Format::block_size`] pixels, with the width and height rounded up
    /// to whole blocks. [`Format::blocks_len`] gives its length. Blocks that
    /// reach past the right or bottom edge are cropped to the image.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is:
    ///
    /// - [`Error::Format`] if blocks of `format` don't decode to `out`'s
    ///   pixel format;
    /// - [`Error::Blocks`] if `blocks` is the wrong length for the image;
    /// - [`Error::Stride`] if `out`'s stride is shorter than a row of its
    ///   pixels;
    /// - [`Error::Pixels`] if `out` is too short for its rows;
    /// - [`Error::TooLarge`] if the image is larger than this platform can
    ///   address.
    pub fn decode(&self, format: Format, blocks: &[u8], out: PixelsMut<'_>) -> Result<(), Error> {
        let PixelsMut {
            data,
            width,
            height,
            stride,
            format: pixels,
        } = out;
        if !format.decodes_to(pixels) {
            return Err(Error::Format { format, pixels });
        }
        let image = Image {
            format,
            pixels,
            width,
            height,
            stride,
        };
        let Some((w, h)) = image.sizes(blocks.len(), data.len())? else {
            return Ok(());
        };
        let level = match self.path {
            Path::Reference => None,
            Path::Fast(level) => Some(level),
        };
        match format {
            Format::Bc7 => {
                let blocks = blocks.as_chunks().0;
                bc7::image(level, self.profile, blocks, w, h, data, stride, pixels);
            }
            Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 => {
                let profile = self.profile;
                s3tc::DECODERS.image(level, profile, format, pixels, blocks, w, h, data, stride);
            }
            Format::Bc4Unorm | Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => {
                let profile = self.profile;
                rgtc::DECODERS.image(level, profile, format, pixels, blocks, w, h, data, stride);
            }
            Format::Bc6hUfloat | Format::Bc6hSfloat => {
                let signed = format == Format::Bc6hSfloat;
                let blocks = blocks.as_chunks().0;
                bc6h::image(level, blocks, w, h, data, stride, signed, pixels);
            }
        }
        Ok(())
    }
}

/// The decoders of a family of formats whose arithmetic a [`Profile`]
/// says, S3TC's or RGTC's: of an image, the fast one at a level, and the
/// reference.
#[derive(Clone, Copy)]
pub(crate) struct Profiled {
    /// The fast decoder, at a level where `runs` says it beats the
    /// reference.
    pub(crate) fast: FastImage,
    /// The reference decoder.
    pub(crate) reference: ReferenceImage,
    /// Whether the fast decoder runs at a level: S3TC's, built on the
    /// shuffle of bytes, where the level has it as an instruction
    /// ([`shuffles`](crate::level::shuffles)); RGTC's wherever there are
    /// vectors ([`vectors`](crate::level::vectors)).
    pub(crate) runs: fn(fearless_simd::Level) -> bool,
}

/// A family's fast decoder of an image: at a level, by a profile, the
/// blocks of a format into pixels of a width and height, rows a stride
/// apart.
type FastImage =
    fn(fearless_simd::Level, Profile, Format, PixelFormat, &[u8], usize, usize, &mut [u8], usize);

/// A family's reference decoder of an image, as [`FastImage`] but for the
/// level.
type ReferenceImage = fn(Profile, Format, PixelFormat, &[u8], usize, usize, &mut [u8], usize);

impl Profiled {
    /// Decodes `blocks` of `format`, rows of them from the top, into the
    /// `width` by `height` pixels of `out`, whose rows are `stride` bytes
    /// apart, as `pixels`, by `profile`'s arithmetic: with the fast decoder
    /// at `level` where the family's `runs` says so, or with the reference.
    /// The caller has checked the sizes, and that `format` decodes to
    /// `pixels`.
    #[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
    pub(crate) fn image(
        self,
        level: Option<fearless_simd::Level>,
        profile: Profile,
        format: Format,
        pixels: PixelFormat,
        blocks: &[u8],
        width: usize,
        height: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        match level {
            Some(level) if (self.runs)(level) => {
                (self.fast)(
                    level, profile, format, pixels, blocks, width, height, out, stride,
                );
            }
            _ => (self.reference)(profile, format, pixels, blocks, width, height, out, stride),
        }
    }
}

impl core::fmt::Debug for Profiled {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Profiled").finish_non_exhaustive()
    }
}

/// What a caller asks to decode, but for the buffers.
struct Image {
    format: Format,
    pixels: PixelFormat,
    width: u32,
    height: u32,
    stride: usize,
}

impl Image {
    /// The image's width and height, where `blocks` bytes are its blocks
    /// and `data` bytes at its stride hold its pixels; none where the image
    /// has no pixels, and so takes no blocks and has none to write. The
    /// sums are [`Format::blocks_len`], [`PixelFormat::row_bytes`] and
    /// [`PixelFormat::len`], which a caller sizes its buffers by.
    fn sizes(&self, blocks: usize, data: usize) -> Result<Option<(usize, usize)>, Error> {
        let Self {
            format,
            pixels,
            width,
            height,
            stride,
        } = *self;
        let too_large = Error::TooLarge { width, height };
        let expected = format.blocks_len(width, height).ok_or(too_large)?;
        if blocks != expected {
            return Err(Error::Blocks {
                width,
                height,
                expected,
                found: blocks,
            });
        }
        if width == 0 || height == 0 {
            return Ok(None);
        }
        let row = pixels.row_bytes(width).ok_or(too_large)?;
        if stride < row {
            return Err(Error::Stride { width, stride, row });
        }
        let expected = pixels.len(width, height, stride).ok_or(too_large)?;
        if data < expected {
            return Err(Error::Pixels {
                expected,
                found: data,
            });
        }
        let (w, h) = (
            usize::try_from(width).or(Err(too_large))?,
            usize::try_from(height).or(Err(too_large))?,
        );
        Ok(Some((w, h)))
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut decoder = f.debug_struct("Decoder");
        match self.path {
            Path::Reference => decoder.field("reference", &true),
            Path::Fast(_) => decoder.field("level", &self.level()),
        };
        decoder.field("profile", &self.profile);
        decoder.finish()
    }
}

/// Decodes `blocks` of `format` into `out`, with the fast decoder and
/// [`Profile::Exact`].
///
/// This is the same as [`Decoder::new`] followed by [`Decoder::decode`].
///
/// # Errors
///
/// The same as [`Decoder::decode`].
pub fn decode(format: Format, blocks: &[u8], out: PixelsMut<'_>) -> Result<(), Error> {
    Decoder::new().decode(format, blocks, out)
}
