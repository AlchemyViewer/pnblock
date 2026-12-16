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
#[cfg(test)]
pub(crate) use crate::level::every_level;
pub(crate) use crate::level::{Level, best, named};
use crate::pixels::{PixelFormat, PixelsMut};
use crate::profile::Profile;
use crate::rgtc;
use crate::s3tc;

/// A decoder of blocks: which code decodes, and whose arithmetic it
/// follows, chosen once and used for any number of images.
///
/// Every decoder of a [`Profile`] gives the same pixels for the same
/// blocks: the fast decoder at every instruction set, and the reference. A
/// decode starts no threads and allocates nothing, and decodes of separate
/// rows of blocks are independent, so a caller that wants threads can give
/// each a band of the image.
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
    /// The fast decoder, with the best instruction set of the machine it
    /// runs on. Without the `std` feature it cannot ask the machine, and
    /// takes what the build's target has.
    #[must_use]
    pub fn new() -> Self {
        Self {
            path: Path::Fast(best()),
            profile: Profile::Exact,
        }
    }

    /// The fast decoder held to `level`; none where the machine lacks it.
    /// [`Level::available`] gives the levels it has.
    ///
    /// A build whose target has a level already (one built for x86-64-v3
    /// has [`Level::Avx2`]) holds no code for a lesser one, and a decoder
    /// held to a lesser one there runs the target's.
    #[must_use]
    pub fn at(level: Level) -> Option<Self> {
        let path = Path::Fast(level.within(best())?);
        Some(Self {
            path,
            profile: Profile::Exact,
        })
    }

    /// The reference decoder: the specification's, a field at a time, and
    /// many times slower.
    #[must_use]
    pub fn reference() -> Self {
        Self {
            path: Path::Reference,
            profile: Profile::Exact,
        }
    }

    /// The decoder, following `profile`'s arithmetic in place of the one
    /// it had: [`Profile::Exact`] unless set. Which code decodes is
    /// unchanged.
    #[must_use]
    pub fn with_profile(self, profile: Profile) -> Self {
        Self { profile, ..self }
    }

    /// Whose arithmetic the decoder follows.
    #[must_use]
    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// The instruction set the decoder's vector code runs on. The
    /// reference decoder has none, and neither has the fast decoder on a
    /// machine with none of [`Level`]'s, where it runs the reference's
    /// code.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        let Path::Fast(token) = self.path else {
            return None;
        };
        named(token)
    }

    /// Decodes the image `out` holds, of its width and height, from
    /// `blocks`, of `format`, into `out`.
    ///
    /// `blocks` holds the image's blocks in rows from the top,
    /// [`Format::block_bytes`] each: one for each block's width of pixels
    /// across and each block's height down ([`Format::block_size`]), both
    /// rounded up, as [`Format::blocks_len`] counts them. A block that
    /// reaches past the right or the bottom edge is cut to the image.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] where blocks of `format` do not decode to `out`'s
    /// pixel format, and another [`Error`] where `blocks` is not the
    /// image's size, `out`'s stride is less than a row of pixels, or `out`
    /// is too short; nothing has been written then.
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
            Format::Bc7 => bc7::image(level, blocks.as_chunks().0, w, h, data, stride, pixels),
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
    /// The fast decoder, at a level that has the shuffle of bytes it is
    /// built on.
    pub(crate) fast: FastImage,
    /// The reference decoder.
    pub(crate) reference: ReferenceImage,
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
    /// at `level` where it has the shuffle of bytes the fast decoders are
    /// built on ([`shuffles`](crate::level::shuffles)), or with the
    /// reference. The caller has checked the sizes, and that `format`
    /// decodes to `pixels`.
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
            Some(level) if crate::level::shuffles(level) => {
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
            return Err(Error::Stride { width, stride });
        }
        let expected = pixels.len(width, height, stride).ok_or(too_large)?;
        if data < expected {
            return Err(Error::Output {
                expected,
                found: data,
            });
        }
        let (w, h) = (
            usize::try_from(width).map_err(|_| too_large)?,
            usize::try_from(height).map_err(|_| too_large)?,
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

/// Decodes the image `out` holds, of its width and height, from `blocks`,
/// of `format`, into `out` with the fast decoder and [`Profile::Exact`]:
/// [`Decoder::decode`] of [`Decoder::new`].
///
/// # Errors
///
/// As [`Decoder::decode`].
pub fn decode(format: Format, blocks: &[u8], out: PixelsMut<'_>) -> Result<(), Error> {
    Decoder::new().decode(format, blocks, out)
}
