//! Decoding an image: [`Decoder`] checks that the blocks' format decodes
//! to the pixel format asked for, and the sizes a caller gives, and hands
//! the blocks to their format's fast decoder or to its reference.

pub(crate) mod lanes;
pub(crate) mod size;
#[cfg(test)]
pub(crate) mod tests;

use core::fmt;

use crate::bc6h;
use crate::bc7;
use crate::error::Error;
use crate::format::Format;
use crate::level::{Level, best, named, shuffles, vectors};
use crate::pixels::{PixelFormat, PixelsMut, Rows};
use crate::profile::Profile;
use crate::rgtc;
use crate::s3tc;
use size::Sizes;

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
    /// `blocks` holds the image's blocks in rows from the image's top, each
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
            flipped,
        } = out;
        if !format.decodes_to(pixels) {
            return Err(Error::Format { format, pixels });
        }
        let sizes = Sizes {
            pixels,
            width,
            height,
            stride,
        };
        let Some((width, height)) = checked(format, sizes, blocks.len(), data.len())? else {
            return Ok(());
        };
        let image = &mut Image {
            format,
            profile: self.profile,
            blocks,
            width,
            height,
            pixels,
            out: data,
            rows: Rows {
                stride,
                height,
                flipped,
            },
        };
        let level = match self.path {
            Path::Reference => None,
            Path::Fast(level) => Some(level),
        };
        match format {
            Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 => {
                s3tc::image(level, image);
            }
            Format::Bc4Unorm | Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => {
                rgtc::image(level, image);
            }
            Format::Bc6hUfloat | Format::Bc6hSfloat => bc6h::image(level, image),
            Format::Bc7 => bc7::image(level, image),
        }
        Ok(())
    }
}

/// The width and height of the image whose sizes are `sizes`, where `blocks`
/// bytes are its blocks in `format` and `data` bytes hold its pixels; none
/// where the image has no pixels, and so takes no blocks and has none to
/// write.
fn checked(
    format: Format,
    sizes: Sizes,
    blocks: usize,
    data: usize,
) -> Result<Option<(usize, usize)>, Error> {
    sizes.blocks(format, blocks)?;
    if sizes.width == 0 || sizes.height == 0 {
        return Ok(None);
    }
    sizes.data(data, false)?;
    // Neither is more than the bytes the pixels take, which a `usize` holds.
    Ok(Some((sizes.width as usize, sizes.height as usize)))
}

/// An image to decode. Its sizes are checked, neither its width nor its
/// height is 0, and its format decodes to how its pixels are laid out.
pub(crate) struct Image<'a> {
    /// The format of its blocks.
    pub(crate) format: Format,
    /// Whose arithmetic the decode follows.
    pub(crate) profile: Profile,
    /// Its blocks, in rows from its top.
    pub(crate) blocks: &'a [u8],
    /// The pixels across.
    pub(crate) width: usize,
    /// The rows of them.
    pub(crate) height: usize,
    /// How its pixels are laid out.
    pub(crate) pixels: PixelFormat,
    /// Where its pixels go.
    pub(crate) out: &'a mut [u8],
    /// Where each row of them starts in `out`.
    pub(crate) rows: Rows,
}

impl Image<'_> {
    /// Decodes the image with one of its format's two decoders: `fast` where
    /// there is a `level` and it [`runs`] at it, and otherwise `reference`.
    pub(crate) fn decode_by(
        &mut self,
        level: Option<fearless_simd::Level>,
        fast: fn(fearless_simd::Level, &mut Image<'_>),
        reference: fn(&mut Image<'_>),
    ) {
        match level {
            Some(level) if runs(self.format, level) => fast(level, self),
            _ => reference(self),
        }
    }
}

/// Whether the fast decoder of `format` runs at `level`, or leaves its blocks
/// to the reference: BC1 to BC3's and BC7's run where the level has their
/// shuffles of bytes as an instruction ([`shuffles`]), and BC4 to BC6H's
/// wherever it has vectors ([`vectors`]).
fn runs(format: Format, level: fearless_simd::Level) -> bool {
    match format {
        Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 | Format::Bc7 => {
            shuffles(level)
        }
        Format::Bc4Unorm
        | Format::Bc4Snorm
        | Format::Bc5Unorm
        | Format::Bc5Snorm
        | Format::Bc6hUfloat
        | Format::Bc6hSfloat => vectors(level),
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
