//! What blocks hold: [`Format`], and what a caller asks of one to size its
//! buffers: the bytes of an image's blocks, and the pixel formats its
//! blocks decode to.

mod codes;

pub use codes::Transfer;

use crate::pixels::PixelFormat;

/// A block-compressed texture format, named as Vulkan names it.
///
/// Every format here codes an image in blocks of 4×4 pixels
/// ([`Format::block_size`]). Formats with larger blocks may be added
/// later, so to count an image's blocks, ask the format rather than
/// dividing by four.
///
/// Blocks don't record their own format: it comes from the file that
/// holds them, or from you. Once you know it, [`Format::blocks_len`] gives
/// the length of an image's blocks, [`Format::pixel_formats`] what they
/// decode to, and [`PixelFormat::len`] the length of the pixel buffer, all
/// by the same sums a decode checks. A decode to a pixel format that
/// [`Format::pixel_formats`] doesn't list is rejected with
/// [`Error::Format`](crate::Error::Format).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// BC1 without alpha: two RGB565 colours and 2 bits per pixel, in 8
    /// bytes.
    ///
    /// Where a block has three colours and black, the black is opaque.
    Bc1Rgb,
    /// BC1 with 1-bit alpha: like [`Format::Bc1Rgb`], except that where a
    /// block has three colours and black, the black is transparent.
    Bc1Rgba,
    /// BC2: BC1's colours with 4 bits of alpha per pixel, in 16 bytes.
    Bc2,
    /// BC3: BC1's colours with alpha coded as a [`Format::Bc4Unorm`]
    /// block, in 16 bytes.
    ///
    /// Under [`Profile::Exact`](crate::Profile::Exact),
    /// [`Profile::Amd`](crate::Profile::Amd) and
    /// [`Profile::Apple`](crate::Profile::Apple), the alpha decodes as a
    /// BC4 block's channel does to
    /// [`PixelFormat::R8`](crate::PixelFormat::R8). Under the other
    /// profiles it follows the vendor's own arithmetic for BC3's alpha
    /// ([`Profile`](crate::Profile)).
    Bc3,
    /// BC4, unsigned: one channel, with two 8-bit endpoints and 3 bits per
    /// pixel, in 8 bytes.
    Bc4Unorm,
    /// BC4, signed: like [`Format::Bc4Unorm`], from -1 to 1.
    Bc4Snorm,
    /// BC5, unsigned: two channels, each a [`Format::Bc4Unorm`] block, in
    /// 16 bytes.
    Bc5Unorm,
    /// BC5, signed: two channels, each a [`Format::Bc4Snorm`] block.
    Bc5Snorm,
    /// BC6H, unsigned: RGB as half floats, in 16 bytes.
    Bc6hUfloat,
    /// BC6H, signed: RGB as half floats, in 16 bytes.
    Bc6hSfloat,
    /// BC7: RGBA, 8 bits per channel, in one of eight modes, in 16 bytes.
    Bc7,
}

impl Format {
    /// Returns the size of a block in bytes: 8 for BC1 and BC4, 16 for the
    /// others.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Bc1Rgb | Self::Bc1Rgba | Self::Bc4Unorm | Self::Bc4Snorm => 8,
            Self::Bc2
            | Self::Bc3
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc6hUfloat
            | Self::Bc6hSfloat
            | Self::Bc7 => 16,
        }
    }

    /// Returns a block's width and height in pixels: 4 and 4 for every
    /// format here.
    #[must_use]
    pub const fn block_size(self) -> (u32, u32) {
        match self {
            Self::Bc1Rgb
            | Self::Bc1Rgba
            | Self::Bc2
            | Self::Bc3
            | Self::Bc4Unorm
            | Self::Bc4Snorm
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc6hUfloat
            | Self::Bc6hSfloat
            | Self::Bc7 => (4, 4),
        }
    }

    /// Returns the length of a `width` by `height` image's blocks, in
    /// bytes.
    ///
    /// The image takes one block for each tile of [`Format::block_size`]
    /// pixels, with the width and height rounded up to whole blocks. Returns
    /// `None` if the length doesn't fit in a `usize`.
    ///
    /// ```
    /// use pnblock::Format;
    ///
    /// // A 10×6 image is 3 blocks across and 2 down.
    /// assert_eq!(Format::Bc7.blocks_len(10, 6), Some(3 * 2 * 16));
    /// // One row of blocks: the row above that `bc7::Job::below` takes.
    /// assert_eq!(Format::Bc7.blocks_len(10, 1), Some(3 * 16));
    /// ```
    #[must_use]
    pub fn blocks_len(self, width: u32, height: u32) -> Option<usize> {
        let (block_width, block_height) = self.block_size();
        let across = usize::try_from(width.div_ceil(block_width)).ok()?;
        let down = usize::try_from(height.div_ceil(block_height)).ok()?;
        across.checked_mul(down)?.checked_mul(self.block_bytes())
    }

    /// Returns the pixel format to decode to for all the detail the blocks
    /// have.
    ///
    /// That's [`PixelFormat::Rgba8`] for BC1 to BC3 and BC7, and
    /// [`PixelFormat::Rgba16f`] for BC6H, which keep exactly what a decode
    /// with the default profile gives. It's [`PixelFormat::R16`] for BC4 and
    /// [`PixelFormat::Rg16`] for BC5, whose values are sevenths and fifths of
    /// the way between two others: each is rounded to 16 bits, which is finer
    /// than any two of them are apart. [`PixelFormat::R32f`] and
    /// [`PixelFormat::Rg32f`] round them less.
    #[must_use]
    pub const fn full_pixel_format(self) -> PixelFormat {
        match self {
            Self::Bc1Rgb | Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => PixelFormat::Rgba8,
            Self::Bc4Unorm | Self::Bc4Snorm => PixelFormat::R16,
            Self::Bc5Unorm | Self::Bc5Snorm => PixelFormat::Rg16,
            Self::Bc6hUfloat | Self::Bc6hSfloat => PixelFormat::Rgba16f,
        }
    }

    /// Returns whether blocks of this format decode to `pixels`.
    ///
    /// These are the pairs [`Decoder::decode`](crate::Decoder::decode)
    /// accepts.
    #[must_use]
    pub const fn decodes_to(self, pixels: PixelFormat) -> bool {
        use PixelFormat::{Bgra8, R8, R16, R32f, Rg8, Rg16, Rg32f, Rgba8, Rgba16f, Rgba32f};
        match self {
            Self::Bc1Rgb | Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => {
                matches!(pixels, Rgba8 | Bgra8)
            }
            Self::Bc4Unorm => matches!(pixels, Rgba8 | Bgra8 | R8 | R16 | R32f),
            Self::Bc4Snorm => matches!(pixels, R8 | R16 | R32f),
            Self::Bc5Unorm => matches!(pixels, Rgba8 | Bgra8 | Rg8 | Rg16 | Rg32f),
            Self::Bc5Snorm => matches!(pixels, Rg8 | Rg16 | Rg32f),
            Self::Bc6hUfloat | Self::Bc6hSfloat => matches!(pixels, Rgba16f | Rgba32f),
        }
    }

    /// Returns whether blocks of this format are encoded from `pixels`.
    ///
    /// These are the pairs [`encode`](fn@crate::encode) accepts.
    ///
    /// For BC6H, which pnblock has no encoder for, it is false for every pixel
    /// format.
    ///
    /// ```
    /// use pnblock::{Format, PixelFormat};
    ///
    /// // A normal map, as an image loader gives it.
    /// assert!(Format::Bc5Unorm.encodes_from(PixelFormat::Rgba8));
    /// // Those bytes are unsigned, so they make no signed blocks.
    /// assert!(!Format::Bc5Snorm.encodes_from(PixelFormat::Rgba8));
    /// ```
    #[cfg(feature = "encode")]
    #[cfg_attr(docsrs, doc(cfg(feature = "encode")))]
    #[must_use]
    pub const fn encodes_from(self, pixels: PixelFormat) -> bool {
        use PixelFormat::{Bgra8, R8, R16, Rg8, Rg16, Rgb8, Rgba8};
        match self {
            Self::Bc4Unorm => matches!(pixels, R8 | R16 | Rgba8 | Bgra8 | Rgb8),
            Self::Bc4Snorm => matches!(pixels, R8 | R16),
            Self::Bc5Unorm => matches!(pixels, Rg8 | Rg16 | Rgba8 | Bgra8 | Rgb8),
            Self::Bc5Snorm => matches!(pixels, Rg8 | Rg16),
            Self::Bc1Rgb | Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => {
                matches!(pixels, Rgba8 | Bgra8 | Rgb8)
            }
            Self::Bc6hUfloat | Self::Bc6hSfloat => false,
        }
    }

    /// Whether the crate has an encoder for this format.
    #[cfg(feature = "encode")]
    pub(crate) const fn has_encoder(self) -> bool {
        matches!(
            self,
            Self::Bc1Rgb
                | Self::Bc1Rgba
                | Self::Bc2
                | Self::Bc3
                | Self::Bc4Unorm
                | Self::Bc4Snorm
                | Self::Bc5Unorm
                | Self::Bc5Snorm
                | Self::Bc7
        )
    }

    /// Returns every pixel format that blocks of this format decode to.
    #[must_use]
    pub fn pixel_formats(self) -> &'static [PixelFormat] {
        use PixelFormat::{Bgra8, R8, R16, R32f, Rg8, Rg16, Rg32f, Rgba8, Rgba16f, Rgba32f};
        match self {
            Self::Bc1Rgb | Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => &[Rgba8, Bgra8],
            Self::Bc4Unorm => &[Rgba8, Bgra8, R8, R16, R32f],
            Self::Bc4Snorm => &[R8, R16, R32f],
            Self::Bc5Unorm => &[Rgba8, Bgra8, Rg8, Rg16, Rg32f],
            Self::Bc5Snorm => &[Rg8, Rg16, Rg32f],
            Self::Bc6hUfloat | Self::Bc6hSfloat => &[Rgba16f, Rgba32f],
        }
    }

    /// Returns the number of channels a block holds: 1 for BC4, 2 for BC5,
    /// 3 for BC1 without alpha and BC6H, and 4 for the others.
    #[must_use]
    pub const fn channels(self) -> u8 {
        match self {
            Self::Bc4Unorm | Self::Bc4Snorm => 1,
            Self::Bc5Unorm | Self::Bc5Snorm => 2,
            Self::Bc1Rgb | Self::Bc6hUfloat | Self::Bc6hSfloat => 3,
            Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => 4,
        }
    }

    /// Returns whether a block holds alpha: true for BC1 with alpha, BC2,
    /// BC3 and BC7.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7)
    }

    /// Returns whether a block's values are signed: true for signed BC4,
    /// BC5 and BC6H.
    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::Bc4Snorm | Self::Bc5Snorm | Self::Bc6hSfloat)
    }

    /// Returns whether a block's values are floats: true for BC6H.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Bc6hUfloat | Self::Bc6hSfloat)
    }
}
