//! What blocks hold: [`Format`], and what a caller asks of one to size its
//! buffers: the bytes of an image's blocks, and the pixel formats its
//! blocks decode to.

mod codes;

pub use codes::Transfer;

use crate::pixels::PixelFormat;

/// How a block's bytes are read: a block-compressed format, as Vulkan
/// names them.
///
/// Each format codes an image in blocks of the width and height
/// [`Format::block_size`] gives, four pixels by four for each format here.
/// Formats with larger blocks may be added, so a caller that counts an
/// image's blocks asks the format rather than dividing by four.
///
/// Blocks carry no mark of their format: it comes from the file that
/// holds them, or from the caller. Given one, the methods here say what
/// an image's blocks take ([`Format::blocks_len`]) and what they decode
/// to ([`Format::pixel_formats`]), and [`PixelFormat::len`] the pixels'
/// buffer, from the same sums a decode checks.
///
/// A format's blocks decode to the pixel formats
/// [`Format::pixel_formats`] lists. A decode of any other pair is refused
/// with [`Error::Format`](crate::Error::Format).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// BC1 without alpha: two RGB565 colours and two bits a pixel, eight
    /// bytes. Where a block has three colours and black, the black is
    /// opaque.
    Bc1Rgb,
    /// BC1 with a bit of alpha: as [`Format::Bc1Rgb`], but where a block
    /// has three colours and black, the black is transparent.
    Bc1Rgba,
    /// BC2: BC1's colours with four bits of alpha a pixel, sixteen bytes.
    Bc2,
    /// BC3: BC1's colours with alpha laid out as a [`Format::Bc4Unorm`]
    /// block, sixteen bytes. The alpha decodes as a BC4 block's channel
    /// does to [`PixelFormat::R8`](crate::PixelFormat::R8) under
    /// [`Profile::Exact`](crate::Profile::Exact) and
    /// [`Profile::Amd`](crate::Profile::Amd); under the others, by the
    /// vendor's own arithmetic for BC3's alpha ([`Profile`](crate::Profile)).
    Bc3,
    /// BC4, unsigned: one channel, two 8-bit endpoints and three bits a
    /// pixel, eight bytes.
    Bc4Unorm,
    /// BC4, signed: as [`Format::Bc4Unorm`], from -1 to 1.
    Bc4Snorm,
    /// BC5, unsigned: two channels, a [`Format::Bc4Unorm`] block each,
    /// sixteen bytes.
    Bc5Unorm,
    /// BC5, signed: two channels, a [`Format::Bc4Snorm`] block each.
    Bc5Snorm,
    /// BC6H, unsigned: RGB in half floats, sixteen bytes.
    Bc6hUfloat,
    /// BC6H, signed: RGB in half floats, sixteen bytes.
    Bc6hSfloat,
    /// BC7: RGBA, a byte a channel, in one of eight modes, sixteen bytes.
    Bc7,
}

impl Format {
    /// The bytes a block takes: 8 for BC1 and BC4, 16 for the others.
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

    /// The width and the height of a block, in pixels: 4 and 4 for every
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

    /// The bytes of the blocks of an image of `width` by `height` pixels:
    /// a block for each block's width of pixels across and each block's
    /// height down ([`Format::block_size`]), both rounded up. None where
    /// that is more than a `usize` holds.
    #[must_use]
    pub fn blocks_len(self, width: u32, height: u32) -> Option<usize> {
        let (block_width, block_height) = self.block_size();
        let across = usize::try_from(width.div_ceil(block_width)).ok()?;
        let down = usize::try_from(height.div_ceil(block_height)).ok()?;
        across.checked_mul(down)?.checked_mul(self.block_bytes())
    }

    /// The pixel format that keeps all that a decode with the default
    /// profile gives, every value the blocks can decode to:
    /// [`PixelFormat::Rgba8`] for BC1 to BC3 and BC7, [`PixelFormat::R16`]
    /// for BC4, [`PixelFormat::Rg16`] for BC5 and [`PixelFormat::Rgba16f`]
    /// for BC6H.
    #[must_use]
    pub const fn full_pixel_format(self) -> PixelFormat {
        match self {
            Self::Bc1Rgb | Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => PixelFormat::Rgba8,
            Self::Bc4Unorm | Self::Bc4Snorm => PixelFormat::R16,
            Self::Bc5Unorm | Self::Bc5Snorm => PixelFormat::Rg16,
            Self::Bc6hUfloat | Self::Bc6hSfloat => PixelFormat::Rgba16f,
        }
    }

    /// Whether blocks of this format decode to `pixels`: whether
    /// [`Decoder::decode`](crate::Decoder::decode) takes the pair.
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

    /// Every pixel format blocks of this format decode to.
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

    /// The channels a block holds: 1 for BC4, 2 for BC5, 3 for BC1 without
    /// alpha and BC6H, and 4 for the others.
    #[must_use]
    pub const fn channels(self) -> u8 {
        match self {
            Self::Bc4Unorm | Self::Bc4Snorm => 1,
            Self::Bc5Unorm | Self::Bc5Snorm => 2,
            Self::Bc1Rgb | Self::Bc6hUfloat | Self::Bc6hSfloat => 3,
            Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7 => 4,
        }
    }

    /// Whether a block holds alpha: BC1 with alpha, BC2, BC3 and BC7.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::Bc1Rgba | Self::Bc2 | Self::Bc3 | Self::Bc7)
    }

    /// Whether a block's values are signed: BC4 and BC5 SNORM, and signed
    /// BC6H.
    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::Bc4Snorm | Self::Bc5Snorm | Self::Bc6hSfloat)
    }

    /// Whether a block's values are floats: BC6H's.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Bc6hUfloat | Self::Bc6hSfloat)
    }
}
