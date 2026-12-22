//! The pixels BC7's encoder reads, RGBA8, BGRA8 and RGB8, and the order of
//! their bytes.

use crate::error::Error;
use crate::format::Format;
use crate::pixels::{PixelFormat, Pixels};

/// The order of the bytes of one pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// Red, green, blue, alpha.
    Rgba,
    /// Blue, green, red, alpha.
    Bgra,
    /// Red, green, blue, and an alpha of 255 understood.
    Rgb,
}

impl Order {
    /// The order of the bytes of `pixels`, whose format the caller has
    /// checked ([`readable`]). Any other is given RGBA's only for a value
    /// to hold.
    #[inline(always)]
    pub(crate) const fn of(pixels: &Pixels<'_>) -> Self {
        match pixels.format {
            PixelFormat::Bgra8 => Self::Bgra,
            PixelFormat::Rgb8 => Self::Rgb,
            _ => Self::Rgba,
        }
    }
}

/// Refuses pixels the encoder does not read: any but RGBA8, BGRA8 and
/// RGB8.
pub(crate) fn readable(pixels: &Pixels<'_>) -> Result<(), Error> {
    match pixels.format {
        PixelFormat::Rgba8 | PixelFormat::Bgra8 | PixelFormat::Rgb8 => Ok(()),
        pixels => Err(Error::Source {
            format: Format::Bc7,
            pixels,
        }),
    }
}
