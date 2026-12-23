//! The pixels the colour formats are encoded from, RGBA8, BGRA8 and RGB8,
//! and the order of their bytes.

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
    /// checked ([`readable`](crate::encode::size::readable)). Any other is given RGBA's only for a value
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
