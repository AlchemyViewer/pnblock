//! A caller's pixels: [`Pixels`], which an encode reads, and [`PixelsMut`],
//! which a decode writes, each a run of bytes with a stride.

use core::fmt;

/// How a decode writes a pixel: its channels, in order, and the bytes
/// each takes. Values wider than a byte are little-endian, and no
/// alignment is asked of the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Red, green, blue, alpha: a byte each.
    Rgba8,
    /// Blue, green, red, alpha: a byte each.
    Bgra8,
    /// Red: a byte, unsigned, or two's complement for a signed format.
    R8,
    /// Red, green: a byte each, as [`PixelFormat::R8`].
    Rg8,
    /// Red: two bytes, unsigned, or two's complement for a signed format.
    R16,
    /// Red, green: two bytes each, as [`PixelFormat::R16`].
    Rg16,
    /// Red, green, blue, alpha: a half float each, two bytes.
    Rgba16f,
    /// Red, green, blue, alpha: a float each, four bytes.
    Rgba32f,
    /// Red: a float, four bytes.
    R32f,
    /// Red, green: a float each, four bytes.
    Rg32f,
}

impl PixelFormat {
    /// The bytes a pixel takes: 1 to 16.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::R8 => 1,
            Self::Rg8 | Self::R16 => 2,
            Self::Rgba8 | Self::Bgra8 | Self::Rg16 | Self::R32f => 4,
            Self::Rgba16f | Self::Rg32f => 8,
            Self::Rgba32f => 16,
        }
    }

    /// The channels a pixel holds: 1 to 4.
    #[must_use]
    pub const fn channels(self) -> u8 {
        match self {
            Self::R8 | Self::R16 | Self::R32f => 1,
            Self::Rg8 | Self::Rg16 | Self::Rg32f => 2,
            Self::Rgba8 | Self::Bgra8 | Self::Rgba16f | Self::Rgba32f => 4,
        }
    }

    /// The bytes of a row of `width` pixels: the least stride a decode
    /// takes. None where that is more than a `usize` holds.
    #[must_use]
    pub fn row_bytes(self, width: u32) -> Option<usize> {
        usize::try_from(width)
            .ok()?
            .checked_mul(self.bytes_per_pixel())
    }

    /// The bytes of a buffer for an image of `width` by `height` pixels
    /// whose rows are `stride` bytes apart, a stride of at least
    /// [`row_bytes`](Self::row_bytes): the last row takes only its
    /// pixels, as a decode checks. None where that is more than a `usize`
    /// holds.
    #[must_use]
    pub fn len(self, width: u32, height: u32, stride: usize) -> Option<usize> {
        let row = self.row_bytes(width)?;
        if row == 0 || height == 0 {
            return Some(0);
        }
        let above = usize::try_from(height - 1).ok()?;
        stride.checked_mul(above)?.checked_add(row)
    }
}

/// A caller's buffer for an image's pixels, in rows from the top, each
/// pixel the bytes its [`PixelFormat`] gives.
///
/// Each row begins `stride` bytes after the one before, which is at least
/// a pixel's bytes for each pixel of the image's width. A decode writes
/// the image's pixels and nothing else: the bytes between the end of a
/// row's pixels and the next row are left as they were, and the last row
/// need not run on to a whole stride.
pub struct PixelsMut<'a> {
    pub(crate) data: &'a mut [u8],
    pub(crate) stride: usize,
    pub(crate) format: PixelFormat,
}

impl<'a> PixelsMut<'a> {
    /// The buffer `data` with rows `stride` bytes apart, to hold pixels as
    /// `format` lays them out. A decode checks its size against the image.
    #[must_use]
    pub fn new(data: &'a mut [u8], stride: usize, format: PixelFormat) -> Self {
        Self {
            data,
            stride,
            format,
        }
    }
}

// The buffer prints as its length: its bytes would run to hundreds of
// thousands of characters for an image of 256 by 256.
impl fmt::Debug for PixelsMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PixelsMut")
            .field("stride", &self.stride)
            .field("format", &self.format)
            .field("len", &self.data.len())
            .finish()
    }
}

/// The bytes of one pixel of an image to encode.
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
    /// The bytes a pixel takes.
    pub(crate) const fn bytes(self) -> usize {
        match self {
            Self::Rgba | Self::Bgra => 4,
            Self::Rgb => 3,
        }
    }
}

/// An image to encode: a caller's pixels, a byte a channel, in rows from
/// the top.
///
/// Each row begins `stride` bytes after the one before, which is at least
/// the bytes of a row of pixels. An encode reads the image's pixels and
/// nothing else: what lies between the end of a row's pixels and the next
/// row is never looked at, and the last row need not run on to a whole
/// stride. The width and the height may be anything, and the blocks at the
/// right and the bottom edge of an image that is not whole blocks are
/// fitted to the pixels the image has.
#[derive(Clone, Copy)]
pub struct Pixels<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: usize,
    pub(crate) order: Order,
}

impl<'a> Pixels<'a> {
    /// An image of `width` by `height` pixels in `data`, four bytes a
    /// pixel: red, green, blue, alpha. An encode checks the buffer's size.
    #[must_use]
    pub const fn rgba8(data: &'a [u8], width: u32, height: u32, stride: usize) -> Self {
        Self::new(data, width, height, stride, Order::Rgba)
    }

    /// An image of `width` by `height` pixels in `data`, four bytes a
    /// pixel: blue, green, red, alpha. An encode checks the buffer's size.
    #[must_use]
    pub const fn bgra8(data: &'a [u8], width: u32, height: u32, stride: usize) -> Self {
        Self::new(data, width, height, stride, Order::Bgra)
    }

    /// An image of `width` by `height` pixels in `data`, three bytes a
    /// pixel: red, green, blue. Every pixel is opaque, as though its alpha
    /// were 255. An encode checks the buffer's size.
    #[must_use]
    pub const fn rgb8(data: &'a [u8], width: u32, height: u32, stride: usize) -> Self {
        Self::new(data, width, height, stride, Order::Rgb)
    }

    const fn new(data: &'a [u8], width: u32, height: u32, stride: usize, order: Order) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            order,
        }
    }

    /// The image's width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The image's height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }
}

// The buffer prints as its length, as `PixelsMut`'s does.
impl fmt::Debug for Pixels<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pixels")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("order", &self.order)
            .field("len", &self.data.len())
            .finish()
    }
}
