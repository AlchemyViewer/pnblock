//! A caller's pixels: [`Pixels`], which an encode reads, and [`PixelsMut`],
//! which a decode writes, each a run of bytes with a stride.

/// The order of a pixel's four bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Red, green, blue, alpha.
    Rgba8,
    /// Blue, green, red, alpha.
    Bgra8,
}

/// A caller's buffer for an image's pixels, four bytes each, in rows from
/// the top.
///
/// Each row begins `stride` bytes after the one before, which is at least
/// four bytes for each pixel of the image's width. A decode writes the
/// image's pixels and nothing else: the bytes between the end of a row's
/// pixels and the next row are left as they were, and the last row need
/// not run on to a whole stride.
#[derive(Debug)]
pub struct PixelsMut<'a> {
    pub(crate) data: &'a mut [u8],
    pub(crate) stride: usize,
    pub(crate) format: PixelFormat,
}

impl<'a> PixelsMut<'a> {
    /// The buffer `data` with rows `stride` bytes apart, to hold pixels in
    /// `format`'s order. A decode checks its size against the image.
    #[must_use]
    pub fn new(data: &'a mut [u8], stride: usize, format: PixelFormat) -> Self {
        Self {
            data,
            stride,
            format,
        }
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
#[derive(Clone, Copy, Debug)]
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
