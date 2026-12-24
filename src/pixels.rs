//! A caller's pixels: [`Pixels`], which an encode reads, and [`PixelsMut`],
//! which a decode writes, each an image's size and a run of bytes with a
//! stride.

use core::fmt;

/// How a pixel's bytes are laid out: its channels, in order, and the size
/// of each.
///
/// Values wider than a byte are little-endian, and buffers need no
/// particular alignment. A decode writes the pixel formats its block format
/// decodes to ([`Format::pixel_formats`](crate::Format::pixel_formats)), and
/// an encode reads those its block format is encoded from
/// ([`Format::encodes_from`](crate::Format::encodes_from)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Red, green, blue, alpha: a byte each.
    Rgba8,
    /// Blue, green, red, alpha: a byte each.
    Bgra8,
    /// Red, green, blue: a byte each.
    ///
    /// An encode reads every pixel as opaque, as though its alpha were
    /// 255. No block format decodes to it.
    Rgb8,
    /// Red: a byte, unsigned, or two's complement for a signed format.
    R8,
    /// Red, green: a byte each, unsigned or signed as for
    /// [`PixelFormat::R8`].
    Rg8,
    /// Red: two bytes, unsigned, or two's complement for a signed format.
    R16,
    /// Red, green: two bytes each, unsigned or signed as for
    /// [`PixelFormat::R16`].
    Rg16,
    /// Red, green, blue, alpha: a two-byte half float each.
    Rgba16f,
    /// Red, green, blue, alpha: a four-byte float each.
    Rgba32f,
    /// Red: a four-byte float.
    R32f,
    /// Red, green: a four-byte float each.
    Rg32f,
}

impl PixelFormat {
    /// Returns the size of a pixel in bytes, from 1 to 16.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::R8 => 1,
            Self::Rg8 | Self::R16 => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 | Self::Bgra8 | Self::Rg16 | Self::R32f => 4,
            Self::Rgba16f | Self::Rg32f => 8,
            Self::Rgba32f => 16,
        }
    }

    /// Returns the number of channels in a pixel, from 1 to 4.
    #[must_use]
    pub const fn channels(self) -> u8 {
        match self {
            Self::R8 | Self::R16 | Self::R32f => 1,
            Self::Rg8 | Self::Rg16 | Self::Rg32f => 2,
            Self::Rgb8 => 3,
            Self::Rgba8 | Self::Bgra8 | Self::Rgba16f | Self::Rgba32f => 4,
        }
    }

    /// Returns the length of a row of `width` pixels, in bytes.
    ///
    /// This is the smallest stride a decode or an encode accepts. Returns
    /// `None` if the length doesn't fit in a `usize`.
    #[must_use]
    pub fn row_bytes(self, width: u32) -> Option<usize> {
        usize::try_from(width)
            .ok()?
            .checked_mul(self.bytes_per_pixel())
    }

    /// Returns the length of a buffer for a `width` by `height` image.
    ///
    /// The image's rows are `stride` bytes apart.
    ///
    /// `stride` is at least [`row_bytes`](Self::row_bytes). The last row
    /// needs room only for its own pixels, as a decode and an encode
    /// check. Returns `None` if the length doesn't fit in a `usize`.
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

/// Where each row of an image starts in its buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rows {
    /// The bytes from one row to the next.
    pub(crate) stride: usize,
    /// How many there are.
    pub(crate) height: usize,
    /// Whether the image's last row is the buffer's first.
    pub(crate) flipped: bool,
}

impl Rows {
    /// Rows from the image's top, `stride` bytes apart: however many, as it is
    /// only from the last that they are counted.
    #[cfg(any(feature = "encode", test))]
    pub(crate) const fn upright(stride: usize) -> Self {
        Self {
            stride,
            height: 0,
            flipped: false,
        }
    }

    /// Where the row `y` down from the image's top starts, in an image whose
    /// sizes are checked.
    #[inline(always)]
    pub(crate) const fn start(self, y: usize) -> usize {
        let row = if self.flipped { self.height - 1 - y } else { y };
        row * self.stride
    }

    /// Where the first in the buffer of the `count` rows from the row `top`
    /// starts.
    #[inline(always)]
    pub(crate) const fn band(self, top: usize, count: usize) -> usize {
        let row = if self.flipped {
            self.height - top - count
        } else {
            top
        };
        row * self.stride
    }
}

/// A buffer for a decode to write an image into.
///
/// The image is stored in rows from the top, or from the bottom with
/// [`PixelsMut::flipped`], with each pixel laid out as its [`PixelFormat`]
/// says. Each row starts `stride` bytes after the one before, and the stride
/// is at least the length of a row of pixels.
///
/// A decode writes the image's pixels and nothing else. Any bytes between
/// the end of one row's pixels and the start of the next are left as they
/// were, and the last row doesn't need to fill a whole stride.
pub struct PixelsMut<'a> {
    pub(crate) data: &'a mut [u8],
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: usize,
    pub(crate) format: PixelFormat,
    pub(crate) flipped: bool,
}

impl<'a> PixelsMut<'a> {
    /// Wraps `data` as a `width` by `height` image, laid out as `format`.
    ///
    /// Its rows are `stride` bytes apart.
    ///
    /// A decode checks the buffer's size against the image.
    #[must_use]
    pub fn new(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        stride: usize,
        format: PixelFormat,
    ) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            format,
            flipped: false,
        }
    }

    /// Returns this buffer with the image's rows the other way up: its last
    /// row first, as OpenGL has a texture's. Flipping it again undoes it.
    ///
    /// A decode writes each row once, in its place, and reads none back, so
    /// the buffer may be mapped GPU memory here too.
    ///
    /// ```
    /// use pnblock::{Format, PixelFormat, PixelsMut};
    ///
    /// // Two blocks, one above the other: red over blue.
    /// let blocks = [[0x00, 0xF8, 0, 0, 0, 0, 0, 0], [0x1F, 0, 0, 0, 0, 0, 0, 0]];
    /// let mut rgba = [0; 4 * 8 * 4];
    /// let out = PixelsMut::new(&mut rgba, 4, 8, 4 * 4, PixelFormat::Rgba8);
    /// pnblock::decode(Format::Bc1Rgb, blocks.as_flattened(), out.flipped())?;
    /// assert_eq!(rgba[..4], [0, 0, 255, 255]);
    /// assert_eq!(rgba[4 * 4 * 7..][..4], [255, 0, 0, 255]);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[must_use]
    pub fn flipped(self) -> Self {
        Self {
            flipped: !self.flipped,
            ..self
        }
    }
}

// The buffer prints as its length: its bytes would run to hundreds of
// thousands of characters for an image of 256 by 256.
impl fmt::Debug for PixelsMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PixelsMut")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("format", &self.format)
            .field("flipped", &self.flipped)
            .field("len", &self.data.len())
            .finish()
    }
}

/// An image to encode.
///
/// The image is stored in rows from the top, or from the bottom with
/// [`Pixels::flipped`], with each pixel laid out as its [`PixelFormat`] says.
/// Each row starts `stride` bytes after the one before, and the stride is at
/// least the length of a row of pixels.
///
/// An encode reads the image's pixels and nothing else. Bytes between the
/// end of one row's pixels and the start of the next are never looked at,
/// and the last row doesn't need to fill a whole stride. The image can be
/// any width and height: where it isn't a whole number of blocks, the
/// blocks at the right and bottom edges are fitted to the pixels there
/// are.
///
/// [`Format::encodes_from`](crate::Format::encodes_from) says which pixel
/// formats each block format is encoded from. An encode rejects any other
/// with [`Error::Source`](crate::Error::Source).
///
/// [`Pixels::packed`] wraps rows with nothing between them, and
/// [`Pixels::new`] rows a stride apart, as do [`Pixels::rgba8`],
/// [`Pixels::bgra8`] and [`Pixels::rgb8`].
#[cfg(feature = "encode")]
#[derive(Clone, Copy)]
pub struct Pixels<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride: usize,
    pub(crate) format: PixelFormat,
    /// Whether the buffer must be the image's length exactly
    /// ([`Pixels::packed`]).
    pub(crate) packed: bool,
    /// Whether the image's last row is the buffer's first
    /// ([`Pixels::flipped`]).
    pub(crate) flipped: bool,
}

#[cfg(feature = "encode")]
impl<'a> Pixels<'a> {
    /// Wraps `data` as a `width` by `height` image, laid out as `format`.
    ///
    /// Its rows are `stride` bytes apart.
    ///
    /// An encode checks that it can read `format`, and checks the buffer's
    /// size.
    #[must_use]
    pub const fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
        format: PixelFormat,
    ) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            format,
            packed: false,
            flipped: false,
        }
    }

    /// Wraps `data` as a `width` by `height` image whose rows are packed.
    ///
    /// Each row starts right after the one before, and the pixels are laid out
    /// as `format`.
    ///
    /// `data` must be exactly the image's length, and an encode returns
    /// [`Error::Pixels`](crate::Error::Pixels) if it's longer or shorter. So
    /// an image given the wrong pixel format is caught, where
    /// [`Pixels::new`] allows a buffer longer than its image.
    ///
    /// Values wider than a byte are little-endian.
    ///
    /// ```
    /// use pnblock::{Effort, Error, Format, PixelFormat, Pixels};
    ///
    /// // 8×8 pixels of RGBA8, said to be of one byte each.
    /// let rgba = [90u8, 160, 220, 255].repeat(8 * 8);
    /// let wrong = Pixels::packed(&rgba, 8, 8, PixelFormat::R8);
    /// let mut blocks = [0; 4 * 8];
    /// let result = pnblock::encode(Format::Bc4Unorm, Effort::Fast, wrong, &mut blocks);
    /// assert!(matches!(result, Err(Error::Pixels { .. })));
    /// ```
    #[must_use]
    pub fn packed(data: &'a [u8], width: u32, height: u32, format: PixelFormat) -> Self {
        // A row too long to address is refused by the encode, which works
        // its length out again.
        let stride = format.row_bytes(width).unwrap_or(usize::MAX);
        Self {
            packed: true,
            ..Self::new(data, width, height, stride, format)
        }
    }

    /// Wraps `data` as a `width` by `height` RGBA8 image with rows `stride`
    /// bytes apart.
    ///
    /// Each pixel is four bytes: red, green, blue, alpha. An encode checks
    /// the buffer's size.
    #[must_use]
    pub const fn rgba8(data: &'a [u8], width: u32, height: u32, stride: usize) -> Self {
        Self::new(data, width, height, stride, PixelFormat::Rgba8)
    }

    /// Wraps `data` as a `width` by `height` BGRA8 image with rows `stride`
    /// bytes apart.
    ///
    /// Each pixel is four bytes: blue, green, red, alpha. An encode checks
    /// the buffer's size.
    #[must_use]
    pub const fn bgra8(data: &'a [u8], width: u32, height: u32, stride: usize) -> Self {
        Self::new(data, width, height, stride, PixelFormat::Bgra8)
    }

    /// Wraps `data` as a `width` by `height` RGB8 image with rows `stride`
    /// bytes apart.
    ///
    /// Each pixel is three bytes: red, green, blue. Every pixel is opaque,
    /// as though its alpha were 255. An encode checks the buffer's size.
    #[must_use]
    pub const fn rgb8(data: &'a [u8], width: u32, height: u32, stride: usize) -> Self {
        Self::new(data, width, height, stride, PixelFormat::Rgb8)
    }

    /// Returns this image with its rows the other way up: the buffer's last row
    /// is its first, as in a texture read back from OpenGL. Flipping it again
    /// undoes it.
    ///
    /// The blocks are those of the image so turned, copied nowhere.
    ///
    /// ```
    /// use pnblock::{Effort, Format, PixelFormat, Pixels};
    ///
    /// // Two rows of blocks, dark over light, and the same with the light first.
    /// let upright = [[20u8; 16], [200; 16]];
    /// let turned = [upright[1], upright[0]];
    /// let upright = Pixels::packed(upright.as_flattened(), 4, 8, PixelFormat::R8);
    /// let turned = Pixels::packed(turned.as_flattened(), 4, 8, PixelFormat::R8);
    /// let (mut want, mut got) = ([0; 2 * 8], [0; 2 * 8]);
    /// pnblock::encode(Format::Bc4Unorm, Effort::Fast, upright, &mut want)?;
    /// pnblock::encode(Format::Bc4Unorm, Effort::Fast, turned.flipped(), &mut got)?;
    /// assert_eq!(got, want);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[must_use]
    pub const fn flipped(mut self) -> Self {
        self.flipped = !self.flipped;
        self
    }

    /// Its rows, in the buffer.
    #[inline(always)]
    const fn rows(&self) -> Rows {
        Rows {
            stride: self.stride,
            height: self.height as usize,
            flipped: self.flipped,
        }
    }

    /// Where the row `y` down from the image's top starts in the buffer, in an
    /// image whose sizes are checked.
    #[inline(always)]
    pub(crate) const fn start(&self, y: usize) -> usize {
        self.rows().start(y)
    }

    /// The `count` rows from the row `top`, which the image has, as an image
    /// of their own.
    #[inline(always)]
    pub(crate) fn band(&self, top: usize, count: usize) -> Self {
        Self {
            data: &self.data[self.rows().band(top, count)..],
            height: count as u32,
            ..*self
        }
    }

    /// The pixels of the row of blocks `row`, which the image has: four rows,
    /// or as many as are left.
    pub(crate) fn block_row(&self, row: usize) -> Self {
        let top = 4 * row;
        self.band(top, (self.height as usize - top).min(4))
    }

    /// Returns the image's width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the image's height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }
}

// The buffer prints as its length, as `PixelsMut`'s does.
#[cfg(feature = "encode")]
impl fmt::Debug for Pixels<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pixels")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("format", &self.format)
            .field("flipped", &self.flipped)
            .field("len", &self.data.len())
            .finish()
    }
}
