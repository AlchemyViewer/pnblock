//! The sizes a caller gives of an image and its buffers, and the errors
//! where they do not fit each other: what a decode and an encode both check
//! before a pixel is read or written.

use crate::error::Error;
use crate::format::Format;
use crate::pixels::PixelFormat;

/// An image's sizes, as a caller gives them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sizes {
    /// How its pixels are laid out.
    pub(crate) pixels: PixelFormat,
    /// The pixels across.
    pub(crate) width: u32,
    /// The rows of them.
    pub(crate) height: u32,
    /// The bytes from one row to the next.
    pub(crate) stride: usize,
}

impl Sizes {
    /// The error where the image is larger than the platform can address.
    pub(crate) const fn too_large(self) -> Error {
        Error::TooLarge {
            width: self.width,
            height: self.height,
        }
    }

    /// The length of the image's blocks in `format`, as
    /// [`Format::blocks_len`] gives it, by which a caller sizes its buffer.
    pub(crate) fn blocks_len(self, format: Format) -> Result<usize, Error> {
        format
            .blocks_len(self.width, self.height)
            .ok_or(self.too_large())
    }

    /// Refuses `found` bytes as the image's blocks in `format` where they
    /// are not of the blocks' length.
    pub(crate) fn blocks(self, format: Format, found: usize) -> Result<(), Error> {
        let expected = self.blocks_len(format)?;
        if found == expected {
            return Ok(());
        }
        Err(Error::Blocks {
            width: self.width,
            height: self.height,
            expected,
            found,
        })
    }

    /// The length of a row of the image's pixels, which its stride is no
    /// less than.
    pub(crate) fn row(self) -> Result<usize, Error> {
        let (width, stride) = (self.width, self.stride);
        let row = self.pixels.row_bytes(width).ok_or(self.too_large())?;
        if stride < row {
            return Err(Error::Stride { width, stride, row });
        }
        Ok(row)
    }

    /// Refuses a stride shorter than a row, and `found` bytes where the
    /// image's pixels do not fit in them or, `packed`, do not fill them. The
    /// length is [`PixelFormat::len`]'s, by which a caller sizes its buffer.
    pub(crate) fn data(self, found: usize, packed: bool) -> Result<(), Error> {
        self.row()?;
        let expected = self
            .pixels
            .len(self.width, self.height, self.stride)
            .ok_or(self.too_large())?;
        if found < expected || (packed && found != expected) {
            return Err(Error::Pixels { expected, found });
        }
        Ok(())
    }
}
