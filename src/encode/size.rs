//! The sizes of an image to encode and of its blocks, checked before a
//! pixel is read.

use crate::error::Error;
use crate::format::Format;
use crate::pixels::Pixels;

/// How many blocks an image has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Size {
    /// The blocks of a row.
    across: usize,
    /// The blocks in all.
    pub(crate) count: usize,
}

impl Size {
    /// The blocks of `format` that the image `pixels` has, where `blocks`
    /// is of their length.
    pub(crate) fn of(format: Format, pixels: &Pixels<'_>, blocks: &[u8]) -> Result<Self, Error> {
        let (width, height) = (pixels.width, pixels.height);
        let too_large = Error::TooLarge { width, height };
        let across = usize::try_from(width).map_err(|_| too_large)?.div_ceil(4);
        let down = usize::try_from(height).map_err(|_| too_large)?.div_ceil(4);
        let count = across.checked_mul(down).ok_or(too_large)?;
        let expected = count.checked_mul(format.block_bytes()).ok_or(too_large)?;
        if blocks.len() != expected {
            return Err(Error::Blocks {
                width,
                height,
                expected,
                found: blocks.len(),
            });
        }
        Ok(Self { across, count })
    }

    /// The blocks of a row, where the image `pixels`, whose size this is,
    /// has a stride no less than its rows and a buffer that holds them;
    /// none where it has no blocks.
    pub(crate) fn across(self, pixels: &Pixels<'_>) -> Result<Option<usize>, Error> {
        if self.count == 0 {
            return Ok(None);
        }
        let (width, height) = (pixels.width, pixels.height);
        let too_large = Error::TooLarge { width, height };
        let row = pixels.format.row_bytes(width).ok_or(too_large)?;
        if pixels.stride < row {
            return Err(Error::Stride {
                width,
                stride: pixels.stride,
                row,
            });
        }
        let expected = pixels
            .format
            .len(width, height, pixels.stride)
            .ok_or(too_large)?;
        if pixels.data.len() < expected {
            return Err(Error::Pixels {
                expected,
                found: pixels.data.len(),
            });
        }
        Ok(Some(self.across))
    }
}

/// The row of blocks `above` a band of the image `pixels`, `BYTES` to a
/// block, where it is a whole row; or none of them where it is empty.
pub(crate) fn row_above<'a, const BYTES: usize>(
    pixels: &Pixels<'_>,
    above: &'a [u8],
) -> Result<&'a [[u8; BYTES]], Error> {
    let width = pixels.width;
    let row = usize::try_from(width.div_ceil(4))
        .ok()
        .and_then(|across| across.checked_mul(BYTES))
        .ok_or(Error::TooLarge {
            width,
            height: pixels.height,
        })?;
    if !above.is_empty() && above.len() != row {
        return Err(Error::Above {
            width,
            expected: row,
            found: above.len(),
        });
    }
    let (above, _) = above.as_chunks::<BYTES>();
    Ok(above)
}
