//! The sizes of an image to encode and of its blocks, checked before a
//! pixel is read.

use crate::decode::size::Sizes;
use crate::encode::Metric;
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
    /// The blocks that the image `pixels` has.
    fn image(pixels: &Pixels<'_>) -> Result<Self, Error> {
        let too_large = sizes(pixels).too_large();
        let across = usize::try_from(pixels.width).or(Err(too_large))?;
        let down = usize::try_from(pixels.height).or(Err(too_large))?;
        let (across, down) = (across.div_ceil(4), down.div_ceil(4));
        let count = across.checked_mul(down).ok_or(too_large)?;
        Ok(Self { across, count })
    }

    /// The blocks of `format` that the image `pixels` has, where `blocks`
    /// is of their length.
    pub(crate) fn of(format: Format, pixels: &Pixels<'_>, blocks: &[u8]) -> Result<Self, Error> {
        let size = Self::image(pixels)?;
        sizes(pixels).blocks(format, blocks.len())?;
        Ok(size)
    }

    /// The blocks of a row, where the image `pixels`, whose size this is,
    /// has a stride no less than its rows and a buffer that holds them, of
    /// exactly their length where they are packed; none where it has no
    /// blocks.
    pub(crate) fn across(self, pixels: &Pixels<'_>) -> Result<Option<usize>, Error> {
        let found = pixels.data.len();
        if self.count == 0 {
            if pixels.packed && found != 0 {
                return Err(Error::Pixels { expected: 0, found });
            }
            return Ok(None);
        }
        sizes(pixels).data(found, pixels.packed)?;
        Ok(Some(self.across))
    }
}

/// The sizes of the image `pixels`, as a decode checks them too.
pub(crate) const fn sizes(pixels: &Pixels<'_>) -> Sizes {
    Sizes {
        pixels: pixels.format,
        width: pixels.width,
        height: pixels.height,
        stride: pixels.stride,
    }
}

/// Refuses pixels that `format` is not encoded from.
pub(crate) const fn readable(format: Format, pixels: &Pixels<'_>) -> Result<(), Error> {
    let pixels = pixels.format;
    if format.encodes_from(pixels) {
        Ok(())
    } else if format.has_encoder() {
        Err(Error::Source { format, pixels })
    } else {
        Err(Error::NoEncoder { format })
    }
}

/// Refuses a `metric` that counts nothing of blocks of `format`.
pub(crate) const fn counted(format: Format, metric: Metric) -> Result<(), Error> {
    if metric.counts(format) {
        Ok(())
    } else {
        Err(Error::Weights { format })
    }
}

/// A buffer of the length of the blocks of `format` that the image `pixels`
/// has, once nothing about the image is wrong: a width that is far too great
/// is an error then, and not an allocation.
#[cfg(feature = "std")]
pub(crate) fn buffer(format: Format, pixels: &Pixels<'_>) -> Result<std::vec::Vec<u8>, Error> {
    readable(format, pixels)?;
    room(format, pixels)
}

/// [`buffer`], where the caller has found that `format` is encoded from such
/// pixels.
#[cfg(feature = "std")]
pub(crate) fn room(format: Format, pixels: &Pixels<'_>) -> Result<std::vec::Vec<u8>, Error> {
    Size::image(pixels)?.across(pixels)?;
    Ok(std::vec![0; sizes(pixels).blocks_len(format)?])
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
