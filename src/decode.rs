//! Decoding an image: [`Decoder`] checks the sizes a caller gives and
//! hands the blocks to the fast decoder or to the reference.

pub(crate) mod walk;

use core::fmt;

use crate::error::Error;
#[cfg(test)]
pub(crate) use crate::level::every_level;
pub(crate) use crate::level::{Level, best, named};
use crate::pixels::PixelsMut;
use crate::{fast, reference};

/// A BC7 decoder: which code decodes, chosen once and used for any number
/// of images.
///
/// Every decoder gives the same pixels for the same blocks. A decode
/// starts no threads and allocates nothing, and decodes of separate rows
/// of blocks are independent, so a caller that wants threads can give
/// each a band of the image.
#[derive(Clone, Copy)]
pub struct Decoder {
    path: Path,
}

#[derive(Clone, Copy)]
enum Path {
    Reference,
    Fast(fearless_simd::Level),
}

impl Decoder {
    /// The fast decoder, with the best instruction set of the machine it
    /// runs on. Without the `std` feature it cannot ask the machine, and
    /// takes what the build's target has.
    #[must_use]
    pub fn new() -> Self {
        Self {
            path: Path::Fast(best()),
        }
    }

    /// The fast decoder held to `level`; none where the machine lacks it.
    /// [`Level::available`] gives the levels it has.
    ///
    /// A build whose target has a level already (one built for x86-64-v3
    /// has [`Level::Avx2`]) holds no code for a lesser one, and a decoder
    /// held to a lesser one there runs the target's.
    #[must_use]
    pub fn at(level: Level) -> Option<Self> {
        let path = Path::Fast(level.within(best())?);
        Some(Self { path })
    }

    /// The reference decoder: the specification's, a field at a time, and
    /// many times slower.
    #[must_use]
    pub fn reference() -> Self {
        Self {
            path: Path::Reference,
        }
    }

    /// The instruction set the decoder's vector code runs on. The
    /// reference decoder has none, and neither has the fast decoder on a
    /// machine with none of [`Level`]'s, where it runs the reference's
    /// code.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        let Path::Fast(token) = self.path else {
            return None;
        };
        named(token)
    }

    /// Decodes an image of `width` by `height` pixels from `blocks` into
    /// `out`.
    ///
    /// `blocks` holds the image's blocks in rows from the top, sixteen
    /// bytes each: one for every four pixels across and every four down,
    /// both rounded up. A block that reaches past the right or the bottom
    /// edge is cut to the image.
    ///
    /// # Errors
    ///
    /// An [`Error`] where `blocks` is not the image's size, `out`'s stride
    /// is less than a row of pixels, or `out` is too short; nothing has
    /// been written then.
    pub fn decode(
        &self,
        blocks: &[u8],
        width: u32,
        height: u32,
        out: PixelsMut<'_>,
    ) -> Result<(), Error> {
        let PixelsMut {
            data,
            stride,
            format,
        } = out;
        let too_large = Error::TooLarge { width, height };
        let (w, h) = (
            usize::try_from(width).map_err(|_| too_large)?,
            usize::try_from(height).map_err(|_| too_large)?,
        );
        let expected = w
            .div_ceil(4)
            .checked_mul(h.div_ceil(4))
            .and_then(|count| count.checked_mul(16))
            .ok_or(too_large)?;
        if blocks.len() != expected {
            return Err(Error::Blocks {
                width,
                height,
                expected,
                found: blocks.len(),
            });
        }
        if w == 0 || h == 0 {
            return Ok(());
        }
        let row = w.checked_mul(4).ok_or(too_large)?;
        if stride < row {
            return Err(Error::Stride { width, stride });
        }
        let expected = stride
            .checked_mul(h - 1)
            .and_then(|above| above.checked_add(row))
            .ok_or(too_large)?;
        if data.len() < expected {
            return Err(Error::Output {
                expected,
                found: data.len(),
            });
        }
        let (blocks, _) = blocks.as_chunks::<16>();
        match self.path {
            Path::Reference => reference::image(blocks, w, h, data, stride, format),
            Path::Fast(level) => fast::image(level, blocks, w, h, data, stride, format),
        }
        Ok(())
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut decoder = f.debug_struct("Decoder");
        match self.path {
            Path::Reference => decoder.field("reference", &true),
            Path::Fast(_) => decoder.field("level", &self.level()),
        };
        decoder.finish()
    }
}

/// Decodes an image of `width` by `height` pixels from `blocks` into `out`
/// with the fast decoder: [`Decoder::decode`] of [`Decoder::new`].
///
/// # Errors
///
/// As [`Decoder::decode`].
pub fn decode(blocks: &[u8], width: u32, height: u32, out: PixelsMut<'_>) -> Result<(), Error> {
    Decoder::new().decode(blocks, width, height, out)
}
