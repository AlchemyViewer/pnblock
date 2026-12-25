//! Why a decode or an encode was refused: [`Error`]. Neither blocks nor
//! pixels are ever at fault, since any block's bytes decode to something
//! and any pixels encode to something. What can be wrong is the sizes of
//! what a caller passes, a pixel format asked of blocks that do not decode
//! to it, pixels given to an encoder that does not read their format, and
//! weights that count nothing.

use crate::format::Format;
use crate::pixels::PixelFormat;

/// Why a decode or an encode was refused.
///
/// The blocks and pixels themselves are never at fault: any bytes decode
/// to something, and any pixels encode to something. What can go wrong is
/// a size that doesn't fit, a pixel format the blocks don't decode to,
/// pixels the encoder can't read, or weights that count nothing.
///
/// Later releases may add variants, and fields to a variant, so a `match`
/// needs a wildcard arm, and a variant's pattern needs `..`:
///
/// ```
/// use pnblock::{Error, Format, PixelFormat, PixelsMut};
///
/// let blocks = [0u8; 16];
/// let mut pixels = [0u8; 4 * 4 * 4];
/// // A stride of 8 bytes is less than a row of 4 RGBA8 pixels.
/// let out = PixelsMut::new(&mut pixels, 4, 4, 8, PixelFormat::Rgba8);
/// match pnblock::decode(Format::Bc7, &blocks, out) {
///     Err(Error::Stride { stride, row, .. }) => assert_eq!((stride, row), (8, 16)),
///     other => panic!("{other:?}"),
/// }
/// ```
// `Copy` is a promise once published: every variant, now and later, has
// `Copy` fields only, which suits a crate that never allocates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The blocks are the wrong length for the image.
    ///
    /// An image takes [`Format::block_bytes`] for every block's width of
    /// pixels across and every block's height down
    /// ([`Format::block_size`]), both rounded up, as
    /// [`Format::blocks_len`] gives it.
    #[error("an image of {width} by {height} takes {expected} bytes of blocks, not {found}")]
    #[non_exhaustive]
    Blocks {
        /// The image's width in pixels.
        width: u32,
        /// The image's height in pixels.
        height: u32,
        /// The length of blocks the image takes, in bytes.
        expected: usize,
        /// The length given, in bytes.
        found: usize,
    },
    /// The stride is shorter than a row of the image's pixels.
    #[error("a stride of {stride} bytes is less than a row of {width} pixels, which takes {row}")]
    #[non_exhaustive]
    Stride {
        /// The image's width in pixels.
        width: u32,
        /// The stride given, in bytes.
        stride: usize,
        /// The length of a row of the image's pixels, in bytes: the least
        /// stride there can be ([`PixelFormat::row_bytes`]).
        row: usize,
    },
    /// The pixels' buffer is too short for the image's rows at its stride: the
    /// pixels to encode, or the buffer a decode writes to. Or the pixels to
    /// encode are packed ([`Pixels::packed`](crate::Pixels::packed)), and the
    /// buffer isn't exactly their length.
    ///
    /// The last row doesn't need to fill a whole stride
    /// ([`PixelFormat::len`]).
    #[error("the pixels take {expected} bytes, and {found} were given")]
    #[non_exhaustive]
    Pixels {
        /// The length the pixels take, in bytes.
        expected: usize,
        /// The length given, in bytes.
        found: usize,
    },
    /// The row of blocks above a band is the wrong length.
    ///
    /// For [`Job::below`](crate::bc7::Job::below), the row above must be
    /// empty, or one row of the band's blocks, as long as
    /// [`Format::blocks_len`] gives for the band's width and one row of
    /// pixels.
    #[error("a row of blocks above a band {width} pixels wide takes {expected} bytes, not {found}")]
    #[non_exhaustive]
    Above {
        /// The band's width in pixels.
        width: u32,
        /// The length of a row of the band's blocks, in bytes.
        expected: usize,
        /// The length given, in bytes.
        found: usize,
    },
    /// There isn't exactly one choice for each of the image's blocks
    /// ([`Job::choices`](crate::bc7::Job::choices)).
    #[error("the image has {expected} blocks, and {found} choices were given")]
    #[non_exhaustive]
    Choices {
        /// The number of blocks in the image.
        expected: usize,
        /// The number of choices given.
        found: usize,
    },
    /// Blocks of this format don't decode to the pixel format asked for.
    #[error("{format:?} blocks do not decode to {pixels:?} pixels")]
    #[non_exhaustive]
    Format {
        /// The blocks' format.
        format: Format,
        /// The pixel format asked for.
        pixels: PixelFormat,
    },
    /// pnblock doesn't encode this format, from any pixels.
    #[error("pnblock has no encoder for {format:?} blocks")]
    #[non_exhaustive]
    NoEncoder {
        /// The format asked for.
        format: Format,
    },
    /// The encoder for this format can't read pixels of this pixel format
    /// ([`Format::encodes_from`]).
    #[error("{format:?} blocks are not encoded from {pixels:?} pixels")]
    #[non_exhaustive]
    Source {
        /// The blocks' format.
        format: Format,
        /// The pixels' format.
        pixels: PixelFormat,
    },
    /// The metric's weights count no channel the blocks hold
    /// ([`Metric::Weights`](crate::Metric::Weights)): all four are 0 or, for
    /// BC1, those of red, green and blue are.
    #[error("weights of 0 on every channel that {format:?} blocks hold count no error")]
    #[non_exhaustive]
    Weights {
        /// The blocks' format.
        format: Format,
    },
    /// The image is larger, in bytes, than this platform can address.
    #[error("an image of {width} by {height} is more than this platform can address")]
    #[non_exhaustive]
    TooLarge {
        /// The image's width in pixels.
        width: u32,
        /// The image's height in pixels.
        height: u32,
    },
}
