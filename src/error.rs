//! Why a decode or an encode was refused: [`Error`]. Neither blocks nor
//! pixels are ever at fault, since any block's bytes decode to something
//! and any pixels encode to something. What can be wrong is the sizes of
//! what a caller passes, a pixel format asked of blocks that do not decode
//! to it, and pixels given to an encoder that does not read their format.

use crate::format::Format;
use crate::pixels::PixelFormat;

/// Why a decode or an encode was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The blocks are not the image's: a block's bytes
    /// ([`Format::block_bytes`]) for each block's width of pixels across
    /// and each block's height down ([`Format::block_size`]), both rounded
    /// up, as [`Format::blocks_len`] gives them.
    #[error("an image of {width} by {height} takes {expected} bytes of blocks, not {found}")]
    Blocks {
        /// The image's width in pixels.
        width: u32,
        /// The image's height in pixels.
        height: u32,
        /// The bytes of blocks the image takes.
        expected: usize,
        /// The bytes given.
        found: usize,
    },
    /// The stride is less than a row of the image's pixels.
    #[error("a stride of {stride} bytes is less than a row of {width} pixels")]
    Stride {
        /// The image's width in pixels.
        width: u32,
        /// The stride given, in bytes.
        stride: usize,
    },
    /// The output is too short for the image's rows at its stride. The
    /// last row need not run on to a whole stride.
    #[error("the pixels take {expected} bytes of output, and {found} were given")]
    Output {
        /// The bytes of output the image takes.
        expected: usize,
        /// The bytes given.
        found: usize,
    },
    /// The pixels to encode are too short for the image's rows at its
    /// stride. The last row need not run on to a whole stride.
    #[error("the image takes {expected} bytes of pixels, and {found} were given")]
    Pixels {
        /// The bytes of pixels the image takes.
        expected: usize,
        /// The bytes given.
        found: usize,
    },
    /// The row of blocks above a band
    /// ([`Encoder::encode_below`](crate::bc7::Encoder::encode_below)) is
    /// neither empty nor a row of the band's blocks: a block's bytes for
    /// each four pixels across, rounded up.
    #[error("a row of blocks above a band {width} pixels wide takes {expected} bytes, not {found}")]
    Above {
        /// The band's width in pixels.
        width: u32,
        /// The bytes of a row of the band's blocks.
        expected: usize,
        /// The bytes given.
        found: usize,
    },
    /// The choices are not one for each of the image's blocks.
    #[error("the image has {expected} blocks, and {found} choices were given")]
    Choices {
        /// The blocks the image has.
        expected: usize,
        /// The choices given.
        found: usize,
    },
    /// Blocks of the format given do not decode to the pixel format asked
    /// for.
    #[error("{format:?} blocks do not decode to {pixels:?} pixels")]
    Format {
        /// The blocks' format.
        format: Format,
        /// The pixel format asked for.
        pixels: PixelFormat,
    },
    /// The encoder of the format given does not read pixels of the pixel
    /// format given.
    #[error("{format:?} blocks are not encoded from {pixels:?} pixels")]
    Source {
        /// The blocks' format.
        format: Format,
        /// The pixels' format.
        pixels: PixelFormat,
    },
    /// The image's size in bytes is more than this platform can address.
    #[error("an image of {width} by {height} is more than this platform can address")]
    TooLarge {
        /// The image's width in pixels.
        width: u32,
        /// The image's height in pixels.
        height: u32,
    },
}
