//! Why a decode or an encode was refused: [`Error`]. Neither blocks nor
//! pixels are ever at fault, since any sixteen bytes decode to something
//! and any pixels encode to something; only the sizes of what a caller
//! passes can be wrong.

/// Why a decode or an encode was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The blocks are not the image's: sixteen bytes for every four pixels
    /// across and every four down, both rounded up.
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
    /// The choices are not one for each of the image's blocks.
    #[error("the image has {expected} blocks, and {found} choices were given")]
    Choices {
        /// The blocks the image has.
        expected: usize,
        /// The choices given.
        found: usize,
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
