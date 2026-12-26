//! What the encoders of every format share: how much work one does
//! ([`Effort`]) and what it counts as error ([`Metric`]), the checks of an
//! image and its blocks ([`size`]), and an encode spread over a thread pool
//! ([`threads`]). Those of the colour formats share more ([`color`]), and
//! those of BC1 to BC6H have one kind of [`job`].
//!
//! What else a format reads, how it fits a block and what it reports are
//! its own.

pub(crate) mod color;
mod effort;
pub(crate) mod job;
mod metric;
pub(crate) mod plane;
pub(crate) mod size;
#[cfg(feature = "parallel")]
pub(crate) mod threads;

pub use effort::Effort;
pub(crate) use effort::{REFERENCE, no_reference};
pub use metric::Metric;

use crate::error::Error;
use crate::format::Format;
use crate::pixels::Pixels;
use crate::{bc6h, bc7, rgtc, s3tc};

/// Encodes the image `pixels` into `blocks` of `format`, at `effort`.
///
/// It is the counterpart of [`decode`](fn@crate::decode), and
/// [`encode_to_vec`] is the same into a new buffer. `blocks` must be exactly
/// [`Format::blocks_len`] bytes long: a block for each 4×4 tile of the image,
/// in rows from the top left. Where the width or height isn't a multiple of
/// 4, the blocks at the edges are fitted to the pixels there are.
///
/// [`Format::encodes_from`] says which pixels each format is encoded from:
/// floats for BC6H, and integers for the others.
/// BC4 holds one channel and takes red from a colour image, and BC5 two and
/// takes red and green. **To encode another channel**, such as the roughness
/// in the green of a packed map, use
/// [`rgtc::Settings::with_channel`](crate::rgtc::Settings::with_channel).
///
/// BC1 with alpha ([`Format::Bc1Rgba`]) makes a pixel transparent where its
/// alpha is under 128, and opaque elsewhere.
///
/// The blocks are those the format's own encoder writes at that effort with
/// its other settings at their defaults. Use that encoder for its settings,
/// for a report of how closely the blocks match, or to spread the work over
/// threads: [`bc7::Encoder`](crate::bc7::Encoder),
/// [`bc6h::Encoder`](crate::bc6h::Encoder),
/// [`rgtc::Encoder`](crate::rgtc::Encoder) for BC4 and BC5, or
/// [`s3tc::Encoder`](crate::s3tc::Encoder) for BC1, BC2 and BC3.
///
/// ```
/// use pnblock::{Effort, Format, PixelFormat, Pixels};
///
/// // A roughness map of 10×6 pixels, one byte each: 3 blocks by 2.
/// let grey: Vec<u8> = (0..10 * 6).map(|i| 100 + i).collect();
/// let pixels = Pixels::packed(&grey, 10, 6, PixelFormat::R8);
/// let mut blocks = [0; 3 * 2 * 8];
/// pnblock::encode(Format::Bc4Unorm, Effort::Default, pixels, &mut blocks)?;
/// # Ok::<(), pnblock::Error>(())
/// ```
///
/// # Errors
///
/// Nothing is written when an error is returned. The error is:
///
/// - [`Error::Source`] if `format` isn't encoded from such pixels;
/// - [`Error::Blocks`] if `blocks` isn't the image's size;
/// - [`Error::Stride`] if the image's stride is less than a row of its
///   pixels;
/// - [`Error::Pixels`] if the image's buffer is too short for its rows, or
///   isn't exactly the length of packed ones ([`Pixels::packed`]);
/// - [`Error::TooLarge`] if the image is larger than this platform can
///   address.
pub fn encode(
    format: Format,
    effort: Effort,
    pixels: Pixels<'_>,
    blocks: &mut [u8],
) -> Result<(), Error> {
    // Nobody sees a report, so where an encoder can leave the blocks' error
    // out, it does.
    if let Some(settings) = rgtc::Settings::for_format(format, effort) {
        rgtc::Encoder::new(settings).run(&pixels, blocks, false)?;
    } else if let Some(settings) = s3tc::Settings::for_format(format, effort) {
        s3tc::Encoder::new(settings).run(&pixels, blocks, false)?;
    } else if let Some(settings) = bc6h::Settings::for_format(format, effort) {
        bc6h::Encoder::new(settings).run(&pixels, blocks, false)?;
    } else {
        debug_assert_eq!(format, Format::Bc7);
        bc7::Encoder::new(bc7::Settings::new(effort)).encode(pixels, blocks)?;
    }
    Ok(())
}

/// Encodes the image `pixels` to `format`, at `effort`, into a new buffer.
///
/// It writes what [`encode`](fn@crate::encode) writes, and its docs say what
/// each format reads. Needs the `std` feature, which is on by default.
///
/// ```
/// use pnblock::{Effort, Error, Format, PixelFormat, Pixels};
///
/// /// Compresses an RGBA8 image, as an image loader gives it.
/// fn compress(rgba: &[u8], width: u32, height: u32, normal_map: bool) -> Result<Vec<u8>, Error> {
///     let format = if normal_map { Format::Bc5Unorm } else { Format::Bc7 };
///     let pixels = Pixels::packed(rgba, width, height, PixelFormat::Rgba8);
///     pnblock::encode_to_vec(format, Effort::Default, pixels)
/// }
/// # let flat = [128u8, 128, 255, 255].repeat(8 * 8);
/// # assert_eq!(compress(&flat, 8, 8, true)?.len(), 4 * 16);
/// # assert_eq!(compress(&flat, 8, 8, false)?.len(), 4 * 16);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Those of [`encode`](fn@crate::encode), but for [`Error::Blocks`].
#[cfg(feature = "std")]
pub fn encode_to_vec(
    format: Format,
    effort: Effort,
    pixels: Pixels<'_>,
) -> Result<std::vec::Vec<u8>, Error> {
    let mut blocks = size::buffer(format, &pixels)?;
    encode(format, effort, pixels, &mut blocks)?;
    Ok(blocks)
}
