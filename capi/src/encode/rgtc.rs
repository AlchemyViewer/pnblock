//! Pixels to BC4 and BC5 blocks.

use pnblock::rgtc::{Channel, Encoder, Mode, Report, Settings};
use pnblock::{Effort, Pixels};

use super::{Image, Share, encode_flipped, pnblock_encode_params, read_effort, read_params};
use crate::ffi::{Out, Plain, Result, apart, bytes_mut, guard, read_in, status, versioned};
use crate::format::read_format;
use crate::pool::pnblock_pool;
use crate::types::{PNBLOCK_INVALID_ARGUMENT, PNBLOCK_NO_ENCODER, pnblock_pixels, pnblock_status};

/// A channel of an image's pixels.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_channel {
    /// Red.
    PNBLOCK_CHANNEL_RED = 0,
    /// Green.
    PNBLOCK_CHANNEL_GREEN = 1,
    /// Blue.
    PNBLOCK_CHANNEL_BLUE = 2,
    /// Alpha. It is 255 at every pixel of `PNBLOCK_PIXELS_RGB8`.
    PNBLOCK_CHANNEL_ALPHA = 3,
}

/// `pnblock_rgtc_settings.flags`: decode every value that is the least or
/// the greatest its format has to exactly that, for masks and cut-outs.
///
/// Those are 0 and 1, or -1 and 1 for a signed format. Other values in the
/// same blocks may be a little further off.
pub const PNBLOCK_RGTC_EXACT_EXTREMES: u32 = 1 << 0;

/// How to encode BC4 or BC5, which are also known as RGTC.
///
/// `format` must be set. Zeros in the rest are the defaults:
/// `PNBLOCK_EFFORT_DEFAULT`, and BC4 of the red channel.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_rgtc_settings {
    /// `sizeof(pnblock_rgtc_settings)`.
    pub struct_size: usize,
    /// The blocks' `pnblock_format`: `PNBLOCK_FORMAT_BC4_UNORM`,
    /// `PNBLOCK_FORMAT_BC4_SNORM`, `PNBLOCK_FORMAT_BC5_UNORM` or
    /// `PNBLOCK_FORMAT_BC5_SNORM`.
    pub format: u32,
    /// A `pnblock_effort`, or 0 for the default.
    pub effort: u32,
    /// The `pnblock_channel` that BC4 takes from pixels with colours. Pixels
    /// of one channel are encoded as they are, and BC5 always takes red and
    /// green.
    pub channel: u32,
    /// `PNBLOCK_RGTC_EXACT_EXTREMES`, or 0.
    pub flags: u32,
}

/// What an encode did.
///
/// Errors are in steps of the image's own values: one 255th of the range for
/// unsigned pixels of 8 bits and one 65,535th for 16 bits, and 1/127 and
/// 1/32,767 for signed ones. Each value is compared with what its block
/// decodes to by `PNBLOCK_PROFILE_EXACT`, before any rounding.
///
/// No function merges two reports. The library adds the errors up as whole
/// numbers and rounds the sum once, so sums of these fields can differ from
/// the whole image's report in their last digits.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct pnblock_rgtc_report {
    /// `sizeof(pnblock_rgtc_report)`.
    pub struct_size: usize,
    /// The squared error of every value, summed: a pixel's one, or its two
    /// for BC5.
    pub error: f64,
    /// The same of the block with the most.
    pub worst: f64,
    /// The peak signal-to-noise ratio in decibels, over the whole range the
    /// format has: higher is closer. It is infinite where the error is 0.
    pub psnr: f64,
    /// The pixels encoded, which the error is over.
    pub pixels: u64,
    /// The blocks encoded.
    pub blocks: u64,
    /// The blocks whose pixels pick from their two endpoints and six values
    /// between them.
    ///
    /// Each half of a BC5 block, which holds one channel, counts here or in
    /// `blocks_six` by itself. So the two add up to `blocks` for BC4, and to
    /// twice that for BC5.
    pub blocks_eight: u64,
    /// The blocks whose pixels pick from their two endpoints, four values
    /// between them, and the least and the greatest value of the format.
    pub blocks_six: u64,
}

versioned!(
    pnblock_rgtc_settings => 24,
    pnblock_rgtc_report => 64,
);

// SAFETY: integers alone.
unsafe impl Plain for pnblock_rgtc_settings {}

/// The channel a `pnblock_channel` names.
fn read_channel(value: u32) -> Result<Channel> {
    const RED: u32 = pnblock_channel::PNBLOCK_CHANNEL_RED as u32;
    const GREEN: u32 = pnblock_channel::PNBLOCK_CHANNEL_GREEN as u32;
    const BLUE: u32 = pnblock_channel::PNBLOCK_CHANNEL_BLUE as u32;
    const ALPHA: u32 = pnblock_channel::PNBLOCK_CHANNEL_ALPHA as u32;
    match value {
        RED => Ok(Channel::Red),
        GREEN => Ok(Channel::Green),
        BLUE => Ok(Channel::Blue),
        ALPHA => Ok(Channel::Alpha),
        _ => Err(PNBLOCK_INVALID_ARGUMENT),
    }
}

/// The settings a `pnblock_rgtc_settings` asks for.
fn read_settings(from: &pnblock_rgtc_settings) -> Result<Settings> {
    if from.flags & !PNBLOCK_RGTC_EXACT_EXTREMES != 0 {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    let (format, effort) = (read_format(from.format)?, read_effort(from.effort)?);
    let channel = read_channel(from.channel)?;
    let settings = Settings::for_format(format, effort).ok_or(PNBLOCK_NO_ENCODER)?;
    Ok(settings
        .with_channel(channel)
        .with_exact_extremes(from.flags & PNBLOCK_RGTC_EXACT_EXTREMES != 0))
}

/// `report` as the caller reads it.
fn report_value(report: &Report) -> pnblock_rgtc_report {
    pnblock_rgtc_report {
        struct_size: size_of::<pnblock_rgtc_report>(),
        error: report.error(),
        worst: report.worst(),
        psnr: report.psnr(),
        pixels: report.pixels(),
        blocks: report.blocks(),
        blocks_eight: report.blocks_of(Mode::Eight),
        blocks_six: report.blocks_of(Mode::Six),
    }
}

/// Encodes `pixels` into BC4 or BC5 `blocks`, whichever format `settings`
/// names.
///
/// BC4 is encoded from R8 and R16, and BC5 from RG8 and RG16, whose values
/// are in two's complement for a signed format. The unsigned formats are
/// encoded from RGBA8, BGRA8 and RGB8 too: BC4 from the channel `settings`
/// names, and BC5 from red and green. The image can be of any width and
/// height. `blocks_size` is exactly what `pnblock_blocks_size` gives for it.
/// The same pixels and settings make the same blocks on every machine, with
/// one version of the library.
///
/// `params` and `report` may each be NULL: for none of what it holds, and
/// for no report. `settings` may not, as it names the format.
///
/// With `PNBLOCK_FLIP_ROWS` the blocks are those of the image whose last row
/// is the first in memory.
///
/// With a pool in `params->pool`, the encode spreads over the pool's
/// threads, and its blocks and report are the same as on the calling thread
/// alone.
///
/// No block depends on another. So an image can be encoded in bands of
/// rows, in any order, where each but the last is a multiple of 4 rows.
///
/// # Safety
///
/// `settings` is NULL, or points to a `pnblock_rgtc_settings` whose
/// `struct_size` is set, as `pixels`, `params` and `report` each are to
/// theirs. `pixels->data` is NULL or `size` readable bytes, and `blocks` NULL
/// or `blocks_size` writable bytes that nothing else uses during the call,
/// which need not be initialised. `params->pool` is NULL, or a pool from
/// `pnblock_pool_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_rgtc_encode(
    settings: *const pnblock_rgtc_settings,
    pixels: *const pnblock_pixels,
    blocks: *mut u8,
    blocks_size: usize,
    params: *const pnblock_encode_params,
    report: *mut pnblock_rgtc_report,
) -> pnblock_status {
    guard(|| {
        let out = if report.is_null() {
            None
        } else {
            // SAFETY: as this function's contract.
            Some(unsafe { Out::new(report) }?)
        };
        // SAFETY: as this function's contract.
        let settings = read_settings(&unsafe { read_in(settings) }?)?;
        // SAFETY: as this function's contract.
        let pixels = unsafe { read_in(pixels) }?;
        // SAFETY: as this function's contract.
        let (flip, pool) = unsafe { read_params(params) }?;
        apart((pixels.data, pixels.size), (blocks, blocks_size))?;
        // SAFETY: as this function's contract.
        let image = unsafe { Image::new(&pixels) }?;
        // SAFETY: as this function's contract; apart from the pixels, as
        // checked.
        let blocks = unsafe { bytes_mut(blocks, blocks_size) }?;
        let done = encode_image(settings, &image, flip, blocks, pool)?;
        if let Some(out) = out {
            out.write(&report_value(&done));
        }
        Ok(())
    })
}

/// Encodes `image`, with its rows from the last to the first where `flip`
/// says so, on the threads of `pool` where it is given.
pub(super) fn encode_image(
    settings: Settings,
    image: &Image<'_>,
    flip: bool,
    blocks: &mut [u8],
    pool: Option<&pnblock_pool>,
) -> Result<Report> {
    let encoder = Encoder::new(settings);
    if !flip || blocks.is_empty() {
        return encode(&encoder, image.pixels(), blocks, pool);
    }
    let share = Share {
        format: settings.format(),
        pool,
        least: least_shared(&encoder),
    };
    encode_flipped(
        image,
        blocks,
        &share,
        (),
        |pixels, blocks, ()| encode(&encoder, pixels, blocks, None),
        Report::merge,
    )
}

/// Encodes one image, or one band of it, on the threads of `pool` where it
/// is given.
#[cfg_attr(
    not(feature = "parallel"),
    expect(unused_variables, reason = "a pool keeps no threads")
)]
fn encode(
    encoder: &Encoder,
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    pool: Option<&pnblock_pool>,
) -> Result<Report> {
    #[cfg(feature = "parallel")]
    if let Some(threads) = pnblock_pool::kept(pool) {
        let job = encoder.job(pixels, blocks).parallel_in(threads);
        return job.encode().map_err(status);
    }
    encoder.encode(pixels, blocks).map_err(status)
}

/// The blocks an image has for each thread that shares it, at least: from a
/// twentieth of a millisecond of work to a third, as `Job::parallel_in`
/// spreads one.
fn least_shared(encoder: &Encoder) -> usize {
    match encoder.settings().effort() {
        Effort::Fastest => 32_768,
        Effort::Faster => 16_384,
        Effort::Fast => 8_192,
        _ => 4_096,
    }
}
