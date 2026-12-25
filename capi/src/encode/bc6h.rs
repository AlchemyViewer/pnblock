//! Pixels to BC6H blocks.

use pnblock::Pixels;
use pnblock::bc6h::{Encoder, Report, Settings};

use super::{pnblock_encode_params, read_effort, read_encode, run};
use crate::ffi::{Out, Plain, Result, guard, read_in, status, versioned};
use crate::format::read_format;
use crate::pool::pnblock_pool;
use crate::types::{PNBLOCK_NO_ENCODER, pnblock_pixels, pnblock_status};

/// How to encode BC6H.
///
/// `format` must be set. Zero in `effort` is `PNBLOCK_EFFORT_DEFAULT`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_bc6h_settings {
    /// `sizeof(pnblock_bc6h_settings)`.
    pub struct_size: usize,
    /// The blocks' `pnblock_format`: `PNBLOCK_FORMAT_BC6H_UFLOAT`, which
    /// holds numbers from 0 to 65,504, or `PNBLOCK_FORMAT_BC6H_SFLOAT`, which
    /// holds them from -65,504 to 65,504.
    ///
    /// Use the unsigned one for light, which it holds a little more precisely.
    pub format: u32,
    /// A `pnblock_effort`, or 0 for the default.
    pub effort: u32,
}

/// What an encode did.
///
/// Errors are in steps of a half float: from one half float to the next is
/// one step, near 0 and at 65,504 alike. A step is about a thousandth of the
/// value, so an error counts by how large it is beside the value it is in.
/// Only under 0.00006 are the steps all of one size. Each red, green and blue
/// is compared with what its block decodes to, and one that the format cannot
/// hold as the number that was encoded in its place.
///
/// No function merges two reports. The library adds the errors up as whole
/// numbers and rounds the sum once, so sums of these fields can differ from
/// the whole image's report in their last digits.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct pnblock_bc6h_report {
    /// `sizeof(pnblock_bc6h_report)`.
    pub struct_size: usize,
    /// The squared error of every value, summed: a pixel's red, green and
    /// blue.
    pub error: f64,
    /// The same of the block with the most.
    pub worst: f64,
    /// The peak signal-to-noise ratio in decibels: higher is closer. It is
    /// infinite where the error is 0.
    ///
    /// The peak is 65,535 steps of a half float, the usual one for encodes of
    /// half floats. No image reaches it, so the number is only good beside
    /// others like it.
    pub psnr: f64,
    /// The pixels encoded, which the error is over.
    pub pixels: u64,
    /// The blocks encoded.
    pub blocks: u64,
}

versioned!(
    pnblock_bc6h_settings => 16,
    pnblock_bc6h_report => 48,
);

// SAFETY: integers alone.
unsafe impl Plain for pnblock_bc6h_settings {}

/// The settings a `pnblock_bc6h_settings` asks for.
fn read_settings(from: &pnblock_bc6h_settings) -> Result<Settings> {
    let (format, effort) = (read_format(from.format)?, read_effort(from.effort)?);
    Settings::for_format(format, effort).ok_or(PNBLOCK_NO_ENCODER)
}

/// `report` as the caller reads it.
fn report_value(report: &Report) -> pnblock_bc6h_report {
    pnblock_bc6h_report {
        struct_size: size_of::<pnblock_bc6h_report>(),
        error: report.error(),
        worst: report.worst(),
        psnr: report.psnr(),
        pixels: report.pixels(),
        blocks: report.blocks(),
    }
}

/// Encodes `pixels` into BC6H `blocks`, unsigned or signed as `settings`
/// says.
///
/// BC6H is encoded from RGBA16F and RGBA32F, at any width and height. Alpha
/// is not read, as the format has none. Numbers it cannot hold are changed
/// first:
///
/// - NaN becomes 0.
/// - Infinity, and anything over 65,504, becomes 65,504. Under -65,504 it
///   becomes -65,504.
/// - In the unsigned format, anything under 0 becomes 0.
/// - Floats of 32 bits are rounded to the nearest half float.
///
/// A block of pixels all alike decodes to exactly their half floats.
///
/// `blocks_size` is exactly what `pnblock_blocks_size` gives for the image.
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
/// `settings` is NULL, or points to a `pnblock_bc6h_settings` whose
/// `struct_size` is set, as `pixels`, `params` and `report` each are to
/// theirs. `pixels->data` is NULL or `size` readable bytes, and `blocks` NULL
/// or `blocks_size` writable bytes that nothing else uses during the call,
/// which need not be initialised. `params->pool` is NULL, or a pool from
/// `pnblock_pool_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_bc6h_encode(
    settings: *const pnblock_bc6h_settings,
    pixels: *const pnblock_pixels,
    blocks: *mut u8,
    blocks_size: usize,
    params: *const pnblock_encode_params,
    report: *mut pnblock_bc6h_report,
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
        let (image, blocks, pool) = unsafe { read_encode(pixels, blocks, blocks_size, params) }?;
        let done = encode(settings, image, blocks, pool)?;
        if let Some(out) = out {
            out.write(&report_value(&done));
        }
        Ok(())
    })
}

/// Encodes the image `pixels`, on the threads of `pool` where it is given.
pub(super) fn encode(
    settings: Settings,
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    pool: Option<&pnblock_pool>,
) -> Result<Report> {
    let encoder = Encoder::new(settings);
    run!(encoder.job(pixels, blocks), pool)
}
