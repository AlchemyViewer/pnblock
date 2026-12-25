//! Pixels to blocks: the encode to any format, and what every format's own
//! encode shares: its efforts and metrics, and the caller's image.

mod bc6h;
mod bc7;
mod rgtc;
mod s3tc;

use pnblock::{Effort, Format, Metric, Pixels};

pub use bc6h::*;
#[cfg(test)]
pub(crate) use bc7::renew;
pub use bc7::*;
pub use rgtc::*;
pub use s3tc::*;

use crate::ffi::{
    Plain, Result, apart, bytes, bytes_mut, guard, read_in, read_optional, status, versioned,
};
use crate::format::{read_format, read_pixel_format, rows};
use crate::pool::pnblock_pool;
use crate::types::{PNBLOCK_FLIP_ROWS, PNBLOCK_INVALID_ARGUMENT, pnblock_pixels, pnblock_status};

/// How much work an encode does for its quality, the least first.
///
/// 0, in a call or in a struct's field, is `PNBLOCK_EFFORT_DEFAULT`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_effort {
    /// The quickest, for textures as they stream in.
    PNBLOCK_EFFORT_FASTEST = 1,
    /// A little slower and a little better, for a thread with time to spare.
    PNBLOCK_EFFORT_FASTER = 2,
    /// For blocks written once and read many times, as in a disk cache.
    PNBLOCK_EFFORT_FAST = 3,
    /// For a build step, where an image is encoded once for everyone.
    PNBLOCK_EFFORT_DEFAULT = 4,
}

/// The effort a `pnblock_effort` names, 0 the default.
fn read_effort(value: u32) -> Result<Effort> {
    const FASTEST: u32 = pnblock_effort::PNBLOCK_EFFORT_FASTEST as u32;
    const FASTER: u32 = pnblock_effort::PNBLOCK_EFFORT_FASTER as u32;
    const FAST: u32 = pnblock_effort::PNBLOCK_EFFORT_FAST as u32;
    const DEFAULT: u32 = pnblock_effort::PNBLOCK_EFFORT_DEFAULT as u32;
    match value {
        FASTEST => Ok(Effort::Fastest),
        FASTER => Ok(Effort::Faster),
        FAST => Ok(Effort::Fast),
        0 | DEFAULT => Ok(Effort::Default),
        _ => Err(PNBLOCK_INVALID_ARGUMENT),
    }
}

/// How an encode counts error.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_metric {
    /// Squared error, every channel alike.
    PNBLOCK_METRIC_UNIFORM = 0,
    /// Squared error weighted as colour is seen, for colour textures. Data,
    /// such as normal maps and masks, wants `PNBLOCK_METRIC_UNIFORM`.
    PNBLOCK_METRIC_PERCEPTUAL = 1,
    /// Squared error, each channel's by the `weights` of the settings.
    PNBLOCK_METRIC_WEIGHTS = 2,
}

/// The metric a `pnblock_metric` names, by `weights` where it is one of
/// weights.
fn read_metric(value: u32, weights: [u16; 4]) -> Result<Metric> {
    const UNIFORM: u32 = pnblock_metric::PNBLOCK_METRIC_UNIFORM as u32;
    const PERCEPTUAL: u32 = pnblock_metric::PNBLOCK_METRIC_PERCEPTUAL as u32;
    const WEIGHTS: u32 = pnblock_metric::PNBLOCK_METRIC_WEIGHTS as u32;
    match value {
        UNIFORM => Ok(Metric::Uniform),
        PERCEPTUAL => Ok(Metric::Perceptual),
        // All 0 is what a zeroed struct has where they are forgotten.
        WEIGHTS if weights != [0; 4] => Ok(Metric::Weights(weights)),
        _ => Err(PNBLOCK_INVALID_ARGUMENT),
    }
}

/// What `pnblock_encode`, `pnblock_s3tc_encode`, `pnblock_rgtc_encode` and
/// `pnblock_bc6h_encode` take beside the image and its settings. Zeros are the
/// defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_encode_params {
    /// `sizeof(pnblock_encode_params)`.
    pub struct_size: usize,
    /// A pool from `pnblock_pool_new` whose threads the encode spreads
    /// over, or NULL to encode on the caller's thread alone.
    ///
    /// The call returns once the pool's threads have taken up all of its
    /// work. So don't give it a pool whose threads are waiting for the
    /// calling thread, on a lock or the like, as they can be in a callback
    /// of other work on the same threads: neither would go on.
    pub pool: *const pnblock_pool,
    /// `PNBLOCK_FLIP_ROWS`, or 0.
    pub flags: u32,
    /// Zero.
    pub reserved: u32,
}

versioned!(pnblock_encode_params => 24);

// SAFETY: integers and a raw pointer.
unsafe impl Plain for pnblock_encode_params {
    fn reserved_zero(&self) -> bool {
        self.reserved == 0
    }
}

/// Whether the `pnblock_encode_params` at `params` asks for rows flipped, and
/// its pool, where it has one.
///
/// # Safety
///
/// `params` is NULL, or points to a struct whose `struct_size` is set, and
/// whose `pool` is NULL or a pool not freed while the reference lives.
unsafe fn read_params<'a>(
    params: *const pnblock_encode_params,
) -> Result<(bool, Option<&'a pnblock_pool>)> {
    // SAFETY: as this function's contract.
    let Some(params) = unsafe { read_optional(params) }? else {
        return Ok((false, None));
    };
    if params.flags & !PNBLOCK_FLIP_ROWS != 0 || !params.pool.is_aligned() {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    // SAFETY: as this function's contract; aligned, as checked.
    let pool = unsafe { params.pool.as_ref() };
    Ok((params.flags & PNBLOCK_FLIP_ROWS != 0, pool))
}

/// The image, the blocks and the pool that a call was given to encode with,
/// each checked as far as it can be before the encode.
///
/// # Safety
///
/// As [`pnblock_encode`], while what is returned lives.
unsafe fn read_encode<'a>(
    pixels: *const pnblock_pixels,
    blocks: *mut u8,
    blocks_size: usize,
    params: *const pnblock_encode_params,
) -> Result<(Pixels<'a>, &'a mut [u8], Option<&'a pnblock_pool>)> {
    // SAFETY: as this function's contract.
    let pixels = unsafe { read_in(pixels) }?;
    // SAFETY: as this function's contract.
    let (flip, pool) = unsafe { read_params(params) }?;
    apart((pixels.data, pixels.size), (blocks, blocks_size))?;
    // SAFETY: as this function's contract.
    let image = unsafe { read_image(&pixels, flip) }?;
    // SAFETY: as this function's contract; apart from the pixels, as checked.
    let blocks = unsafe { bytes_mut(blocks, blocks_size) }?;
    Ok((image, blocks, pool))
}

/// Runs `job`, one of any encoder's, on the threads that `pool` keeps, an
/// `Option<&pnblock_pool>`, where it keeps any.
macro_rules! run {
    ($job:expr, $pool:expr) => {{
        let (job, pool) = ($job, $pool);
        #[cfg(feature = "parallel")]
        let job = match pnblock_pool::kept(pool) {
            Some(threads) => job.parallel_in(threads),
            None => job,
        };
        // No pool keeps any in a build without the feature.
        #[cfg(not(feature = "parallel"))]
        let _ = pool;
        job.encode().map_err(status)
    }};
}
use run;

/// Encodes `pixels` into `blocks` of `format`, a `pnblock_format`, at
/// `effort`, a `pnblock_effort` or 0 for the default.
///
/// It is the counterpart of `pnblock_decode`, and encodes to every format.
/// `pnblock_encodes_from` says which pixel formats a format is encoded from:
/// floats for BC6H, and integers for the others. BC4 takes red from pixels
/// with colours, and BC5 red and green. In BC1 with alpha, a pixel whose alpha
/// is under 128 becomes transparent. `pnblock_bc6h_encode` says what becomes
/// of NaN, and of the other numbers that BC6H cannot hold.
///
/// The image can be of any width and height. `blocks_size` is exactly what
/// `pnblock_blocks_size` gives for it. The same pixels and effort make the
/// same blocks on every machine, with one version of the library.
///
/// `params` may be NULL for the defaults. With `PNBLOCK_FLIP_ROWS` the
/// blocks are those of the image whose last row is the first in memory. With
/// a pool, the encode spreads over the pool's threads, and its blocks are
/// the same as on the calling thread alone.
///
/// The blocks are those that the format's own function, `pnblock_s3tc_encode`,
/// `pnblock_rgtc_encode`, `pnblock_bc6h_encode` or `pnblock_bc7_encode`,
/// writes at the effort with every other setting its default. Use that
/// function for its settings, or for a report.
///
/// # Safety
///
/// `pixels` is NULL, or points to a `pnblock_pixels` whose `struct_size` is
/// set and whose `data` is NULL or `size` readable bytes. `blocks` is NULL,
/// or `blocks_size` writable bytes that nothing else uses during the call,
/// which need not be initialised. `params` is NULL, or points to a
/// `pnblock_encode_params` whose `struct_size` is set and whose `pool` is
/// NULL, or a pool from `pnblock_pool_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_encode(
    format: u32,
    effort: u32,
    pixels: *const pnblock_pixels,
    blocks: *mut u8,
    blocks_size: usize,
    params: *const pnblock_encode_params,
) -> pnblock_status {
    guard(|| {
        let (format, effort) = (read_format(format)?, read_effort(effort)?);
        // SAFETY: as this function's contract.
        let (image, blocks, pool) = unsafe { read_encode(pixels, blocks, blocks_size, params) }?;
        if pnblock_pool::threads(pool) < 2 {
            // Which measures no error, as nobody sees a report.
            pnblock::encode(format, effort, image, blocks).map_err(status)
        } else if let Some(settings) = pnblock::rgtc::Settings::for_format(format, effort) {
            rgtc::encode(settings, image, blocks, pool).map(drop)
        } else if let Some(settings) = pnblock::s3tc::Settings::for_format(format, effort) {
            s3tc::encode(settings, image, blocks, pool).map(drop)
        } else if let Some(settings) = pnblock::bc6h::Settings::for_format(format, effort) {
            bc6h::encode(settings, image, blocks, pool).map(drop)
        } else {
            debug_assert_eq!(format, Format::Bc7);
            let settings = pnblock::bc7::Settings::new(effort);
            bc7::encode(settings, image, blocks, &[], None, pool).map(drop)
        }
    })
}

/// The image that `pixels` describes, whose sizes an encode checks, its last
/// row the first in memory where `flip` says so.
///
/// # Safety
///
/// `pixels.data` is NULL, or `size` readable bytes that nothing writes while
/// the image lives.
unsafe fn read_image<'a>(pixels: &pnblock_pixels, flip: bool) -> Result<Pixels<'a>> {
    let format = read_pixel_format(pixels.format)?;
    let (_, stride) = rows(format, pixels.width, pixels.stride)?;
    // SAFETY: as this function's contract.
    let data = unsafe { bytes(pixels.data, pixels.size) }?;
    let image = Pixels::new(data, pixels.width, pixels.height, stride, format);
    Ok(if flip { image.flipped() } else { image })
}
