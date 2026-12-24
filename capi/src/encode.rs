//! Pixels to blocks: the encode to any format, and what every format's own
//! encode shares: its efforts and metrics, the caller's image, and rows
//! flipped as they are encoded.

mod bc7;
mod rgtc;
mod s3tc;

use std::sync::{Mutex, MutexGuard, PoisonError};

use pnblock::{Effort, Format, Metric, PixelFormat, Pixels};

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
use crate::types::{
    PNBLOCK_BAD_BLOCKS_SIZE, PNBLOCK_BAD_PIXEL_FORMAT, PNBLOCK_BAD_PIXELS_SIZE, PNBLOCK_BAD_STRIDE,
    PNBLOCK_FLIP_ROWS, PNBLOCK_INVALID_ARGUMENT, PNBLOCK_NO_ENCODER, PNBLOCK_TOO_LARGE,
    pnblock_pixels, pnblock_status,
};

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

/// What `pnblock_encode`, `pnblock_s3tc_encode` and `pnblock_rgtc_encode`
/// take beside the image and its settings. Zeros are the defaults.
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

/// Encodes `pixels` into `blocks` of `format`, a `pnblock_format`, at
/// `effort`, a `pnblock_effort` or 0 for the default.
///
/// It is the counterpart of `pnblock_decode`. The library encodes to every
/// format but BC6H, for which the call returns `PNBLOCK_NO_ENCODER`.
/// `pnblock_encodes_from` says which pixel formats a format is encoded from.
/// BC4 takes red from pixels with colours, and BC5 red and green. In BC1
/// with alpha, a pixel whose alpha is under 128 becomes transparent.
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
/// `pnblock_rgtc_encode` or `pnblock_bc7_encode`, writes at the effort with
/// every other setting its default. Use that function for its settings, or
/// for a report.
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
        let pixels = unsafe { read_in(pixels) }?;
        // SAFETY: as this function's contract.
        let (flip, pool) = unsafe { read_params(params) }?;
        apart((pixels.data, pixels.size), (blocks, blocks_size))?;
        // SAFETY: as this function's contract.
        let image = unsafe { Image::new(&pixels) }?;
        // SAFETY: as this function's contract; apart from the pixels, as
        // checked.
        let blocks = unsafe { bytes_mut(blocks, blocks_size) }?;
        if !flip && pnblock_pool::threads(pool) < 2 {
            // Which measures no error, as nobody sees a report.
            pnblock::encode(format, effort, image.pixels(), blocks).map_err(status)
        } else if let Some(settings) = pnblock::rgtc::Settings::for_format(format, effort) {
            rgtc::encode_image(settings, &image, flip, blocks, pool).map(drop)
        } else if let Some(settings) = pnblock::s3tc::Settings::for_format(format, effort) {
            s3tc::encode_image(settings, &image, flip, blocks, pool).map(drop)
        } else if format == Format::Bc7 {
            let settings = pnblock::bc7::Settings::new(effort);
            bc7::encode_image(settings, &image, flip, blocks, &[], None, pool).map(drop)
        } else {
            Err(PNBLOCK_NO_ENCODER)
        }
    })
}

/// The caller's pixels.
struct Image<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    /// The bytes of a row's pixels.
    row: usize,
    /// The bytes from one row to the next.
    stride: usize,
    format: PixelFormat,
}

impl<'a> Image<'a> {
    /// The image `pixels` describes, whose sizes an encode checks.
    ///
    /// # Safety
    ///
    /// `pixels.data` is NULL, or `size` readable bytes that nothing writes
    /// while the image lives.
    unsafe fn new(pixels: &pnblock_pixels) -> Result<Self> {
        let format = read_pixel_format(pixels.format)?;
        let (row, stride) = rows(format, pixels.width, pixels.stride)?;
        Ok(Self {
            // SAFETY: as this function's contract.
            data: unsafe { bytes(pixels.data, pixels.size) }?,
            width: pixels.width,
            height: pixels.height,
            row,
            stride,
            format,
        })
    }

    /// Its pixels, the first row in memory the image's first.
    fn pixels(&self) -> Pixels<'a> {
        Pixels::new(self.data, self.width, self.height, self.stride, self.format)
    }

    /// The bytes of a row of the image's blocks of `format`, which take
    /// `len` bytes, more than none. The pixel format and every size are
    /// checked, in the order that an encode checks them, so that none is
    /// found wrong once a flipped image's first band is written.
    fn across(&self, format: Format, len: usize) -> Result<usize> {
        if !format.encodes_from(self.format) {
            return Err(PNBLOCK_BAD_PIXEL_FORMAT);
        }
        let expected = format.blocks_len(self.width, self.height);
        if len != expected.ok_or(PNBLOCK_TOO_LARGE)? {
            return Err(PNBLOCK_BAD_BLOCKS_SIZE);
        }
        if self.stride < self.row {
            return Err(PNBLOCK_BAD_STRIDE);
        }
        let needed = self.format.len(self.width, self.height, self.stride);
        if self.data.len() < needed.ok_or(PNBLOCK_TOO_LARGE)? {
            return Err(PNBLOCK_BAD_PIXELS_SIZE);
        }
        Ok(len / (self.height as usize).div_ceil(4))
    }
}

/// How the bands of a flipped image are shared between threads.
struct Share<'a> {
    /// The blocks' format.
    format: Format,
    /// The pool whose threads share them, where there is one.
    pool: Option<&'a pnblock_pool>,
    /// The blocks an image has for each thread that shares it, at least:
    /// one with fewer for a second stays on the caller's thread.
    least: usize,
}

/// The blocks a thread takes at a time where threads share a flipped image,
/// at least: enough that taking them costs little, and few enough that a
/// copy of their rows is small.
const SHARED_BAND: usize = 1024;

/// Encodes `image` with its rows from the last to the first: a band at a
/// time, from a copy of the band's rows in that order, which gives the
/// blocks of the flipped image whole. It is for encodes whose blocks don't
/// depend on each other.
///
/// Where threads share the bands, each copies and encodes the next until
/// none is left. The caller's thread has `own` to work with, and the pool's
/// each a default. `encode` gives a band's report, and `merge` adds one to
/// another.
fn encode_flipped<Own: Default, Report: Default + Send>(
    image: &Image<'_>,
    blocks: &mut [u8],
    share: &Share<'_>,
    mut own: Own,
    encode: impl Fn(Pixels<'_>, &mut [u8], &mut Own) -> Result<Report> + Sync,
    merge: fn(&mut Report, &Report),
) -> Result<Report> {
    let across = image.across(share.format, blocks.len())?;
    let block = share.format.block_bytes();
    let most = (blocks.len() / block).div_ceil(share.least);
    let threads = pnblock_pool::threads(share.pool).min(most);
    // One thread takes few enough rows of blocks to stay in the cache, and
    // enough that what a call costs whatever its size is little beside them.
    let rows = if threads < 2 {
        4
    } else {
        (block * SHARED_BAND).div_ceil(across).max(4)
    };
    let flip = Flip::new(image, rows);
    let mut copy = flip.room()?;
    let bands = blocks.chunks_mut(rows * across).enumerate();
    let mut total = Report::default();
    if threads < 2 {
        for (b, band) in bands {
            let report = encode(flip.band(&mut copy, b), band, &mut own)?;
            merge(&mut total, &report);
        }
        return Ok(total);
    }

    let bands = Mutex::new(bands);
    let done = Mutex::new(Vec::new());
    let work = |mut copy: Vec<u8>, mut own: Own| {
        loop {
            let Some((b, band)) = lock(&bands).next() else {
                break;
            };
            let report = encode(flip.band(&mut copy, b), band, &mut own);
            lock(&done).push(report);
        }
    };
    pnblock_pool::share(
        share.pool,
        threads - 1,
        || work(copy, own),
        // A thread with no memory for a copy leaves the bands to the rest.
        || {
            if let Ok(copy) = flip.room() {
                work(copy, Own::default());
            }
        },
    );
    for report in done.into_inner().unwrap_or_else(PoisonError::into_inner) {
        merge(&mut total, &report?);
    }
    Ok(total)
}

/// A flipped image, in bands.
struct Flip<'a> {
    image: &'a Image<'a>,
    /// The rows of pixels in a band, a multiple of 4.
    rows: usize,
}

impl<'a> Flip<'a> {
    /// `image` in bands of `rows` rows of blocks.
    const fn new(image: &'a Image<'a>, rows: usize) -> Self {
        Self {
            image,
            rows: 4 * rows,
        }
    }

    /// Room for a copy of a band's rows.
    fn room(&self) -> Result<Vec<u8>> {
        let rows = self.rows.min(self.image.height as usize);
        let size = self.image.row.checked_mul(rows).ok_or(PNBLOCK_TOO_LARGE)?;
        let mut copy = Vec::new();
        copy.try_reserve_exact(size).or(Err(PNBLOCK_TOO_LARGE))?;
        copy.resize(size, 0u8);
        Ok(copy)
    }

    /// The band `b` from the top of the flipped image, its rows copied into
    /// `copy`.
    fn band<'c>(&self, copy: &'c mut [u8], b: usize) -> Pixels<'c> {
        let image = self.image;
        let below = image.height as usize - b * self.rows;
        let count = self.rows.min(below);
        for (k, to) in copy.chunks_exact_mut(image.row).take(count).enumerate() {
            let from = (below - 1 - k) * image.stride;
            to.copy_from_slice(&image.data[from..][..image.row]);
        }
        Pixels::new(copy, image.width, count as u32, image.row, image.format)
    }
}

/// `mutex`'s value, whether or not a thread panicked while it held it: the
/// panic ends the encode all the same.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
