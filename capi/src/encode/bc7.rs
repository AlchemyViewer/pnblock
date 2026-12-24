//! Pixels to BC7 blocks.

use std::mem::offset_of;
use std::ptr;

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Encoder, Mode, Report, Scratch, Settings};
use pnblock::{Effort, Format, Pixels};

use super::{Flip, Image, Share, read_effort, read_metric};
use crate::ffi::{
    Out, Plain, Result, apart, bytes, bytes_mut, guard, read_in, read_optional, status, versioned,
};
use crate::pool::pnblock_pool;
#[cfg(not(feature = "unstable-rdo"))]
use crate::types::PNBLOCK_UNSUPPORTED;
use crate::types::{
    PNBLOCK_BAD_ABOVE_SIZE, PNBLOCK_FLIP_ROWS, PNBLOCK_INTERNAL, PNBLOCK_INVALID_ARGUMENT,
    PNBLOCK_TOO_LARGE, pnblock_pixels, pnblock_status,
};

/// Whether an encode chooses its blocks again for their size once a general
/// compressor has packed them, for a disk cache, and at what trade.
///
/// RDO is still being tuned. It needs a library built with the `unstable-rdo`
/// feature: without it, an encode that asks for it fails with
/// `PNBLOCK_UNSUPPORTED`. The blocks it writes, and whether a library offers
/// it at all, may change in any release.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum pnblock_rdo {
    /// It does not.
    PNBLOCK_RDO_NONE = 0,
    /// The trade for any image but a normal map.
    PNBLOCK_RDO_STANDARD = 1,
    /// The trade for normal maps, which keeps more of their angles.
    PNBLOCK_RDO_NORMAL_MAP = 2,
}

/// `pnblock_bc7_settings.flags`: count the blocks that decode further than
/// `threshold` from the pixels, in `pnblock_bc7_report.over`.
pub const PNBLOCK_BC7_THRESHOLD: u32 = 1 << 0;
/// `pnblock_bc7_settings.flags`: hold a pixel whose alpha is 0 to the
/// threshold in alpha alone.
///
/// The blocks still hold its colour, and the report counts it. For BC2 and
/// BC3, `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` leaves it out of those too.
pub const PNBLOCK_BC7_IGNORE_CLEAR_COLOR: u32 = 1 << 1;
/// `pnblock_bc7_settings.flags`: count the pixels by their alpha, in
/// `pnblock_bc7_report`'s `alpha_` fields.
pub const PNBLOCK_BC7_ALPHA_COUNTS: u32 = 1 << 2;
/// `pnblock_bc7_settings.flags`: decode every pixel whose alpha is 0 or 255
/// to exactly that, for alpha testing.
pub const PNBLOCK_BC7_EXACT_EXTREMES: u32 = 1 << 3;

/// `counted` of a `pnblock_bc7_report` and of a `pnblock_s3tc_report`: `over`
/// was counted.
pub const PNBLOCK_COUNTED_OVER: u32 = 1 << 0;
/// `pnblock_bc7_report.counted`: the `alpha_` fields were counted.
pub const PNBLOCK_COUNTED_ALPHA: u32 = 1 << 1;
/// `pnblock_bc7_report.counted`: `rewritten` was counted.
pub const PNBLOCK_COUNTED_REWRITTEN: u32 = 1 << 2;

/// How to encode BC7.
///
/// Zeros are the defaults: `PNBLOCK_EFFORT_DEFAULT`, every channel counted
/// alike, and nothing counted but the error.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_bc7_settings {
    /// `sizeof(pnblock_bc7_settings)`.
    pub struct_size: usize,
    /// A `pnblock_effort`, or 0 for the default.
    pub effort: u32,
    /// A `pnblock_metric`.
    pub metric: u32,
    /// With `PNBLOCK_METRIC_WEIGHTS`, what a unit of squared error counts for
    /// in red, green, blue and alpha. All 0 is refused.
    pub weights: [u16; 4],
    /// A `pnblock_rdo`.
    pub rdo: u32,
    /// 0, or the `pnblock_effort` that encodes the blocks over the threshold
    /// again: each new block is kept where it is within the threshold, or
    /// where its error is less. Without `PNBLOCK_BC7_THRESHOLD` it changes
    /// nothing.
    pub escalation: u32,
    /// With `PNBLOCK_BC7_THRESHOLD`, the most a channel may differ, 0 to 255.
    pub threshold: u32,
    /// `PNBLOCK_BC7_THRESHOLD`, `PNBLOCK_BC7_IGNORE_CLEAR_COLOR`,
    /// `PNBLOCK_BC7_ALPHA_COUNTS` and `PNBLOCK_BC7_EXACT_EXTREMES`, or 0.
    pub flags: u32,
}

/// What one encode takes beside its settings. Zeros are the defaults.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_bc7_encode_params {
    /// `sizeof(pnblock_bc7_encode_params)`.
    pub struct_size: usize,
    /// Working memory kept from one encode to the next, or NULL to set it up
    /// on the stack, which takes up to about 230 KB. With a pool, the calling
    /// thread uses it, and the pool's threads set up their own on their
    /// stacks.
    pub scratch: *mut pnblock_bc7_scratch,
    /// Where the pixels are a band of a larger image, the last row of blocks
    /// of the band above, which `pnblock_rdo` chooses beside; NULL at the
    /// image's top.
    pub above: *const u8,
    /// The bytes at `above`: 0, or one row of the image's blocks.
    pub above_size: usize,
    /// `PNBLOCK_FLIP_ROWS`, or 0.
    pub flags: u32,
    /// Zero.
    pub reserved: u32,
    /// A pool from `pnblock_pool_new` whose threads the encode spreads
    /// over, or NULL to encode on the caller's thread alone.
    ///
    /// The call returns once the pool's threads have taken up all of its
    /// work. So don't give it a pool whose threads are waiting for the
    /// calling thread, on a lock or the like, as they can be in a callback
    /// of other work on the same threads: neither would go on.
    pub pool: *const pnblock_pool,
}

/// What an encode did.
///
/// Errors are in the metric's own unit: reports of different metrics, or of
/// `PNBLOCK_METRIC_PERCEPTUAL` at different efforts, do not compare but by
/// their `psnr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct pnblock_bc7_report {
    /// `sizeof(pnblock_bc7_report)`.
    pub struct_size: usize,
    /// The squared error of the blocks as they decode, summed.
    pub error: u64,
    /// The same of the block with the most.
    pub worst: u64,
    /// The pixels encoded, which the error is over.
    pub pixels: u64,
    /// The blocks in each of BC7's eight modes.
    pub modes: [u64; 8],
    /// With `PNBLOCK_COUNTED_OVER`, the blocks over the threshold.
    pub over: u64,
    /// With `PNBLOCK_COUNTED_ALPHA`, the pixels whose alpha is 0.
    pub alpha_clear: u64,
    /// The same whose alpha is 255. Pixels without alpha count here.
    pub alpha_opaque: u64,
    /// The same whose alpha is between.
    pub alpha_partial: u64,
    /// With `PNBLOCK_COUNTED_REWRITTEN`, the blocks that `pnblock_rdo`
    /// changed.
    pub rewritten: u64,
    /// Which counts were made, `PNBLOCK_COUNTED_` flags. One not made is 0.
    pub counted: u32,
    /// Written zero; reserved for a later field.
    pub reserved: u32,
    /// The peak signal-to-noise ratio in decibels, of the four channels
    /// together, each counted by its weight: higher is closer. An opaque
    /// image's alpha counts too, unless its weight is 0. It is infinite where
    /// the error is 0.
    pub psnr: f64,
}

/// The encoder's working memory, about 260 KB, made by
/// `pnblock_bc7_scratch_new`.
///
/// Keeping it between encodes saves setting it up for each, and keeps an
/// encode to about 50 KB of stack. One encode uses it at a time.
#[derive(Debug)]
pub struct pnblock_bc7_scratch {
    scratch: Box<Scratch>,
}

versioned!(
    pnblock_bc7_settings => 40,
    pnblock_bc7_encode_params => 40,
    pnblock_bc7_report => 144,
);

// SAFETY: integers alone.
unsafe impl Plain for pnblock_bc7_settings {}
// SAFETY: integers and raw pointers.
unsafe impl Plain for pnblock_bc7_encode_params {
    fn reserved_zero(&self) -> bool {
        self.reserved == 0
    }
}
// SAFETY: integers and a float.
unsafe impl Plain for pnblock_bc7_report {
    fn reserved_zero(&self) -> bool {
        self.reserved == 0
    }
}

/// The settings a `pnblock_bc7_settings` asks for.
fn read_settings(from: &pnblock_bc7_settings) -> Result<Settings> {
    const NONE: u32 = pnblock_rdo::PNBLOCK_RDO_NONE as u32;
    const STANDARD: u32 = pnblock_rdo::PNBLOCK_RDO_STANDARD as u32;
    const NORMAL_MAP: u32 = pnblock_rdo::PNBLOCK_RDO_NORMAL_MAP as u32;
    const KNOWN: u32 = PNBLOCK_BC7_THRESHOLD
        | PNBLOCK_BC7_IGNORE_CLEAR_COLOR
        | PNBLOCK_BC7_ALPHA_COUNTS
        | PNBLOCK_BC7_EXACT_EXTREMES;
    if from.flags & !KNOWN != 0 {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    let flag = |flag: u32| from.flags & flag != 0;
    let mut settings = Settings::new(read_effort(from.effort)?)
        .with_metric(read_metric(from.metric, from.weights)?)
        .with_clear_color_ignored(flag(PNBLOCK_BC7_IGNORE_CLEAR_COLOR))
        .with_alpha_counts(flag(PNBLOCK_BC7_ALPHA_COUNTS))
        .with_exact_extremes(flag(PNBLOCK_BC7_EXACT_EXTREMES));
    settings = match from.rdo {
        NONE => settings,
        #[cfg(feature = "unstable-rdo")]
        STANDARD => settings.with_rdo(Rdo::Standard),
        #[cfg(feature = "unstable-rdo")]
        NORMAL_MAP => settings.with_rdo(Rdo::NormalMap),
        #[cfg(not(feature = "unstable-rdo"))]
        STANDARD | NORMAL_MAP => return Err(PNBLOCK_UNSUPPORTED),
        _ => return Err(PNBLOCK_INVALID_ARGUMENT),
    };
    if from.escalation != 0 {
        settings = settings.with_escalation(read_effort(from.escalation)?);
    }
    if flag(PNBLOCK_BC7_THRESHOLD) {
        let most = u8::try_from(from.threshold).or(Err(PNBLOCK_INVALID_ARGUMENT))?;
        settings = settings.with_threshold(most);
    }
    Ok(settings)
}

impl pnblock_bc7_settings {
    /// The settings of the struct at `settings`, or none where it is NULL.
    ///
    /// The struct is read as `pnblock_bc7_encode` reads its own, by its
    /// `struct_size`, and what the encode refuses is refused with the same
    /// status.
    ///
    /// Not part of the API: where pnj2k's C API is built into one library
    /// with this one, its encodes to BC7 take their settings this way.
    ///
    /// # Errors
    ///
    /// `PNBLOCK_INVALID_ARGUMENT` for a struct the encode refuses, and
    /// `PNBLOCK_UNSUPPORTED` for RDO in a library without it.
    ///
    /// # Safety
    ///
    /// `settings` is NULL, or points to a `pnblock_bc7_settings` whose
    /// `struct_size` is set.
    #[doc(hidden)]
    pub unsafe fn read(
        settings: *const Self,
    ) -> std::result::Result<Option<Settings>, pnblock_status> {
        // SAFETY: as this function's contract.
        unsafe { read_optional(settings) }?
            .map(|from| read_settings(&from))
            .transpose()
    }
}

impl pnblock_bc7_report {
    /// `report` as `pnblock_bc7_encode` writes it, with this library's
    /// `struct_size`.
    ///
    /// Not part of the API: where pnj2k's C API is built into one library
    /// with this one, it reports its encodes to BC7 this way.
    #[doc(hidden)]
    #[must_use]
    pub fn of(report: &Report) -> Self {
        let (over, alpha) = (report.over(), report.alpha());
        #[cfg(feature = "unstable-rdo")]
        let rewritten = report.rewritten();
        let mut counted = 0;
        for (made, flag) in [
            (over.is_some(), PNBLOCK_COUNTED_OVER),
            (alpha.is_some(), PNBLOCK_COUNTED_ALPHA),
            #[cfg(feature = "unstable-rdo")]
            (rewritten.is_some(), PNBLOCK_COUNTED_REWRITTEN),
        ] {
            counted |= if made { flag } else { 0 };
        }
        let alpha = alpha.unwrap_or_default();
        let mode = |mode: usize| Mode::new(mode as u8).map_or(0, |m| report.blocks_of(m));
        Self {
            struct_size: size_of::<Self>(),
            error: report.error(),
            worst: report.worst(),
            pixels: report.pixels(),
            modes: std::array::from_fn(mode),
            over: over.unwrap_or(0),
            alpha_clear: alpha.clear(),
            alpha_opaque: alpha.opaque(),
            alpha_partial: alpha.partial(),
            #[cfg(feature = "unstable-rdo")]
            rewritten: rewritten.unwrap_or(0),
            // Never counted without RDO.
            #[cfg(not(feature = "unstable-rdo"))]
            rewritten: 0,
            counted,
            reserved: 0,
            psnr: report.psnr(),
        }
    }
}

/// Returns new working memory for encodes, or NULL where the library fails.
///
/// `pnblock_bc7_scratch_free` frees it.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_bc7_scratch_new() -> *mut pnblock_bc7_scratch {
    let mut made = ptr::null_mut();
    guard(|| {
        made = Box::into_raw(Box::new(pnblock_bc7_scratch {
            scratch: Scratch::boxed(),
        }));
        Ok(())
    });
    made
}

/// Frees a scratch. NULL is ignored.
///
/// # Safety
///
/// `scratch` is NULL, or from `pnblock_bc7_scratch_new`, used by no call and
/// not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_bc7_scratch_free(scratch: *mut pnblock_bc7_scratch) {
    if !scratch.is_null() {
        // SAFETY: as this function's contract: from `Box::into_raw`, and
        // freed once.
        drop(unsafe { Box::from_raw(scratch) });
    }
}

/// Encodes `pixels` into BC7 `blocks`.
///
/// The pixels are RGBA8, BGRA8 or RGB8, whose alpha counts as 255, at any
/// width and height. `blocks_size` is exactly what `pnblock_blocks_size`
/// gives for them. The same pixels and settings make the same blocks on
/// every machine, with one version of the library.
///
/// `settings`, `params` and `report` may each be NULL: for the defaults, for
/// none of what it holds, and for no report.
///
/// With `PNBLOCK_FLIP_ROWS` the blocks are those of the image whose last row
/// is the first in memory.
///
/// With a pool in `params->pool`, the encode spreads over the pool's
/// threads, and its blocks and report are the same as on the calling thread
/// alone.
///
/// An image can be encoded a band of rows at a time, from its top: each band
/// but the last is a multiple of 4 rows, and is given the last row of blocks
/// of the band before it as `params->above`. The blocks are then those of
/// the whole image.
///
/// # Safety
///
/// `settings` is NULL, or points to a `pnblock_bc7_settings` whose
/// `struct_size` is set, as `pixels`, `params` and `report` each are to
/// theirs. `pixels->data` is NULL or `size` readable bytes, `blocks` NULL or
/// `blocks_size` writable bytes that nothing else uses during the call, which
/// need not be initialised, and `params->above` NULL or `above_size` readable
/// bytes. `params->scratch` is NULL, or from `pnblock_bc7_scratch_new` and
/// used by no other call, and `params->pool` NULL or a pool from
/// `pnblock_pool_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_bc7_encode(
    settings: *const pnblock_bc7_settings,
    pixels: *const pnblock_pixels,
    blocks: *mut u8,
    blocks_size: usize,
    params: *const pnblock_bc7_encode_params,
    report: *mut pnblock_bc7_report,
) -> pnblock_status {
    let mut used = ptr::null_mut();
    let status = guard(|| {
        let out = if report.is_null() {
            None
        } else {
            // SAFETY: as this function's contract.
            Some(unsafe { Out::new(report) }?)
        };
        // SAFETY: as this function's contract.
        let settings = unsafe { pnblock_bc7_settings::read(settings) }?.unwrap_or_default();
        // SAFETY: as this function's contract.
        let pixels = unsafe { read_in(pixels) }?;
        // SAFETY: as this function's contract.
        let params = unsafe { read_optional(params) }?;
        let (above, flags, pool) = params.map_or(((ptr::null(), 0), 0, ptr::null()), |p| {
            used = p.scratch;
            ((p.above, p.above_size), p.flags, p.pool)
        });
        if flags & !PNBLOCK_FLIP_ROWS != 0 || !used.is_aligned() || !pool.is_aligned() {
            return Err(PNBLOCK_INVALID_ARGUMENT);
        }
        apart((pixels.data, pixels.size), (blocks, blocks_size))?;
        apart(above, (blocks, blocks_size))?;
        // SAFETY: as this function's contract.
        let image = unsafe { Image::new(&pixels) }?;
        // SAFETY: as this function's contract.
        let above = unsafe { bytes(above.0, above.1) }?;
        // SAFETY: as this function's contract; apart from the pixels and the
        // row above, as checked.
        let blocks = unsafe { bytes_mut(blocks, blocks_size) }?;
        // SAFETY: as this function's contract.
        let scratch = unsafe { used.as_mut() }.map(|s| &mut *s.scratch);
        // SAFETY: as this function's contract.
        let pool = unsafe { pool.as_ref() };
        let flip = flags & PNBLOCK_FLIP_ROWS != 0;
        let done = encode_image(settings, &image, flip, blocks, above, scratch, pool)?;
        if let Some(out) = out {
            out.write(&pnblock_bc7_report::of(&done));
        }
        Ok(())
    });
    if status == PNBLOCK_INTERNAL && !used.is_null() {
        // SAFETY: as this function's contract: no other call uses it.
        unsafe { renew(used) };
    }
    status
}

/// Gives `scratch` memory no encode has touched, after one that panicked
/// may have left its own half set up.
///
/// # Safety
///
/// `scratch` points to a scratch that nothing else uses.
pub(crate) unsafe fn renew(scratch: *mut pnblock_bc7_scratch) {
    guard(|| {
        // SAFETY: as this function's contract.
        unsafe { (*scratch).scratch = Scratch::boxed() };
        Ok(())
    });
}

/// Encodes `image`, or one band of an image, with its rows from the last to
/// the first where `flip` says so, on the threads of `pool` where it is
/// given.
pub(super) fn encode_image(
    settings: Settings,
    image: &Image<'_>,
    flip: bool,
    blocks: &mut [u8],
    above: &[u8],
    scratch: Option<&mut Scratch>,
    pool: Option<&pnblock_pool>,
) -> Result<Report> {
    let encoder = Encoder::new(settings);
    if !flip || blocks.is_empty() {
        encode(&encoder, image.pixels(), blocks, above, scratch, pool)
    } else {
        encode_flipped(&encoder, image, blocks, above, scratch, pool)
    }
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
    above: &[u8],
    scratch: Option<&mut Scratch>,
    pool: Option<&pnblock_pool>,
) -> Result<Report> {
    let mut job = encoder.job(pixels, blocks).below(above);
    if let Some(scratch) = scratch {
        job = job.scratch(scratch);
    }
    #[cfg(feature = "parallel")]
    if let Some(threads) = pnblock_pool::kept(pool) {
        job = job.parallel_in(threads);
    }
    job.encode().map_err(status)
}

/// Encodes `image` with its rows from the last to the first.
///
/// With RDO, which chooses each row of blocks beside the one above, the
/// bands are encoded one after another, each below the last, and each is
/// spread over the pool. Without it, the pool's threads share them.
fn encode_flipped<'b>(
    encoder: &Encoder,
    image: &Image<'_>,
    blocks: &'b mut [u8],
    mut above: &'b [u8],
    mut scratch: Option<&mut Scratch>,
    pool: Option<&pnblock_pool>,
) -> Result<Report> {
    // Every size is checked before the first band is written, and in the
    // order that an upright image's are: the row above comes first.
    let row = usize::try_from(image.width.div_ceil(4))
        .ok()
        .and_then(|across| across.checked_mul(Format::Bc7.block_bytes()))
        .ok_or(PNBLOCK_TOO_LARGE)?;
    if !above.is_empty() && above.len() != row {
        return Err(PNBLOCK_BAD_ABOVE_SIZE);
    }
    let across = image.across(Format::Bc7, blocks.len())?;
    if !chooses_beside_above(encoder) {
        let share = Share {
            format: Format::Bc7,
            pool,
            least: least_shared(encoder),
        };
        return super::encode_flipped(
            image,
            blocks,
            &share,
            scratch,
            |pixels, blocks, scratch| {
                encode(encoder, pixels, blocks, &[], scratch.as_deref_mut(), None)
            },
            Report::merge,
        );
    }

    // The rows of blocks in a band: few enough to stay in the cache, or
    // where it is spread over a pool, whose threads run out of work at its
    // end, at least 4 MB of RGBA pixels.
    let rows = if pnblock_pool::threads(pool) < 2 {
        4
    } else {
        (Format::Bc7.block_bytes() * 65536)
            .div_ceil(across)
            .max(128)
    };
    let flip = Flip::new(image, rows);
    let mut copy = flip.room()?;
    let mut total = Report::default();
    for (b, band) in blocks.chunks_mut(rows * across).enumerate() {
        let (pixels, scratch) = (flip.band(&mut copy, b), scratch.as_deref_mut());
        total.merge(&encode(encoder, pixels, band, above, scratch, pool)?);
        above = &band[band.len() - across..];
    }
    Ok(total)
}

/// Whether `encoder` chooses a row of blocks beside the row above it, as RDO
/// does, so that the rows are encoded in order.
#[cfg_attr(
    not(feature = "unstable-rdo"),
    expect(unused_variables, reason = "only RDO reads the row above")
)]
fn chooses_beside_above(encoder: &Encoder) -> bool {
    #[cfg(feature = "unstable-rdo")]
    return encoder.settings().rdo().is_some();
    #[cfg(not(feature = "unstable-rdo"))]
    false
}

/// The blocks an image has for each thread that shares it, at least: about
/// a quarter of a millisecond of work, as `Job::parallel_in` spreads one.
fn least_shared(encoder: &Encoder) -> usize {
    match encoder.settings().effort() {
        Effort::Fastest => 4096,
        Effort::Faster | Effort::Fast => 2048,
        _ => 1024,
    }
}

/// Adds `band`, the report of another band of the same image, to `into`.
///
/// A count that either lacks, of a band that has blocks, is lacking in the sum.
/// A report of zeros, its `struct_size` set, is that of no blocks, to start
/// from. The `psnr` is that of the bands together, to a rounding. It is NaN,
/// not a number, where one with an error is of an earlier header, whose
/// report has no `psnr`.
///
/// # Safety
///
/// Each is NULL, or points to a `pnblock_bc7_report` whose `struct_size` is
/// set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_bc7_report_merge(
    into: *mut pnblock_bc7_report,
    band: *const pnblock_bc7_report,
) -> pnblock_status {
    guard(|| {
        // SAFETY: as this function's contract.
        let a = unsafe { read_in(into) }?;
        // SAFETY: as this function's contract.
        let b = unsafe { read_in(band) }?;
        // SAFETY: as this function's contract.
        let out = unsafe { Out::new(into) }?;
        out.write(&merged(&a, &b));
        Ok(())
    })
}

/// The PSNR of the blocks of `a` and of `b` together: NaN where one with an
/// error has none.
fn merged_psnr(a: &pnblock_bc7_report, b: &pnblock_bc7_report) -> f64 {
    // What a report's pixels weigh, which it doesn't say but its error and its
    // PSNR do between them; none where it has no error to say it.
    let weight = |report: &pnblock_bc7_report| {
        let error = report.error as f64;
        // Read as 0 from the struct of an earlier header, which ends before it.
        let told = report.struct_size > offset_of!(pnblock_bc7_report, psnr);
        let psnr = if told { report.psnr } else { f64::NAN };
        (error != 0.0).then(|| error * 10f64.powf(psnr / 10.0))
    };
    // Those of one without an error weigh as the other's do.
    let like = |report: &pnblock_bc7_report, other: f64, of: &pnblock_bc7_report| {
        // No encode has an error of no pixels, but a caller's struct may.
        other / of.pixels.max(1) as f64 * report.pixels as f64
    };
    let weight = match (weight(a), weight(b)) {
        (Some(a), Some(b)) => a + b,
        (Some(own), None) => own + like(b, own, a),
        (None, Some(own)) => own + like(a, own, b),
        (None, None) => return f64::INFINITY,
    };
    10.0 * (weight / (a.error as f64 + b.error as f64)).log10()
}

/// The report of the blocks of `a` and of `b` together, as
/// [`Report::merge`] gives it.
fn merged(a: &pnblock_bc7_report, b: &pnblock_bc7_report) -> pnblock_bc7_report {
    let empty = |report: &pnblock_bc7_report| report.modes.iter().all(|&blocks| blocks == 0);
    // What both counted, and what one did where the other has no blocks.
    let beside = |counted: u32, other: &pnblock_bc7_report| if empty(other) { counted } else { 0 };
    let counted = a.counted & b.counted | beside(a.counted, b) | beside(b.counted, a);
    let count = |flag: u32, a: u64, b: u64| {
        if counted & flag == 0 {
            0
        } else {
            a.saturating_add(b)
        }
    };
    pnblock_bc7_report {
        struct_size: a.struct_size,
        error: a.error.saturating_add(b.error),
        worst: a.worst.max(b.worst),
        pixels: a.pixels.saturating_add(b.pixels),
        modes: std::array::from_fn(|m| a.modes[m].saturating_add(b.modes[m])),
        over: count(PNBLOCK_COUNTED_OVER, a.over, b.over),
        alpha_clear: count(PNBLOCK_COUNTED_ALPHA, a.alpha_clear, b.alpha_clear),
        alpha_opaque: count(PNBLOCK_COUNTED_ALPHA, a.alpha_opaque, b.alpha_opaque),
        alpha_partial: count(PNBLOCK_COUNTED_ALPHA, a.alpha_partial, b.alpha_partial),
        rewritten: count(PNBLOCK_COUNTED_REWRITTEN, a.rewritten, b.rewritten),
        counted,
        reserved: 0,
        psnr: merged_psnr(a, b),
    }
}
