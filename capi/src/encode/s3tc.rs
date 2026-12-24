//! Pixels to BC1, BC2 and BC3 blocks.

use pnblock::s3tc::{Encoder, Mode, Report, Settings};
use pnblock::{Effort, Pixels, rgtc};

use super::{
    Image, PNBLOCK_COUNTED_OVER, Share, encode_flipped, pnblock_encode_params, read_effort,
    read_metric, read_params,
};
use crate::ffi::{Out, Plain, Result, apart, bytes_mut, guard, read_in, status, versioned};
use crate::format::read_format;
use crate::pool::pnblock_pool;
use crate::types::{PNBLOCK_INVALID_ARGUMENT, PNBLOCK_NO_ENCODER, pnblock_pixels, pnblock_status};

/// `pnblock_s3tc_settings.flags`: count the blocks that decode further than
/// `threshold` from the pixels, in `pnblock_s3tc_report.over`.
pub const PNBLOCK_S3TC_THRESHOLD: u32 = 1 << 0;
/// `pnblock_s3tc_settings.flags`: make the pixels whose alpha is under
/// `alpha_cutoff` transparent, in place of those under 128.
///
/// It applies to `PNBLOCK_FORMAT_BC1_RGBA`, and changes nothing for the other
/// formats.
pub const PNBLOCK_S3TC_ALPHA_CUTOFF: u32 = 1 << 1;
/// `pnblock_s3tc_settings.flags`: let dark pixels take the format's black,
/// which leaves a block's three colours to its brighter pixels.
///
/// It helps where blocks mix black with other colours: text, outlines, or
/// the dark background of an atlas. Most textures take a few percent longer
/// to encode, and one that is dark all over up to seven times as long at the
/// fastest effort.
///
/// Use it only where nothing reads the texture's alpha: in BC1 with alpha
/// the same black is transparent, and Direct3D has only BC1 with alpha.
///
/// It applies to `PNBLOCK_FORMAT_BC1_RGB`, and changes nothing for the other
/// formats.
pub const PNBLOCK_S3TC_BLACK: u32 = 1 << 2;
/// `pnblock_s3tc_settings.flags`: decode every pixel whose alpha is 0 or 255
/// to exactly that, for alpha testing.
///
/// Without it, such a pixel may decode a little off where that serves its
/// block better. With it, other alphas in the same blocks may be a little
/// further off.
///
/// It applies to `PNBLOCK_FORMAT_BC3`, and changes nothing for the other
/// formats, which always keep 0 and 255 exact.
pub const PNBLOCK_S3TC_EXACT_EXTREMES: u32 = 1 << 3;
/// `pnblock_s3tc_settings.flags`: leave the colour of every pixel whose alpha
/// is 0 out of the blocks' colours, of the threshold and of the report.
///
/// The pixels that show come out closer, and a clear pixel decodes to one of
/// its block's colours. It suits a texture whose clear pixels hold colours
/// that mean nothing, as many image editors leave them.
///
/// Do not use it for a texture whose colours are premultiplied by alpha.
/// There a clear pixel must stay black, or its colour is added to what lies
/// behind it.
///
/// It does more than `PNBLOCK_BC7_IGNORE_CLEAR_COLOR`, which leaves the
/// colour out of the threshold alone.
///
/// It applies to `PNBLOCK_FORMAT_BC2` and `PNBLOCK_FORMAT_BC3`, and changes
/// nothing for BC1, whose transparent pixels have no colour.
pub const PNBLOCK_S3TC_IGNORE_CLEAR_COLOR: u32 = 1 << 4;

/// How to encode BC1, BC2 or BC3, which are also known as DXT1, DXT3 and
/// DXT5, and together as S3TC.
///
/// `format` must be set. Zeros in the rest are the defaults:
/// `PNBLOCK_EFFORT_DEFAULT`, every channel counted alike, pixels transparent
/// where their alpha is under 128, and nothing counted but the error.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct pnblock_s3tc_settings {
    /// `sizeof(pnblock_s3tc_settings)`.
    pub struct_size: usize,
    /// The blocks' `pnblock_format`:
    ///
    /// - `PNBLOCK_FORMAT_BC1_RGB`, which looks at no alpha;
    /// - `PNBLOCK_FORMAT_BC1_RGBA`, whose pixels are each opaque or
    ///   transparent, and black where they are transparent;
    /// - `PNBLOCK_FORMAT_BC2`, whose alpha is each pixel's nearest of 16
    ///   steps;
    /// - `PNBLOCK_FORMAT_BC3`, whose alpha is smooth.
    pub format: u32,
    /// A `pnblock_effort`, or 0 for the default.
    pub effort: u32,
    /// A `pnblock_metric`.
    pub metric: u32,
    /// With `PNBLOCK_METRIC_WEIGHTS`, what a unit of squared error counts for
    /// in red, green, blue and alpha. Alpha's changes no fit. BC1 does not
    /// look at it, and for BC2 and BC3 it counts in the error. All 0 is
    /// refused, and so for BC1 are red, green and blue all 0.
    pub weights: [u16; 4],
    /// With `PNBLOCK_S3TC_ALPHA_CUTOFF`, the alpha under which a pixel of
    /// `PNBLOCK_FORMAT_BC1_RGBA` becomes transparent, 0 to 255. With 0, none
    /// does.
    pub alpha_cutoff: u32,
    /// 0, or the `pnblock_effort` that encodes the blocks over the threshold
    /// again: each new block is kept where its error is less. Without
    /// `PNBLOCK_S3TC_THRESHOLD` it changes nothing.
    pub escalation: u32,
    /// With `PNBLOCK_S3TC_THRESHOLD`, the most a channel may differ, 0 to 255.
    /// A channel the metric weighs 0 is not looked at. BC2's alpha is up to 8
    /// off by itself.
    pub threshold: u32,
    /// `PNBLOCK_S3TC_THRESHOLD`, `PNBLOCK_S3TC_ALPHA_CUTOFF`,
    /// `PNBLOCK_S3TC_BLACK`, `PNBLOCK_S3TC_EXACT_EXTREMES` and
    /// `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR`, or 0. One that does not apply to
    /// the format changes nothing.
    pub flags: u32,
    /// Zero.
    pub reserved: u32,
}

/// What an encode did.
///
/// Errors are against what the blocks decode to by `PNBLOCK_PROFILE_EXACT`.
/// For BC1 they are of red, green and blue, over the pixels that are not
/// transparent. For BC2 and BC3 they are of alpha too, over every pixel, but
/// for the colours that `PNBLOCK_S3TC_IGNORE_CLEAR_COLOR` leaves out.
/// They are in the metric's own unit: reports of different metrics do not
/// compare but by their `psnr`. Those of different efforts do.
///
/// No function merges two reports. The error and the counts of an image's
/// bands add up to the whole image's, and its `worst` is the greatest of
/// theirs. `psnr` doesn't add up, and `struct_size` and `counted` stay as they
/// are in each.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct pnblock_s3tc_report {
    /// `sizeof(pnblock_s3tc_report)`.
    pub struct_size: usize,
    /// The squared error of the blocks as they decode, summed.
    pub error: u64,
    /// The same of the block with the most.
    pub worst: u64,
    /// The peak signal-to-noise ratio in decibels, of the channels the error
    /// is of together, each counted by its weight: higher is closer. It is
    /// infinite where the error is 0.
    pub psnr: f64,
    /// The pixels encoded.
    pub pixels: u64,
    /// The pixels encoded as transparent, which the error leaves out. It is 0
    /// for every format but `PNBLOCK_FORMAT_BC1_RGBA`.
    pub transparent: u64,
    /// The blocks encoded.
    pub blocks: u64,
    /// The blocks whose pixels pick from their two endpoints and two colours
    /// between them. Every block of BC2 and BC3 is one of these.
    pub blocks_four: u64,
    /// The blocks whose pixels pick from their two endpoints, the colour
    /// halfway between them, and black. In `PNBLOCK_FORMAT_BC1_RGBA` the
    /// black is transparent.
    pub blocks_three: u64,
    /// The blocks of `PNBLOCK_FORMAT_BC3` whose alphas pick from their two
    /// endpoints and six values between them. This and `alpha_blocks_six`
    /// add up to `blocks` for BC3, and are 0 for the other formats.
    pub alpha_blocks_eight: u64,
    /// The blocks of `PNBLOCK_FORMAT_BC3` whose alphas pick from their two
    /// endpoints, four values between them, 0 and 255.
    pub alpha_blocks_six: u64,
    /// With `PNBLOCK_COUNTED_OVER`, the blocks over the threshold.
    pub over: u64,
    /// Which counts were made: `PNBLOCK_COUNTED_OVER`, or 0. One not made is
    /// 0.
    pub counted: u32,
    /// Written zero; reserved for a later field.
    pub reserved: u32,
}

versioned!(
    pnblock_s3tc_settings => 48,
    pnblock_s3tc_report => 104,
);

// SAFETY: integers alone.
unsafe impl Plain for pnblock_s3tc_settings {
    fn reserved_zero(&self) -> bool {
        self.reserved == 0
    }
}

/// The settings a `pnblock_s3tc_settings` asks for.
fn read_settings(from: &pnblock_s3tc_settings) -> Result<Settings> {
    const KNOWN: u32 = PNBLOCK_S3TC_THRESHOLD
        | PNBLOCK_S3TC_ALPHA_CUTOFF
        | PNBLOCK_S3TC_BLACK
        | PNBLOCK_S3TC_EXACT_EXTREMES
        | PNBLOCK_S3TC_IGNORE_CLEAR_COLOR;
    if from.flags & !KNOWN != 0 {
        return Err(PNBLOCK_INVALID_ARGUMENT);
    }
    let flag = |flag: u32| from.flags & flag != 0;
    let byte = |value: u32| u8::try_from(value).or(Err(PNBLOCK_INVALID_ARGUMENT));
    let (format, effort) = (read_format(from.format)?, read_effort(from.effort)?);
    let metric = read_metric(from.metric, from.weights)?;
    let escalation = match from.escalation {
        0 => None,
        effort => Some(read_effort(effort)?),
    };
    let cutoff = flag(PNBLOCK_S3TC_ALPHA_CUTOFF)
        .then(|| byte(from.alpha_cutoff))
        .transpose()?;
    let threshold = flag(PNBLOCK_S3TC_THRESHOLD)
        .then(|| byte(from.threshold))
        .transpose()?;
    let mut settings = Settings::for_format(format, effort)
        .ok_or(PNBLOCK_NO_ENCODER)?
        .with_metric(metric)
        .with_black(flag(PNBLOCK_S3TC_BLACK))
        .with_exact_extremes(flag(PNBLOCK_S3TC_EXACT_EXTREMES))
        .with_clear_color_ignored(flag(PNBLOCK_S3TC_IGNORE_CLEAR_COLOR));
    if let Some(cutoff) = cutoff {
        settings = settings.with_alpha_cutoff(cutoff);
    }
    if let Some(threshold) = threshold {
        settings = settings.with_threshold(threshold);
    }
    if let Some(effort) = escalation {
        settings = settings.with_escalation(effort);
    }
    Ok(settings)
}

/// `report` as the caller reads it.
fn report_value(report: &Report) -> pnblock_s3tc_report {
    let over = report.over();
    pnblock_s3tc_report {
        struct_size: size_of::<pnblock_s3tc_report>(),
        error: report.error(),
        worst: report.worst(),
        psnr: report.psnr(),
        pixels: report.pixels(),
        transparent: report.transparent(),
        blocks: report.blocks(),
        blocks_four: report.blocks_of(Mode::Four),
        blocks_three: report.blocks_of(Mode::Three),
        alpha_blocks_eight: report.alpha_blocks_of(rgtc::Mode::Eight),
        alpha_blocks_six: report.alpha_blocks_of(rgtc::Mode::Six),
        over: over.unwrap_or(0),
        counted: over.map_or(0, |_| PNBLOCK_COUNTED_OVER),
        reserved: 0,
    }
}

/// Encodes `pixels` into BC1, BC2 or BC3 `blocks`, whichever format
/// `settings` names.
///
/// The pixels are RGBA8, BGRA8 or RGB8, whose alpha counts as 255, at any
/// width and height. `blocks_size` is exactly what `pnblock_blocks_size`
/// gives for them. The same pixels and settings make the same blocks on
/// every machine, with one version of the library.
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
/// `settings` is NULL, or points to a `pnblock_s3tc_settings` whose
/// `struct_size` is set, as `pixels`, `params` and `report` each are to
/// theirs. `pixels->data` is NULL or `size` readable bytes, and `blocks` NULL
/// or `blocks_size` writable bytes that nothing else uses during the call,
/// which need not be initialised. `params->pool` is NULL, or a pool from
/// `pnblock_pool_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_s3tc_encode(
    settings: *const pnblock_s3tc_settings,
    pixels: *const pnblock_pixels,
    blocks: *mut u8,
    blocks_size: usize,
    params: *const pnblock_encode_params,
    report: *mut pnblock_s3tc_report,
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

/// The blocks an image has for each thread that shares it, at least: about a
/// tenth of a millisecond of work, as `Job::parallel_in` spreads one.
fn least_shared(encoder: &Encoder) -> usize {
    match encoder.settings().effort() {
        Effort::Fastest => 32_768,
        Effort::Faster => 16_384,
        Effort::Fast => 4_096,
        _ => 2_048,
    }
}
