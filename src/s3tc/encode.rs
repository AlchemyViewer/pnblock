//! Encoding an image to BC1, BC2 or BC3: [`Encoder`] reads a caller's pixels,
//! and each block's colours are fitted to a colour block. That is all of a
//! block of BC1, and the second half of the others', after their [`alpha`].
//!
//! Reading and fitting are apart. A fit takes a block's colours, which of them
//! count and how much each channel does ([`colors::Colors`], or sixteen blocks
//! of them in a [`fit::Batch`]), and never an image, so that one encoder of a
//! colour block serves all three.
//! Its error is exact, in whole numbers, against what the reference decoder
//! makes of the block by the exact profile.
//!
//! [`solid`] looks up the best block of one colour, [`exhaustive`] finds the
//! best there is of any, and [`fit`] a good one, for sixteen blocks at once.
//! [`black`] gives dark pixels BC1's black where the settings allow it.

mod alpha;
mod black;
pub(crate) mod colors;
pub(crate) mod exhaustive;
pub(crate) mod fit;
#[cfg(feature = "parallel")]
mod job;
mod over;
mod read;
mod report;
mod settings;
pub(crate) mod solid;
#[cfg(test)]
mod tests;
mod weigh;

use fearless_simd::dispatch;
use fearless_simd::prelude::*;

use super::block::Color;
use crate::encode::color::check;
use crate::encode::color::texels::Texels;
use crate::encode::size::{Size, readable};
use crate::encode::{REFERENCE, no_reference};
use crate::error::Error;
use crate::format::Format;
use crate::level::Level;
use crate::pixels::Pixels;
use colors::{Colors, Palettes};
use fit::{Batch, Fits, How, LANES, Plan};
#[cfg(feature = "parallel")]
pub use job::Job;
use over::Stored;
pub use report::Report;
use settings::LeftOut;
pub use settings::Settings;
use weigh::Counting;

/// A block, and how far it decodes from the colours it was fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fitted {
    pub(crate) block: Color,
    /// The weighted squared error of the pixels that count.
    pub(crate) error: u64,
}

/// An encoder of BC1, BC2 and BC3 images.
///
/// It turns [`Pixels`] of RGBA8, BGRA8 or RGB8 into blocks as its [`Settings`]
/// say, and each encode returns a [`Report`]. For an encode that needs no
/// settings but an effort, [`pnblock::encode`](crate::encode) is shorter.
///
/// The same pixels and settings make the same blocks on every machine and
/// every instruction set, with the same version of pnblock. A later release
/// may write different, better blocks.
///
/// An encoder holds only its settings. It's small, can be copied, and can be
/// shared between threads. An encode allocates nothing, and needs up to 31 KB
/// of stack in an optimised x86-64 build, or 160 KB at
/// [`Effort::Reference`](crate::Effort::Reference).
///
/// ```
/// use pnblock::s3tc::{Encoder, Settings};
/// use pnblock::{Effort, Format, PixelFormat, Pixels};
///
/// // An image of 8×8 pixels, as an image loader gives it.
/// let rgba = [90u8, 160, 220, 255].repeat(8 * 8);
/// let pixels = Pixels::new(&rgba, 8, 8, 8 * 4, PixelFormat::Rgba8);
///
/// let encoder = Encoder::new(Settings::bc1(Effort::Default));
/// let mut blocks = vec![0; Format::Bc1Rgb.blocks_len(8, 8).unwrap()];
/// let report = encoder.encode(pixels, &mut blocks)?;
/// assert_eq!(report.blocks(), 4);
/// # Ok::<(), pnblock::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Encoder {
    settings: Settings,
    counting: Counting,
    /// The instruction set the vector code runs on where the encoder is
    /// held to one; otherwise the machine's best, found at each encode.
    level: Option<fearless_simd::Level>,
}

impl Encoder {
    /// Creates an encoder with `settings`.
    #[must_use]
    pub const fn new(settings: Settings) -> Self {
        Self {
            settings,
            counting: Counting::of(settings.metric(), settings.alpha_apart()),
            level: None,
        }
    }

    /// Creates an encoder with `settings`, pinned to `level`.
    ///
    /// Returns `None` if the CPU doesn't support `level`.
    ///
    /// [`Level::available`] lists the levels the CPU supports. The level
    /// changes how fast an encode runs, but never what it writes: every level
    /// makes the same blocks.
    #[must_use]
    pub fn at(settings: Settings, level: Level) -> Option<Self> {
        Some(Self {
            level: Some(level.within(crate::level::best())?),
            ..Self::new(settings)
        })
    }

    /// Returns the instruction set the encoder's SIMD code runs on.
    ///
    /// It is the level the encoder is pinned to ([`Encoder::at`]), or the
    /// machine's best, and `None` where that is none of [`Level`]'s.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        crate::level::named(self.vectors())
    }

    /// Returns the settings the encoder was made with.
    #[must_use]
    pub const fn settings(&self) -> Settings {
        self.settings
    }

    /// Encodes the image `pixels` into `blocks`, and returns a report of the
    /// blocks written.
    ///
    /// `blocks` must be exactly
    /// [`Format::blocks_len`](crate::Format::blocks_len) bytes long, for the
    /// settings' format: a block for each 4×4 tile of the image, in rows from
    /// the top left. Where the width or height isn't a multiple of 4, the
    /// blocks at the edges are fitted to the pixels there are.
    ///
    /// A block of one colour decodes to the nearest colour the format can
    /// give it, at every effort. With the channels counted alike, none is off
    /// by more than 1, or by more than 2 in a block with a transparent pixel.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is:
    ///
    /// - [`Error::Source`] if the pixels aren't RGBA8, BGRA8 or RGB8;
    /// - [`Error::Blocks`] if `blocks` isn't the image's size;
    /// - [`Error::Stride`] if the image's stride is less than a row of its
    ///   pixels;
    /// - [`Error::Pixels`] if the image's buffer is too short for its rows;
    /// - [`Error::TooLarge`] if the image is larger than this platform can
    ///   address.
    pub fn encode(&self, pixels: Pixels<'_>, blocks: &mut [u8]) -> Result<Report, Error> {
        self.run(&pixels, blocks, true)
    }

    /// Starts an encode of the image `pixels` into `blocks`, with options.
    ///
    /// The [`Job`] it returns can be spread over a thread pool
    /// ([`Job::parallel`], [`Job::parallel_in`]), and [`Job::encode`] runs
    /// it.
    ///
    /// Needs the `parallel` feature.
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[inline]
    pub fn job<'a>(&'a self, pixels: Pixels<'a>, blocks: &'a mut [u8]) -> Job<'a> {
        Job::new(self, pixels, blocks)
    }

    /// The instruction set the vector code runs on.
    fn vectors(&self) -> fearless_simd::Level {
        self.level.unwrap_or_else(crate::level::best)
    }

    /// [`Encoder::encode`], its report's error only where `measured`.
    pub(crate) fn run(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
        measured: bool,
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, blocks)? else {
            return Ok(self.of_nothing());
        };
        Ok(if self.settings.format().block_bytes() == 8 {
            let (blocks, _) = blocks.as_chunks_mut::<8>();
            self.blocks(pixels, blocks, across, measured)
        } else {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.blocks(pixels, blocks, across, measured)
        })
    }

    /// The blocks across the image `pixels`; none where it has no blocks. An
    /// [`Error`] where the format is not encoded from such pixels, or a size
    /// is wrong.
    fn sized(&self, pixels: &Pixels<'_>, blocks: &[u8]) -> Result<Option<usize>, Error> {
        let format = self.settings.format();
        readable(format, pixels)?;
        Size::of(format, pixels, blocks)?.across(pixels)
    }

    /// The report of an image of no blocks.
    fn of_nothing(&self) -> Report {
        let report = Report::default();
        match self.settings.threshold() {
            Some(_) => report.with_over(0),
            None => report,
        }
    }

    /// Encodes `pixels`, an image of `across` blocks a row whose sizes are
    /// checked, into `blocks`, and holds them to the settings' threshold.
    fn blocks<const BYTES: usize>(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
        measured: bool,
    ) -> Report {
        let mut report = self.fitted(pixels, blocks, across, measured);
        self.hold(pixels, blocks, across, &mut report);
        report
    }

    /// [`Encoder::blocks`], but for the threshold.
    fn fitted<const BYTES: usize>(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
        measured: bool,
    ) -> Report {
        let counting = &self.counting;
        let count = u64::from(pixels.width) * u64::from(pixels.height);
        if BYTES == 8 {
            let report = self.colored(pixels, blocks, across, measured);
            return report.of_image(count, counting.sum(), counting.factor);
        }
        // Each row of blocks is made whole, its two halves and what they come
        // to, while its pixels are at hand.
        let mut report = Report::default();
        // The pixels whose colour counts nowhere.
        let mut unseen = 0;
        for (row, blocks) in blocks.chunks_mut(across).enumerate() {
            let pixels = &pixels.block_row(row);
            alpha::encode(self.vectors(), &self.settings, pixels, blocks);
            let mut own = self.colored(pixels, blocks, across, false).of_four();
            if measured {
                let stored = Stored::of(self.settings.format());
                let weigh = &counting.own;
                let shown = self.settings.left_out() == Some(LeftOut::Clear);
                let level = self.vectors();
                let (error, worst) =
                    check::measure(level, stored, pixels, blocks, across, weigh, shown);
                own = own.with_errors(error, worst);
                if shown {
                    unseen += alpha::clear(pixels);
                }
            }
            if self.settings.format() == Format::Bc3 {
                own = own.with_alpha(alpha::modes(blocks));
            }
            report.merge(&own);
        }
        let colors = counting.sum() - counting.own.weights[3];
        report
            .of_image(count, counting.sum(), 1)
            .without(unseen, colors)
    }

    /// Fits the colours of [`Encoder::fitted`]'s blocks, into the last eight
    /// bytes of each.
    fn colored<const BYTES: usize>(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
        measured: bool,
    ) -> Report {
        let settings = &self.settings;
        if let Some(plan) = Plan::of(settings.effort()) {
            let how = How {
                weights: self.counting.fit,
                palettes: settings.palettes(),
                measured,
            };
            let left_out = settings.left_out();
            dispatch!(self.vectors(), simd => {
                planned(simd, pixels, (blocks, across), (&plan, &how), left_out)
            })
        } else if REFERENCE {
            self.searched(pixels, blocks, across)
        } else {
            no_reference()
        }
    }

    /// The colours of `texels`, as the settings have them fitted.
    fn colors(&self, texels: &Texels) -> Colors {
        let (settings, weights) = (&self.settings, self.counting.fit);
        match settings.left_out() {
            Some(LeftOut::Transparent(cutoff)) => Colors::cut_out(texels, weights, cutoff),
            Some(LeftOut::Clear) => Colors::shown(texels, weights, settings.palettes()),
            None => Colors::new(texels, weights, settings.palettes()),
        }
    }

    /// [`Encoder::colored`] by the exhaustive search, a block at a time.
    fn searched<const BYTES: usize>(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
    ) -> Report {
        let mut report = Report::default();
        let level = self.vectors();
        for (n, block) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let colors = self.colors(&texels);
            let best = exhaustive::best(level, &colors);
            *color_half(block) = best.block.pack();
            let transparent = colors.clear.count_ones();
            report.count_one(best.block.mode(), best.error, transparent);
        }
        report
    }
}

/// [`Encoder::colored`] by a plan, sixteen blocks at a time.
#[inline(always)]
fn planned<S: Simd, const BYTES: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    (blocks, across): (&mut [[u8; BYTES]], usize),
    (plan, how): (&Plan, &How),
    left_out: Option<LeftOut>,
) -> Report {
    let mut report = Report::default();
    let mut batch = Batch::new();
    let mut fits = Fits::NONE;
    for (row, blocks) in blocks.chunks_mut(across).enumerate() {
        for (n, run) in blocks.chunks_mut(LANES).enumerate() {
            let (at, count) = ([4 * LANES * n, 4 * row], run.len());
            read::batch(simd, pixels, at, count, left_out, &mut batch);
            if how.palettes == Palettes::Black {
                fits = black::blocks(simd, &batch, plan, how);
            } else {
                batch.blocks_into(simd, plan, how, &mut fits);
            }
            put(&fits, run);
            report.count(&fits, count, batch.transparent(count), how.measured);
        }
    }
    report
}

/// The half of a block that holds its colours: the last eight bytes, after
/// the alpha of a format that has it apart.
#[inline(always)]
fn color_half<const BYTES: usize>(block: &mut [u8; BYTES]) -> &mut [u8; 8] {
    let (halves, _) = block.as_chunks_mut::<8>();
    &mut halves[BYTES / 8 - 1]
}

/// Puts the colours of the first blocks of `fits` in `run`, as many as it
/// holds.
#[inline(always)]
fn put<const BYTES: usize>(fits: &Fits, run: &mut [[u8; BYTES]]) {
    if BYTES == 8 && run.len() == LANES {
        // All at once, as two vectors.
        let (halves, _) = run.as_flattened_mut().as_chunks_mut::<{ 4 * LANES }>();
        for (half, own) in halves.iter_mut().zip(fits.bytes()) {
            *half = *own;
        }
        return;
    }
    for (lane, block) in run.iter_mut().enumerate() {
        *color_half(block) = *fits.block(lane);
    }
}

#[cfg(feature = "std")]
impl Encoder {
    /// Encodes the image `pixels` into a new buffer.
    ///
    /// Returns the blocks, and a report of them.
    ///
    /// It writes what [`Encoder::encode`] writes, and sizes the buffer for
    /// you. Needs the `std` feature, which is on by default.
    ///
    /// ```
    /// use pnblock::s3tc::{Encoder, Settings};
    /// use pnblock::{Effort, PixelFormat, Pixels};
    ///
    /// // A cut-out of 4×4 pixels: the top half shows, and the rest doesn't.
    /// let mut rgba = [60u8, 140, 40, 255].repeat(4 * 4);
    /// for pixel in rgba[32..].chunks_mut(4) {
    ///     pixel[3] = 0;
    /// }
    /// let pixels = Pixels::packed(&rgba, 4, 4, PixelFormat::Rgba8);
    ///
    /// let encoder = Encoder::new(Settings::bc1_alpha(Effort::Default));
    /// let (blocks, report) = encoder.encode_to_vec(pixels)?;
    /// assert_eq!(blocks.len(), 8);
    /// assert_eq!(report.transparent(), 8);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::encode`], but for [`Error::Blocks`].
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn encode_to_vec(&self, pixels: Pixels<'_>) -> Result<(std::vec::Vec<u8>, Report), Error> {
        let mut blocks = crate::encode::size::buffer(self.settings.format(), &pixels)?;
        let report = self.encode(pixels, &mut blocks)?;
        Ok((blocks, report))
    }
}

impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("level", &self.level())
            .finish_non_exhaustive()
    }
}
