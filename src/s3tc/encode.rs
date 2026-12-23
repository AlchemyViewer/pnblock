//! Encoding an image to BC1: [`Encoder`] reads a caller's pixels, and each
//! block's colours are fitted to a colour block.
//!
//! Reading and fitting are apart. A fit takes a block's colours, which of them
//! count and how much each channel does ([`colors::Colors`], or sixteen blocks
//! of them in a [`fit::Batch`]), and never an image, so that one encoder of a
//! colour block serves BC1 now, and the colour of BC2 and BC3 when they come.
//! Its error is exact, in whole numbers, against what the reference decoder
//! makes of the block by the exact profile.
//!
//! [`solid`] looks up the best block of one colour, [`exhaustive`] finds the
//! best there is of any, and [`fit`] a good one, for sixteen blocks at once.
//! [`black`] gives dark pixels BC1's black where the settings allow it.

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
use super::palette;
use crate::encode::color::texels::Texels;
use crate::encode::size::{Size, readable};
use crate::error::Error;
use crate::level::Level;
use crate::pixels::Pixels;
use crate::profile::Profile;
use colors::{Colors, Palettes};
use fit::{Batch, How, LANES, Plan};
#[cfg(feature = "parallel")]
pub use job::Job;
pub use report::Report;
pub use settings::Settings;
use weigh::Counting;

/// A block, and how far it decodes from the colours it was fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fitted {
    pub(crate) block: Color,
    /// The weighted squared error of the pixels that count.
    pub(crate) error: u32,
}

/// An encoder of BC1 images.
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
/// shared between threads. An encode allocates nothing, and needs up to 25 KB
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
            counting: Counting::of(settings.metric(), settings.effort()),
            level: None,
        }
    }

    /// Creates an encoder with `settings`, pinned to `level`, or `None` if the
    /// CPU doesn't support it.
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

    /// Returns the instruction set the encoder's SIMD code runs on, or `None`
    /// where that is none of [`Level`]'s. It is the level the encoder is
    /// pinned to ([`Encoder::at`]), or the machine's best.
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
        let (blocks, _) = blocks.as_chunks_mut::<8>();
        Ok(self.blocks(pixels, blocks, across, measured))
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
    fn blocks(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 8]],
        across: usize,
        measured: bool,
    ) -> Report {
        let mut report = self.fitted(pixels, blocks, across, measured);
        self.hold(pixels, blocks, across, &mut report);
        report
    }

    /// [`Encoder::blocks`], but for the threshold.
    fn fitted(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 8]],
        across: usize,
        measured: bool,
    ) -> Report {
        let (settings, counting) = (&self.settings, &self.counting);
        let mut report = if let Some(plan) = Plan::of(settings.effort()) {
            let how = How {
                weights: counting.fit,
                palettes: settings.palettes(),
                measured: measured && counting.factor.is_some(),
            };
            let cutoff = settings.cutoff();
            dispatch!(self.vectors(), simd => {
                planned(simd, pixels, (blocks, across), (&plan, &how), cutoff)
            })
        } else {
            self.searched(pixels, blocks, across)
        };
        if measured && counting.factor.is_none() {
            let (error, worst) = self.measured(pixels, blocks, across);
            report = report.with_errors(error, worst);
        }
        let count = u64::from(pixels.width) * u64::from(pixels.height);
        report.of_image(count, counting.sum(), counting.factor.unwrap_or(1))
    }

    /// The colours of `texels`, as the settings have them fitted.
    fn colors(&self, texels: &Texels) -> Colors {
        let (settings, weights) = (&self.settings, self.counting.fit);
        match settings.cutoff() {
            Some(cutoff) => Colors::cut_out(texels, weights, cutoff),
            None => Colors::new(texels, weights, settings.palettes()),
        }
    }

    /// [`Encoder::fitted`] by the exhaustive search, a block at a time.
    fn searched(&self, pixels: &Pixels<'_>, blocks: &mut [[u8; 8]], across: usize) -> Report {
        let mut report = Report::default();
        let level = self.vectors();
        for (n, block) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let colors = self.colors(&texels);
            let best = exhaustive::best(level, &colors);
            *block = best.block.pack();
            let transparent = colors.clear.count_ones();
            report.count_one(best.block.mode(), u64::from(best.error), transparent);
        }
        report
    }

    /// The error of `blocks` by the metric's own weights, and that of the
    /// block with the most, each decoded and measured alone.
    fn measured(&self, pixels: &Pixels<'_>, blocks: &[[u8; 8]], across: usize) -> (u64, u64) {
        let (mut error, mut worst) = (0, 0);
        for (n, block) in blocks.iter().enumerate() {
            let mut texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            texels.mask &= !self.colors(&texels).clear;
            let block = Color::parse(block);
            let [first, second] = block.ends;
            let palette = palette::colors(Profile::Exact, first, second, first > second);
            let decoded = block.codes.map(|code| palette[usize::from(code)]);
            let one = texels.error(&decoded, &self.counting.own.weights);
            error += one;
            worst = worst.max(one);
        }
        (error, worst)
    }
}

/// [`Encoder::fitted`] by a plan, sixteen blocks at a time.
#[inline(always)]
fn planned<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    (blocks, across): (&mut [[u8; 8]], usize),
    (plan, how): (&Plan, &How),
    cutoff: Option<u8>,
) -> Report {
    let mut report = Report::default();
    let mut batch = Batch::new();
    for (row, blocks) in blocks.chunks_mut(across).enumerate() {
        for (n, run) in blocks.chunks_mut(LANES).enumerate() {
            let (at, count) = ([4 * LANES * n, 4 * row], run.len());
            read::batch(simd, pixels, at, count, cutoff, &mut batch);
            let fits = if how.palettes == Palettes::Black {
                black::blocks(simd, &batch, plan, how)
            } else {
                batch.blocks(simd, plan, how)
            };
            for (lane, block) in run.iter_mut().enumerate() {
                *block = *fits.block(lane);
            }
            report.count(&fits, count, batch.transparent(count));
        }
    }
    report
}

#[cfg(feature = "std")]
impl Encoder {
    /// Encodes the image `pixels` into a new buffer, and returns the blocks
    /// and a report of them.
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
