//! Encoding an image to BC6H: [`Encoder`] reads a caller's pixels by
//! [the rules](input) that make them values a block can hold, and each block
//! of them is fitted.
//!
//! Reading and fitting are apart. [`quick`] fits sixteen blocks at once, and
//! [`exhaustive`] finds the best block there is for one, as near as can be
//! told. That search has the fits of a mode of one subset ([`fit`]) and of two
//! ([`two`]), and those the pixels that share a line ([`part`]), where a fit of
//! them begins ([`shapes`]), and the endpoints that a mode can store
//! ([`grid`]).
//!
//! What an error in each value counts for is a number for each pixel and
//! channel ([`texels`]). A block of one colour is coded by a rule ([`solid`]).
//! A block's bytes are its [`Fields`]' to write.

pub(crate) mod exhaustive;
pub(crate) mod fit;
pub(crate) mod grid;
pub(crate) mod input;
#[cfg(feature = "parallel")]
mod parallel;
pub(crate) mod part;
pub(crate) mod quick;
mod read;
mod report;
mod settings;
pub(crate) mod shapes;
pub(crate) mod solid;
#[cfg(test)]
mod tests;
pub(crate) mod texels;
pub(crate) mod two;

use fearless_simd::dispatch;
use fearless_simd::prelude::*;

use super::fields::Fields;
use crate::encode::job::job;
use crate::encode::size::{Size, readable};
use crate::encode::{Effort, REFERENCE, no_reference};
use crate::error::Error;
use crate::level::Level;
use crate::pixels::Pixels;
use quick::{Batch, Fits, LANES, Plan, Twos};
pub use report::Report;
pub use settings::Settings;

/// A block, and its error against the values it was fitted to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fitted {
    pub(crate) fields: Fields,
    /// The squared error of every value by its weight. Where the weights are
    /// whole numbers it is one too, and exact.
    pub(crate) error: f64,
}

/// An encoder of BC6H images.
///
/// It turns [`Pixels`] of half floats ([`Rgba16f`]) or single floats
/// ([`Rgba32f`]) into blocks as its [`Settings`] say, and each encode returns a
/// [`Report`]. Alpha isn't read: BC6H has none.
///
/// Numbers the format can't hold are changed first:
///
/// - NaN becomes 0.
/// - Infinity, and anything over 65,504, becomes 65,504. Under -65,504 it
///   becomes -65,504.
/// - In the unsigned format, anything under 0 becomes 0.
/// - Single floats are rounded to the nearest half float.
///
/// A block of 4×4 pixels all alike decodes to exactly their half floats, at
/// every effort.
///
/// The same pixels and settings make the same blocks on every machine and
/// every instruction set, with the same version of pnblock. A later release
/// may write different, better blocks.
///
/// An encoder holds only its settings. It's small, can be copied, and can be
/// shared between threads. An encode allocates nothing. In an optimised x86-64
/// build it needs up to 75 KB of stack, or 32 KB at [`Effort::Fastest`] and
/// 175 KB at [`Effort::Reference`].
///
/// ```
/// use pnblock::bc6h::{Encoder, Settings};
/// use pnblock::{Effort, Format, PixelFormat, Pixels};
///
/// // A patch of bright sky, 8×8 pixels of four floats each.
/// let sky: Vec<u8> = [2.5f32, 4.0, 9.0, 1.0]
///     .iter()
///     .flat_map(|value| value.to_le_bytes())
///     .collect();
/// let sky = sky.repeat(8 * 8);
/// let pixels = Pixels::packed(&sky, 8, 8, PixelFormat::Rgba32f);
///
/// let encoder = Encoder::new(Settings::bc6h(Effort::Fastest));
/// let mut blocks = vec![0; Format::Bc6hUfloat.blocks_len(8, 8).unwrap()];
/// let report = encoder.encode(pixels, &mut blocks)?;
/// assert_eq!(report.blocks(), 4);
/// assert_eq!(report.error(), 0.0);
/// # Ok::<(), pnblock::Error>(())
/// ```
///
/// [`Rgba16f`]: crate::PixelFormat::Rgba16f
/// [`Rgba32f`]: crate::PixelFormat::Rgba32f
#[derive(Clone, Copy)]
pub struct Encoder {
    settings: Settings,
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
            settings,
            level: Some(level.within(crate::level::best())?),
        })
    }

    /// Returns the instruction set the encoder's SIMD code runs on.
    ///
    /// It is the level the encoder is pinned to ([`Encoder::at`]), or the
    /// machine's best, and `None` where that is none of [`Level`]'s.
    ///
    /// Every effort but [`Effort::Reference`], which is scalar code, runs at
    /// this level.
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
    /// [`Format::blocks_len`](crate::Format::blocks_len) bytes long: 16 bytes
    /// for each 4×4 tile of the image, in rows from the top left. Where the
    /// width or height isn't a multiple of 4, the blocks at the edges are
    /// fitted to the pixels there are.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is:
    ///
    /// - [`Error::Source`] if the pixels aren't half or single floats with four
    ///   channels;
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
    /// (`Job::parallel` and `Job::parallel_in`, with the `parallel` feature),
    /// and [`Job::encode`] runs it.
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
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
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

    /// Encodes `pixels`, an image of `across` blocks a row whose sizes are
    /// checked, into `blocks`; the report's error only where `measured`.
    fn blocks(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        across: usize,
        measured: bool,
    ) -> Report {
        let effort = self.settings.effort();
        let report = if effort == Effort::Reference {
            if !REFERENCE {
                no_reference()
            }
            searched(pixels, blocks, across, self.settings.format().is_signed())
        } else {
            let plan = Plan::of(effort);
            let shape = (across, plan, measured);
            if plan.has_two() {
                self.planned_twos(pixels, blocks, shape)
            } else {
                self.planned(pixels, blocks, shape, None)
            }
        };
        report.of_image(u64::from(pixels.width) * u64::from(pixels.height))
    }

    /// [`Encoder::blocks`] by a plan that has two subsets.
    ///
    /// Out of line, so that a plan of one has none of the stack this takes.
    #[inline(never)]
    fn planned_twos(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        shape: (usize, &Plan, bool),
    ) -> Report {
        self.planned(pixels, blocks, shape, Some(&mut Twos::new()))
    }

    /// [`Encoder::blocks`] by a plan.
    ///
    /// What the blocks are fitted in is made here, once: each instruction set's
    /// code would have stack of its own for it. Out of line, so that the search
    /// has none of it.
    #[inline(never)]
    fn planned(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        shape: (usize, &Plan, bool),
        twos: Option<&mut Twos>,
    ) -> Report {
        let room = (&mut Batch::new(), &mut Fits::new(), twos);
        if self.settings.format().is_signed() {
            dispatch!(self.vectors(), simd => planned::<_, true>(simd, pixels, blocks, shape, room))
        } else {
            dispatch!(self.vectors(), simd => planned::<_, false>(simd, pixels, blocks, shape, room))
        }
    }
}

/// [`Encoder::planned`] sixteen blocks at a time, in the format that is `SIGNED`
/// or not.
#[inline(always)]
fn planned<S: Simd, const SIGNED: bool>(
    simd: S,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    (across, plan, measured): (usize, &Plan, bool),
    (batch, fits, mut twos): (&mut Batch, &mut Fits, Option<&mut Twos>),
) -> Report {
    let mut report = Report::default();
    for (row, blocks) in blocks.chunks_mut(across).enumerate() {
        for (n, run) in blocks.chunks_mut(LANES).enumerate() {
            let at = [4 * LANES * n, 4 * row];
            read::batch::<S, SIGNED>(simd, pixels, at, run.len(), batch);
            batch.blocks::<S, SIGNED>(simd, plan, measured, fits, twos.as_deref_mut());
            for (lane, block) in run.iter_mut().enumerate() {
                *block = fits.block(lane);
                report.count(if measured { fits.error(lane) } else { 0 });
            }
        }
    }
    report
}

/// [`Encoder::blocks`] by the search for the best, a block at a time.
///
/// Out of line, so that no other encode has the stack this takes.
#[inline(never)]
fn searched(pixels: &Pixels<'_>, blocks: &mut [[u8; 16]], across: usize, signed: bool) -> Report {
    let mut report = Report::default();
    for (n, block) in blocks.iter_mut().enumerate() {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let best = exhaustive::best(&read::texels(pixels, left, top, signed));
        *block = best.fields.pack();
        report.count(best.error as u64);
    }
    report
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

job! {
    /// ```
    /// use pnblock::bc6h::{Encoder, Settings};
    /// use pnblock::{Effort, PixelFormat, Pixels};
    ///
    /// // A black image of 4×4 pixels, four half floats each.
    /// let black = [0u8; 4 * 4 * 8];
    /// let pixels = Pixels::packed(&black, 4, 4, PixelFormat::Rgba16f);
    ///
    /// let encoder = Encoder::new(Settings::bc6h(Effort::Fastest));
    /// let mut blocks = [0; 16];
    /// let report = encoder.job(pixels, &mut blocks).encode()?;
    /// assert_eq!(report.blocks(), 1);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
}
