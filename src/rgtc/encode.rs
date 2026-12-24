//! Encoding an image to BC4 or BC5: [`Encoder`] reads a channel or two of a
//! caller's pixels, and each channel's values are fitted to blocks of their
//! own.
//!
//! Reading and fitting are apart. A fit takes sixteen values of one channel
//! and a weight for each ([`values::Values`], or sixteen blocks of them in a
//! [`fit::Batch`]) and never an image, so that the one encoder of a channel
//! serves BC4, each half of BC5's block and BC3's alpha. The error of a
//! block is exact, in whole numbers, against what the reference decoder
//! makes of it.
//!
//! [`exhaustive`] finds the best block there is, and [`fit`] a good one,
//! for sixteen blocks at once.

pub(crate) mod exhaustive;
pub(crate) mod fit;
#[cfg(feature = "parallel")]
mod job;
mod read;
mod report;
#[cfg(test)]
mod tests;
pub(crate) mod values;

use fearless_simd::dispatch;
use fearless_simd::prelude::*;

use super::block::{Block, Mode};
use crate::encode::size::{Size, readable};
use crate::encode::{Effort, REFERENCE, no_reference};
use crate::error::Error;
use crate::format::Format;
use crate::level::Level;
use crate::pixels::Pixels;
use fit::bytes::ByteBatch;
use fit::floats::FloatBatch;
use fit::{Batch, Begun, Fits, How, LANES, NEVER, Plan, Stage};
#[cfg(feature = "parallel")]
pub use job::Job;
use read::Slot;
pub use report::Report;

/// A block, and how far it decodes from the values it was fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fitted {
    pub(crate) block: Block,
    /// The weighted squared error, on the scale of the values' source.
    pub(crate) error: u64,
}

/// A channel of an image's pixels ([`Settings::with_channel`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Channel {
    /// Red, the first channel of an RGBA8 pixel.
    #[default]
    Red,
    /// Green.
    Green,
    /// Blue.
    Blue,
    /// Alpha. It is 255 at every pixel of an RGB8 image.
    Alpha,
}

/// How an [`Encoder`] encodes, and to which format.
///
/// Start from the format you want, with an [`Effort`], and add what you need
/// with the `with_*` methods:
///
/// ```
/// use pnblock::rgtc::{Channel, Settings};
/// use pnblock::{Effort, Format};
///
/// // The roughness of a glTF material, which is the green channel of its
/// // packed map.
/// let settings = Settings::bc4(Effort::Default).with_channel(Channel::Green);
/// assert_eq!(settings.format(), Format::Bc4Unorm);
/// ```
// `Eq` and `Hash` are promises once published: every option, now and later,
// carries integers, never floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// One of the four [`Settings::for_format`] takes.
    format: Format,
    effort: Effort,
    channel: Channel,
    exact_extremes: bool,
}

impl Settings {
    /// The settings of `effort` for `format`, one of this module's.
    const fn new(format: Format, effort: Effort) -> Self {
        Self {
            format,
            effort,
            channel: Channel::Red,
            exact_extremes: false,
        }
    }

    /// Creates settings for BC4: one channel, from 0 to 1
    /// ([`Format::Bc4Unorm`]).
    ///
    /// It holds roughness, metalness, occlusion, a mask or a height map.
    #[must_use]
    pub const fn bc4(effort: Effort) -> Self {
        Self::new(Format::Bc4Unorm, effort)
    }

    /// Creates settings for signed BC4: one channel, from -1 to 1
    /// ([`Format::Bc4Snorm`]).
    #[must_use]
    pub const fn bc4_snorm(effort: Effort) -> Self {
        Self::new(Format::Bc4Snorm, effort)
    }

    /// Creates settings for BC5: two channels, each from 0 to 1
    /// ([`Format::Bc5Unorm`]).
    ///
    /// It holds a normal map's X and Y, and the shader works out Z.
    #[must_use]
    pub const fn bc5(effort: Effort) -> Self {
        Self::new(Format::Bc5Unorm, effort)
    }

    /// Creates settings for signed BC5: two channels, each from -1 to 1
    /// ([`Format::Bc5Snorm`]).
    #[must_use]
    pub const fn bc5_snorm(effort: Effort) -> Self {
        Self::new(Format::Bc5Snorm, effort)
    }

    /// Creates settings for `format`, or returns `None` if it isn't BC4 or
    /// BC5.
    #[must_use]
    pub const fn for_format(format: Format, effort: Effort) -> Option<Self> {
        match format {
            Format::Bc4Unorm | Format::Bc4Snorm | Format::Bc5Unorm | Format::Bc5Snorm => {
                Some(Self::new(format, effort))
            }
            _ => None,
        }
    }

    /// Returns these settings with `effort`, and the rest as they are.
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Returns these settings with BC4 encoding `channel` of the pixels. The
    /// default is [`Channel::Red`].
    ///
    /// It applies to pixels with colours: [`Rgba8`](crate::PixelFormat::Rgba8),
    /// [`Bgra8`](crate::PixelFormat::Bgra8) and
    /// [`Rgb8`](crate::PixelFormat::Rgb8). An image of one channel is read as
    /// it is. It has no effect on BC5, which always holds red and green.
    #[must_use]
    pub const fn with_channel(mut self, channel: Channel) -> Self {
        self.channel = channel;
        self
    }

    /// Returns these settings with the format's extreme values kept exact, or
    /// not.
    ///
    /// The least and greatest values are kept exact if `exact` is true, and
    /// fitted like any other if false, as they are by default.
    ///
    /// Every value at 0 or 1 then decodes to exactly that (or, for a signed
    /// format, every value at -1 or 1). It suits a mask or a cut-out, where
    /// "not quite 0" shows. Other values in the same blocks may be a little
    /// further off, and an encode takes up to a fifth longer.
    #[must_use]
    pub const fn with_exact_extremes(mut self, exact: bool) -> Self {
        self.exact_extremes = exact;
        self
    }

    /// Returns the format the blocks are in.
    ///
    /// [`Format::blocks_len`] gives the length of their buffer.
    #[must_use]
    pub const fn format(&self) -> Format {
        self.format
    }

    /// Returns the effort.
    #[must_use]
    pub const fn effort(&self) -> Effort {
        self.effort
    }

    /// Returns the channel BC4 encodes ([`Settings::with_channel`]).
    #[must_use]
    pub const fn channel(&self) -> Channel {
        self.channel
    }

    /// Returns whether the least and greatest values are kept exact
    /// ([`Settings::with_exact_extremes`]).
    #[must_use]
    pub const fn exact_extremes(&self) -> bool {
        self.exact_extremes
    }

    /// Whether the format has two channels.
    const fn two(&self) -> bool {
        matches!(self.format, Format::Bc5Unorm | Format::Bc5Snorm)
    }
}

/// An encoder of BC4 and BC5 images.
///
/// It turns [`Pixels`] into blocks as its [`Settings`] say, and each encode
/// returns a [`Report`]. For an encode that needs no settings but an effort,
/// [`pnblock::encode`](crate::encode) is shorter.
///
/// | Format | Pixels it encodes |
/// |---|---|
/// | BC4 | [`R8`], [`R16`]; one channel of [`Rgba8`], [`Bgra8`] or [`Rgb8`] |
/// | BC4, signed | [`R8`], [`R16`], in two's complement |
/// | BC5 | [`Rg8`], [`Rg16`]; red and green of [`Rgba8`], [`Bgra8`] or [`Rgb8`] |
/// | BC5, signed | [`Rg8`], [`Rg16`], in two's complement |
///
/// 16-bit pixels keep more of their precision than 8-bit ones: a block's
/// values lie between its 8-bit endpoints.
///
/// An encoder holds only its settings. It's small, can be copied, and can be
/// shared between threads. An encode allocates nothing, and needs up to 35 KB
/// of stack in an optimised x86-64 build.
///
/// ```
/// use pnblock::rgtc::{Encoder, Settings};
/// use pnblock::{Effort, Format, PixelFormat, Pixels};
///
/// // A flat normal map of 8×8 pixels, as an image loader gives it.
/// let rgba = [128u8, 128, 255, 255].repeat(8 * 8);
/// let pixels = Pixels::new(&rgba, 8, 8, 8 * 4, PixelFormat::Rgba8);
///
/// let encoder = Encoder::new(Settings::bc5(Effort::Default));
/// let mut blocks = vec![0; Format::Bc5Unorm.blocks_len(8, 8).unwrap()];
/// let report = encoder.encode(pixels, &mut blocks)?;
/// assert_eq!(report.blocks(), 4);
/// assert_eq!(report.error(), 0.0);
/// # Ok::<(), pnblock::Error>(())
/// ```
///
/// [`R8`]: crate::PixelFormat::R8
/// [`R16`]: crate::PixelFormat::R16
/// [`Rg8`]: crate::PixelFormat::Rg8
/// [`Rg16`]: crate::PixelFormat::Rg16
/// [`Rgba8`]: crate::PixelFormat::Rgba8
/// [`Bgra8`]: crate::PixelFormat::Bgra8
/// [`Rgb8`]: crate::PixelFormat::Rgb8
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
    /// `blocks` must be exactly [`Format::blocks_len`] bytes long, for the
    /// settings' format: a block for each 4×4 tile of the image, in rows from
    /// the top left. Where the width or height isn't a multiple of 4, the
    /// blocks at the edges are fitted to the pixels there are.
    ///
    /// A block of 8-bit values that lie within seven steps of each other
    /// decodes to exactly those values, at every effort.
    ///
    /// # Errors
    ///
    /// Nothing is written when an error is returned. The error is:
    ///
    /// - [`Error::Source`] if the format isn't encoded from such pixels;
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
        let Some((slots, across)) = self.sized(pixels, blocks)? else {
            return Ok(Report::default());
        };
        Ok(match slots {
            Slots::One(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<8>();
                self.blocks(pixels, &slots, across, blocks, measured)
            }
            Slots::Two(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<16>();
                self.blocks(pixels, &slots, across, blocks, measured)
            }
        })
    }

    /// Where the format's channels lie in the image `pixels`, and its blocks
    /// across; none where it has no blocks. An [`Error`] where the format is
    /// not encoded from such pixels, or a size is wrong.
    fn sized(&self, pixels: &Pixels<'_>, blocks: &[u8]) -> Result<Option<(Slots, usize)>, Error> {
        let format = self.settings.format;
        readable(format, pixels)?;
        let signed = format.is_signed();
        let slots = if self.settings.two() {
            read::slots(pixels.format, signed, 0).map(Slots::Two)
        } else {
            read::slots(pixels.format, signed, self.settings.channel as usize).map(Slots::One)
        };
        let slots = slots.ok_or(Error::Source {
            format,
            pixels: pixels.format,
        })?;
        let across = Size::of(format, pixels, blocks)?.across(pixels)?;
        Ok(across.map(|across| (slots, across)))
    }

    /// Encodes the channels at `slots` of `pixels`, an image of `across`
    /// blocks a row whose sizes are checked, into `blocks`.
    fn blocks<const CHANNELS: usize, const BYTES: usize>(
        &self,
        pixels: &Pixels<'_>,
        slots: &[Slot; CHANNELS],
        across: usize,
        blocks: &mut [[u8; BYTES]],
        measured: bool,
    ) -> Report {
        let keep = self.settings.exact_extremes;
        let report = if let Some(plan) = Plan::of(self.settings.effort) {
            let how = How { keep, measured };
            if slots[0].source.whole() {
                dispatch!(self.vectors(), simd => {
                    apart::<_, ByteBatch, _, _>(simd, pixels, slots, across, blocks, (&plan, how))
                })
            } else {
                dispatch!(self.vectors(), simd => {
                    apart::<_, FloatBatch, _, _>(simd, pixels, slots, across, blocks, (&plan, how))
                })
            }
        } else if REFERENCE {
            searched(pixels, slots, across, blocks, keep)
        } else {
            no_reference()
        };
        let count = u64::from(pixels.width) * u64::from(pixels.height);
        report.of_image(count, CHANNELS as u64)
    }
}

/// Encodes the alpha of `pixels`, a row of blocks, into the first eight bytes
/// of each of `blocks`, as BC4 encodes the same values at `effort` and with
/// exact extremes or without: BC3's alpha.
pub(crate) fn alpha<const BYTES: usize>(
    level: fearless_simd::Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; BYTES]],
    effort: Effort,
    exact: bool,
) {
    const ALPHA: usize = 3;
    let encoder = Encoder {
        level: Some(level),
        ..Encoder::new(Settings::bc4(effort).with_exact_extremes(exact))
    };
    let slots = read::slots::<1>(pixels.format, false, ALPHA);
    let slots = slots.expect("pixels with colours, as the caller checked");
    encoder.blocks(pixels, &slots, blocks.len(), blocks, false);
}

/// Where the channels encoded lie in a pixel.
#[derive(Clone, Copy)]
enum Slots {
    /// BC4's one.
    One([Slot; 1]),
    /// BC5's red and green.
    Two([Slot; 2]),
}

/// The most blocks fitted before the blocks gathered from them are searched,
/// however few those are: a part of a row, or as many whole rows as have no
/// more.
const RUN: usize = 64 * LANES;

/// [`Encoder::blocks`] by a plan, sixteen blocks at a time.
///
/// Blocks of 8-bit values are often exact by rule. Where a batch has enough of
/// those, the others are gathered with other batches', so that a search has a
/// block in every lane. Where few of a batch's blocks need the search in the
/// second mode, they are gathered for that too.
#[inline(always)]
fn fitted<S: Simd, B: Batch, const CHANNELS: usize, const BYTES: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    across: usize,
    blocks: &mut [[u8; BYTES]],
    (plan, how): (&Plan, How),
) -> Report {
    let mut report = Report::default();
    // The channels are of one source.
    let source = slots[0].source;
    let mut batches = [B::new(source); CHANNELS];
    let mut gathered = [Gathered::<B>::new(source, plan); CHANNELS];
    let mut errors = Errors([0; RUN]);
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let rows = (RUN / across).max(1);
    for (band, blocks) in blocks.chunks_mut(rows * across).enumerate() {
        for (part, run) in blocks.chunks_mut(RUN).enumerate() {
            errors.0[..run.len()].fill(0);
            let mut six = 0;
            for (y, line) in (0..run.len()).step_by(across).enumerate() {
                let top = 4 * (rows * band + y);
                let end = run.len().min(line + across);
                for first in (line..end).step_by(LANES) {
                    let count = LANES.min(end - first);
                    let left = 4 * (RUN * part + first - line);
                    if left + 4 * LANES <= width && top + 4 <= height {
                        B::read(simd, pixels, slots, [left, top], &mut batches);
                    } else {
                        for (batch, slot) in batches.iter_mut().zip(slots) {
                            batch.put((0..count).map(|n| slot.block(pixels, left + 4 * n, top)));
                        }
                    }
                    for channel in 0..CHANNELS {
                        let mut written = Written {
                            run: &mut *run,
                            errors: &mut errors.0,
                            six: &mut six,
                            channel,
                            measured: how.measured,
                        };
                        let (batch, gathered) = (&batches[channel], &mut gathered[channel]);
                        gathered.fit(simd, (plan, how), batch, (first, count), &mut written);
                    }
                }
            }
            for (channel, gathered) in gathered.iter_mut().enumerate() {
                let mut written = Written {
                    run: &mut *run,
                    errors: &mut errors.0,
                    six: &mut six,
                    channel,
                    measured: how.measured,
                };
                gathered.finish(simd, (plan, how), &mut written);
            }
            if how.measured {
                let halves = (run.len() * CHANNELS) as u32;
                report.count(source, &errors.0[..run.len()], by_mode(halves - six, six));
            }
        }
    }
    report
}

/// [`fitted`], in a function of its own at every level. The one at the level
/// the build is for would else be part of its caller, and its arrays on the
/// stack under those of every other.
#[inline(never)]
fn apart<S: Simd, B: Batch, const CHANNELS: usize, const BYTES: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    across: usize,
    blocks: &mut [[u8; BYTES]],
    how: (&Plan, How),
) -> Report {
    simd.vectorize(
        #[inline(always)]
        || fitted::<S, B, CHANNELS, BYTES>(simd, pixels, slots, across, blocks, how),
    )
}

/// The lanes whose bits are set in `mask`, from the first.
fn lanes(mut mask: u16) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask.wrapping_sub(1);
        (lane < LANES).then_some(lane)
    })
}

/// The blocks of a channel gathered from several batches, by what they need.
#[derive(Clone, Copy)]
struct Gathered<B> {
    /// Those that need the whole search.
    new: Group<B>,
    /// Those that need the search in the second mode alone.
    begun: Half<B>,
    /// Room for what the search in the first mode finds of a batch.
    found: Begun,
    /// [`Plan::worth_gathering`] and [`Plan::worth_leaving`].
    worth: [u32; 2],
}

impl<B: Batch> Gathered<B> {
    /// None yet, of `source`, to be fitted to `plan`.
    fn new(source: values::Source, plan: &Plan) -> Self {
        Self {
            new: Group::new(source),
            begun: Half {
                group: Group::new(source),
                found: Begun::default(),
            },
            found: Begun::default(),
            worth: [plan.worth_gathering(), plan.worth_leaving()],
        }
    }

    /// Fits the blocks of `batch` as `how` says, the first `count` of which
    /// are the run's from `first` on, writes those that are done, and adds the
    /// others to these, fitting sixteen of a kind once there are as many.
    #[inline(always)]
    fn fit<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        (plan, how): (&Plan, How),
        batch: &B,
        (first, count): (usize, usize),
        written: &mut Written<'_, BYTES>,
    ) {
        let Self {
            new,
            begun,
            found,
            worth: [exact, second],
        } = self;
        let stage = Stage::New {
            exact: *exact,
            second: *second,
            begun: found,
        };
        let fits = batch.blocks(simd, plan, how, stage);
        let all = u16::MAX >> (LANES - count);
        if all & fits.done == u16::MAX {
            written.put_all(&fits, first);
            return;
        }
        written.put(&fits, all & fits.done, |lane| first + lane);
        for lane in lanes(all & fits.begun) {
            if begun.add(batch, lane, first + lane, found) {
                begun.finish(simd, (plan, how), written);
            }
        }
        for lane in lanes(all & !(fits.done | fits.begun)) {
            if new.add(batch, lane, first + lane) {
                new.finish(simd, (plan, how), begun, written);
            }
        }
    }

    /// Fits the blocks there still are as `how` says, however few, and writes
    /// them.
    fn finish<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        how: (&Plan, How),
        written: &mut Written<'_, BYTES>,
    ) {
        if self.new.count != 0 {
            self.new.finish(simd, how, &mut self.begun, written);
        }
        if self.begun.group.count != 0 {
            self.begun.finish(simd, how, written);
        }
    }
}

/// Up to sixteen blocks gathered from several batches, and where in a run
/// each came from.
#[derive(Clone, Copy)]
struct Group<B> {
    batch: B,
    places: [usize; LANES],
    count: usize,
}

impl<B: Batch> Group<B> {
    /// None yet, of `source`.
    fn new(source: values::Source) -> Self {
        Self {
            batch: B::new(source),
            places: [0; LANES],
            count: 0,
        }
    }

    /// Adds the block in `lane` of `batch`, the run's at `place`, and says
    /// whether every lane has a block now.
    #[inline(always)]
    fn add(&mut self, batch: &B, lane: usize, place: usize) -> bool {
        self.batch.take(self.count, batch, lane);
        self.places[self.count] = place;
        self.count += 1;
        self.count == LANES
    }

    /// Fits the blocks as `how` says, writes those that are done, adds the
    /// others to `begun`, and leaves none here.
    fn finish<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        (plan, how): (&Plan, How),
        begun: &mut Half<B>,
        written: &mut Written<'_, BYTES>,
    ) {
        self.batch.fill(self.count);
        let mut found = Begun::default();
        let stage = Stage::New {
            exact: NEVER,
            second: plan.worth_leaving(),
            begun: &mut found,
        };
        let fits = self.batch.blocks(simd, plan, how, stage);
        let all = u16::MAX >> (LANES - self.count);
        written.put(&fits, all & fits.done, |lane| self.places[lane]);
        for lane in lanes(all & fits.begun) {
            if begun.add(&self.batch, lane, self.places[lane], &found) {
                begun.finish(simd, (plan, how), written);
            }
        }
        self.count = 0;
        self.batch.clear();
    }
}

/// Blocks gathered for the search in the second mode.
#[derive(Clone, Copy)]
struct Half<B> {
    group: Group<B>,
    /// What the search in the first mode found of each.
    found: Begun,
}

impl<B: Batch> Half<B> {
    /// [`Group::add`], of a block of which the search in the first mode found
    /// what `found` has in its `lane`.
    #[inline(always)]
    fn add(&mut self, batch: &B, lane: usize, place: usize, found: &Begun) -> bool {
        self.found.take(self.group.count, found, lane);
        self.group.add(batch, lane, place)
    }

    /// Fits the blocks as `how` says, writes them, and leaves none.
    fn finish<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        (plan, how): (&Plan, How),
        written: &mut Written<'_, BYTES>,
    ) {
        let Self { group, found } = self;
        group.batch.fill(group.count);
        found.fill(group.count);
        let stage = Stage::Begun(found);
        let fits = group.batch.blocks(simd, plan, how, stage);
        let all = u16::MAX >> (LANES - group.count);
        written.put(&fits, all, |lane| group.places[lane]);
        group.count = 0;
        group.batch.clear();
    }
}

/// The error of each block of a run, aligned as the widest vectors are: the
/// second channel's are added to the first's just after those are written,
/// and would wait for them across two lines of the cache.
#[repr(C, align(64))]
struct Errors([u64; RUN]);

/// What a run of blocks has come to so far, for one channel of it.
struct Written<'a, const BYTES: usize> {
    run: &'a mut [[u8; BYTES]],
    /// Each block's error, its channels' added up.
    errors: &'a mut [u64; RUN],
    /// The channels' blocks in [`Mode::Six`].
    six: &'a mut u32,
    channel: usize,
    /// Whether the errors were measured, or are left at none.
    measured: bool,
}

impl<const BYTES: usize> Written<'_, BYTES> {
    /// Writes the blocks of `fits` in `lanes`, a bit each, each to its
    /// `place` in the run.
    #[inline(always)]
    fn put(&mut self, fits: &Fits, lanes: u16, place: impl Fn(usize) -> usize) {
        for lane in 0..LANES {
            if lanes >> lane & 1 != 0 {
                let place = place(lane);
                self.run[place].as_chunks_mut::<8>().0[self.channel] = *fits.block(lane);
                self.errors[place] += fits.errors[lane];
            }
        }
        *self.six += (fits.six & lanes).count_ones();
    }

    /// Writes all sixteen blocks of `fits`, side by side in the run from its
    /// `first` on.
    #[inline(always)]
    fn put_all(&mut self, fits: &Fits, first: usize) {
        let blocks = &mut self.run[first..first + LANES];
        for (lane, block) in blocks.iter_mut().enumerate() {
            block.as_chunks_mut::<8>().0[self.channel] = *fits.block(lane);
        }
        if self.measured {
            let sums = &mut self.errors[first..first + LANES];
            for (sum, error) in sums.iter_mut().zip(&fits.errors) {
                *sum += error;
            }
        }
        *self.six += fits.six.count_ones();
    }
}

/// [`Encoder::blocks`] by the exhaustive search, a block at a time.
fn searched<const CHANNELS: usize, const BYTES: usize>(
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    across: usize,
    blocks: &mut [[u8; BYTES]],
    keep: bool,
) -> Report {
    let mut report = Report::default();
    for (n, block) in blocks.iter_mut().enumerate() {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let (mut error, mut six) = (0, 0);
        for (slot, bytes) in slots.iter().zip(block.as_chunks_mut::<8>().0) {
            let values = slot.block(pixels, left, top);
            let best = exhaustive::best(&values, keep);
            *bytes = best.block.pack();
            error += best.error;
            six += u32::from(best.block.mode(slot.source.signed()) == Mode::Six);
        }
        let modes = by_mode(CHANNELS as u32 - six, six);
        report.count(slots[0].source, &[error], modes);
    }
    report
}

/// The counts of the two modes, each at its place in a [`Report`].
fn by_mode(eight: u32, six: u32) -> [u32; 2] {
    let mut modes = [0; 2];
    modes[Mode::Eight as usize] = eight;
    modes[Mode::Six as usize] = six;
    modes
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
    /// use pnblock::rgtc::{Channel, Encoder, Settings};
    /// use pnblock::{Effort, PixelFormat, Pixels};
    ///
    /// // A packed map of 4×4 pixels: occlusion, roughness, metalness.
    /// let packed = [255u8, 90, 0].repeat(4 * 4);
    /// let pixels = Pixels::packed(&packed, 4, 4, PixelFormat::Rgb8);
    ///
    /// let settings = Settings::bc4(Effort::Default).with_channel(Channel::Green);
    /// let (blocks, report) = Encoder::new(settings).encode_to_vec(pixels)?;
    /// assert_eq!(blocks.len(), 8);
    /// assert_eq!(report.error(), 0.0);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::encode`], but for [`Error::Blocks`].
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    pub fn encode_to_vec(&self, pixels: Pixels<'_>) -> Result<(std::vec::Vec<u8>, Report), Error> {
        let mut blocks = crate::encode::size::buffer(self.settings.format, &pixels)?;
        let report = self.encode(pixels, &mut blocks)?;
        Ok((blocks, report))
    }
}

impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("level", &self.level())
            .finish()
    }
}
