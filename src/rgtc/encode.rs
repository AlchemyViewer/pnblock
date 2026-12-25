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
mod gather;
#[cfg(feature = "parallel")]
mod parallel;
mod read;
mod report;
mod settings;
#[cfg(test)]
mod tests;
pub(crate) mod values;

use fearless_simd::dispatch;

use super::block::{Block, Mode};
use crate::encode::job::job;
use crate::encode::size::{Size, readable};
use crate::encode::{Effort, REFERENCE, no_reference};
use crate::error::Error;
use crate::level::Level;
use crate::pixels::Pixels;
use fit::bytes::ByteBatch;
use fit::floats::FloatBatch;
use fit::{How, Plan};
use gather::apart;
use read::Slot;
pub use report::Report;
pub use settings::{Channel, Settings};

/// A block, and how far it decodes from the values it was fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fitted {
    pub(crate) block: Block,
    /// The weighted squared error, on the scale of the values' source.
    pub(crate) error: u64,
}

/// An encoder of BC4 and BC5 images.
///
/// It turns [`Pixels`] into blocks as its [`Settings`] say, and each encode
/// returns a [`Report`]. For an encode that needs no settings but an effort,
/// [`pnblock::encode`](fn@crate::encode) is shorter.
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
    /// `blocks` must be exactly
    /// [`Format::blocks_len`](crate::Format::blocks_len) bytes long, for the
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
    /// - [`Error::Pixels`] if the image's buffer is too short for its rows, or
    ///   isn't exactly the length of packed ones ([`Pixels::packed`]);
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
        let format = self.settings.format();
        readable(format, pixels)?;
        let signed = format.is_signed();
        let slots = if self.settings.two() {
            read::slots(pixels.format, signed, 0).map(Slots::Two)
        } else {
            read::slots(pixels.format, signed, self.settings.channel() as usize).map(Slots::One)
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
        let keep = self.settings.exact_extremes();
        let report = if let Some(plan) = Plan::of(self.settings.effort()) {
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
            .finish()
    }
}

job! {
    /// ```
    /// use pnblock::rgtc::{Encoder, Settings};
    /// use pnblock::{Effort, PixelFormat, Pixels};
    ///
    /// let grey = vec![90; 1024 * 1024];
    /// let pixels = Pixels::packed(&grey, 1024, 1024, PixelFormat::R8);
    /// let mut blocks = vec![0; 256 * 256 * 8];
    /// let encoder = Encoder::new(Settings::bc4(Effort::Default));
    /// let job = encoder.job(pixels, &mut blocks);
    /// # #[cfg(feature = "parallel")]
    /// let job = job.parallel();
    /// let report = job.encode()?;
    /// assert_eq!(report.blocks(), 256 * 256);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
}
