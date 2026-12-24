//! What an encode of BC1, BC2 or BC3 comes to: [`Report`].

use super::fit::Fits;
use crate::encode::color::sum;
use crate::rgtc;
use crate::s3tc::block::Mode;

/// How closely an encode's blocks match its pixels.
///
/// It also counts the blocks coded in each mode.
///
/// # The error
///
/// The error is exact: every pixel is compared with what its block decodes to
/// under [`Profile::Exact`](crate::Profile::Exact), each channel counted by
/// the encoder's [`Metric`](crate::Metric): red, green and blue, and for BC2
/// and BC3 alpha too. It covers the image's own pixels and none past its
/// edges. It leaves out what no one sees: of BC1 with alpha, the pixels that
/// became transparent, which have no colour, and the colour of clear pixels
/// where the settings ignore it
/// ([`Settings::with_clear_color_ignored`](super::Settings::with_clear_color_ignored)).
///
/// Its unit is the metric's:
///
/// - under [`Metric::Uniform`](crate::Metric::Uniform), a unit of a channel's
///   8-bit value, squared;
/// - under [`Metric::Weights`](crate::Metric::Weights), that times each
///   channel's weight;
/// - under [`Metric::Perceptual`](crate::Metric::Perceptual), 32nds of it, by
///   weights that are the same at every effort.
///
/// Errors in different units can't be compared or added up, and a report
/// doesn't say which unit its own is in. [`Report::psnr`] is on one scale for
/// all.
///
/// ```
/// use pnblock::s3tc::{Encoder, Settings};
/// use pnblock::{Effort, PixelFormat, Pixels};
///
/// // A ramp of greys, 16×16 pixels.
/// let grey: Vec<u8> = (0..=255).flat_map(|grey| [grey; 3]).collect();
/// let pixels = Pixels::packed(&grey, 16, 16, PixelFormat::Rgb8);
/// let mut blocks = [0; 16 * 8];
/// let encoder = Encoder::new(Settings::bc1(Effort::Default));
/// let report = encoder.encode(pixels, &mut blocks)?;
///
/// assert_eq!(report.blocks(), 16);
/// assert!(report.psnr() > 38.0);
/// # Ok::<(), pnblock::Error>(())
/// ```
///
/// # Merging
///
/// Reports of separate bands of an image add up with [`Report::merge`]. The
/// default report is that of no blocks: it counts nothing, and merges into
/// any other as nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    error: u64,
    worst: u64,
    pixels: u64,
    transparent: u64,
    /// The pixels the error is of, each by the sum of its channels' weights.
    weight: u64,
    modes: [u64; 2],
    /// The blocks of BC3 by the mode of their alpha.
    alpha: [u64; 2],
    /// The blocks over the settings' threshold; none without one.
    over: Option<u64>,
}

impl Report {
    /// Returns the squared error of every block, summed, in the metric's unit
    /// (see [`Report`]).
    #[must_use]
    pub const fn error(&self) -> u64 {
        self.error
    }

    /// Returns the squared error of the block with the most error.
    ///
    /// It is in the metric's unit (see [`Report`]).
    #[must_use]
    pub const fn worst(&self) -> u64 {
        self.worst
    }

    /// Returns the peak signal-to-noise ratio of the encode, in decibels:
    /// higher is closer.
    ///
    /// It is that of the channels the error covers together, over the pixels it
    /// covers. Under a metric that weighs the channels apart, each counts in
    /// it by its weight. It is infinite where every pixel decodes exactly.
    #[must_use]
    pub fn psnr(&self) -> f64 {
        if self.error == 0 {
            return f64::INFINITY;
        }
        10.0 * libm::log10(255.0 * 255.0 * self.weight as f64 / self.error as f64)
    }

    /// Returns the number of pixels encoded: the image's own.
    #[must_use]
    pub const fn pixels(&self) -> u64 {
        self.pixels
    }

    /// Returns the number of pixels encoded as transparent. It is 0 for every
    /// format but BC1 with alpha.
    #[must_use]
    pub const fn transparent(&self) -> u64 {
        self.transparent
    }

    /// Returns the number of blocks encoded.
    #[must_use]
    pub const fn blocks(&self) -> u64 {
        self.modes[0] + self.modes[1]
    }

    /// Returns the number of blocks coded in `mode`.
    #[must_use]
    pub const fn blocks_of(&self, mode: Mode) -> u64 {
        self.modes[mode as usize]
    }

    /// Returns the number of blocks of BC3 whose alpha is coded in `mode`. It
    /// is 0 for the other formats.
    #[must_use]
    pub const fn alpha_blocks_of(&self, mode: rgtc::Mode) -> u64 {
        self.alpha[mode as usize]
    }

    /// Returns the number of blocks that are over the threshold.
    ///
    /// Those are the blocks that decode further than it from their pixels.
    /// `None` means no threshold was set
    /// ([`Settings::with_threshold`](super::Settings::with_threshold)).
    ///
    /// The blocks are counted after any are encoded again
    /// ([`Settings::with_escalation`](super::Settings::with_escalation)).
    #[must_use]
    pub const fn over(&self) -> Option<u64> {
        self.over
    }

    /// Adds `other` to this report, as if the blocks of both encodes were
    /// one encode's.
    ///
    /// The errors add up only where both encodes counted them alike, by the
    /// same metric and weights. Nothing checks that they did.
    ///
    /// [`Report::over`] is the sum of the two where both counted it. It is
    /// `None` where either report has blocks it didn't count.
    pub fn merge(&mut self, other: &Self) {
        let empty = [self.blocks() == 0, other.blocks() == 0];
        self.over = sum([self.over, other.over], empty, |a, b| a + b);
        self.error = self.error.saturating_add(other.error);
        self.worst = self.worst.max(other.worst);
        self.pixels += other.pixels;
        self.transparent += other.transparent;
        self.weight = self.weight.saturating_add(other.weight);
        let counts = self.modes.iter_mut().chain(&mut self.alpha);
        for (count, other) in counts.zip(other.modes.into_iter().chain(other.alpha)) {
            *count += other;
        }
    }

    /// Counts the first `count` blocks of `fits`, with `transparent` pixels
    /// among them, and their errors where they are `measured`.
    #[inline(always)]
    pub(super) fn count(&mut self, fits: &Fits, count: usize, transparent: u32, measured: bool) {
        if measured {
            for &one in &fits.errors[..count] {
                self.error += one;
                self.worst = self.worst.max(one);
            }
        }
        let three = (fits.three & (u16::MAX >> (16 - count))).count_ones();
        self.modes[Mode::Three as usize] += u64::from(three);
        self.modes[Mode::Four as usize] += (count - three as usize) as u64;
        self.transparent += u64::from(transparent);
    }

    /// Counts the block `block` stores, of `error` and with `transparent`
    /// pixels.
    pub(super) fn count_one(&mut self, mode: Mode, error: u64, transparent: u32) {
        self.error += error;
        self.worst = self.worst.max(error);
        self.modes[mode as usize] += 1;
        self.transparent += u64::from(transparent);
    }

    /// Counts a block in the mode `after` in place of one in `before`.
    pub(super) fn recount(&mut self, before: Mode, after: Mode) {
        self.modes[before as usize] -= 1;
        self.modes[after as usize] += 1;
    }

    /// Counts a block whose alpha is by mode as `after` says in place of one
    /// as `before` does.
    pub(super) fn recount_alpha(&mut self, before: [u64; 2], after: [u64; 2]) {
        for mode in 0..2 {
            self.alpha[mode] = self.alpha[mode] - before[mode] + after[mode];
        }
    }

    /// This report with every block's colours four, as BC2 and BC3 read them,
    /// those between equal endpoints too.
    pub(super) const fn of_four(mut self) -> Self {
        self.modes[Mode::Four as usize] += self.modes[Mode::Three as usize];
        self.modes[Mode::Three as usize] = 0;
        self
    }

    /// This report with the blocks of `alpha` by the mode of their alpha.
    pub(super) const fn with_alpha(mut self, alpha: [u64; 2]) -> Self {
        self.alpha = alpha;
        self
    }

    /// This report with `error` for its blocks' error, and `worst` for the
    /// most of one.
    pub(super) const fn with_errors(mut self, error: u64, worst: u64) -> Self {
        self.error = error;
        self.worst = worst;
        self
    }

    /// This report, its error in units of which one is `factor` of those it
    /// was counted in, of an image of `pixels` whose channels weigh `weight`
    /// together.
    pub(super) fn of_image(self, pixels: u64, weight: u32, factor: u32) -> Self {
        Self {
            error: self.error.saturating_mul(u64::from(factor)),
            worst: self.worst.saturating_mul(u64::from(factor)),
            pixels,
            weight: (pixels - self.transparent).saturating_mul(u64::from(weight)),
            ..self
        }
    }

    /// [`Report::of_image`] of a format that has alpha apart from its colours,
    /// counted in the units it is to be in. The channels weigh `weight`
    /// together, and the `colors` of them. No pixel is transparent: those
    /// counted so are the ones whose colour the error leaves out.
    pub(super) fn of_image_apart(self, pixels: u64, weight: u32, colors: u32) -> Self {
        let unseen = self.transparent.saturating_mul(u64::from(colors));
        let opaque = Self {
            transparent: 0,
            ..self
        };
        let report = opaque.of_image(pixels, weight, 1);
        Self {
            weight: report.weight.saturating_sub(unseen),
            ..report
        }
    }

    /// This report with `over` blocks over the threshold.
    pub(super) const fn with_over(mut self, over: u64) -> Self {
        self.over = Some(over);
        self
    }
}

#[cfg(feature = "parallel")]
impl crate::encode::threads::Merge for Report {
    fn merge(&mut self, other: &Self) {
        Self::merge(self, other);
    }
}
