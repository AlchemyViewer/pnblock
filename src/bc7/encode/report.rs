//! What an encode comes to: [`Report`].

use super::Settings;
#[cfg(feature = "unstable-rdo")]
use super::rdo::Tally;
#[cfg(doc)]
use super::{Effort, Encoder, Job, Metric};
use crate::bc7::block::Mode;
use crate::encode::color::{AlphaCounts, sum};

/// What an encode did: the error of its blocks as they decode, how many it
/// coded in each mode, and anything else the settings asked it to count.
///
/// # The error
///
/// The error is the squared error of every block as it decodes, against the
/// image's pixels, with each channel counted by the encoder's [`Metric`].
/// Pixels of a block at the image's edge that lie beyond the image aren't
/// counted.
///
/// The error's unit is the metric's:
///
/// - under [`Metric::Uniform`], a unit of a channel's 8-bit value, squared;
/// - under [`Metric::Weights`], that times each channel's weight;
/// - under [`Metric::Perceptual`], 32nds of it, by the effort's own weights.
///
/// A report doesn't record which. Reports made under different metrics,
/// different weights or, under [`Metric::Perceptual`], different efforts are in
/// different units: their errors can't be compared or added up.
/// [`Report::psnr`] is on one scale for all.
///
/// # Merging
///
/// Reports of separate bands of an image add up with [`Report::merge`]. The
/// default report is that of no blocks: it counts nothing, and merges into any
/// other as nothing.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Report {
    pub(super) error: u64,
    pub(super) worst: u64,
    pub(super) pixels: u64,
    /// The pixels, each by the sum of its channels' weights.
    pub(super) weight: u64,
    pub(super) modes: [u64; 8],
    /// The blocks over the settings' threshold; none without one.
    pub(super) over: Option<u64>,
    /// The pixels with alpha 0, 255 and between; none where the settings
    /// do not ask for them.
    pub(super) alpha: Option<AlphaCounts>,
    /// The blocks the settings' pass for size changed; none without one.
    #[cfg(feature = "unstable-rdo")]
    pub(super) rewritten: Option<u64>,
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
    /// It is that of the four channels together, each counted by its weight in
    /// the metric. It is infinite where every pixel decodes exactly.
    ///
    /// Alpha counts under [`Metric::Uniform`], in an opaque image too, whose
    /// alpha decodes exactly: such an image scores 1.2 dB higher than its
    /// colours alone. To measure those, give alpha no weight, as in
    /// `Metric::Weights([1, 1, 1, 0])`.
    ///
    /// ```
    /// use pnblock::bc7::{Encoder, Settings};
    /// use pnblock::{Effort, Pixels};
    ///
    /// let rgba: Vec<u8> = (0..=255).flat_map(|i| [i, 128, 255 - i, 255]).collect();
    /// let encoder = Encoder::new(Settings::new(Effort::Default));
    /// let mut blocks = [0; 16 * 16];
    /// let report = encoder.encode(Pixels::rgba8(&rgba, 16, 16, 16 * 4), &mut blocks)?;
    /// assert!(report.psnr() > 40.0);
    /// # Ok::<(), pnblock::Error>(())
    /// ```
    #[must_use]
    pub fn psnr(&self) -> f64 {
        if self.error == 0 {
            return f64::INFINITY;
        }
        10.0 * libm::log10(255.0 * 255.0 * self.weight as f64 / self.error as f64)
    }

    /// Returns the number of pixels encoded: the image's own, which the error
    /// is summed over.
    #[must_use]
    pub const fn pixels(&self) -> u64 {
        self.pixels
    }

    /// Returns the number of blocks encoded.
    #[must_use]
    pub fn blocks(&self) -> u64 {
        self.modes.iter().sum()
    }

    /// Returns the number of blocks that are over the threshold.
    ///
    /// Those are the blocks that decode further than it from their pixels.
    /// `None` means no threshold was set ([`Settings::with_threshold`]).
    ///
    /// The blocks are counted after any are encoded again
    /// ([`Settings::with_escalation`]), with the colour of clear pixels left
    /// out if the settings say so ([`Settings::with_clear_color_ignored`]).
    /// `Some(0)` means a threshold was set and no block is over it.
    #[must_use]
    pub const fn over(&self) -> Option<u64> {
        self.over
    }

    /// Returns how many of the image's pixels are clear, opaque and in
    /// between.
    ///
    /// `None` means the settings didn't ask ([`Settings::with_alpha_counts`]).
    ///
    /// An image of three bytes per pixel has every pixel opaque.
    #[must_use]
    pub const fn alpha(&self) -> Option<AlphaCounts> {
        self.alpha
    }

    /// Returns the number of blocks RDO changed ([`Settings::with_rdo`]): those
    /// written differently from how the effort made them. `None` if the
    /// settings don't ask for RDO.
    ///
    /// `Some(0)` means RDO was asked for and no block changed. It is always
    /// `Some(0)`:
    ///
    /// - at [`Effort::Reference`], which has no RDO;
    /// - in an encode given its choices ([`Job::choices`]), which changes no
    ///   block for size;
    /// - under [`Metric::Weights`] that sum past 255 after dividing by their
    ///   greatest common divisor, where RDO leaves every block as it is
    ///   ([`Settings::with_rdo`] shows how to scale them down).
    ///
    /// Needs the `unstable-rdo` feature, as [`Settings::with_rdo`] does.
    #[cfg(feature = "unstable-rdo")]
    #[cfg_attr(docsrs, doc(cfg(feature = "unstable-rdo")))]
    #[must_use]
    pub const fn rewritten(&self) -> Option<u64> {
        self.rewritten
    }

    /// Returns the number of blocks coded in `mode`.
    #[must_use]
    pub const fn blocks_of(&self, mode: Mode) -> u64 {
        self.modes[mode.number() as usize]
    }

    /// Adds `other` to this report, as if the blocks of both encodes were one
    /// encode's.
    ///
    /// The errors add up only when both reports are in the same unit: made
    /// under the same metric and weights and, under [`Metric::Perceptual`], at
    /// the same effort (see [`Report`]). Nothing checks that they are.
    ///
    /// A count ([`Report::over`], [`Report::alpha`] or, with RDO,
    /// `Report::rewritten`) is the sum of the two reports' where both made it.
    /// It is `None` where either report has blocks it didn't count, because
    /// the count for those blocks isn't known. A report of no blocks, like the
    /// default one, has no uncounted blocks, so reports merged one by one into
    /// a default one count just what they would together.
    pub fn merge(&mut self, other: &Self) {
        let empty = [self.blocks() == 0, other.blocks() == 0];
        self.error = self.error.saturating_add(other.error);
        self.worst = self.worst.max(other.worst);
        self.pixels += other.pixels;
        self.weight = self.weight.saturating_add(other.weight);
        for (count, other) in self.modes.iter_mut().zip(other.modes) {
            *count += other;
        }
        *self = Self {
            over: sum([self.over, other.over], empty, |a, b| a + b),
            alpha: sum([self.alpha, other.alpha], empty, AlphaCounts::plus),
            #[cfg(feature = "unstable-rdo")]
            rewritten: sum([self.rewritten, other.rewritten], empty, |a, b| a + b),
            ..*self
        };
    }

    /// Counts one block of `mode` with `pixels` of the image's pixels and
    /// the squared error `error`.
    pub(super) fn count(&mut self, mode: Mode, pixels: u32, error: u64) {
        self.error = self.error.saturating_add(error);
        self.worst = self.worst.max(error);
        self.pixels += u64::from(pixels);
        // A mode's number is under 8: the mask changes none, and spares a
        // check of each block's.
        self.modes[usize::from(mode.number()) & 7] += 1;
    }

    /// This report, set to count what `settings` ask counted, each from 0,
    /// and nothing else.
    pub(super) fn counting(self, settings: &Settings) -> Self {
        Self {
            over: settings.threshold().map(|_| 0),
            alpha: settings.alpha_counts().then_some(AlphaCounts::NONE),
            #[cfg(feature = "unstable-rdo")]
            rewritten: settings.rdo().map(|_| 0),
            ..self
        }
    }

    /// This report, of an image's blocks as its bands were encoded, made that
    /// of the blocks the pass for size wrote: `tally` is what the pass gave,
    /// and `written` what was reported of its blocks.
    #[cfg(feature = "unstable-rdo")]
    pub(super) const fn rewritten_as(&self, tally: &Tally, written: &Self) -> Self {
        Self {
            error: tally.error_after,
            worst: tally.worst_after,
            pixels: self.pixels,
            weight: self.weight,
            rewritten: Some(tally.rewritten),
            ..*written
        }
    }
}

// As derived, but for the blocks RDO changed, printed only where they were
// counted: so turning the `unstable-rdo` feature on, which Cargo does for
// every crate in a build, changes nothing printed.
impl core::fmt::Debug for Report {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut report = f.debug_struct("Report");
        report
            .field("error", &self.error)
            .field("worst", &self.worst)
            .field("pixels", &self.pixels)
            .field("weight", &self.weight)
            .field("modes", &self.modes)
            .field("over", &self.over)
            .field("alpha", &self.alpha);
        #[cfg(feature = "unstable-rdo")]
        if self.rewritten.is_some() {
            report.field("rewritten", &self.rewritten);
        }
        report.finish()
    }
}
