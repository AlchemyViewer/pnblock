//! What an encode of BC4 or BC5 comes to: [`Report`].

use super::values::Source;
use crate::rgtc::block::Mode;

/// How closely an encode's blocks match its pixels.
///
/// The error is exact: every value is compared with what its block decodes
/// to under [`Profile::Exact`](crate::Profile::Exact), before any rounding.
/// It covers the image's own values, both channels' for BC5, and none past
/// its edges.
///
/// ```
/// use pnblock::rgtc::{Encoder, Settings};
/// use pnblock::{Effort, PixelFormat, Pixels};
///
/// // A ramp of greys, 16×16 pixels.
/// let grey: Vec<u8> = (0..=255).collect();
/// let pixels = Pixels::new(&grey, 16, 16, 16, PixelFormat::R8);
/// let mut blocks = [0; 16 * 8];
/// let encoder = Encoder::new(Settings::bc4(Effort::Default));
/// let report = encoder.encode(pixels, &mut blocks)?;
///
/// assert_eq!(report.blocks(), 16);
/// assert!(report.psnr() > 40.0);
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
    /// The squared error, on the scale of the source.
    error: u128,
    worst: u64,
    pixels: u64,
    /// The values encoded: a pixel's one, or two for BC5.
    values: u64,
    blocks: u64,
    /// The channels' blocks in each mode.
    modes: [u64; 2],
    /// What the values were; none of no blocks.
    source: Option<Source>,
}

impl Report {
    /// Returns the squared error of every value, summed, in the image's own
    /// units: steps of one 255th of the range for unsigned 8-bit pixels, of
    /// one 65,535th for 16-bit ones, and of 1/127 and 1/32,767 for signed
    /// ones.
    ///
    /// [`Report::psnr`] puts it on the usual scale for comparing images.
    #[must_use]
    pub fn error(&self) -> f64 {
        self.error as f64 / self.unit()
    }

    /// Returns the squared error of the block with the most error.
    ///
    /// It is in the units of [`Report::error`]. A block of BC5 counts both its
    /// channels.
    #[must_use]
    pub fn worst(&self) -> f64 {
        self.worst as f64 / self.unit()
    }

    /// Returns the peak signal-to-noise ratio of the encode, in decibels:
    /// higher is closer.
    ///
    /// It compares the mean squared error of the values with the whole range
    /// the format has, from 0 to 1, or from -1 to 1 for a signed format.
    /// At 48 dB, 8-bit values are off by about one step. It is infinite where
    /// every value decodes exactly.
    #[must_use]
    pub fn psnr(&self) -> f64 {
        let Some(source) = self.source.filter(|_| self.error != 0) else {
            return f64::INFINITY;
        };
        let scale = source.scale();
        let range = f64::from(scale.most) - f64::from(scale.least);
        10.0 * libm::log10(range * range * self.values as f64 / self.error as f64)
    }

    /// Returns the number of pixels encoded: the image's own.
    #[must_use]
    pub const fn pixels(&self) -> u64 {
        self.pixels
    }

    /// Returns the number of blocks encoded.
    #[must_use]
    pub const fn blocks(&self) -> u64 {
        self.blocks
    }

    /// Returns the number of blocks coded in `mode`.
    ///
    /// A block of BC5 has two halves, one for each channel, and each has a
    /// mode of its own. So for BC5 this counts halves, and the two modes'
    /// counts add up to twice [`Report::blocks`].
    #[must_use]
    pub const fn blocks_of(&self, mode: Mode) -> u64 {
        self.modes[mode as usize]
    }

    /// Adds `other` to this report, as if the blocks of both encodes were
    /// one encode's.
    ///
    /// The errors add up only where both encodes read the same kind of
    /// pixel: both 8 bits or both 16, and both signed or neither. Nothing
    /// checks that they did.
    pub fn merge(&mut self, other: &Self) {
        self.error = self.error.saturating_add(other.error);
        self.worst = self.worst.max(other.worst);
        self.pixels += other.pixels;
        self.values += other.values;
        self.blocks += other.blocks;
        for (count, other) in self.modes.iter_mut().zip(other.modes) {
            *count += other;
        }
        self.source = self.source.or(other.source);
    }

    /// The square of a step of the image's own values, on the scale.
    fn unit(&self) -> f64 {
        let value = self.source.map_or(1, |source| source.scale().value);
        f64::from(value) * f64::from(value)
    }

    /// Counts the first of `errors`, one a block, `halves` of each in
    /// [`Mode::Six`] or [`Mode::Eight`], for blocks of `source`.
    #[inline(always)]
    pub(super) fn count(&mut self, source: Source, errors: &[u64], halves: [u32; 2]) {
        // A run's errors are far from too many for 64 bits.
        let (mut sum, mut worst) = (0, 0);
        for &error in errors {
            sum += error;
            worst = worst.max(error);
        }
        self.error += u128::from(sum);
        self.worst = self.worst.max(worst);
        self.blocks += errors.len() as u64;
        self.modes[Mode::Eight as usize] += u64::from(halves[Mode::Eight as usize]);
        self.modes[Mode::Six as usize] += u64::from(halves[Mode::Six as usize]);
        self.source = Some(source);
    }

    /// This report, of an image of `pixels` with `channels` encoded.
    pub(super) fn of_image(self, pixels: u64, channels: u64) -> Self {
        Self {
            pixels,
            values: pixels * channels,
            ..self
        }
    }
}

#[cfg(feature = "parallel")]
impl crate::encode::threads::Merge for Report {
    fn merge(&mut self, other: &Self) {
        Self::merge(self, other);
    }
}
