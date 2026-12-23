//! How BC1's encodes count error under each metric ([`Counting`]), and the
//! weights of [`Metric::Perceptual`] tuned for it.
//!
//! The fits count by the metric's weights over their greatest common divisor,
//! and few that anyone uses are then too heavy for a block's error to fit 32
//! bits ([`Colors::light`](super::colors::Colors::light)). By those that are,
//! the fits count in two numbers of 32 bits, exact all the same.
//!
//! Of BC1, alpha's weight is not looked at: of its two alphas a pixel has the
//! one its own says, whatever that costs. BC2 and BC3 code alpha apart, so its
//! weight changes no block of theirs either, and counts in the error alone.

use crate::encode::Metric;
use crate::encode::color::weigh::Weigh;

/// How an encode counts error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counting {
    /// What a unit of squared error counts for in each channel, to the fits.
    pub(crate) fit: [u32; 3],
    /// What an error by those is multiplied by to be in the metric's own
    /// units.
    pub(crate) factor: u32,
    /// The metric's own weights, 0 for BC1's alpha.
    pub(crate) own: Weigh,
}

impl Counting {
    /// How `metric` counts, at every effort alike, of a format that has its
    /// alpha `apart` from its colours, or of BC1.
    pub(crate) const fn of(metric: Metric, apart: bool) -> Self {
        let weights = match metric {
            Metric::Uniform => [1; 3],
            Metric::Weights([red, green, blue, _]) => [red as u32, green as u32, blue as u32],
            Metric::Perceptual => PERCEPTUAL,
        };
        let [red, green, blue] = weights;
        let alpha = match metric {
            _ if !apart => 0,
            Metric::Uniform => 1,
            Metric::Weights([.., alpha]) => alpha as u32,
            Metric::Perceptual => PERCEPTUAL_ALPHA,
        };
        let own = Weigh::weights([red, green, blue, alpha]);
        // The perceptual weights are 32nds of a unit, and stay so.
        let (fit, factor) = if matches!(metric, Metric::Perceptual) {
            (weights, 1)
        } else {
            let over = Weigh::normalised([red, green, blue, 0]);
            let [red, green, blue, _] = over.weights;
            ([red, green, blue], over.factor)
        };
        Self { fit, factor, own }
    }

    /// The sum of the metric's own weights, of the channels that count.
    pub(crate) const fn sum(&self) -> u32 {
        self.own.sum()
    }
}

/// [`Metric::Perceptual`]'s red, green and blue, in 32nds of the unit: tuned
/// on whole colour textures against a measure of how alike two images look
/// to people, and against the error in luma and in all three. An effort gains
/// next to nothing by weights of its own.
const PERCEPTUAL: [u32; 3] = [26, 56, 14];

/// Alpha's in the formats that have it apart, a whole unit: no choice of
/// theirs weighs it against a colour, so it only says how the error counts.
const PERCEPTUAL_ALPHA: u32 = 32;

#[cfg(test)]
mod tests;
