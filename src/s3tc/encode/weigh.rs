//! How BC1's encodes count error under each metric ([`Counting`]), and the
//! weights of [`Metric::Perceptual`] tuned for each effort.
//!
//! The fits count a block's error in 32-bit lanes, by weights that sum to
//! [`Colors::HEAVIEST`] at most. A metric's weights are first taken over their
//! greatest common divisor, and few that anyone uses are heavier then. Those
//! that are, are scaled down to fit, and their ratios rounded. The error an
//! encode reports is by the metric's own weights all the same: each block is
//! then measured again by those.
//!
//! Alpha's weight is not looked at: of BC1's two alphas a pixel has the one
//! its own says, whatever that costs.

use super::colors::Colors;
use crate::encode::color::weigh::Weigh;
use crate::encode::{Effort, Metric};

/// How an encode counts error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counting {
    /// What a unit of squared error counts for in each channel, to the fits.
    pub(crate) fit: [u32; 3],
    /// What an error by those is multiplied by to be in the metric's own
    /// units; none where they are not those of the metric but near it.
    pub(crate) factor: Option<u32>,
    /// The metric's own weights, 0 for alpha.
    pub(crate) own: Weigh,
}

impl Counting {
    /// How `metric` counts at `effort`: the reference effort counts as
    /// [`Effort::Default`] does.
    pub(crate) const fn of(metric: Metric, effort: Effort) -> Self {
        let weights = match metric {
            Metric::Uniform => [1; 3],
            Metric::Weights([red, green, blue, _]) => [red as u32, green as u32, blue as u32],
            Metric::Perceptual => colors(effort),
        };
        let [red, green, blue] = weights;
        let own = Weigh::weights([red, green, blue, 0]);
        // The perceptual weights are 32nds of a unit, and stay so.
        let (fit, factor) = if matches!(metric, Metric::Perceptual) {
            (weights, 1)
        } else {
            let over = Weigh::normalised(own.weights);
            let [red, green, blue, _] = over.weights;
            ([red, green, blue], over.factor)
        };
        let sum = fit[0] as u64 + fit[1] as u64 + fit[2] as u64;
        if sum <= Colors::HEAVIEST as u64 {
            return Self {
                fit,
                factor: Some(factor),
                own,
            };
        }
        // Three weights rounded, and none of them to nothing, come to less
        // than three over what they are scaled to.
        let most = Colors::HEAVIEST as u64 - 3;
        let mut scaled = [0; 3];
        let mut channel = 0;
        while channel < 3 {
            let near = (fit[channel] as u64 * most + sum / 2) / sum;
            scaled[channel] = if near == 0 && fit[channel] != 0 {
                1
            } else {
                near as u32
            };
            channel += 1;
        }
        Self {
            fit: scaled,
            factor: None,
            own,
        }
    }

    /// The sum of the metric's own weights, of the channels that count.
    pub(crate) const fn sum(&self) -> u32 {
        self.own.sum()
    }
}

/// [`Metric::Perceptual`]'s red, green and blue at `effort`, in 32nds of the
/// unit.
const fn colors(effort: Effort) -> [u32; 3] {
    match effort {
        Effort::Fastest | Effort::Faster | Effort::Fast | Effort::Default | Effort::Reference => {
            [21, 58, 17]
        }
    }
}

#[cfg(test)]
mod tests;
