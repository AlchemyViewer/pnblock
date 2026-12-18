//! How the efforts count error, and in what units they read it.
//!
//! An effort counts each channel's squared error by its weight, and works
//! to thresholds (the estimated errors under which it settles, the prices it
//! puts on alpha's extremes) set in the uniform metric's units. Weights are
//! read in those units: the metric's weights are first taken over their
//! greatest common divisor, and then over the power of two nearest the mean
//! weight of the colours that count, or of alpha where no colour counts. So
//! a grey error, alike in red, green and blue, is held to the thresholds
//! about as the uniform metric holds it, within a factor of the square root
//! of 2, and weights all alike are the uniform metric exactly, at its speed.
//!
//! The unit is a power of two so that every estimate in floats is the
//! uniform metric's arithmetic scaled exactly: the efforts' vector lanes,
//! their code a block at a time and the fit of a block's own choice make
//! the same blocks whatever the weights. The common divisor goes back into
//! the error an encode reports, which stays in the metric's own units.
//!
//! Under [`Metric::Perceptual`] a block whose pixels are all opaque is
//! counted by weights of its own, each effort's in 32nds of the unit, and
//! any other block every channel alike, 32 each: [`Weigh::at`] gives a
//! block's. The two differ only in the colours, which count in both.

use super::{Effort, Metric};

/// How an effort counts error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Weigh {
    /// What a unit of squared error counts for in each channel: red,
    /// green, blue and alpha. Of a block with alpha under 255, where
    /// `opaque` is not the same.
    pub(crate) weights: [u32; 4],
    /// What a unit of squared error counts for in each channel of a block
    /// whose pixels are all opaque.
    pub(crate) opaque: [u32; 4],
    /// How many times a squared error in `weights`' units is halved to be
    /// in the uniform metric's, which the efforts' thresholds are in.
    pub(crate) shift: u8,
    /// What a squared error in `weights`' units is multiplied by to be in
    /// the metric's own: the common divisor taken out of its weights.
    pub(crate) factor: u32,
}

impl Weigh {
    /// How `metric` counts error at `effort`: the reference effort weighs
    /// as [`Effort::Default`] does.
    pub(crate) const fn of(metric: Metric, effort: Effort) -> Self {
        match metric {
            Metric::Uniform => Self::weights([1; 4]),
            Metric::Weights([red, green, blue, alpha]) => {
                Self::normalised([red as u32, green as u32, blue as u32, alpha as u32])
            }
            Metric::Perceptual => Self::perceptual(effort),
        }
    }

    /// `weights` as they are, each a unit of the uniform metric's error: as
    /// the efforts' own tests and tools give them.
    pub(crate) const fn weights(weights: [u32; 4]) -> Self {
        Self {
            weights,
            opaque: weights,
            shift: 0,
            factor: 1,
        }
    }

    /// [`Metric::Perceptual`] at `effort`: each effort's red, green and
    /// blue in 32nds of the unit on an opaque block, tuned on whole colour
    /// textures against every figure at once, and alpha, and every channel
    /// of another block, at 32.
    pub(crate) const fn perceptual(effort: Effort) -> Self {
        let [red, green, blue] = match effort {
            Effort::Faster => [24, 51, 21],
            Effort::Fast => [30, 37, 29],
            Effort::Fastest | Effort::Default | Effort::Reference => [21, 58, 17],
        };
        Self {
            weights: [32; 4],
            opaque: [red, green, blue, 32],
            shift: 5,
            factor: 1,
        }
    }

    /// How a block counts error: by `opaque` where its pixels are all
    /// opaque, otherwise by `weights`.
    pub(crate) const fn at(&self, opaque: bool) -> Self {
        let weights = if opaque { self.opaque } else { self.weights };
        Self {
            weights,
            opaque: weights,
            ..*self
        }
    }

    /// The greater of the two sums of the weights: what the lanes must
    /// hold.
    pub(crate) const fn sum(&self) -> u32 {
        let (mut weights, mut opaque) = (0, 0);
        let mut c = 0;
        while c < 4 {
            weights += self.weights[c];
            opaque += self.opaque[c];
            c += 1;
        }
        if weights > opaque { weights } else { opaque }
    }

    /// Whether every weight of both is 1.
    pub(crate) fn unit(&self) -> bool {
        self.weights == [1; 4] && self.opaque == [1; 4]
    }

    /// `weights` over their greatest common divisor, read in units of the
    /// power of two nearest the mean of the colours' that are not 0, or
    /// alpha's where every colour's is. Weights all 0 are as they are.
    pub(crate) const fn normalised(weights: [u32; 4]) -> Self {
        let mut factor = 0;
        let mut c = 0;
        while c < 4 {
            factor = gcd(factor, weights[c]);
            c += 1;
        }
        if factor == 0 {
            return Self::weights(weights);
        }
        let weights = [
            weights[0] / factor,
            weights[1] / factor,
            weights[2] / factor,
            weights[3] / factor,
        ];
        let (mut sum, mut count) = (0u64, 0u64);
        c = 0;
        while c < 3 {
            if weights[c] != 0 {
                sum += weights[c] as u64;
                count += 1;
            }
            c += 1;
        }
        if count == 0 {
            (sum, count) = (weights[3] as u64, 1);
        }
        // The mean is `sum / count`, at least 1: the power of two nearest
        // it in ratio is `2^shift` for the greatest `shift` whose
        // `4^shift / 2` is at most the mean squared, which is 0 or more.
        let mut shift = 0;
        while (count * count) << (2 * shift) <= 2 * sum * sum {
            shift += 1;
        }
        Self {
            weights,
            opaque: weights,
            shift: shift - 1,
            factor,
        }
    }

    /// Each channel's weight in the uniform metric's units, as the efforts'
    /// estimates read it, of a block with alpha: exact.
    pub(crate) fn floats(&self) -> [f32; 4] {
        floats(&self.weights, self.shift)
    }

    /// The same in units of the metric's own: what an encode's error is
    /// counted by, the common divisor put back.
    pub(crate) const fn counted(&self) -> Self {
        let f = self.factor;
        let [w, o] = [self.weights, self.opaque];
        Self {
            weights: [w[0] * f, w[1] * f, w[2] * f, w[3] * f],
            opaque: [o[0] * f, o[1] * f, o[2] * f, o[3] * f],
            factor: 1,
            ..*self
        }
    }
}

/// `weights` in the uniform metric's units: each halved `shift` times,
/// exact.
pub(crate) fn floats(weights: &[u32; 4], shift: u8) -> [f32; 4] {
    let unit = 1.0 / (1u32 << shift) as f32;
    weights.map(|weight| weight as f32 * unit)
}

/// The greatest common divisor of `a` and `b`; the other where one is 0.
const fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests;
