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
mod tests {
    use super::*;

    #[test]
    fn weights_all_alike_are_the_uniform_metric_over_their_factor() {
        for k in [1, 2, 3, 7, 64, 255, 1000, 65_535] {
            let weigh = Weigh::of(Metric::Weights([k; 4]), Effort::Fast);
            assert_eq!(weigh.weights, [1; 4], "{k}");
            assert_eq!(weigh.shift, 0, "{k}");
            assert_eq!(weigh.factor, u32::from(k), "{k}");
        }
        assert_eq!(
            Weigh::of(Metric::Uniform, Effort::Fast),
            Weigh::weights([1; 4])
        );
    }

    #[test]
    fn the_unit_is_the_power_of_two_nearest_the_colours_mean() {
        let unit = |weights: [u16; 4]| {
            let weigh = Weigh::of(Metric::Weights(weights), Effort::Default);
            (weigh.weights, weigh.shift, weigh.factor)
        };
        // Means of 1, 4/3, 5/3, 7/3 and 32, by the colours that count.
        assert_eq!(unit([1, 1, 1, 9]), ([1, 1, 1, 9], 0, 1));
        assert_eq!(unit([2, 4, 2, 2]), ([1, 2, 1, 1], 0, 2));
        assert_eq!(unit([1, 3, 1, 1]), ([1, 3, 1, 1], 1, 1));
        assert_eq!(unit([2, 3, 2, 0]), ([2, 3, 2, 0], 1, 1));
        assert_eq!(unit([21, 58, 17, 32]), ([21, 58, 17, 32], 5, 1));
        // A colour of 0 is left out of the mean, and alpha is the unit
        // where every colour is 0.
        assert_eq!(unit([0, 6, 0, 3]), ([0, 2, 0, 1], 1, 3));
        assert_eq!(unit([0, 0, 0, 5]), ([0, 0, 0, 1], 0, 5));
        assert_eq!(unit([0; 4]), ([0; 4], 0, 1));
        // The square root of 2 apart: 2^shift / mean is in [1/sqrt 2,
        // sqrt 2) for every mean.
        for mean in 1..65_535u16 {
            let (_, shift, _) = unit([mean, mean, mean + 1, 0]);
            let mean = (3.0 * f64::from(mean) + 1.0) / 3.0;
            let ratio = f64::from(1u32 << shift) / mean;
            assert!(
                (core::f64::consts::FRAC_1_SQRT_2..core::f64::consts::SQRT_2).contains(&ratio),
                "{mean} {shift}"
            );
        }
        // The greatest weights' shift.
        assert_eq!(unit([65_535, 65_534, 65_533, 1]).1, 16);
    }

    #[test]
    fn perceptual_weighs_opaque_blocks_by_the_effort_and_others_alike() {
        for effort in [
            Effort::Fastest,
            Effort::Faster,
            Effort::Fast,
            Effort::Default,
            Effort::Reference,
        ] {
            let weigh = Weigh::of(Metric::Perceptual, effort);
            // The colours' mean is the unit, in which alpha and every
            // channel of a block with alpha are 1: as the uniform metric
            // counts a grey error and alpha.
            let [red, green, blue, alpha] = weigh.opaque;
            assert_eq!((red + green + blue, alpha), (96, 32), "{effort:?}");
            assert_eq!(weigh.weights, [32; 4], "{effort:?}");
            assert_eq!((weigh.shift, weigh.factor), (5, 1), "{effort:?}");
            let ones = weigh.at(false).floats().map(f32::to_bits);
            assert_eq!(ones, [1f32.to_bits(); 4], "{effort:?}");
            assert_eq!(weigh.at(true).weights, weigh.opaque, "{effort:?}");
            assert_eq!(weigh.at(true).at(false), weigh.at(true), "{effort:?}");
            assert!(weigh.sum() <= 255, "{effort:?}");
        }
        assert_eq!(
            Weigh::of(Metric::Perceptual, Effort::Reference),
            Weigh::of(Metric::Perceptual, Effort::Default)
        );
    }
}
