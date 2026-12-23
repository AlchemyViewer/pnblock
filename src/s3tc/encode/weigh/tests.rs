//! The weights the fits count by against the metric's own.

use super::Counting;
use crate::encode::{Effort, Metric};
use crate::s3tc::encode::colors::Colors;

fn weights(weights: [u16; 4]) -> Counting {
    Counting::of(Metric::Weights(weights), Effort::Default)
}

#[test]
fn weights_that_fit_are_the_metrics_over_their_factor() {
    let uniform = Counting::of(Metric::Uniform, Effort::Fast);
    assert_eq!((uniform.fit, uniform.factor), ([1; 3], Some(1)));
    assert_eq!((uniform.own.weights, uniform.sum()), ([1, 1, 1, 0], 3));
    for k in [1, 2, 7, 1000, 65_535] {
        let alike = weights([k; 4]);
        assert_eq!((alike.fit, alike.factor), ([1; 3], Some(u32::from(k))));
        assert_eq!(alike.sum(), 3 * u32::from(k));
    }
    // Alpha's weight is no part of it, and neither is it of the factor.
    let some = weights([20, 0, 300, 7]);
    assert_eq!((some.fit, some.factor), ([1, 0, 15], Some(20)));
    let none = weights([0, 0, 0, 9]);
    assert_eq!((none.fit, none.factor, none.sum()), ([0; 3], Some(1), 0));
    for effort in [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
    ] {
        let eye = Counting::of(Metric::Perceptual, effort);
        assert_eq!(eye.factor, Some(1));
        // A grey error counts as it does under the uniform metric.
        assert_eq!(eye.sum(), 3 * 32, "{effort:?}");
        assert!(eye.fit[1] > eye.fit[0] && eye.fit[0] >= eye.fit[2]);
    }
}

#[test]
fn heavier_weights_are_scaled_and_none_of_them_lost() {
    for own in [
        [299, 587, 114, 1000],
        [65_535, 65_534, 65_533, 0],
        [65_535, 1, 1, 0],
        [1, 254, 1, 0],
        [0, 65_535, 1, 0],
        [128, 128, 129, 5],
    ] {
        let counting = weights(own);
        assert_eq!(counting.factor, None, "{own:?}");
        let sum: u32 = counting.fit.iter().sum();
        assert!(
            sum <= Colors::HEAVIEST && sum > Colors::HEAVIEST - 8,
            "{own:?}: {counting:?}"
        );
        let own = own.map(u32::from);
        assert_eq!(counting.own.weights, [own[0], own[1], own[2], 0]);
        for channel in 0..3 {
            let exact = f64::from(own[channel]) / f64::from(counting.sum());
            let found = f64::from(counting.fit[channel]) / f64::from(sum);
            assert!((exact - found).abs() < 0.01, "{own:?}: {counting:?}");
            assert_eq!(own[channel] == 0, counting.fit[channel] == 0, "{own:?}");
        }
    }
}
