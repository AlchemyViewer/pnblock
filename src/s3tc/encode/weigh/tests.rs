//! The weights the fits count by against the metric's own.

use super::Counting;
use crate::encode::Metric;
use crate::s3tc::encode::colors::Colors;

fn weights(weights: [u16; 4]) -> Counting {
    Counting::of(Metric::Weights(weights), false)
}

#[test]
fn weights_that_fit_are_the_metrics_over_their_factor() {
    let uniform = Counting::of(Metric::Uniform, false);
    assert_eq!((uniform.fit, uniform.factor), ([1; 3], 1));
    assert_eq!((uniform.own.weights, uniform.sum()), ([1, 1, 1, 0], 3));
    for k in [1, 2, 7, 1000, 65_535] {
        let alike = weights([k; 4]);
        assert_eq!((alike.fit, alike.factor), ([1; 3], u32::from(k)));
        assert_eq!(alike.sum(), 3 * u32::from(k));
    }
    // Alpha's weight is no part of it, and neither is it of the factor.
    let some = weights([20, 0, 300, 7]);
    assert_eq!((some.fit, some.factor), ([1, 0, 15], 20));
    let none = weights([0, 0, 0, 9]);
    assert_eq!((none.fit, none.factor, none.sum()), ([0; 3], 1, 0));
    // A grey error counts as it does under the uniform metric.
    let eye = Counting::of(Metric::Perceptual, false);
    assert_eq!((eye.factor, eye.sum()), (1, 3 * 32));
    assert!(eye.fit[1] > eye.fit[0] && eye.fit[0] > eye.fit[2]);
}

#[test]
fn heavy_weights_are_the_metrics_own() {
    for own in [
        [299, 587, 114, 1000],
        [65_535, 65_534, 65_533, 0],
        [65_535, 1, 1, 0],
        [0, 65_535, 1, 0],
        [128, 128, 129, 5],
    ] {
        let counting = weights(own);
        let [red, green, blue, _] = own.map(u32::from);
        assert_eq!((counting.fit, counting.factor), ([red, green, blue], 1));
        assert_eq!(counting.own.weights, [red, green, blue, 0]);
        assert!(!Colors::light(counting.fit), "{own:?}");
    }
    let shared = weights([3000, 6000, 1500, 7]);
    assert_eq!((shared.fit, shared.factor), ([2, 4, 1], 1500));
}

/// Alpha that a format holds apart counts in the error by its own weight, and
/// leaves what the colours are fitted by as it was.
#[test]
fn alpha_held_apart_counts_in_the_error_alone() {
    let metrics = [
        (Metric::Uniform, 1, 4),
        (Metric::Perceptual, 32, 4 * 32),
        (Metric::Weights([20, 0, 300, 7]), 7, 327),
        (Metric::Weights([0, 0, 0, 9]), 9, 9),
    ];
    for (metric, alpha, sum) in metrics {
        let [apart, within] = [true, false].map(|apart| Counting::of(metric, apart));
        assert_eq!((apart.fit, apart.factor), (within.fit, within.factor));
        assert_eq!(
            (apart.own.weights[3], apart.sum()),
            (alpha, sum),
            "{metric:?}"
        );
        assert_eq!(within.own.weights[3], 0);
        assert_eq!(apart.own.weights[..3], within.own.weights[..3]);
    }
}
