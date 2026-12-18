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
fn the_unit_is_the_power_of_two_nearest_the_colors_mean() {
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
