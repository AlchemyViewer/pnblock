use super::*;

#[test]
fn perceptual_weighs_opaque_blocks_by_the_effort_and_others_alike() {
    for effort in [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
        Effort::Reference,
    ] {
        let weighed = weigh(Metric::Perceptual, effort);
        // The colours' mean is the unit, in which alpha and every
        // channel of a block with alpha are 1: as the uniform metric
        // counts a grey error and alpha.
        let [red, green, blue, alpha] = weighed.opaque;
        assert_eq!((red + green + blue, alpha), (96, 32), "{effort:?}");
        assert_eq!(weighed.weights, [32; 4], "{effort:?}");
        assert_eq!((weighed.shift, weighed.factor), (5, 1), "{effort:?}");
        let ones = weighed.at(false).floats().map(f32::to_bits);
        assert_eq!(ones, [1f32.to_bits(); 4], "{effort:?}");
        assert_eq!(weighed.at(true).weights, weighed.opaque, "{effort:?}");
        assert_eq!(weighed.at(true).at(false), weighed.at(true), "{effort:?}");
        assert!(weighed.sum() <= 255, "{effort:?}");
    }
    assert_eq!(
        weigh(Metric::Perceptual, Effort::Reference),
        weigh(Metric::Perceptual, Effort::Default)
    );
}
