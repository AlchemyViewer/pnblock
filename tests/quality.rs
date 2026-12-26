//! How near each encoder's blocks come, one effort and one metric beside
//! another, on images made here. Every other test holds the bytes, or the
//! error to what the blocks decode to, and passes for blocks that are far
//! from as near as they could be.

use pnblock::{Effort, Format, Metric, PixelFormat, Pixels, bc6h, bc7, rgtc, s3tc};

const SIDE: u32 = 64;

/// The efforts from the quickest.
const EFFORTS: [Effort; 4] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
];

/// Those encoded from bytes: every one but BC6H.
const FORMATS: [Format; 7] = [
    Format::Bc1Rgb,
    Format::Bc1Rgba,
    Format::Bc2,
    Format::Bc3,
    Format::Bc4Unorm,
    Format::Bc5Unorm,
    Format::Bc7,
];

/// An image's pixel at a place, opaque.
type Image = fn(u32, u32) -> [u8; 3];

/// Its alpha there.
type Alpha = fn(u32, u32) -> u8;

/// The light that a value of an image has there, for BC6H.
type Light = fn(f32, u32, u32) -> f32;

/// Noise of a byte that is the same in every run.
fn noise(x: u32, y: u32) -> u32 {
    let mut z = (x + SIDE * y).wrapping_mul(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    (z ^ (z >> 13)) & 0xFF
}

/// Images of the kinds that textures mix, with their names.
const IMAGES: [(&str, Image); 6] = [
    ("a gradient", |x, y| {
        [(3 * x) as u8, (255 - 3 * y) as u8, (x + 2 * y) as u8]
    }),
    ("waves", |x, y| {
        let wave = |at: u32, by: f32| (127.5 + 127.0 * (at as f32 * by).sin()) as u8;
        [wave(x, 0.3), wave(y, 0.23), wave(x + y, 0.17)]
    }),
    ("bricks", |x, y| {
        let joint = y % 16 < 2 || (x + 16 * (y / 16 % 2)) % 32 < 2;
        let base = if joint {
            [150, 145, 140]
        } else {
            [165, 80, 55]
        };
        base.map(|value| (value + noise(x, y) % 24) as u8)
    }),
    ("red beside blue", |x, y| {
        if (x + 3 * y) / 7 % 2 == 0 {
            [220, 30, 20]
        } else {
            [15, 40, 210]
        }
    }),
    ("steep steps", |x, y| {
        let step = (x / 5 + y / 7) % 4;
        [60 * step as u8, 255 - 80 * step as u8, 40]
    }),
    ("noise", |x, y| {
        [noise(x, y), noise(x + 77, y), noise(x, y + 99)].map(|value| value as u8)
    }),
];

/// Lights to see those images in, with their names.
const LIGHTS: [(&str, Light); 4] = [
    ("dim", |value, _, _| value / 4_096.0),
    ("in the sun", |value, _, _| value * 16.0),
    ("by a lamp", |value, x, y| {
        value * 4.0 / (1 + x.abs_diff(21).pow(2) + y.abs_diff(30).pow(2)) as f32
    }),
    ("about 0", |value, _, _| value / 128.0 - 1.0),
];

/// `image` in RGBA8, each pixel's alpha by `alpha`.
fn made(image: Image, alpha: impl Fn(u32, u32) -> u8) -> Vec<u8> {
    let places = (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y)));
    places
        .flat_map(|(x, y)| {
            let [red, green, blue] = image(x, y);
            [red, green, blue, alpha(x, y)]
        })
        .collect()
}

/// The PSNR of `rgba` in `format` at `effort` under `metric`.
fn psnr(format: Format, effort: Effort, metric: Metric, rgba: &[u8]) -> f64 {
    let pixels = Pixels::packed(rgba, SIDE, SIDE, PixelFormat::Rgba8);
    let mut blocks = vec![0; format.blocks_len(SIDE, SIDE).expect("a size")];
    let blocks = &mut blocks;
    let psnr = if let Some(settings) = rgtc::Settings::for_format(format, effort) {
        rgtc::Encoder::new(settings)
            .encode(pixels, blocks)
            .map(|report| report.psnr())
    } else if let Some(settings) = s3tc::Settings::for_format(format, effort) {
        let encoder = s3tc::Encoder::new(settings.with_metric(metric));
        encoder.encode(pixels, blocks).map(|report| report.psnr())
    } else {
        let settings = bc7::Settings::new(effort).with_metric(metric);
        bc7::Encoder::new(settings)
            .encode(pixels, blocks)
            .map(|report| report.psnr())
    };
    psnr.expect("sizes that agree")
}

/// A PSNR above which one of BC7's blocks is as good as another: an image
/// that mixes few colours comes within a step or two of exact at every
/// effort, and which comes nearest is chance.
const NEAR: f64 = 42.0;

/// No effort scores below a quicker one, whatever the image, the metric or
/// the alpha.
#[test]
fn a_slower_effort_comes_as_near_as_a_quicker_one() {
    let alphas: [(&str, Alpha); 3] = [
        ("opaque", |_, _| 255),
        ("soft", |x, y| (2 * x + y) as u8),
        ("cut out", |x, y| if (x + y) % 2 == 0 { 0 } else { 255 }),
    ];
    for (name, image) in IMAGES {
        for (alpha, of) in alphas {
            let rgba = made(image, of);
            for format in FORMATS {
                // Measured: 0.01 dB at most, and for BC7 0.23.
                let (most, slack) = match format {
                    Format::Bc7 => (NEAR, 0.5),
                    _ => (f64::INFINITY, 0.1),
                };
                for metric in [
                    Metric::Uniform,
                    Metric::Weights([1, 1, 1, 0]),
                    Metric::Weights([1, 1, 0, 0]),
                ] {
                    let scores = EFFORTS.map(|effort| psnr(format, effort, metric, &rgba));
                    let mut best = f64::NEG_INFINITY;
                    for score in scores {
                        assert!(
                            score.min(most) >= best.min(most) - slack,
                            "{format:?}, {metric:?}, {name}, {alpha}: {scores:.2?} dB"
                        );
                        best = best.max(score);
                    }
                }
            }
        }
    }
}

/// No effort of BC6H's scores below a quicker one, whatever the image and its
/// light.
#[test]
fn a_slower_effort_of_bc6h_comes_as_near_as_a_quicker_one() {
    for (name, image) in IMAGES {
        for (light, of) in LIGHTS {
            let places = (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y)));
            let rgba: Vec<u8> = places
                .flat_map(|(x, y)| {
                    let [red, green, blue] = image(x, y).map(|value| of(value.into(), x, y));
                    [red, green, blue, 1.0].map(f32::to_le_bytes)
                })
                .flatten()
                .collect();
            let pixels = Pixels::packed(&rgba, SIDE, SIDE, PixelFormat::Rgba32f);
            for format in [Format::Bc6hUfloat, Format::Bc6hSfloat] {
                let scores = EFFORTS.map(|effort| {
                    let settings = bc6h::Settings::for_format(format, effort).expect("BC6H");
                    let mut blocks = vec![0; format.blocks_len(SIDE, SIDE).expect("a size")];
                    let report = bc6h::Encoder::new(settings).encode(pixels, &mut blocks);
                    report.expect("sizes that agree").psnr()
                });
                let mut best = f64::NEG_INFINITY;
                for score in scores {
                    // Measured: none falls at all.
                    assert!(
                        score >= best - 0.1,
                        "{format:?}, {name}, {light}: {scores:.2?} dB"
                    );
                    best = best.max(score);
                }
            }
        }
    }
}

/// An opaque image's colours come as near with no weight on alpha as with
/// one: there is nothing to give up for it.
#[test]
fn an_opaque_image_loses_nothing_without_a_weight_on_alpha() {
    // An exact alpha is one channel of four with no error.
    let alphas = 10.0 * (4.0f64 / 3.0).log10();
    for (name, image) in IMAGES {
        let rgba = made(image, |_, _| 255);
        for format in [Format::Bc1Rgb, Format::Bc2, Format::Bc3, Format::Bc7] {
            for effort in EFFORTS {
                let counted = psnr(format, effort, Metric::Uniform, &rgba);
                let colors = match format {
                    Format::Bc1Rgb => counted,
                    _ => counted - alphas,
                };
                let alone = psnr(format, effort, Metric::Weights([1, 1, 1, 0]), &rgba);
                // Measured: 0.03 dB at most.
                assert!(
                    alone.min(NEAR) > colors.min(NEAR) - 0.1,
                    "{format:?}, {effort:?}, {name}: {alone:.2} dB, and {colors:.2} with alpha"
                );
            }
        }
    }
}

/// A cut-out dithered like a chessboard comes as near whichever of its
/// squares are the clear ones.
#[test]
fn a_chessboard_is_as_near_with_either_half_clear() {
    for (name, image) in IMAGES {
        let half = |odd: u32| made(image, move |x, y| if (x + y) % 2 == odd { 0 } else { 255 });
        let halves = [half(0), half(1)];
        for format in [Format::Bc1Rgba, Format::Bc3, Format::Bc7] {
            for effort in EFFORTS {
                let [even, odd] = [&halves[0], &halves[1]]
                    .map(|rgba| psnr(format, effort, Metric::Uniform, rgba).min(NEAR));
                // Measured: 2.4 dB at most, as the two halves are of other
                // pixels.
                assert!(
                    (even - odd).abs() < 3.0,
                    "{format:?}, {effort:?}, {name}: {even:.2} and {odd:.2} dB"
                );
            }
        }
    }
}
