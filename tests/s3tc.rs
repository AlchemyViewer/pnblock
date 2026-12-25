//! BC1 to BC3 encoded as a caller encodes them, and what they decode to.

#[path = "s3tc/input.rs"]
mod input;

use pnblock::s3tc::{Encoder, Mode, Report, Settings};
use pnblock::{Effort, Error, Format, Level, Metric, PixelFormat, Pixels};
use proptest::prelude::*;

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

/// SplitMix64, for bytes that are the same in every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// `count` pixels of RGBA8 in rows of `width`: smooth ramps between two
/// colours, some with noise, flat patches, black beside bright colours, and
/// noise, in tiles; most opaque, and some with alpha of every kind.
fn image(count: usize, width: usize, seed: u64) -> Vec<u8> {
    let mut random = Random(seed);
    let mut bytes = Vec::new();
    for at in 0..count {
        let (x, y) = (at % width, at / width);
        let noise = random.next().to_le_bytes();
        let part = (5 * x + 3 * y) % 256;
        let ramp = |a: usize, b: usize| ((a * (255 - part) + b * part) / 255) as u8;
        let line = [ramp(30, 220), ramp(180, 90), ramp(60, 70)];
        let color = match (x / 11 + 3 * (y / 9)) % 6 {
            0 => line,
            1 => [0, 1, 2].map(|c| line[c] ^ (noise[c] & 7)),
            2 => [97, 180, 41],
            3 if noise[0].is_multiple_of(3) => [noise[1] & 7, noise[2] & 3, noise[3] & 7],
            3 => [255, 160 + (noise[1] >> 6), 20],
            4 => [90, 90, 90].map(|v| v + (noise[3] & 3)),
            _ => [noise[0], noise[1], noise[2]],
        };
        let alpha = match (x / 17 + y / 13) % 4 {
            0 => noise[4],
            1 => [0, 255][usize::from(noise[4] & 1)],
            _ => 255,
        };
        bytes.extend_from_slice(&color);
        bytes.push(alpha);
    }
    bytes
}

/// The blocks of `pixels` by `settings`, and their report. A build without
/// `std` has no `encode_to_vec`, so there the buffer is made here.
fn encode(settings: Settings, pixels: Pixels<'_>) -> (Vec<u8>, Report) {
    let len = settings
        .format()
        .blocks_len(pixels.width(), pixels.height());
    let mut blocks = vec![0; len.expect("a size")];
    let report = Encoder::new(settings)
        .encode(pixels, &mut blocks)
        .expect("an image it encodes");
    #[cfg(feature = "std")]
    assert_eq!(
        Encoder::new(settings).encode_to_vec(pixels),
        Ok((blocks.clone(), report))
    );
    (blocks, report)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(debug_assertions) { 80 } else { 800 }))]

    /// The bytes of an image chosen by any header: of any values, and of
    /// kinds that come out differently.
    #[test]
    fn every_encode_keeps_its_promises(
        header in any::<[u8; input::HEADER]>(),
        noise in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let mut data = header.to_vec();
        if noise {
            let mut random = Random(seed);
            data.extend((0..600).flat_map(|_| random.next().to_le_bytes()));
        } else {
            data.extend(image(9_000, usize::from(header[2]) + 1, seed));
        }
        input::check(&data);
    }

    #[test]
    fn no_effort_betters_the_best_blocks(
        (width, height) in (1u32..9, 1u32..9),
        alpha in any::<bool>(),
        black in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let bytes = image((width * height) as usize, width as usize, seed);
        let pixels = Pixels::packed(&bytes, width, height, PixelFormat::Rgba8);
        let settings = |effort| if alpha {
            Settings::bc1_alpha(effort)
        } else {
            Settings::bc1(effort).with_black(black)
        };
        let (_, best) = encode(settings(Effort::Reference), pixels);
        for effort in &EFFORTS[..4] {
            let (_, report) = encode(settings(*effort), pixels);
            prop_assert!(report.error() >= best.error(), "{effort:?}");
        }
    }
}

/// What the format makes of an image at each effort, as digests: the same on
/// every machine and at every instruction set, which the tests' runs on other
/// architectures hold.
fn digests(settings: impl Fn(Effort) -> Vec<Settings>) -> Vec<u64> {
    /// FNV-1a.
    fn digest(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
        })
    }
    let bytes = image(77 * 38, 77, 7);
    let whole = Pixels::packed(&bytes, 77, 38, PixelFormat::Rgba8);
    // The search is slow, so it has three blocks alone, from where four kinds of
    // colour and two of alpha meet.
    let first = 4 * (7 * 77 + 8);
    let part = Pixels::new(&bytes[first..], 11, 3, 4 * 77, PixelFormat::Rgba8);
    let mut digests = Vec::new();
    for effort in EFFORTS {
        let pixels = if effort == Effort::Reference {
            part
        } else {
            whole
        };
        let mut all = Vec::new();
        for settings in settings(effort) {
            for metric in [
                Metric::Uniform,
                Metric::Perceptual,
                Metric::Weights([2, 0, 3, 1]),
                Metric::Weights([299, 587, 114, 0]),
            ] {
                let settings = settings.with_metric(metric).with_threshold(24);
                let (blocks, report) = encode(settings, pixels);
                for level in Level::available() {
                    let mut again = vec![0; blocks.len()];
                    let encoder = Encoder::at(settings, level).expect("a level it has");
                    assert_eq!(encoder.encode(pixels, &mut again), Ok(report));
                    assert!(again == blocks, "{level:?}, {settings:?}");
                }
                all.extend_from_slice(&blocks);
                for number in [
                    report.error(),
                    report.worst(),
                    report.over().expect("counted"),
                ] {
                    all.extend_from_slice(&number.to_le_bytes());
                }
                all.extend_from_slice(&report.psnr().to_le_bytes());
            }
        }
        digests.push(digest(&all));
    }
    digests
}

#[test]
fn every_machine_makes_the_same_blocks() {
    let digests = digests(|effort| {
        vec![
            Settings::bc1(effort),
            Settings::bc1(effort).with_black(true),
            Settings::bc1_alpha(effort),
            Settings::bc1_alpha(effort).with_alpha_cutoff(30),
        ]
    });
    assert_eq!(
        digests,
        [
            0x6679_b783_5f37_92f6,
            0xe6b4_2b06_0c25_fb39,
            0x5bea_d1f8_d740_f08a,
            0xccac_100a_2ade_1770,
            0x3fde_4413_eaaf_2d23,
        ]
    );
}

#[test]
fn every_machine_makes_the_same_blocks_with_alpha_apart() {
    let digests = digests(|effort| {
        vec![
            Settings::bc2(effort),
            Settings::bc2(effort).with_clear_color_ignored(true),
            Settings::bc3(effort),
            Settings::bc3(effort)
                .with_exact_extremes(true)
                .with_clear_color_ignored(true),
        ]
    });
    assert_eq!(
        digests,
        [
            0x52ff_b578_51b9_03ae,
            0xfaaa_564a_c4e1_cb89,
            0x8bd9_81b5_57e5_41a9,
            0xfd88_3c13_561d_6ced,
            0x650f_dddc_0ac7_16dd,
        ]
    );
}

/// A cut-out dithered like a chessboard, blue on its left and red on its
/// right, keeps the colours of the pixels that show, whichever fields of the
/// board those are.
#[test]
fn a_chessboard_of_clear_pixels_keeps_its_colors() {
    for effort in EFFORTS {
        for clear in [0, 1] {
            let block: Vec<u8> = (0..16)
                .flat_map(|at| {
                    let (x, y) = (at % 4, at / 4);
                    let alpha = if (x + y) % 2 == clear { 0 } else { 255 };
                    let [red, blue] = if x < 2 { [0, 255] } else { [255, 0] };
                    [red, 0, blue, alpha]
                })
                .collect();
            let pixels = Pixels::packed(&block, 4, 4, PixelFormat::Rgba8);
            for settings in [
                Settings::bc1_alpha(effort),
                Settings::bc2(effort).with_clear_color_ignored(true),
                Settings::bc3(effort).with_clear_color_ignored(true),
            ] {
                let (_, report) = encode(settings, pixels);
                assert!(
                    report.error() <= 5_000,
                    "{settings:?}, clear on {clear}: {}",
                    report.error()
                );
            }
        }
    }
}

#[test]
fn the_order_of_the_channels_changes_nothing() {
    let (width, height) = (67, 10);
    let rgba = image(67 * 10, 67, 12);
    let bgra: Vec<u8> = rgba
        .chunks(4)
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    let rgb: Vec<u8> = rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let opaque: Vec<u8> = rgba
        .chunks(4)
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    for effort in &EFFORTS[..4] {
        for settings in [Settings::bc1(*effort), Settings::bc1_alpha(*effort)] {
            let of = |bytes, format| encode(settings, Pixels::packed(bytes, width, height, format));
            let expected = of(&rgba, PixelFormat::Rgba8);
            assert_eq!(of(&bgra, PixelFormat::Bgra8), expected);
            // An image without alpha is opaque, and BC1 without alpha reads
            // none.
            let expected = of(&opaque, PixelFormat::Rgba8);
            assert_eq!(of(&rgb, PixelFormat::Rgb8), expected);
            assert_eq!(expected.1.transparent(), 0);
            if settings.format() == Format::Bc1Rgb {
                assert_eq!(of(&rgba, PixelFormat::Rgba8), expected);
            }
        }
    }
}

#[test]
fn bytes_between_rows_and_past_the_image_change_nothing() {
    let (width, height) = (66u32, 7u32);
    let packed = image(66 * 7, 66, 13);
    let encoder = Encoder::new(Settings::bc1_alpha(Effort::Fast));
    let (expected, report) = encode(
        encoder.settings(),
        Pixels::packed(&packed, width, height, PixelFormat::Rgba8),
    );
    for fill in [0, 255, 77] {
        let mut data = vec![fill; 300 * 7 + 30];
        for (row, from) in data.chunks_mut(300).zip(packed.chunks(264)) {
            row[..264].copy_from_slice(from);
        }
        let pixels = Pixels::new(&data, width, height, 300, PixelFormat::Rgba8);
        let mut blocks = vec![0; expected.len()];
        assert_eq!(encoder.encode(pixels, &mut blocks), Ok(report));
        assert_eq!(blocks, expected);
    }
}

#[test]
fn the_simple_calls_write_what_the_encoder_does() {
    let rgba = image(37 * 18, 37, 14);
    for effort in EFFORTS {
        // The search takes a while over blocks of noise.
        let (width, height) = if effort == Effort::Reference {
            (6, 5)
        } else {
            (37, 18)
        };
        let len = 4 * (width * height) as usize;
        let pixels = Pixels::packed(&rgba[..len], width, height, PixelFormat::Rgba8);
        for settings in [Settings::bc1(effort), Settings::bc1_alpha(effort)] {
            let format = settings.format();
            let (expected, _) = encode(settings, pixels);
            let mut blocks = vec![0; expected.len()];
            let result = pnblock::encode(format, effort, pixels, &mut blocks);
            assert_eq!(result, Ok(()));
            assert_eq!(blocks, expected, "{format:?}, {effort:?}");
            #[cfg(feature = "std")]
            assert_eq!(
                pnblock::encode_to_vec(format, effort, pixels),
                Ok(expected),
                "{format:?}, {effort:?}"
            );
        }
    }
}

/// Red beside blue, whose green is the same in every pixel: each stays what it
/// is, where a block that ran the two the wrong way would be one purple.
#[test]
fn red_and_blue_stay_apart() {
    let rgba: Vec<u8> = (0..32 * 8)
        .flat_map(|at| match (at + at / 32) % 2 {
            0 => [255, 0, 0, 255],
            _ => [0, 0, 255, 255],
        })
        .collect();
    let pixels = Pixels::packed(&rgba, 32, 8, PixelFormat::Rgba8);
    for effort in EFFORTS {
        for settings in [
            Settings::bc1(effort),
            Settings::bc1_alpha(effort),
            Settings::bc2(effort),
            Settings::bc3(effort),
        ] {
            let (_, report) = encode(settings, pixels);
            assert!(report.psnr() > 24.0, "{settings:?}: {}", report.psnr());
        }
    }
}

/// Bright colours of three kinds beside black: four colours can't hold them,
/// and three and black can.
#[test]
fn black_leaves_three_colors_to_the_rest() {
    let kinds = [[8u8, 8, 8], [240, 60, 30], [250, 200, 40], [245, 130, 35]];
    let rgb: Vec<u8> = (0..16).flat_map(|at| kinds[at * 7 % 4]).collect();
    let pixels = Pixels::packed(&rgb, 4, 4, PixelFormat::Rgb8);
    for effort in EFFORTS {
        let settings = Settings::bc1(effort);
        assert!(!settings.black());
        let (_, without) = encode(settings, pixels);
        let (_, with) = encode(settings.with_black(true), pixels);
        assert!(
            4 * with.error() < without.error(),
            "{effort:?}: {with:?}, {without:?}"
        );
        assert_eq!(with.blocks_of(Mode::Three), 1);
        // It is BC1 without alpha's alone.
        let alpha = Settings::bc1_alpha(effort);
        let other = encode(alpha.with_black(true), pixels);
        assert_eq!(other, encode(alpha, pixels));
    }
}

#[test]
fn settings_and_encoders_say_what_they_were_given() {
    let settings = Settings::bc1_alpha(Effort::Fast)
        .with_effort(Effort::Faster)
        .with_metric(Metric::Perceptual)
        .with_alpha_cutoff(77)
        .with_black(true)
        .with_threshold(9)
        .with_escalation(Effort::Default);
    assert_eq!(settings.format(), Format::Bc1Rgba);
    assert_eq!(settings.effort(), Effort::Faster);
    assert_eq!(settings.metric(), Metric::Perceptual);
    assert_eq!(settings.alpha_cutoff(), 77);
    assert!(settings.black());
    assert_eq!(settings.threshold(), Some(9));
    assert_eq!(settings.escalation(), Some(Effort::Default));
    assert_eq!(settings.without_threshold().threshold(), None);
    assert_eq!(settings.without_escalation().escalation(), None);
    assert_eq!(Encoder::new(settings).settings(), settings);
    assert_eq!(Encoder::new(settings).level(), Level::available().next());
    for level in Level::available() {
        let encoder = Encoder::at(settings, level).expect("a level it has");
        assert_eq!(encoder.level(), Some(level));
        let printed = format!("{encoder:?}");
        assert!(printed.len() < 300, "{printed}");
    }
    let plain = Settings::bc1(Effort::Fast);
    assert_eq!(plain.format(), Format::Bc1Rgb);
    assert_eq!(
        (plain.metric(), plain.alpha_cutoff()),
        (Metric::Uniform, 128)
    );
    assert_eq!((plain.threshold(), plain.escalation()), (None, None));
    assert_eq!(
        Settings::for_format(Format::Bc1Rgb, Effort::Fast),
        Some(plain)
    );
    assert_eq!(Settings::for_format(Format::Bc4Unorm, Effort::Fast), None);
    for (format, plain) in [
        (Format::Bc2, Settings::bc2(Effort::Fast)),
        (Format::Bc3, Settings::bc3(Effort::Fast)),
    ] {
        assert_eq!(plain.format(), format);
        assert_eq!(Settings::for_format(format, Effort::Fast), Some(plain));
        assert!(!plain.exact_extremes() && !plain.clear_color_ignored());
        let both = plain
            .with_exact_extremes(true)
            .with_clear_color_ignored(true);
        assert!(both.exact_extremes() && both.clear_color_ignored());
        assert_eq!(Encoder::new(both).settings(), both);
    }
}

/// The options of one format change nothing of another's blocks.
#[test]
fn an_option_of_another_format_changes_nothing() {
    let rgba: Vec<u8> = (0..32 * 8 * 4).map(|n| (n * n / 7 % 256) as u8).collect();
    for effort in EFFORTS {
        // The search is slow, so it has two blocks alone.
        let (width, height) = if effort == Effort::Reference {
            (8, 4)
        } else {
            (32, 8)
        };
        let pixels = Pixels::new(&rgba, width, height, 32 * 4, PixelFormat::Rgba8);
        for settings in [Settings::bc2(effort), Settings::bc3(effort)] {
            let other = settings.with_black(true).with_alpha_cutoff(200);
            assert_eq!(encode(other, pixels), encode(settings, pixels));
        }
        for settings in [Settings::bc1(effort), Settings::bc1_alpha(effort)] {
            let other = settings
                .with_exact_extremes(true)
                .with_clear_color_ignored(true);
            assert_eq!(encode(other, pixels), encode(settings, pixels));
        }
        let plain = Settings::bc2(effort);
        assert_eq!(
            encode(plain.with_exact_extremes(true), pixels),
            encode(plain, pixels)
        );
    }
}

/// Weights that count no channel a format holds are refused, and nothing is
/// written: for BC1 alpha's alone is none.
#[test]
fn weights_that_count_nothing_are_refused() {
    let pixels = Pixels::packed(&[7; 64], 4, 4, PixelFormat::Rgba8);
    for effort in EFFORTS {
        for (settings, len, alpha) in [
            (Settings::bc1(effort), 8, false),
            (Settings::bc1_alpha(effort), 8, false),
            (Settings::bc2(effort), 16, true),
            (Settings::bc3(effort), 16, true),
        ] {
            let encode = |weights| {
                let mut blocks = vec![9; len];
                let settings = settings.with_metric(Metric::Weights(weights));
                let result = Encoder::new(settings).encode(pixels, &mut blocks);
                (result, blocks == vec![9; len])
            };
            let (result, untouched) = encode([0; 4]);
            assert!(
                matches!(result, Err(Error::Weights { .. })) && untouched,
                "{settings:?}: {result:?}"
            );
            let (result, untouched) = encode([0, 0, 0, 5]);
            assert_eq!(result.is_ok(), alpha, "{settings:?}: {result:?}");
            assert_eq!(untouched, !alpha, "{settings:?}");
            assert!(encode([0, 0, 1, 0]).0.is_ok(), "{settings:?}");
        }
    }
}

/// A job with no options encodes as the encoder does, in every build.
#[test]
fn a_job_is_an_encode() {
    let pixels = image(20 * 12, 20, 5);
    let pixels = Pixels::packed(&pixels, 20, 12, PixelFormat::Rgba8);
    let encoder = Encoder::new(Settings::bc3(Effort::Fast));
    let (mut want, mut got) = ([0; 5 * 3 * 16], [0; 5 * 3 * 16]);
    let report = encoder.encode(pixels, &mut want);
    let job = encoder.job(pixels, &mut got);
    assert!(!format!("{job:?}").contains("parallel"), "{job:?}");
    assert_eq!(job.encode(), report);
    assert_eq!(got, want);
}

/// A block of one colour in the channels that have a weight is as near to it
/// as a block can be at every effort, whatever is in the channel without one.
#[test]
fn a_channel_of_no_weight_leaves_a_flat_block_flat() {
    let mut random = Random(41);
    for _ in 0..200 {
        let [red, green, blue, without, ..] = random.next().to_le_bytes();
        let without = usize::from(without % 3);
        let mut weights = [3, 5, 2, 0];
        weights[without] = 0;
        let flat = [red, green, blue, 255].repeat(16);
        let mut noisy = flat.clone();
        for pixel in noisy.as_chunks_mut::<4>().0 {
            pixel[without] = random.next() as u8;
        }
        for effort in EFFORTS {
            let settings = Settings::bc1(effort).with_metric(Metric::Weights(weights));
            let [flat, noisy] = [&flat, &noisy].map(|image| {
                let pixels = Pixels::packed(image, 4, 4, PixelFormat::Rgba8);
                let report = Encoder::new(settings).encode(pixels, &mut [0; 8]);
                report.expect("sizes that agree").error()
            });
            assert_eq!(noisy, flat, "{effort:?}, {weights:?}, {red} {green} {blue}");
        }
    }
}

/// An encode fits a thread of the size its docs' figures come to in a
/// release build on Windows, where a thread keeps about 33 KB for itself and
/// has its stack in steps of 64. The figures are of an optimised build, so a
/// build of any other has no such test. An overflow ends the program, and
/// names the thread.
#[test]
#[cfg(all(target_arch = "x86_64", not(debug_assertions)))]
fn an_encode_fits_the_stack_the_docs_give() {
    let rgba = image(70 * 37, 70, 8);
    for level in Level::available() {
        for effort in EFFORTS {
            // The reference effort takes as much for one block as for all.
            let (kb, width, height) = match effort {
                Effort::Reference => (256, 4, 4),
                _ => (128, 70, 37),
            };
            for settings in [
                Settings::bc1(effort).with_black(true),
                Settings::bc1_alpha(effort),
                Settings::bc2(effort),
                Settings::bc3(effort).with_exact_extremes(true),
            ] {
                let settings = settings.with_threshold(0);
                let pixels = Pixels::new(&rgba, width, height, 70 * 4, PixelFormat::Rgba8);
                let count = settings.format().blocks_len(width, height).expect("a size");
                std::thread::scope(|scope| {
                    std::thread::Builder::new()
                        .name(format!("{level:?} {settings:?}, {kb} KB"))
                        .stack_size(kb * 1024)
                        .spawn_scoped(scope, move || {
                            let encoder = Encoder::at(settings, level).expect("a level it has");
                            let report = encoder.encode(pixels, &mut vec![0; count]);
                            report.expect("sizes that agree");
                        })
                        .expect("a thread starts");
                });
            }
        }
    }
}
