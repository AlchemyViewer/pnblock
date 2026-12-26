//! BC6H encoded as a caller encodes it, and what its blocks decode to.

#[path = "bc6h_encode/input.rs"]
mod input;
mod random;

use pnblock::bc6h::{Encoder, Report, Settings};
use pnblock::{Effort, Error, Format, Level, PixelFormat, Pixels};
use proptest::prelude::*;
use random::Random;

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

const FORMATS: [Format; 2] = [Format::Bc6hUfloat, Format::Bc6hSfloat];

const PIXELS: [PixelFormat; 2] = [PixelFormat::Rgba16f, PixelFormat::Rgba32f];

/// `count` pixels of four single floats in rows of `width`: smooth light, some
/// of it with noise, the least numbers above 0, a lamp in the dark, a ramp
/// through 0, and numbers of every size and either sign, in tiles. Sums and
/// products alone make it, so it is the same on every machine.
fn image(count: usize, width: usize, seed: u64) -> Vec<[f32; 4]> {
    let mut random = Random(seed);
    let pixel = |at: usize| {
        let (x, y) = (at % width, at / width);
        let noise = random.next();
        let lit = (noise >> 48).is_multiple_of(5);
        [0, 1, 2, 3].map(|channel| {
            let bits = (noise >> (16 * channel)) as u16;
            let ramp = 0.25 + (x * (3 + channel) + y * (9 - 2 * channel)) as f32 / 64.0;
            match (x / 11 + 3 * (y / 9)) % 6 {
                0 => ramp,
                1 => ramp * (1.0 + f32::from(bits & 63) / 512.0),
                2 => f32::from(bits & 0xFFF) / 16_777_216.0,
                3 if lit => [65_504.0, 40_000.0, 900.0, 1.0][channel],
                3 => (channel + 1) as f32 / 128.0,
                4 => (x % 11 + channel) as f32 / 8.0 - 0.75,
                _ => {
                    let power = (1u32 << (bits >> 10 & 31).min(30)) as f32;
                    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
                    sign * f32::from(1_024 + (bits & 1_023)) * power / 33_554_432.0
                }
            }
        })
    };
    (0..count).map(pixel).collect()
}

/// `image` as the bytes of `pixels`, its numbers rounded to the nearest where
/// those are half floats.
fn bytes(image: &[[f32; 4]], pixels: PixelFormat) -> Vec<u8> {
    let numbers = image.as_flattened().iter();
    match pixels {
        PixelFormat::Rgba16f => numbers
            .flat_map(|&number| half(number).to_le_bytes())
            .collect(),
        _ => numbers.flat_map(|number| number.to_le_bytes()).collect(),
    }
}

/// The bits of the half float nearest to `number`, which is none too large.
fn half(number: f32) -> u16 {
    let steps = input::steps(f64::from(number), true);
    steps.unsigned_abs() as u16 | if steps < 0 { 0x8000 } else { 0 }
}

/// The settings of `format` at `effort`.
fn settings(format: Format, effort: Effort) -> Settings {
    Settings::for_format(format, effort).expect("BC6H")
}

/// The blocks of `pixels` by `settings`, and their report. A build without
/// `std` has no `encode_to_vec`, so there the buffer is made here.
fn encode(settings: Settings, pixels: Pixels<'_>) -> (Vec<u8>, Report) {
    let format = settings.format();
    let len = format.blocks_len(pixels.width(), pixels.height());
    let mut blocks = vec![0; len.expect("a size")];
    let report = Encoder::new(settings)
        .encode(pixels, &mut blocks)
        .expect("an image it encodes");
    #[cfg(feature = "std")]
    if settings.effort() != Effort::Reference {
        assert_eq!(
            Encoder::new(settings).encode_to_vec(pixels),
            Ok((blocks.clone(), report))
        );
    }
    (blocks, report)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(debug_assertions) { 80 } else { 800 }))]

    /// The bytes of an image chosen by any header: of any values, and of
    /// kinds that come out differently.
    #[test]
    fn every_encode_keeps_its_promises(
        mut header in any::<[u8; input::HEADER]>(),
        noise in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let data = if noise {
            let mut random = Random(seed);
            (0..600).flat_map(|_| random.next().to_le_bytes()).collect()
        } else {
            // The image's own pixels, with none made alike.
            header[5..].fill(0);
            let pixels = input::PIXELS[usize::from(header[1] & 7) % input::PIXELS.len()];
            bytes(&image(9_000, usize::from(header[2]) + 1, seed), pixels)
        };
        input::check(&[&header[..], &data].concat());
    }
}

/// The images are chosen, as the reference search is near the best and not sure
/// of it.
#[test]
fn no_effort_betters_the_best_blocks() {
    let data = bytes(&image(77 * 38, 77, 3), PixelFormat::Rgba16f);
    // Smooth light, a lamp in the dark, a ramp through 0, noise, two kinds that
    // meet, and a block that the image's edges cut.
    for (left, top, width, height) in [
        (4, 2, 4, 4),
        (37, 2, 4, 4),
        (48, 2, 4, 4),
        (59, 2, 4, 4),
        (31, 7, 4, 4),
        (15, 3, 3, 2),
    ] {
        let data = &data[8 * (top * 77 + left)..];
        let pixels = Pixels::new(data, width, height, 8 * 77, PixelFormat::Rgba16f);
        for format in FORMATS {
            let (_, best) = encode(settings(format, Effort::Reference), pixels);
            for effort in &EFFORTS[..4] {
                let (_, report) = encode(settings(format, *effort), pixels);
                assert!(
                    report.error() >= best.error(),
                    "{format:?}, {effort:?}, from {left}, {top}: {report:?} and {best:?}"
                );
            }
        }
    }
}

/// What each format makes of an image at each effort, as digests: the same
/// on every machine and at every instruction set, which the tests' runs on
/// other architectures hold. The reference search has a test of its own beside
/// its code.
#[test]
fn every_machine_makes_the_same_blocks() {
    /// FNV-1a.
    fn digest(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
        })
    }
    let (width, height) = (77, 38);
    let image = image(77 * 38, 77, 7);
    let images = PIXELS.map(|pixels| bytes(&image, pixels));
    let mut digests = Vec::new();
    for effort in &EFFORTS[..4] {
        let mut all = Vec::new();
        let mut lines = 0;
        for format in FORMATS {
            let settings = settings(format, *effort);
            let [halves, singles] = [0, 1].map(|n| {
                let pixels = Pixels::packed(&images[n], width, height, PIXELS[n]);
                let (blocks, report) = encode(settings, pixels);
                for level in Level::available() {
                    let mut again = vec![0; blocks.len()];
                    let encoder = Encoder::at(settings, level).expect("a level it has");
                    assert_eq!(encoder.encode(pixels, &mut again), Ok(report));
                    assert!(again == blocks, "{level:?}, {settings:?}");
                }
                (blocks, report)
            });
            // The half floats are those the single ones are rounded to.
            assert!(halves == singles, "{settings:?}");
            let (blocks, report) = halves;
            // The modes of one line have the numbers 3, 7, 11 and 15.
            let blocks_of_one = blocks.chunks(16).filter(|block| block[0] & 0x13 == 3);
            lines += blocks_of_one.count();
            all.extend_from_slice(&blocks);
            for number in [report.error(), report.worst(), report.psnr()] {
                all.extend_from_slice(&number.to_le_bytes());
            }
        }
        // Of 400 blocks, some of either kind.
        let some = if *effort == Effort::Fastest {
            400..=400
        } else {
            40..=360
        };
        assert!(some.contains(&lines), "{lines} of one line at {effort:?}");
        digests.push(digest(&all));
    }
    assert_eq!(
        digests,
        [
            0xaeff_c29a_e6de_96ff,
            0xea7c_9bca_b7e3_e872,
            0x9a7c_a86a_b874_ee84,
            0x4423_dc12_b10d_23a9,
        ]
    );
}

/// Every half float there is, in blocks of one colour each: they decode to
/// exactly it, or to what the docs say becomes of one the format lacks.
#[test]
fn a_block_of_one_color_is_exact() {
    // 256 blocks a row, whose reds are every half float in turn, with greens
    // and blues of other sizes.
    let block = |at: usize| (at / 1_024 / 4 * 256 + at % 1_024 / 4) as u16;
    let color = |red: u16| [red, red.rotate_left(5), red.wrapping_mul(40_503)];
    let mut data = vec![0; 1_024 * 1_024 * 8];
    for (at, pixel) in data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let color = color(block(at)).map(u16::to_le_bytes);
        pixel[..6].copy_from_slice(color.as_flattened());
    }
    let pixels = Pixels::packed(&data, 1_024, 1_024, PixelFormat::Rgba16f);
    for format in FORMATS {
        let steps = |number| input::steps(number, format.is_signed());
        let expected: Vec<[i32; 3]> = (0..=u16::MAX)
            .map(|red| color(red).map(|bits| steps(input::number(bits))))
            .collect();
        for effort in &EFFORTS[..4] {
            let (blocks, report) = encode(settings(format, *effort), pixels);
            assert_eq!(report.error(), 0.0, "{format:?}, {effort:?}");
            let decoded = input::decode(format, &blocks, 1_024);
            for (at, [red, green, blue, _]) in decoded.into_iter().enumerate() {
                let found = [red, green, blue].map(|number| input::steps(number.into(), true));
                let expected = expected[usize::from(block(at))];
                assert_eq!(found, expected, "{format:?}, {effort:?}, {at}");
            }
        }
    }
}

/// Numbers the format can't hold encode as those that the docs say they
/// become, beside others that it can.
#[test]
fn numbers_the_format_lacks_become_those_it_has() {
    let least = f32::from_bits(1);
    let half_least = 1.0 / 33_554_432.0;
    // What each number is encoded as, in the unsigned format and the signed.
    let numbers = [
        (f32::NAN, [0.0, 0.0]),
        (-f32::NAN, [0.0, 0.0]),
        (f32::from_bits(0x7F80_0001), [0.0, 0.0]),
        (f32::INFINITY, [65_504.0, 65_504.0]),
        (f32::NEG_INFINITY, [0.0, -65_504.0]),
        (f32::MAX, [65_504.0, 65_504.0]),
        (f32::MIN, [0.0, -65_504.0]),
        (65_504.0, [65_504.0, 65_504.0]),
        (65_505.0, [65_504.0, 65_504.0]),
        (65_519.996, [65_504.0, 65_504.0]),
        (65_520.0, [65_504.0, 65_504.0]),
        (-65_520.0, [0.0, -65_504.0]),
        (-0.0, [0.0, 0.0]),
        (-3.0, [0.0, -3.0]),
        (least, [0.0, 0.0]),
        (-least, [0.0, 0.0]),
        // Halfway from 0 to the least half float, and just over it.
        (half_least, [0.0, 0.0]),
        (half_least * 1.000_001, [2.0 * half_least, 2.0 * half_least]),
        (-half_least * 1.000_001, [0.0, -2.0 * half_least]),
        // Halfway from 1 to the next, and from there to the one after.
        (1.0 + 1.0 / 2_048.0, [1.0, 1.0]),
        (1.0 + 3.0 / 2_048.0, [1.0 + 1.0 / 512.0, 1.0 + 1.0 / 512.0]),
    ];
    // Each in a channel of a pixel of its own among pixels of 0.5 to 2, in
    // batches of whole blocks and in blocks that the image's edges cut.
    for (width, height) in [(68u32, 7u32), (3, 2)] {
        let count = (width * height) as usize;
        for (n, format) in FORMATS.into_iter().enumerate() {
            for (at, (number, becomes)) in numbers.into_iter().enumerate() {
                let mut random = Random(at as u64);
                let base: Vec<[f32; 4]> = (0..count)
                    .map(|_| {
                        [0, 16, 32, 48].map(|bit| 0.5 + (random.next() >> bit & 255) as f32 / 170.0)
                    })
                    .collect();
                let (mut given, mut meant) = (base.clone(), base);
                for pixel in (at % 5..count).step_by(5) {
                    given[pixel][pixel % 3] = number;
                    meant[pixel][pixel % 3] = becomes[n];
                }
                let [given, meant] =
                    [given, meant].map(|image| bytes(&image, PixelFormat::Rgba32f));
                for effort in &EFFORTS[..4] {
                    let [given, meant] = [&given, &meant].map(|data| {
                        let pixels = Pixels::packed(data, width, height, PixelFormat::Rgba32f);
                        encode(settings(format, *effort), pixels)
                    });
                    assert_eq!(given, meant, "{number} in {format:?}, {effort:?}");
                }
            }
        }
    }
}

#[test]
fn bytes_between_rows_and_past_the_image_change_nothing() {
    let (width, height) = (66u32, 7u32);
    let packed = bytes(&image(66 * 7, 66, 13), PixelFormat::Rgba16f);
    let encoder = Encoder::new(Settings::bc6h(Effort::Fast));
    let (expected, report) = encode(
        encoder.settings(),
        Pixels::packed(&packed, width, height, PixelFormat::Rgba16f),
    );
    // Rows packed, an odd number of bytes apart, a few pixels, and far; and
    // black between them, or NaN, or NaN of the other sign.
    for stride in [66 * 8, 66 * 8 + 5, 600, 70_001] {
        for fill in [0, 0x7C, 0xFF] {
            let mut data = vec![fill; stride * 7 + 30];
            for (row, from) in data.chunks_mut(stride).zip(packed.chunks(66 * 8)) {
                row[..66 * 8].copy_from_slice(from);
            }
            let pixels = Pixels::new(&data, width, height, stride, PixelFormat::Rgba16f);
            let mut blocks = vec![0; expected.len()];
            assert_eq!(encoder.encode(pixels, &mut blocks), Ok(report));
            assert_eq!(blocks, expected);
        }
    }
    // One row has nothing after it, so its stride can be any.
    let row = &packed[..66 * 8];
    let one = Pixels::packed(row, width, 1, PixelFormat::Rgba16f);
    let expected = encode(encoder.settings(), one);
    for pixels in [
        Pixels::new(row, width, 1, usize::MAX, PixelFormat::Rgba16f),
        Pixels::new(row, width, 1, usize::MAX, PixelFormat::Rgba16f).flipped(),
    ] {
        assert_eq!(encode(encoder.settings(), pixels), expected);
    }
}

#[test]
fn the_simple_calls_write_what_the_encoder_does() {
    let image = image(37 * 18, 37, 14);
    for effort in EFFORTS {
        for (pixels, data) in PIXELS.map(|pixels| (pixels, bytes(&image, pixels))) {
            // The search is slow, so it has one block alone.
            let (width, height) = if effort == Effort::Reference {
                (4, 3)
            } else {
                (37, 18)
            };
            let stride = 37 * pixels.bytes_per_pixel();
            let pixels = Pixels::new(&data, width, height, stride, pixels);
            for format in FORMATS {
                let (expected, _) = encode(settings(format, effort), pixels);
                let mut blocks = vec![0; expected.len()];
                let result = pnblock::encode(format, effort, pixels, &mut blocks);
                assert_eq!(result, Ok(()));
                assert_eq!(blocks, expected, "{format:?}, {effort:?}");
                #[cfg(feature = "std")]
                if effort != Effort::Reference {
                    assert_eq!(
                        pnblock::encode_to_vec(format, effort, pixels),
                        Ok(expected),
                        "{format:?}, {effort:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_mistake_says_what_it_is() {
    let halves = [0u8; 10 * 6 * 8];
    let encoder = Encoder::new(Settings::bc6h_sfloat(Effort::Fast));
    let say = |bytes, pixels, len: usize| {
        let mut blocks = vec![1; len];
        let error = encoder.encode(Pixels::packed(bytes, 10, 6, pixels), &mut blocks);
        assert!(blocks.iter().all(|&byte| byte == 1), "nothing is written");
        error.expect_err("a mistake").to_string()
    };
    // Half floats said to be single ones, and a byte each.
    assert_eq!(
        say(&halves[..], PixelFormat::Rgba32f, 96),
        "the pixels take 960 bytes, and 480 were given"
    );
    assert_eq!(
        say(&halves[..], PixelFormat::Rgba8, 96),
        "Bc6hSfloat blocks are not encoded from Rgba8 pixels"
    );
    // Blocks of another format's size.
    assert_eq!(
        say(&halves[..], PixelFormat::Rgba16f, 48),
        "an image of 10 by 6 takes 96 bytes of blocks, not 48"
    );
}

/// A size no buffer has is an error, and so is a width far too great for its
/// pixels: not an allocation, which would fail or take gigabytes.
#[cfg(feature = "std")]
#[test]
fn a_wrong_size_is_an_error_before_a_buffer_is_made() {
    let data = [0u8; 960];
    for format in FORMATS {
        for pixels in [
            Pixels::packed(&data, u32::MAX, u32::MAX, PixelFormat::Rgba32f),
            Pixels::packed(&data, u32::MAX, 4, PixelFormat::Rgba32f),
            Pixels::new(&data, 4, 4, usize::MAX, PixelFormat::Rgba32f),
        ] {
            for pixels in [pixels, pixels.flipped()] {
                let encoder = Encoder::new(settings(format, Effort::Fastest));
                let error = encoder.encode_to_vec(pixels).expect_err("a mistake");
                assert!(
                    matches!(error, Error::TooLarge { .. } | Error::Pixels { .. }),
                    "{pixels:?}: {error}"
                );
            }
        }
    }
}

#[test]
fn an_image_of_no_pixels_has_no_blocks() {
    for (width, height) in [(0, 0), (0, 9), (9, 0)] {
        for format in FORMATS {
            for pixels in PIXELS {
                let none = Pixels::packed(&[], width, height, pixels);
                let (blocks, report) = encode(settings(format, Effort::Default), none);
                assert_eq!(blocks.len(), 0);
                assert_eq!(report, Report::default());
                assert_eq!((report.error(), report.psnr()), (0.0, f64::INFINITY));
                // Packed pixels are held to their length, which is 0.
                let one = Pixels::packed(&[0; 16], width, height, pixels);
                let result = pnblock::encode(format, Effort::Fastest, one, &mut []);
                assert!(
                    matches!(
                        result,
                        Err(Error::Pixels {
                            expected: 0,
                            found: 16,
                            ..
                        })
                    ),
                    "{format:?} of {width} by {height}: {result:?}"
                );
            }
        }
    }
}

#[test]
fn settings_and_encoders_say_what_they_were_given() {
    let settings = Settings::bc6h_sfloat(Effort::Fast).with_effort(Effort::Faster);
    assert_eq!(settings.format(), Format::Bc6hSfloat);
    assert_eq!(settings.effort(), Effort::Faster);
    assert_eq!(Encoder::new(settings).settings(), settings);
    assert_eq!(Encoder::new(settings).level(), Level::available().next());
    for level in Level::available() {
        let encoder = Encoder::at(settings, level).expect("a level it has");
        assert_eq!(encoder.level(), Some(level));
        assert_eq!(encoder.settings(), settings);
        let printed = format!("{encoder:?}");
        assert!(printed.len() < 200, "{printed}");
    }
    for (format, plain) in [
        (Format::Bc6hUfloat, Settings::bc6h(Effort::Fast)),
        (Format::Bc6hSfloat, Settings::bc6h_sfloat(Effort::Fast)),
    ] {
        assert_eq!(plain.format(), format);
        assert_eq!(Settings::for_format(format, Effort::Fast), Some(plain));
    }
    for other in [Format::Bc5Snorm, Format::Bc7] {
        assert_eq!(Settings::for_format(other, Effort::Fast), None);
    }
}

/// A job with no options encodes as the encoder does, in every build.
#[test]
fn a_job_is_an_encode() {
    let data = bytes(&image(20 * 12, 20, 5), PixelFormat::Rgba16f);
    let pixels = Pixels::packed(&data, 20, 12, PixelFormat::Rgba16f);
    let encoder = Encoder::new(Settings::bc6h(Effort::Fast));
    let (mut want, mut got) = ([0; 5 * 3 * 16], [0; 5 * 3 * 16]);
    let report = encoder.encode(pixels, &mut want);
    let job = encoder.job(pixels, &mut got);
    assert!(!format!("{job:?}").contains("parallel"), "{job:?}");
    assert_eq!(job.encode(), report);
    assert_eq!(got, want);
}

/// An encode fits a thread of the size its docs' figures come to in a
/// release build on Windows, where a thread keeps about 33 KB for itself and
/// has its stack in steps of 64. The figures are of an optimised build, so a
/// build of any other has no such test. An overflow ends the program, and
/// names the thread.
#[test]
#[cfg(all(target_arch = "x86_64", not(debug_assertions)))]
fn an_encode_fits_the_stack_the_docs_give() {
    let image = image(70 * 37, 70, 8);
    for (pixels, data) in PIXELS.map(|pixels| (pixels, bytes(&image, pixels))) {
        for level in Level::available() {
            for (format, effort) in FORMATS.into_iter().flat_map(|f| EFFORTS.map(|e| (f, e))) {
                // The reference effort takes as much for one block as for all.
                let (kb, width, height) = match effort {
                    Effort::Reference => (256, 4, 4),
                    _ => (128, 70, 37),
                };
                let settings = settings(format, effort);
                let stride = 70 * pixels.bytes_per_pixel();
                let pixels = Pixels::new(&data, width, height, stride, pixels);
                let count = format.blocks_len(width, height).expect("a size");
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
