//! BC4 and BC5 encoded as a caller encodes them, and what they decode to;
//! and the calls that encode any format.

#[path = "rgtc/input.rs"]
mod input;

use pnblock::rgtc::{Channel, Encoder, Report, Settings};
use pnblock::{Effort, Error, Format, Level, PixelFormat, Pixels, bc7};
use proptest::prelude::*;

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

const FORMATS: [Format; 11] = [
    Format::Bc1Rgb,
    Format::Bc1Rgba,
    Format::Bc2,
    Format::Bc3,
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
    Format::Bc6hUfloat,
    Format::Bc6hSfloat,
    Format::Bc7,
];

const PIXELS: [PixelFormat; 11] = [
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::Rgb8,
    PixelFormat::R8,
    PixelFormat::Rg8,
    PixelFormat::R16,
    PixelFormat::Rg16,
    PixelFormat::Rgba16f,
    PixelFormat::Rgba32f,
    PixelFormat::R32f,
    PixelFormat::Rg32f,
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

/// `values` whole numbers of `bits` bits, in rows of `width`, little-endian:
/// smooth ramps, some with noise, flat patches, cut-outs of the least and
/// greatest, and noise, in tiles.
fn image(values: usize, width: usize, bits: u32, seed: u64) -> Vec<u8> {
    let mut random = Random(seed);
    let top = (1u64 << bits) - 1;
    let mut bytes = Vec::new();
    for at in 0..values {
        let (x, y) = (at % width, at / width);
        let ramp = (x as u64 * 5 + y as u64 * 3) * (top / 255) % top;
        let noise = random.next();
        let value = match (x / 12 + 3 * (y / 12)) % 6 {
            0 => ramp,
            1 => ramp ^ (noise & (top >> 5)),
            2 => top / 3 + (noise & (top >> 7)),
            3 => [0, top][(noise & 1) as usize],
            4 => [0, top, ramp][(noise % 3) as usize],
            _ => noise & top,
        };
        bytes.extend_from_slice(&value.to_le_bytes()[..bits as usize / 8]);
    }
    bytes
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
    assert_eq!(
        Encoder::new(settings).encode_to_vec(pixels),
        Ok((blocks.clone(), report))
    );
    (blocks, report)
}

/// `pnblock::encode_to_vec`, or in a build without `std`, which has none,
/// `pnblock::encode` into a buffer made here.
fn encode_to_vec(format: Format, effort: Effort, pixels: Pixels<'_>) -> Result<Vec<u8>, Error> {
    #[cfg(feature = "std")]
    return pnblock::encode_to_vec(format, effort, pixels);
    #[cfg(not(feature = "std"))]
    {
        let len = format.blocks_len(pixels.width(), pixels.height());
        let mut blocks = vec![0; len.expect("a size")];
        pnblock::encode(format, effort, pixels, &mut blocks)?;
        Ok(blocks)
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(debug_assertions) { 60 } else { 600 }))]

    /// The bytes of an image chosen by any header: of any values, and of
    /// kinds that come out differently.
    #[test]
    fn every_encode_keeps_its_promises(
        header in any::<[u8; input::HEADER]>(),
        noise in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let bits = if header[0] & 16 == 0 { 8 } else { 16 };
        let mut data = header.to_vec();
        if noise {
            let mut random = Random(seed);
            data.extend((0..600).flat_map(|_| random.next().to_le_bytes()));
        } else {
            data.extend(image(9_000, usize::from(header[2]) + 1, bits, seed));
        }
        input::check(&data);
    }

    #[test]
    fn no_effort_betters_the_best_blocks(
        (width, height) in (1u32..10, 1u32..10),
        format in 0usize..4,
        wide in any::<bool>(),
        exact in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let format = FORMATS[4 + format];
        let bits = if wide { 16 } else { 8 };
        let channels = usize::from(format.channels());
        let values = (width * height) as usize * channels;
        let bytes = image(values, width as usize * channels, bits, seed);
        let pixels = match (bits, channels) {
            (8, 1) => PixelFormat::R8,
            (8, _) => PixelFormat::Rg8,
            (_, 1) => PixelFormat::R16,
            _ => PixelFormat::Rg16,
        };
        let pixels = Pixels::packed(&bytes, width, height, pixels);
        let settings = |effort| Settings::for_format(format, effort)
            .expect("BC4 or BC5")
            .with_exact_extremes(exact);
        let (_, best) = encode(settings(Effort::Reference), pixels);
        for effort in &EFFORTS[..4] {
            let (_, report) = encode(settings(*effort), pixels);
            prop_assert!(report.error() >= best.error(), "{effort:?}");
        }
    }
}

/// What each format makes of an image at each effort, as digests: the same
/// on every machine and at every instruction set, which the tests' runs on
/// other architectures hold.
#[test]
fn every_machine_makes_the_same_blocks() {
    /// FNV-1a.
    fn digest(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3)
        })
    }
    let mut digests = Vec::new();
    for effort in EFFORTS {
        // The search is slow, so it has the first rows alone, which have some
        // of every kind.
        let (width, height) = match effort {
            Effort::Reference => (77, 6),
            _ => (77, 38),
        };
        let mut all = Vec::new();
        for (format, pixels, bits) in [
            (Format::Bc4Unorm, PixelFormat::R8, 8),
            (Format::Bc4Unorm, PixelFormat::R16, 16),
            (Format::Bc4Snorm, PixelFormat::R8, 8),
            (Format::Bc4Snorm, PixelFormat::R16, 16),
            (Format::Bc5Unorm, PixelFormat::Rgb8, 8),
            (Format::Bc5Snorm, PixelFormat::Rg16, 16),
        ] {
            let values = pixels.channels() as usize;
            let bytes = image(77 * height as usize * values, 77 * values, bits, 7);
            let settings = Settings::for_format(format, effort).expect("BC4 or BC5");
            for exact in [false, true] {
                let settings = settings.with_exact_extremes(exact);
                let pixels = Pixels::packed(&bytes, width, height, pixels);
                let (blocks, report) = encode(settings, pixels);
                for level in Level::available() {
                    let mut again = vec![0; blocks.len()];
                    let encoder = Encoder::at(settings, level).expect("a level it has");
                    assert_eq!(encoder.encode(pixels, &mut again), Ok(report));
                    assert!(again == blocks, "{level:?}, {settings:?}");
                }
                all.extend_from_slice(&blocks);
                all.extend_from_slice(&report.error().to_le_bytes());
                all.extend_from_slice(&report.psnr().to_le_bytes());
            }
        }
        digests.push(digest(&all));
    }
    assert_eq!(
        digests,
        [
            0x4602_1c82_1541_cacd,
            0xd62e_6128_4e97_2833,
            0xcaf1_eaed_9aa0_88f9,
            0x02f5_b8ff_4bc8_9ff5,
            0x5bc0_a706_0999_1a65,
        ]
    );
}

/// Four values evenly apart, a row's or a column's, are on the palette of
/// endpoints put out by two thirds of their span, and every effort finds
/// those.
#[test]
fn every_effort_makes_a_straight_gradient_exact() {
    for down in [false, true] {
        let steps = (0..16).map(|at| if down { at / 4 } else { at % 4 });
        let bytes: Vec<u8> = steps.clone().map(|step| 100 + 3 * step).collect();
        let wide = steps.map(|step| 257 * (100 + u16::from(step)));
        let wide: Vec<u8> = wide.flat_map(u16::to_le_bytes).collect();
        for effort in EFFORTS {
            for (data, format) in [(&bytes, PixelFormat::R8), (&wide, PixelFormat::R16)] {
                let pixels = Pixels::packed(data, 4, 4, format);
                let (_, report) = encode(Settings::bc4(effort), pixels);
                assert_eq!(report.error(), 0.0, "{effort:?}, {format:?}, {down}");
            }
        }
    }
}

#[test]
fn a_block_of_bc5_is_two_of_bc4() {
    let (width, height) = (70, 13);
    let rgba = image(70 * 13 * 4, 70 * 4, 8, 11);
    let pixels = Pixels::packed(&rgba, width, height, PixelFormat::Rgba8);
    for effort in EFFORTS {
        let (both, _) = encode(Settings::bc5(effort), pixels);
        let (red, _) = encode(Settings::bc4(effort), pixels);
        let green = Settings::bc4(effort).with_channel(Channel::Green);
        let (green, _) = encode(green, pixels);
        let halves = both.as_chunks::<8>().0.iter();
        let expected = red.as_chunks::<8>().0.iter().zip(green.as_chunks::<8>().0);
        let expected = expected.flat_map(|(red, green)| [red, green]);
        assert!(halves.eq(expected), "{effort:?}");
        // The channel is BC4's alone.
        let other = Settings::bc5(effort).with_channel(Channel::Alpha);
        assert_eq!(encode(other, pixels).0, both);
    }
}

#[test]
fn a_channel_of_colours_encodes_as_that_channel_alone() {
    let (width, height) = (67, 10);
    let rgba = image(67 * 10 * 4, 67 * 4, 8, 12);
    let bgra: Vec<u8> = rgba
        .chunks(4)
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    let rgb: Vec<u8> = rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let channels = [Channel::Red, Channel::Green, Channel::Blue, Channel::Alpha];
    for (at, channel) in channels.into_iter().enumerate() {
        let alone: Vec<u8> = rgba.chunks(4).map(|pixel| pixel[at]).collect();
        let settings = Settings::bc4(Effort::Fast).with_channel(channel);
        let of = |bytes, format| encode(settings, Pixels::packed(bytes, width, height, format)).0;
        let expected = of(&alone, PixelFormat::R8);
        assert_eq!(of(&rgba, PixelFormat::Rgba8), expected, "{channel:?}");
        assert_eq!(of(&bgra, PixelFormat::Bgra8), expected, "{channel:?}");
        if channel == Channel::Alpha {
            let full = vec![255; alone.len()];
            let opaque = encode(
                settings,
                Pixels::packed(&full, width, height, PixelFormat::R8),
            )
            .0;
            assert_eq!(of(&rgb, PixelFormat::Rgb8), opaque);
        } else {
            assert_eq!(of(&rgb, PixelFormat::Rgb8), expected, "{channel:?}");
        }
    }
}

#[test]
fn bytes_between_rows_and_past_the_image_change_nothing() {
    let (width, height) = (66u32, 7u32);
    let packed = image(66 * 7, 66, 8, 13);
    let encoder = Encoder::new(Settings::bc4(Effort::Fast));
    let (expected, report) = encode(
        encoder.settings(),
        Pixels::packed(&packed, width, height, PixelFormat::R8),
    );
    for fill in [0, 255, 77] {
        let mut data = vec![fill; 80 * 7 + 30];
        for (row, from) in data.chunks_mut(80).zip(packed.chunks(66)) {
            row[..66].copy_from_slice(from);
        }
        let pixels = Pixels::new(&data, width, height, 80, PixelFormat::R8);
        let mut blocks = vec![0; expected.len()];
        assert_eq!(encoder.encode(pixels, &mut blocks), Ok(report));
        assert_eq!(blocks, expected);
    }
}

#[test]
fn the_simple_calls_write_what_each_formats_encoder_does() {
    let (width, height) = (37, 18);
    let rgba = image(37 * 18 * 4, 37 * 4, 8, 14);
    let pixels = Pixels::packed(&rgba, width, height, PixelFormat::Rgba8);
    for effort in &EFFORTS[..4] {
        for format in [Format::Bc4Unorm, Format::Bc5Unorm, Format::Bc7] {
            let expected = if format == Format::Bc7 {
                let encoder = bc7::Encoder::new(bc7::Settings::new(*effort));
                let mut blocks = vec![0; 10 * 5 * 16];
                let report = encoder.encode(pixels, &mut blocks);
                let report = report.expect("an image it encodes");
                assert_eq!(report.blocks(), 50);
                #[cfg(feature = "std")]
                assert_eq!(encoder.encode_to_vec(pixels), Ok((blocks.clone(), report)));
                blocks
            } else {
                encode(
                    Settings::for_format(format, *effort).expect("one of its"),
                    pixels,
                )
                .0
            };
            let blocks = encode_to_vec(format, *effort, pixels);
            assert_eq!(blocks.as_ref(), Ok(&expected), "{format:?}, {effort:?}");
            let mut blocks = vec![0; expected.len()];
            assert_eq!(
                pnblock::encode(format, *effort, pixels, &mut blocks),
                Ok(())
            );
            assert_eq!(blocks, expected, "{format:?}, {effort:?}");
        }
    }
}

#[test]
fn a_format_is_encoded_from_the_pixels_it_says() {
    let data = [0; 4 * 4 * 16];
    for format in FORMATS {
        let encoded = PIXELS.iter().any(|&pixels| format.encodes_from(pixels));
        for pixels in PIXELS {
            let image = Pixels::new(&data, 4, 4, 64, pixels);
            let result = encode_to_vec(format, Effort::Fastest, image);
            assert_eq!(
                result.is_ok(),
                format.encodes_from(pixels),
                "{format:?}, {pixels:?}"
            );
            match result {
                Ok(blocks) => assert_eq!(blocks.len(), format.block_bytes()),
                Err(Error::Source {
                    format: a,
                    pixels: b,
                    ..
                }) => {
                    assert!(encoded);
                    assert_eq!((a, b), (format, pixels));
                }
                Err(Error::NoEncoder { format: a, .. }) => {
                    assert!(!encoded);
                    assert_eq!(a, format);
                }
                Err(other) => panic!("{format:?}, {pixels:?}: {other}"),
            }
        }
    }
}

#[test]
fn a_mistake_says_what_it_is() {
    let grey = [0u8; 10 * 6];
    let rgba = [0u8; 10 * 6 * 4];
    let say = |format, bytes, pixels, len: usize| {
        let pixels = Pixels::packed(bytes, 10, 6, pixels);
        let mut blocks = vec![1; len];
        let error = pnblock::encode(format, Effort::Fast, pixels, &mut blocks);
        assert!(blocks.iter().all(|&byte| byte == 1), "nothing is written");
        error.expect_err("a mistake").to_string()
    };
    // RGBA8 said to be one byte a pixel, and the other way about.
    assert_eq!(
        say(Format::Bc4Unorm, &rgba, PixelFormat::R8, 48),
        "the pixels take 60 bytes, and 240 were given"
    );
    assert_eq!(
        say(Format::Bc4Unorm, &grey, PixelFormat::Rgba8, 48),
        "the pixels take 240 bytes, and 60 were given"
    );
    // Blocks of another format's size.
    assert_eq!(
        say(Format::Bc4Unorm, &grey, PixelFormat::R8, 96),
        "an image of 10 by 6 takes 48 bytes of blocks, not 96"
    );
    assert_eq!(
        say(Format::Bc5Snorm, &rgba, PixelFormat::Rgba8, 96),
        "Bc5Snorm blocks are not encoded from Rgba8 pixels"
    );
    assert_eq!(
        say(Format::Bc6hUfloat, &rgba, PixelFormat::Rgba8, 96),
        "pnblock has no encoder for Bc6hUfloat blocks"
    );
    // Packed pixels are held to their length by each format's encoder too.
    let long = Pixels::packed(&rgba, 6, 6, PixelFormat::Rgba8);
    let expected = |error| {
        matches!(
            error,
            Error::Pixels {
                expected: 144,
                found: 240,
                ..
            }
        )
    };
    let encoder = bc7::Encoder::new(bc7::Settings::new(Effort::Fastest));
    let error = encoder.encode(long, &mut [0; 4 * 16]);
    assert!(expected(error.expect_err("a mistake")));
    let encoder = Encoder::new(Settings::bc4(Effort::Fastest));
    let error = encoder.encode(long, &mut [0; 4 * 8]);
    assert!(expected(error.expect_err("a mistake")));
}

/// A size no buffer has is an error, and so is a width far too great for its
/// pixels: not an allocation, which would fail or take gigabytes.
#[cfg(feature = "std")]
#[test]
fn a_wrong_size_is_an_error_before_a_buffer_is_made() {
    let grey = [0u8; 60];
    let huge = Pixels::packed(&grey, u32::MAX, u32::MAX, PixelFormat::Rg16);
    let wide = Pixels::packed(&grey, u32::MAX, 4, PixelFormat::Rgba8);
    let results = [
        pnblock::encode_to_vec(Format::Bc5Unorm, Effort::Fastest, huge),
        pnblock::encode_to_vec(Format::Bc7, Effort::Fastest, wide),
        pnblock::encode_to_vec(Format::Bc4Unorm, Effort::Fastest, wide),
    ];
    for result in results {
        let error = result.expect_err("a mistake");
        assert!(matches!(
            error,
            Error::TooLarge { .. } | Error::Pixels { .. }
        ));
    }
}

#[test]
fn an_image_of_no_pixels_has_no_blocks() {
    for (width, height) in [(0, 0), (0, 9), (9, 0)] {
        let pixels = Pixels::packed(&[], width, height, PixelFormat::Rg8);
        let (blocks, report) = encode(Settings::bc5(Effort::Default), pixels);
        assert_eq!(blocks.len(), 0);
        assert_eq!(report, Report::default());
        assert_eq!((report.error(), report.psnr()), (0.0, f64::INFINITY));
    }
}

/// Packed pixels of an image with none are held to its length too, which is
/// 0: more are the sign of a wrong size, as they are for any other image.
#[test]
fn packed_pixels_of_an_image_of_none_are_an_error() {
    let one = [0u8; 4];
    for (width, height) in [(0, 0), (0, 9), (9, 0)] {
        for format in [Format::Bc4Unorm, Format::Bc5Unorm, Format::Bc7] {
            let packed = Pixels::packed(&one, width, height, PixelFormat::Rgba8);
            let result = pnblock::encode(format, Effort::Fastest, packed, &mut []);
            assert!(
                matches!(
                    result,
                    Err(Error::Pixels {
                        expected: 0,
                        found: 4,
                        ..
                    })
                ),
                "{format:?} of {width} by {height}: {result:?}"
            );
            #[cfg(feature = "std")]
            assert_eq!(
                pnblock::encode_to_vec(format, Effort::Fastest, packed),
                Err(result.expect_err("an error"))
            );
            // A buffer that isn't said to be packed can be longer.
            let stride = 4 * width as usize;
            let rows = Pixels::new(&one, width, height, stride, PixelFormat::Rgba8);
            let result = pnblock::encode(format, Effort::Fastest, rows, &mut []);
            assert_eq!(result, Ok(()), "{format:?} of {width} by {height}");
        }
    }
}

#[test]
fn settings_and_encoders_say_what_they_were_given() {
    let settings = Settings::bc4_snorm(Effort::Fast)
        .with_effort(Effort::Faster)
        .with_channel(Channel::Blue)
        .with_exact_extremes(true);
    assert_eq!(settings.format(), Format::Bc4Snorm);
    assert_eq!(settings.effort(), Effort::Faster);
    assert_eq!(settings.channel(), Channel::Blue);
    assert!(settings.exact_extremes());
    assert_eq!(Encoder::new(settings).settings(), settings);
    assert_eq!(Encoder::new(settings).level(), Level::available().next());
    for level in Level::available() {
        let encoder = Encoder::at(settings, level).expect("a level it has");
        assert_eq!(encoder.level(), Some(level));
        let printed = format!("{encoder:?}");
        assert!(printed.len() < 200, "{printed}");
    }
    for format in FORMATS {
        let settings = Settings::for_format(format, Effort::Fast);
        let made = settings.map(|settings| settings.format());
        assert_eq!(made, (4..8).any(|n| FORMATS[n] == format).then_some(format));
    }
    assert_eq!(Settings::bc4(Effort::Fast).format(), Format::Bc4Unorm);
    assert_eq!(Settings::bc5(Effort::Fast).format(), Format::Bc5Unorm);
    assert_eq!(Settings::bc5_snorm(Effort::Fast).format(), Format::Bc5Snorm);
}

/// A job with no options encodes as the encoder does, in every build.
#[test]
fn a_job_is_an_encode() {
    let grey: Vec<u8> = (0..20 * 12).map(|i| i as u8).collect();
    let pixels = Pixels::packed(&grey, 20, 12, PixelFormat::R8);
    let encoder = Encoder::new(Settings::bc4(Effort::Fast));
    let (mut want, mut got) = ([0; 5 * 3 * 8], [0; 5 * 3 * 8]);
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
    let values: Vec<u8> = (0..70 * 37 * 4u32).map(|i| (i * i / 7) as u8).collect();
    for level in Level::available() {
        for effort in EFFORTS {
            for (settings, format) in [
                (Settings::bc4(effort), PixelFormat::R16),
                (Settings::bc5(effort), PixelFormat::Rg8),
                (Settings::bc5_snorm(effort), PixelFormat::Rg16),
            ] {
                let pixels = Pixels::new(&values, 70, 37, 70 * 4, format);
                let count = settings.format().blocks_len(70, 37).expect("a size");
                std::thread::scope(|scope| {
                    std::thread::Builder::new()
                        .name(format!("{level:?} {settings:?}"))
                        .stack_size(128 * 1024)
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
