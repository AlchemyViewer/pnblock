//! Whole images: what an encode writes and reports against each block by
//! itself and decoded, at every level and on threads.

use std::vec;
use std::vec::Vec;

use super::read::tests::image;
use super::read::texels;
use super::{Encoder, Report, Settings};
use crate::bc6h::encode::exhaustive::tests::checked;
use crate::bc6h::fields::Fields;
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::encode::Effort;
use crate::error::Error;
use crate::format::Format;
use crate::level::Level;
use crate::pixels::{PixelFormat, Pixels};
use crate::testing::{HALF_MAIN_STACK, fresh};

const FORMATS: [Format; 2] = [Format::Bc6hUfloat, Format::Bc6hSfloat];
const EFFORTS: [Effort; 4] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
];
const PIXELS: [PixelFormat; 2] = [PixelFormat::Rgba16f, PixelFormat::Rgba32f];

/// The encoder of `format` at `effort`, at each level the host has.
fn encoders(format: Format, effort: Effort) -> Vec<Encoder> {
    let settings = Settings::for_format(format, effort).unwrap();
    let at = Level::available().map(|level| Encoder::at(settings, level).unwrap());
    core::iter::once(Encoder::new(settings)).chain(at).collect()
}

/// The blocks of `pixels` by `encoder`, and its report.
fn encoded(encoder: &Encoder, pixels: Pixels<'_>) -> (Vec<u8>, Report) {
    let format = encoder.settings().format();
    let len = format.blocks_len(pixels.width(), pixels.height()).unwrap();
    let mut blocks = vec![0; len];
    let report = encoder.encode(pixels, &mut blocks).unwrap();
    #[cfg(feature = "std")]
    assert_eq!(encoder.encode_to_vec(pixels), Ok((blocks.clone(), report)));
    (blocks, report)
}

#[test]
fn an_image_is_its_blocks_at_every_level() {
    let mut random = Random(fresh(84));
    for size in [[1, 1], [4, 4], [63, 5], [64, 8], [131, 9], [0, 4], [4, 0]].repeat(2) {
        for (format, source) in FORMATS.into_iter().flat_map(|f| PIXELS.map(|p| (f, p))) {
            let stride = size[0] * source.bytes_per_pixel() + 4;
            let data = image(&mut random, source, size, stride);
            let [width, height] = size.map(|size| size as u32);
            let pixels = || Pixels::new(&data, width, height, stride, source);
            let across = size[0].div_ceil(4);
            let mut first: Option<(Vec<u8>, Report)> = None;
            let effort = EFFORTS[random.below(4) as usize];
            for encoder in encoders(format, effort) {
                let (blocks, report) = encoded(&encoder, pixels());
                assert_eq!(blocks.len(), 16 * across * size[1].div_ceil(4));
                let first = first.get_or_insert_with(|| (blocks.clone(), report));
                assert_eq!(*first, (blocks, report), "{encoder:?}");
            }
            let (blocks, report) = first.unwrap();
            let (mut sum, mut worst) = (0.0, 0.0f64);
            for (n, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
                let (left, top) = (4 * (n % across), 4 * (n / across));
                let texels = texels(&pixels(), left, top, format.is_signed());
                let fitted = texels.measured(Fields::parse(block).unwrap());
                checked(&texels, &fitted);
                sum += fitted.error;
                worst = worst.max(fitted.error);
            }
            assert!((report.error() - sum).abs() < 0.5, "{report:?} for {sum}");
            assert!(
                (report.worst() - worst).abs() < 0.5,
                "{report:?} for {worst}"
            );
            assert_eq!(report.pixels(), (size[0] * size[1]) as u64);
            assert_eq!(report.blocks(), (blocks.len() / 16) as u64);
        }
    }
}

#[test]
fn the_reference_is_no_worse_and_reports_what_it_writes() {
    // Chosen, as the search is near the best and not sure of it.
    let mut random = Random(85);
    for format in FORMATS {
        let data = image(&mut random, PixelFormat::Rgba16f, [10, 6], 80);
        let pixels = || Pixels::packed(&data, 10, 6, PixelFormat::Rgba16f);
        let by = |effort| {
            let settings = Settings::for_format(format, effort).unwrap();
            encoded(&Encoder::new(settings), pixels())
        };
        let ((_, quick), (blocks, best)) = (by(Effort::Default), by(Effort::Reference));
        assert!(best.error() <= quick.error());
        let error: f64 = (0..6)
            .map(|n| {
                let texels = texels(&pixels(), 4 * (n % 3), 4 * (n / 3), format.is_signed());
                let block = blocks.as_chunks::<16>().0[n];
                texels.measured(Fields::parse(&block).unwrap()).error
            })
            .sum();
        assert!((best.error() - error).abs() < 0.5);
    }
}

#[test]
fn bands_merge_into_the_image() {
    let mut random = Random(fresh(86));
    let data = image(&mut random, PixelFormat::Rgba16f, [40, 24], 320);
    let encoder = Encoder::new(Settings::bc6h(Effort::Fastest));
    let whole = Pixels::packed(&data, 40, 24, PixelFormat::Rgba16f);
    let (blocks, report) = encoded(&encoder, whole);
    let mut merged = Report::default();
    let mut bands = Vec::new();
    for band in data.chunks(320 * 8) {
        let pixels = Pixels::packed(band, 40, 8, PixelFormat::Rgba16f);
        let (blocks, report) = encoded(&encoder, pixels);
        bands.extend(blocks);
        merged.merge(&report);
    }
    assert_eq!((bands, merged), (blocks, report));
}

#[cfg(feature = "parallel")]
#[test]
fn threads_change_nothing() {
    use crate::encode::threads::{Spread, Threads};
    let mut random = Random(fresh(87));
    let size = [133, 70];
    let data = image(&mut random, PixelFormat::Rgba32f, size, size[0] * 16);
    let pixels = || Pixels::packed(&data, 133, 70, PixelFormat::Rgba32f);
    for format in FORMATS {
        let settings = Settings::for_format(format, Effort::Faster).unwrap();
        let encoder = Encoder::new(settings);
        let expected = encoded(&encoder, pixels());
        for (workers, band) in [(2, 1), (3, 40), (8, 100)] {
            let spread = Spread {
                workers,
                band: Some(band),
            };
            let mut blocks = vec![0; expected.0.len()];
            let report = encoder.run_on(Threads::Current, Some(spread), &pixels(), &mut blocks);
            assert_eq!((blocks, report.unwrap()), expected);
        }
        let mut blocks = vec![0; expected.0.len()];
        let report = encoder.job(pixels(), &mut blocks).parallel().encode();
        assert_eq!((blocks, report.unwrap()), expected);
    }
}

#[test]
fn wrong_pixels_and_sizes_are_refused() {
    let encoder = Encoder::new(Settings::bc6h_sfloat(Effort::Fastest));
    let data = [0u8; 64 * 16];
    let mut blocks = [7u8; 4 * 16];
    let mut encode = |pixels: Pixels<'_>, len: usize| {
        let found = encoder.encode(pixels, &mut blocks[..len]);
        assert_eq!(blocks, [7; 4 * 16]);
        found.unwrap_err()
    };
    let format = Format::Bc6hSfloat;
    for pixels in [PixelFormat::Rgba8, PixelFormat::Rgba16f] {
        let wrong = Pixels::new(&data, 8, 8, 64, pixels);
        let found = encode(wrong, 48);
        if pixels == PixelFormat::Rgba8 {
            assert_eq!(found, Error::Source { format, pixels });
        } else {
            assert!(matches!(found, Error::Blocks { .. }), "{found:?}");
        }
    }
    let short = Pixels::new(&data[..100], 8, 8, 64, PixelFormat::Rgba16f);
    assert!(matches!(encode(short, 64), Error::Pixels { .. }));
    let narrow = Pixels::new(&data, 8, 8, 60, PixelFormat::Rgba16f);
    assert!(matches!(encode(narrow, 64), Error::Stride { .. }));
    #[cfg(feature = "std")]
    {
        let pixels = Pixels::packed(&data[..256], 8, 8, PixelFormat::Rgba8);
        let refused = encoder.encode_to_vec(pixels);
        assert!(matches!(refused, Err(Error::Source { .. })));
    }
}

/// An encode at every effort fits half the stack of a Windows program's main
/// thread unoptimised, where a frame holds every value its function names,
/// and the whole of it at the scalar fallback, where a vector is sixteen of
/// everything.
#[test]
fn encodes_fit_a_main_threads_stack() {
    let mut random = Random(fresh(89));
    let data = image(&mut random, PixelFormat::Rgba32f, [70, 9], 1120);
    for level in crate::level::every_level() {
        let stack = HALF_MAIN_STACK * if level.is_fallback() { 2 } else { 1 };
        let data = &data;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(stack)
                .spawn_scoped(scope, move || {
                    let mut blocks = vec![0; 18 * 3 * 16];
                    for format in FORMATS {
                        for (effort, width, height, count) in [
                            (Effort::Fastest, 70, 9, 18 * 3),
                            (Effort::Default, 70, 9, 18 * 3),
                            // The search takes as much stack for one block.
                            (Effort::Reference, 4, 4, 1),
                        ] {
                            let settings = Settings::for_format(format, effort).unwrap();
                            let encoder = Encoder {
                                level: Some(level),
                                ..Encoder::new(settings)
                            };
                            let pixels =
                                Pixels::new(data, width, height, 1120, PixelFormat::Rgba32f);
                            let blocks = &mut blocks[..16 * count];
                            encoder.encode(pixels, blocks).expect("a size");
                        }
                    }
                })
                .expect("a thread");
        });
    }
}

/// The bytes of two images at each effort, the same on every machine: one of
/// noise, and one so smooth that many of its blocks are best as one line.
#[test]
fn every_machine_makes_the_same_blocks() {
    let mut digests = [0xCBF2_9CE4_8422_2325u64; 4];
    let mut lines = [0; 4];
    for (n, effort) in EFFORTS.into_iter().enumerate() {
        let mut random = Random(88);
        for (format, source) in FORMATS.into_iter().flat_map(|f| PIXELS.map(|p| (f, p))) {
            let size = [203, 57];
            let stride = size[0] * source.bytes_per_pixel();
            let noise = image(&mut random, source, size, stride);
            let smooth = smooth(&mut random, size);
            let settings = Settings::for_format(format, effort).unwrap();
            for pixels in [
                Pixels::packed(&noise, 203, 57, source),
                Pixels::packed(&smooth, 203, 57, PixelFormat::Rgba32f),
            ] {
                let (blocks, _) = encoded(&Encoder::new(settings), pixels);
                for block in blocks.as_chunks::<16>().0 {
                    let row = Fields::parse(block).unwrap().row;
                    lines[n] += usize::from(MODES[row].subsets() == 1);
                    for &byte in block {
                        digests[n] = (digests[n] ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3);
                    }
                }
            }
        }
    }
    // Of 6,120 blocks, some of either kind.
    assert!(lines[3] > 600 && lines[3] < 5500, "{lines:?}");
    let expected = [
        0x6037_87CE_4A3C_2C3F,
        0xB6EE_7408_3648_6995,
        0xE0D0_A889_51EF_E807,
        0x0F63_2B6F_AF7E_D427,
    ];
    assert_eq!(digests, expected, "{digests:#018x?}");
}

/// A gradient of single floats with a little noise, by arithmetic that is the
/// same everywhere.
fn smooth(random: &mut Random, size: [usize; 2]) -> Vec<u8> {
    let mut data = Vec::new();
    for y in 0..size[1] {
        for x in 0..size[0] {
            for channel in 0..4 {
                let way = (x * (3 + channel) + y * (5 - channel)) as f32 / 64.0;
                let noise = random.below(64) as f32 / 2048.0;
                data.extend_from_slice(&(way - 3.0 + noise).to_le_bytes());
            }
        }
    }
    data
}
