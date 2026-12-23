//! Whole images: what an encode writes and reports against each block
//! fitted and measured alone, at every level and on threads.

use crate::testing::fresh;
use std::vec;
use std::vec::Vec;

use super::fit::Plan;
use super::fit::tests::fit;
use super::{Channel, Encoder, RUN, Report, Settings, exhaustive, read};
use crate::bc7::block::tests::Random;
use crate::encode::Effort;
use crate::error::Error;
use crate::format::Format;
use crate::level::{Level, best};
use crate::pixels::{PixelFormat, Pixels};
use crate::rgtc::block::{Block, Mode};

const FORMATS: [Format; 4] = [
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
];

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

/// Every pixel format there is.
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

/// An image of smooth ramps with some noise and flat patches, `len` bytes
/// with `size` to a pixel and `width` pixels to a row.
fn image(random: &mut Random, len: usize, size: usize, width: usize) -> Vec<u8> {
    (0..len)
        .map(|at| {
            let (x, y) = (at / size % width, at / size / width);
            let ramp = (3 * x + 5 * y + 40 * (at % size)) as u8;
            match (x / 8 + y / 8) % 4 {
                0 => 200,
                1 => ramp,
                2 => ramp ^ (random.next() & 7) as u8,
                _ => random.next() as u8,
            }
        })
        .collect()
}

/// The bytes and the report of `pixels` encoded by `settings`, a block at a
/// time: each channel's block fitted in a batch of its own.
fn alone(pixels: &Pixels<'_>, settings: Settings) -> (Vec<u8>, Report) {
    let signed = settings.format().is_signed();
    let slots: Vec<_> = if settings.two() {
        read::slots::<2>(pixels.format, signed, 0)
            .expect("a pair encoded")
            .to_vec()
    } else {
        read::slots::<1>(pixels.format, signed, settings.channel() as usize)
            .expect("a pair encoded")
            .to_vec()
    };
    let mut bytes = Vec::new();
    let mut report = Report::default();
    for top in (0..pixels.height as usize).step_by(4) {
        for left in (0..pixels.width as usize).step_by(4) {
            let (mut error, mut modes) = (0, [0; 2]);
            for slot in &slots {
                let values = slot.block(pixels, left, top);
                let keep = settings.exact_extremes();
                let block = match Plan::of(settings.effort()) {
                    Some(plan) => fit(best(), &[values], &plan, keep)[0],
                    None => exhaustive::best(&values, keep).block.pack(),
                };
                bytes.extend_from_slice(&block);
                let block = Block::parse(&block);
                error += values.error(&block);
                modes[block.mode(signed) as usize] += 1;
            }
            report.count(slots[0].source, &[error], modes);
        }
    }
    let count = u64::from(pixels.width) * u64::from(pixels.height);
    (bytes, report.of_image(count, slots.len() as u64))
}

#[test]
fn an_image_is_its_blocks_each_encoded_alone() {
    let mut random = Random(fresh(550));
    // Wide enough for sixteen whole blocks and some over, and cut at every
    // edge; and shapes with none.
    for (width, height, efforts) in [
        (75, 10, &EFFORTS[..4]),
        (128, 4, &EFFORTS[..4]),
        (7, 6, &EFFORTS[..]),
        (1, 1, &EFFORTS[..]),
    ] {
        for format in FORMATS {
            for pixel_format in PIXELS.into_iter().filter(|&one| format.encodes_from(one)) {
                let size = pixel_format.bytes_per_pixel();
                let stride = width as usize * size + 3;
                let len = stride * height as usize;
                let data = image(&mut random, len, size, width as usize);
                let pixels = Pixels::new(&data, width, height, stride, pixel_format);
                for &effort in efforts {
                    let settings = Settings::for_format(format, effort)
                        .expect("a format of the module")
                        .with_channel([Channel::Green, Channel::Alpha][width as usize % 2])
                        .with_exact_extremes(height % 4 == 2);
                    let (expected, report) = alone(&pixels, settings);
                    let what = (settings, pixels);
                    for encoder in Level::available()
                        .filter_map(|level| Encoder::at(settings, level))
                        .chain([Encoder::new(settings)])
                    {
                        let mut found = vec![0; expected.len()];
                        let got = encoder.encode(pixels, &mut found);
                        assert!(found == expected, "{:?}, {what:?}", encoder.level());
                        assert_eq!(got, Ok(report), "{:?}, {what:?}", encoder.level());
                    }
                    // Unmeasured, the blocks are the same.
                    let mut found = vec![0; expected.len()];
                    let encoder = Encoder::new(settings);
                    encoder.run(&pixels, &mut found, false).expect("a size");
                    assert!(found == expected, "{what:?}");
                }
            }
        }
    }
}

/// An image with a row of more blocks than are gathered from at once, and one
/// of more rows, are their tiles each encoded alone.
#[test]
fn a_large_image_is_its_tiles_each_encoded_alone() {
    const TILE: usize = 64;
    let mut random = Random(fresh(554));
    for (width, height) in [(4 * RUN + 90, 7), (200, 4 * RUN / 50 + 30)] {
        for (settings, format) in [
            (Settings::bc4(Effort::Fast), PixelFormat::R8),
            (Settings::bc5_snorm(Effort::Default), PixelFormat::Rg16),
        ] {
            let encoder = Encoder::new(settings);
            let encode = |data: &[u8], width: usize, height: usize, stride| {
                let (width, height) = (width as u32, height as u32);
                let pixels = Pixels::new(data, width, height, stride, format);
                let len = settings.format().blocks_len(width, height);
                let mut blocks = vec![0; len.expect("a size")];
                let report = encoder.encode(pixels, &mut blocks).expect("a size");
                (blocks, report)
            };
            let size = format.bytes_per_pixel();
            let stride = width * size;
            let data = image(&mut random, stride * height, size, width);
            let (whole, expected) = encode(&data, width, height, stride);
            let bytes = settings.format().block_bytes();
            let mut merged = Report::default();
            for (row, blocks) in whole.chunks(width.div_ceil(4) * bytes).enumerate() {
                for (tile, blocks) in blocks.chunks(TILE / 4 * bytes).enumerate() {
                    let (left, top) = (TILE * tile, 4 * row);
                    let (wide, high) = (TILE.min(width - left), 4.min(height - top));
                    let data = &data[top * stride + left * size..];
                    let (alone, report) = encode(data, wide, high, stride);
                    assert!(alone == blocks, "{settings:?}, {left}, {top}");
                    merged.merge(&report);
                }
            }
            assert_eq!(merged, expected, "{settings:?}");
        }
    }
}

/// An encode at every effort fits half the stack of a Windows program's main
/// thread unoptimised, where a frame holds every value its function names,
/// and the whole of it at the scalar fallback, where a vector is sixteen of
/// everything.
#[test]
fn encodes_fit_a_main_threads_stack() {
    const HALF: usize = 512 * 1024;
    let mut random = Random(fresh(553));
    let data = image(&mut random, 70 * 9 * 3, 3, 70);
    for level in crate::level::every_level() {
        let fallback = matches!(level, fearless_simd::Level::Fallback(_));
        let stack = if fallback { 2 * HALF } else { HALF };
        let data = &data;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(stack)
                .spawn_scoped(scope, move || {
                    let pixels = Pixels::new(data, 70, 9, 210, PixelFormat::Rgb8);
                    let mut blocks = vec![0; 18 * 3 * 16];
                    for effort in EFFORTS {
                        let mut encoder =
                            Encoder::new(Settings::bc5(effort).with_exact_extremes(true));
                        encoder.level = Some(level);
                        encoder.encode(pixels, &mut blocks).expect("a size");
                    }
                })
                .expect("a thread starts")
                .join()
                .expect("the encodes fit the stack");
        });
    }
}

#[test]
fn a_format_is_encoded_from_the_pixels_it_says() {
    let data = [0; 16 * 16];
    for format in FORMATS {
        for pixels in PIXELS {
            let settings = Settings::for_format(format, Effort::Fastest).expect("one of these");
            let image = Pixels::new(&data, 4, 4, 64, pixels);
            let mut blocks = vec![0; format.block_bytes()];
            let result = Encoder::new(settings).encode(image, &mut blocks);
            let expected = Error::Source { format, pixels };
            assert_eq!(
                result.is_ok(),
                format.encodes_from(pixels),
                "{format:?}, {pixels:?}"
            );
            assert!(result.is_ok() || result == Err(expected));
        }
    }
}

#[test]
fn a_report_says_how_far_the_blocks_are() {
    // One value three steps off in a block that cannot hold it: worked out
    // by hand from the blocks below.
    let settings = Settings::bc4(Effort::Reference);
    let mut grey = [100u8; 32];
    grey[31] = 101;
    let mut blocks = [0; 16];
    let pixels = Pixels::new(&grey, 4, 8, 4, PixelFormat::R8);
    let report = Encoder::new(settings)
        .encode(pixels, &mut blocks)
        .expect("a size");
    assert_eq!((report.error(), report.worst()), (0.0, 0.0));
    assert_eq!(report.psnr(), f64::INFINITY);
    assert_eq!((report.blocks(), report.pixels()), (2, 32));
    // A block of one value has equal endpoints, and so is in the mode with
    // six; one of two neighbours is in the other.
    assert_eq!(report.blocks_of(Mode::Six), 1);
    assert_eq!(report.blocks_of(Mode::Eight), 1);

    // Every sixteenth of the range, in no order a line of eight can hold:
    // the error in the image's own units is what a decode gives.
    let ramp: Vec<u8> = (0..16).map(|n| 17 * n).collect();
    let pixels = Pixels::new(&ramp, 4, 4, 4, PixelFormat::R8);
    let report = Encoder::new(settings)
        .encode(pixels, &mut blocks[..8])
        .expect("a size");
    let decoded = crate::rgtc::reference::channel(
        crate::Profile::Exact,
        false,
        &blocks[..8].try_into().expect("a block"),
    );
    let expected: f64 = decoded
        .iter()
        .zip(&ramp)
        .map(|(value, &own)| {
            let value = 255.0 * f64::from(value.num) / f64::from(value.den);
            (value - f64::from(own)).powi(2)
        })
        .sum();
    assert!((report.error() - expected).abs() < 1e-6 * expected);
    let psnr = 10.0 * (255.0f64.powi(2) * 16.0 / expected).log10();
    assert!((report.psnr() - psnr).abs() < 1e-9 * psnr);
}

#[test]
fn reports_of_bands_merge_into_the_images() {
    let mut random = Random(fresh(551));
    let data = image(&mut random, 64 * 2 * 40, 2, 64);
    let encoder = Encoder::new(Settings::bc5(Effort::Fast));
    let encode = |rows: core::ops::Range<usize>| {
        let height = rows.len() as u32;
        let data = &data[128 * rows.start..128 * rows.end];
        let mut blocks = vec![0; 16 * 16 * rows.len() / 4];
        let pixels = Pixels::new(data, 64, height, 128, PixelFormat::Rg8);
        let report = encoder.encode(pixels, &mut blocks).expect("a size");
        (blocks, report)
    };
    let (whole, expected) = encode(0..40);
    let mut merged = Report::default();
    let mut blocks = Vec::new();
    for rows in [0..8, 8..12, 12..40] {
        let (band, report) = encode(rows);
        blocks.extend(band);
        merged.merge(&report);
    }
    assert!(blocks == whole);
    assert_eq!(merged, expected);
    assert_eq!(
        merged.blocks_of(Mode::Eight) + merged.blocks_of(Mode::Six),
        2 * merged.blocks()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn threads_change_nothing() {
    use crate::encode::threads::{Spread, Threads};
    let mut random = Random(fresh(552));
    let pools = [1, 2, 16].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().expect("a pool")
    });
    for (width, height) in [(1, 1), (70, 61), (4, 90), (300, 6)] {
        for (settings, format) in [
            (Settings::bc4(Effort::Default), PixelFormat::R8),
            (Settings::bc5_snorm(Effort::Fastest), PixelFormat::Rg16),
            (Settings::bc5(Effort::Faster), PixelFormat::Rgb8),
        ] {
            let stride = width as usize * format.bytes_per_pixel();
            let data = image(
                &mut random,
                stride * height as usize,
                format.bytes_per_pixel(),
                width as usize,
            );
            let pixels = Pixels::new(&data, width, height, stride, format);
            let encoder = Encoder::new(settings);
            let len = settings.format().blocks_len(width, height).expect("a size");
            let mut expected = vec![0; len];
            let report = encoder.encode(pixels, &mut expected);
            for pool in &pools {
                for (workers, band) in [(1, Some(1)), (2, Some(1)), (16, Some(1)), (3, Some(40))] {
                    let spread = Spread { workers, band };
                    let mut found = vec![0; len];
                    let threads = Threads::Pool(pool);
                    let got = encoder.run_spread(threads, spread, &pixels, &mut found);
                    assert!(found == expected, "{spread:?}, {settings:?}, {pixels:?}");
                    assert_eq!(got, report, "{spread:?}, {settings:?}, {pixels:?}");
                }
                let mut found = vec![0; len];
                let got = encoder.job(pixels, &mut found).parallel_in(pool).encode();
                assert!(found == expected && got == report);
            }
        }
    }
}
