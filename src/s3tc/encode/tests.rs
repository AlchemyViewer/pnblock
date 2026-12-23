//! Whole images: what an encode writes and reports against each block fitted
//! alone and decoded, at every level and on threads.

use crate::testing::fresh;
use std::vec;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::colors::{Colors, Palettes};
use super::fit::{Batch, How, Plan};
use super::{Encoder, Report, Settings, black, exhaustive};
use crate::bc7::block::tests::Random;
use crate::encode::color::texels::Texels;
use crate::encode::{Effort, Metric};
use crate::error::Error;
use crate::format::Format;
use crate::level::{Level, best};
use crate::pixels::{PixelFormat, Pixels};
use crate::profile::Profile;
use crate::s3tc::block::{Color, Mode};
use crate::s3tc::reference;

const EFFORTS: [Effort; 5] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
    Effort::Reference,
];

/// The pixels BC1 is encoded from.
const PIXELS: [PixelFormat; 3] = [PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Rgb8];

/// An image of `size` bytes to a pixel in rows of `stride`: ramps, some with
/// noise, flat patches, black beside bright colours, and noise.
fn image(random: &mut Random, len: usize, size: usize, stride: usize) -> Vec<u8> {
    (0..len)
        .map(|at| {
            let (x, y, channel) = (at % stride / size, at / stride, at % size);
            let ramp = (3 * x + 5 * y + 40 * channel) as u8;
            let noise = random.next();
            match (x / 7 + y / 6) % 5 {
                0 => 200,
                1 => ramp,
                2 => ramp ^ (noise & 7) as u8,
                3 if (x + y) % 3 == 0 && channel < 3 => (noise & 3) as u8,
                3 => ramp | 128,
                _ => noise as u8,
            }
        })
        .collect()
}

/// The block of `texels` by `encoder`, in a batch of its own.
fn block(encoder: &Encoder, texels: &Texels) -> [u8; 8] {
    let settings = encoder.settings();
    let weights = encoder.counting.fit;
    let colors = match settings.cutoff() {
        Some(cutoff) => Colors::cut_out(texels, weights, cutoff),
        None => Colors::new(texels, weights, settings.palettes()),
    };
    let Some(plan) = Plan::of(settings.effort()) else {
        return exhaustive::best(best(), &colors).block.pack();
    };
    let mut batch = Batch::new();
    batch.put([&colors]);
    let how = How {
        weights,
        palettes: settings.palettes(),
        measured: false,
    };
    let fits = dispatch!(best(), simd => if how.palettes == Palettes::Black {
        black::blocks(simd, &batch, &plan, &how)
    } else {
        batch.blocks(simd, &plan, &how)
    });
    *fits.block(0)
}

/// What a report says of `block` for `texels`, from what the reference decoder
/// makes of it: its error, its transparent pixels, and whether it is over.
fn said(settings: &Settings, own: &[u32; 4], texels: &Texels, block: &[u8; 8]) -> (u64, u64, bool) {
    let decoded = reference::texels(Profile::Exact, settings.format(), block);
    let (mut error, mut transparent, mut over) = (0, 0, false);
    for pixel in (0..16).filter(|&pixel| texels.has(pixel)) {
        let (texel, decoded) = (texels.rgba[pixel], decoded[pixel]);
        if settings.format() == Format::Bc1Rgba {
            let clear = texel[3] < settings.alpha_cutoff();
            assert_eq!(decoded[3], if clear { 0 } else { 255 }, "{texels:?}");
            if clear {
                transparent += 1;
                continue;
            }
        }
        for channel in 0..3 {
            let off = u64::from(texel[channel].abs_diff(decoded[channel]));
            error += u64::from(own[channel]) * off * off;
            let limit = settings.threshold().map_or(u64::MAX, u64::from);
            over |= own[channel] != 0 && off > limit;
        }
    }
    (error, transparent, over)
}

/// Holds `report` to what `blocks`, an encode of `pixels` by `encoder`, decode
/// to.
fn holds(encoder: &Encoder, pixels: &Pixels<'_>, blocks: &[u8], report: &Report) {
    let settings = encoder.settings();
    let across = (pixels.width as usize).div_ceil(4);
    let (mut error, mut worst, mut transparent, mut over) = (0, 0, 0, 0);
    let mut modes = [0; 2];
    for (n, block) in blocks.as_chunks::<8>().0.iter().enumerate() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let one = said(&settings, &encoder.counting.own.weights, &texels, block);
        error += one.0;
        worst = worst.max(one.0);
        transparent += one.1;
        over += u64::from(one.2);
        modes[Color::parse(block).mode() as usize] += 1;
    }
    let what = (settings, pixels);
    let counted = settings.threshold().map(|_| over);
    assert_eq!((report.error(), report.worst()), (error, worst), "{what:?}");
    assert_eq!(report.over(), counted, "{what:?}");
    assert_eq!(report.transparent(), transparent, "{what:?}");
    for mode in [Mode::Four, Mode::Three] {
        assert_eq!(report.blocks_of(mode), modes[mode as usize], "{what:?}");
    }
    let count = u64::from(pixels.width) * u64::from(pixels.height);
    assert_eq!(report.pixels(), count);
    let weight = (count - transparent) * u64::from(encoder.counting.sum());
    let psnr = 10.0 * (255.0f64.powi(2) * weight as f64 / error as f64).log10();
    assert!(error == 0 && report.psnr() == f64::INFINITY || (report.psnr() - psnr).abs() < 1e-9);
}

/// Settings of every kind at `effort`, one for each `round`.
fn settings(effort: Effort, round: usize) -> Settings {
    let metric = [
        Metric::Uniform,
        Metric::Perceptual,
        Metric::Weights([2, 0, 5, 9]),
        Metric::Weights([299, 587, 114, 1000]),
    ][round % 4];
    let settings = match round % 3 {
        0 => Settings::bc1(effort),
        1 => Settings::bc1_alpha(effort).with_alpha_cutoff([128, 0, 255, 30][round / 3 % 4]),
        _ => Settings::bc1(effort).with_black(true),
    };
    settings.with_metric(metric)
}

#[test]
fn an_image_is_its_blocks_each_encoded_alone() {
    let mut random = Random(fresh(600));
    let mut round = 0;
    // Wide enough for sixteen whole blocks and some over, and cut at every
    // edge; and shapes with none.
    for (width, height, efforts) in [
        (75, 10, &EFFORTS[..4]),
        (128, 4, &EFFORTS[..4]),
        (7, 6, &EFFORTS[..]),
        (1, 1, &EFFORTS[..]),
    ] {
        for pixel_format in PIXELS {
            let size = pixel_format.bytes_per_pixel();
            let stride = width as usize * size + 3;
            let data = image(&mut random, stride * height as usize, size, stride);
            let pixels = Pixels::new(&data, width, height, stride, pixel_format);
            for &effort in efforts {
                for _ in 0..4 {
                    round += 1;
                    let settings = settings(effort, round);
                    let encoder = Encoder::new(settings);
                    let across = (width as usize).div_ceil(4);
                    let expected: Vec<u8> = (0..across * (height as usize).div_ceil(4))
                        .flat_map(|n| {
                            let at = (4 * (n % across), 4 * (n / across));
                            block(&encoder, &Texels::cut(&pixels, at.0, at.1))
                        })
                        .collect();
                    let what = (settings, pixels);
                    let mut found = vec![0; expected.len()];
                    let report = encoder.encode(pixels, &mut found).expect("a size");
                    assert!(found == expected, "{what:?}");
                    holds(&encoder, &pixels, &found, &report);
                    for level in Level::available() {
                        let encoder = Encoder::at(settings, level).expect("a level it has");
                        let mut again = vec![0; expected.len()];
                        let got = encoder.encode(pixels, &mut again);
                        assert!(again == expected, "{level:?}, {what:?}");
                        assert_eq!(got, Ok(report), "{level:?}, {what:?}");
                    }
                    // Unmeasured, the blocks are the same.
                    let mut found = vec![0; expected.len()];
                    encoder.run(&pixels, &mut found, false).expect("a size");
                    assert!(found == expected, "{what:?}");
                }
            }
        }
    }
}

#[test]
fn blocks_over_the_threshold_are_counted_and_encoded_again() {
    let mut random = Random(fresh(601));
    let [mut better, mut fewer] = [0; 2];
    for round in 0..36 {
        let (width, height) = ([70, 9, 256][round % 3], [11, 8][round % 2]);
        let pixel_format = PIXELS[round / 2 % 3];
        let size = pixel_format.bytes_per_pixel();
        let stride = width as usize * size;
        let data = image(&mut random, stride * height as usize, size, stride);
        let pixels = Pixels::packed(&data, width, height, pixel_format);
        let effort = EFFORTS[round % 3];
        let settings = settings(effort, round).with_threshold([0, 12, 40, 255][round / 5 % 4]);
        let encode = |settings: Settings| {
            let encoder = Encoder::new(settings);
            let mut blocks = vec![0; Format::Bc1Rgb.blocks_len(width, height).expect("a size")];
            let report = encoder.encode(pixels, &mut blocks).expect("a size");
            holds(&encoder, &pixels, &blocks, &report);
            for level in Level::available() {
                let encoder = Encoder::at(settings, level).expect("a level it has");
                let mut again = vec![0; blocks.len()];
                assert_eq!(encoder.encode(pixels, &mut again), Ok(report));
                assert!(again == blocks, "{level:?}, {settings:?}, {pixels:?}");
            }
            (blocks, report)
        };
        let (own, report) = encode(settings);
        // A threshold changes no block.
        let (without, _) = encode(settings.without_threshold());
        assert!(own == without);
        let (again, kept) = encode(settings.with_escalation(Effort::Default));
        assert!(kept.error() <= report.error(), "{settings:?}: {pixels:?}");
        // Only the blocks over are encoded again, and only to be better.
        let across = (width as usize).div_ceil(4);
        let weights = Encoder::new(settings).counting.own.weights;
        let blocks = own.as_chunks::<8>().0.iter().zip(again.as_chunks::<8>().0);
        for (n, (before, after)) in blocks.enumerate().filter(|(_, (a, b))| a != b) {
            let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
            let [before, after] =
                [before, after].map(|one| said(&settings, &weights, &texels, one));
            assert!(before.2 && after.0 < before.0, "{settings:?}: {texels:?}");
            better += 1;
        }
        fewer += u32::from(kept.over() < report.over());
    }
    // It happened often enough for the checks above to say something.
    assert!(better > 200 && fewer > 0, "{better}, {fewer}");
}

/// An encode at every effort fits half the stack of a Windows program's main
/// thread unoptimised, where a frame holds every value its function names,
/// and the whole of it at the scalar fallback, where a vector is sixteen of
/// everything.
#[test]
fn encodes_fit_a_main_threads_stack() {
    const HALF: usize = 512 * 1024;
    let mut random = Random(fresh(602));
    let data = image(&mut random, 70 * 9 * 4, 4, 280);
    for level in crate::level::every_level() {
        let fallback = matches!(level, fearless_simd::Level::Fallback(_));
        let stack = if fallback { 2 * HALF } else { HALF };
        let data = &data;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(stack)
                .spawn_scoped(scope, move || {
                    let mut blocks = vec![0; 18 * 3 * 16];
                    for (round, effort) in EFFORTS.into_iter().chain(EFFORTS).enumerate() {
                        for settings in [
                            settings(effort, round + 1),
                            Settings::bc2(effort),
                            Settings::bc3(effort).with_exact_extremes(round % 2 == 0),
                        ] {
                            let settings =
                                settings.with_threshold(9).with_escalation(Effort::Default);
                            let mut encoder = Encoder::new(settings);
                            encoder.level = Some(level);
                            // The search takes as much stack for one block.
                            let (width, height, count) = match effort {
                                Effort::Reference => (4, 4, 1),
                                _ => (70, 9, 18 * 3),
                            };
                            let pixels = Pixels::new(data, width, height, 280, PixelFormat::Rgba8);
                            let size = settings.format().block_bytes() * count;
                            encoder.encode(pixels, &mut blocks[..size]).expect("a size");
                        }
                    }
                })
                .expect("a thread starts")
                .join()
                .expect("the encodes fit the stack");
        });
    }
}

#[test]
fn only_colors_of_eight_bits_are_encoded() {
    let data = [0; 16 * 16];
    for format in [Format::Bc1Rgb, Format::Bc1Rgba, Format::Bc2, Format::Bc3] {
        let settings = Settings::for_format(format, Effort::Fastest).expect("one of these");
        assert_eq!(settings.format(), format);
        for pixels in [
            PixelFormat::Rgba8,
            PixelFormat::Bgra8,
            PixelFormat::Rgb8,
            PixelFormat::R8,
            PixelFormat::Rg16,
            PixelFormat::Rgba16f,
        ] {
            let image = Pixels::new(&data, 4, 4, 64, pixels);
            let blocks = &mut [0; 16][..format.block_bytes()];
            let result = Encoder::new(settings).encode(image, blocks);
            let reads = PIXELS.contains(&pixels);
            assert_eq!(result.is_ok(), reads, "{format:?}, {pixels:?}");
            assert_eq!(format.encodes_from(pixels), reads, "{format:?}, {pixels:?}");
            assert!(reads || result == Err(Error::Source { format, pixels }));
        }
    }
    for format in [
        Format::Bc4Unorm,
        Format::Bc5Unorm,
        Format::Bc6hUfloat,
        Format::Bc7,
    ] {
        assert_eq!(Settings::for_format(format, Effort::Fast), None);
    }
}

#[test]
fn an_image_of_nothing_has_no_blocks() {
    let encoder = Encoder::new(Settings::bc1(Effort::Default).with_threshold(4));
    let pixels = Pixels::packed(&[], 0, 5, PixelFormat::Rgba8);
    let report = encoder.encode(pixels, &mut []).expect("a size");
    assert_eq!((report.blocks(), report.pixels()), (0, 0));
    assert_eq!((report.over(), report.psnr()), (Some(0), f64::INFINITY));
}

#[test]
fn reports_of_bands_merge_into_the_images() {
    let mut random = Random(fresh(603));
    let data = image(&mut random, 64 * 4 * 40, 4, 256);
    let settings = Settings::bc1_alpha(Effort::Fast)
        .with_metric(Metric::Weights([300, 500, 100, 0]))
        .with_threshold(20)
        .with_escalation(Effort::Default);
    let encoder = Encoder::new(settings);
    let encode = |rows: core::ops::Range<usize>| {
        let height = rows.len() as u32;
        let data = &data[256 * rows.start..256 * rows.end];
        let mut blocks = vec![0; 16 * 8 * rows.len() / 4];
        let pixels = Pixels::new(data, 64, height, 256, PixelFormat::Rgba8);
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
    // Blocks nobody counted leave the count unknown.
    let mut uncounted = Report::default();
    Encoder::new(settings.without_threshold())
        .encode(
            Pixels::new(&data, 64, 4, 256, PixelFormat::Rgba8),
            &mut [0; 128],
        )
        .map(|report| uncounted.merge(&report))
        .expect("a size");
    uncounted.merge(&expected);
    assert_eq!(uncounted.over(), None);
}

#[cfg(feature = "parallel")]
#[test]
fn threads_change_nothing() {
    use crate::encode::threads::{Spread, Threads};
    let mut random = Random(fresh(604));
    let pools = [1, 2, 16].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().expect("a pool")
    });
    for (width, height) in [(1, 1), (70, 61), (4, 90), (300, 6)] {
        for (round, format) in PIXELS.into_iter().enumerate() {
            let stride = width as usize * format.bytes_per_pixel();
            let len = stride * height as usize;
            let data = image(&mut random, len, format.bytes_per_pixel(), stride);
            let pixels = Pixels::new(&data, width, height, stride, format);
            let settings = settings(EFFORTS[round], round)
                .with_threshold(30)
                .with_escalation(Effort::Fast);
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
