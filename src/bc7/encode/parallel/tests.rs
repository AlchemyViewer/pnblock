//! An encode spread over threads writes the blocks and the report of the
//! encode on one, whatever the pool, the image's shape, the options and
//! the sizes of the bands and segments.

use std::format;
use std::vec;
use std::vec::Vec;

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use super::{Pieces, SEGMENT, Spread, Threads};
use crate::bc7::block::Block;
use crate::bc7::choice::Choice;
use crate::bc7::encode::{Effort, Encoder, Metric, Report, Scratch, Settings};
use crate::pixels::{PixelFormat, Pixels};
use crate::testing::standard_rdo;

/// An image `width` by `height`: gradients with noise, flat patches, a
/// solid area and, where `alpha`, alpha that is clear, opaque and between,
/// so that every kind of block and many candidates of the pass come up.
fn image(width: u32, height: u32, alpha: bool) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (u64::from(width) << 32 | u64::from(height));
    let mut rgba = Vec::new();
    for y in 0..height {
        for x in 0..width {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = (state >> 59) as u8;
            let flat = (x / 8 + y / 8) % 5 == 0;
            let solid = x < 8 && y < 8;
            let pixel = if solid {
                [40, 90, 200, 255]
            } else if flat {
                [120 + noise / 8, 60, 30, 255]
            } else {
                [
                    (x * 255 / width) as u8 ^ noise,
                    (y * 255 / height) as u8,
                    ((x + y) * 3) as u8 ^ (noise / 2),
                    255,
                ]
            };
            let a = match (alpha, (x / 4 + y / 4) % 3) {
                (false, _) | (true, 0) => pixel[3],
                (true, 1) => 0,
                (true, _) => (x * 7 + y * 5) as u8,
            };
            rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], a]);
        }
    }
    rgba
}

/// `settings` with RDO's trade for normal maps where the build has RDO,
/// and as they are where it hasn't.
const fn normal_map_rdo(settings: Settings) -> Settings {
    #[cfg(feature = "unstable-rdo")]
    return settings.with_rdo(crate::bc7::Rdo::NormalMap);
    #[cfg(not(feature = "unstable-rdo"))]
    settings
}

/// The settings held to: every effort but the reference's, RDO where the
/// build has it, a threshold, an escalation, alpha counts, the clear colour
/// ignored, exact extremes and other metrics, in mixes.
fn settings() -> Vec<Settings> {
    vec![
        Settings::new(Effort::Fastest),
        Settings::new(Effort::Default),
        standard_rdo(Settings::new(Effort::Default)),
        normal_map_rdo(Settings::new(Effort::Fastest)),
        standard_rdo(
            Settings::new(Effort::Faster)
                .with_threshold(20)
                .with_escalation(Effort::Default)
                .with_clear_color_ignored(true)
                .with_alpha_counts(true),
        ),
        Settings::new(Effort::Fast)
            .with_threshold(12)
            .with_escalation(Effort::Default),
        standard_rdo(Settings::new(Effort::Fast).with_exact_extremes(true)),
        Settings::new(Effort::Default)
            .with_threshold(16)
            .with_alpha_counts(true)
            .with_metric(Metric::Perceptual),
        // Weights past what the pass's lanes hold: the pass keeps every
        // block.
        standard_rdo(
            Settings::new(Effort::Fastest).with_metric(Metric::Weights([299, 587, 114, 1000])),
        ),
    ]
}

/// The shapes held to: no pixels, one block, a few, one row and one column
/// of blocks, and shapes cut at the right and bottom edges.
const SHAPES: [(u32, u32); 8] = [
    (0, 8),
    (1, 1),
    (5, 3),
    (40, 36),
    (68, 21),
    (4, 64),
    (260, 4),
    (33, 70),
];

/// The ways of spreading held to: one worker to sixteen, bands of a row
/// to the effort's own, segments of a block to more than a row.
const SPREADS: [Pieces; 8] = [
    spread(1, Some(1), 1),
    spread(1, Some(64), 3),
    spread(2, Some(1), 1),
    spread(2, None, SEGMENT),
    spread(3, Some(40), 2),
    spread(4, Some(1), 5),
    spread(16, Some(1), 1),
    spread(16, Some(200), 1000),
];

const fn spread(workers: usize, band: Option<usize>, segment: usize) -> Pieces {
    Pieces {
        spread: Spread { workers, band },
        segment,
    }
}

/// Pools of one thread, two and sixteen.
fn pools() -> [ThreadPool; 3] {
    [1, 2, 16].map(|threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    })
}

/// The encode of `rgba` on the caller's thread alone.
fn serial(encoder: &Encoder, pixels: Pixels<'_>, choices: Option<&[Choice]>) -> (Vec<u8>, Report) {
    let mut blocks = vec![
        0u8;
        crate::Format::Bc7
            .blocks_len(pixels.width, pixels.height)
            .unwrap()
    ];
    let mut job = encoder.job(pixels, &mut blocks);
    if let Some(choices) = choices {
        job = job.choices(choices);
    }
    let report = job.encode().unwrap();
    (blocks, report)
}

#[test]
fn every_spread_writes_the_serial_encodes_blocks_and_report() {
    let pools = pools();
    let mut scratch = Scratch::boxed();
    let mut runs = 0;
    for (s, settings) in settings().into_iter().enumerate() {
        let encoder = Encoder::new(settings);
        for (i, &(width, height)) in SHAPES.iter().enumerate() {
            let rgba = image(width, height, (s + i) % 2 == 0);
            let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
            let (want, report) = serial(&encoder, pixels, None);
            for (k, &spread) in SPREADS.iter().enumerate() {
                let pool = &pools[k % 3];
                let mut blocks = vec![0u8; want.len()];
                // A pool named and the current pool, each from outside the
                // pool and from one of its threads: outside every pool the
                // current pool is rayon's global one. With a scratch and
                // without.
                let threads = match k % 4 {
                    0 | 1 => Threads::Pool(pool),
                    _ => Threads::Current,
                };
                let scratch = (k % 3 == 0).then_some(&mut *scratch);
                let run = || {
                    encoder.run_spread(threads, spread, &pixels, None, &mut blocks, scratch, &[])
                };
                let got = if k % 2 == 0 { run() } else { pool.install(run) };
                assert_eq!(
                    got.unwrap(),
                    report,
                    "{settings:?}, {width}x{height}, {spread:?}, {threads:?}"
                );
                assert!(
                    blocks == want,
                    "{settings:?}, {width}x{height}, {spread:?}, {threads:?}"
                );
                runs += 1;
            }
        }
    }
    assert_eq!(runs, settings().len() * SHAPES.len() * SPREADS.len());
}

/// A band below the row above, with RDO where the build has it: the
/// threads' pass reads the row above as the serial pass does.
#[test]
fn a_band_below_the_row_above_writes_the_serial_bands_blocks() {
    let pools = pools();
    let encoder = Encoder::new(standard_rdo(Settings::new(Effort::Default)));
    let (width, height) = (52, 40);
    let rgba = image(width, height, false);
    let whole = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    let (blocks, _) = serial(&encoder, whole, None);
    let row = 16 * width.div_ceil(4) as usize;
    // The lower band, from pixel row 16 on, below the upper band's last row
    // of blocks.
    let (upper, _) = blocks.split_at(4 * row);
    let above = &upper[3 * row..];
    let lower = Pixels::rgba8(
        &rgba[16 * 4 * width as usize..],
        width,
        height - 16,
        4 * width as usize,
    );
    let mut want = vec![0u8; blocks.len() - 4 * row];
    let report = encoder.job(lower, &mut want).below(above).encode().unwrap();
    assert!(want == blocks[4 * row..]);
    for (k, &spread) in SPREADS.iter().enumerate() {
        let pool = &pools[k % 3];
        let (above, _) = above.as_chunks::<16>();
        let mut got = vec![0u8; want.len()];
        let threads = Threads::Pool(pool);
        let got_report = encoder.run_spread(threads, spread, &lower, None, &mut got, None, above);
        assert_eq!(got_report.unwrap(), report, "{spread:?}");
        assert!(got == want, "{spread:?}");
    }
}

/// Every mix of a threshold, an escalation, alpha counts and, where the
/// build has it, RDO: an encode, and one told the choices of its blocks,
/// spread, write the blocks and the report they do on one thread, which
/// counts what the settings ask and nothing else.
#[test]
fn every_mix_of_settings_writes_the_serial_encodes_blocks_and_report() {
    let pools = pools();
    let (width, height) = (44, 30);
    let rgba = image(width, height, true);
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    for (effort, mix) in [Effort::Faster, Effort::Default]
        .into_iter()
        .flat_map(|effort| (0..16).map(move |mix| (effort, mix)))
    {
        let [alpha, threshold, escalation, rdo] = [1, 2, 4, 8].map(|bit| mix & bit != 0);
        let mut settings = Settings::new(effort).with_alpha_counts(alpha);
        if threshold {
            settings = settings.with_threshold(12);
        }
        if escalation {
            settings = settings.with_escalation(Effort::Default);
        }
        if rdo {
            settings = standard_rdo(settings);
        }
        let encoder = Encoder::new(settings);
        let (own, own_report) = serial(&encoder, pixels, None);
        let choices: Vec<Choice> = own
            .as_chunks::<16>()
            .0
            .iter()
            .map(|bytes| Choice::of(&Block::parse(bytes).unwrap()).unwrap())
            .collect();
        let choices = Some(choices.as_slice());
        let (told, told_report) = serial(&encoder, pixels, choices);
        for (choices, want, report) in [(None, own, own_report), (choices, told, told_report)] {
            let case = format!("{settings:?}, told {}", choices.is_some());
            assert_eq!(report.over().is_some(), threshold, "{case}");
            assert_eq!(report.alpha().is_some(), alpha, "{case}");
            #[cfg(feature = "unstable-rdo")]
            assert_eq!(report.rewritten().is_some(), rdo, "{case}");
            for (k, &spread) in SPREADS.iter().enumerate() {
                let threads = Threads::Pool(&pools[k % 3]);
                let mut got = vec![0u8; want.len()];
                let got_report =
                    encoder.run_spread(threads, spread, &pixels, choices, &mut got, None, &[]);
                assert_eq!(got_report.unwrap(), report, "{case}, {spread:?}");
                assert!(got == want, "{case}, {spread:?}");
            }
        }
    }
}

/// The reference effort spread a row of blocks a band, every setting asked
/// for beside it: it has no RDO, but counts the blocks changed, at 0.
#[test]
fn the_reference_effort_writes_the_serial_encodes_blocks() {
    let pools = pools();
    let settings = Settings::new(Effort::Reference)
        .with_threshold(8)
        .with_escalation(Effort::Default)
        .with_alpha_counts(true);
    let encoder = Encoder::new(standard_rdo(settings));
    let rgba = image(8, 12, true);
    let pixels = Pixels::rgba8(&rgba, 8, 12, 32);
    let (want, report) = serial(&encoder, pixels, None);
    #[cfg(feature = "unstable-rdo")]
    assert_eq!(report.rewritten(), Some(0));
    for pool in &pools {
        let mut got = vec![0u8; want.len()];
        let threads = Threads::Pool(pool);
        let got_report = encoder.run_spread(
            threads,
            spread(3, None, 1),
            &pixels,
            None,
            &mut got,
            None,
            &[],
        );
        assert_eq!(got_report.unwrap(), report);
        assert!(got == want);
    }
}

/// `rgba`'s pixels laid out as `format`, each row followed by `pad` bytes
/// that no encode reads.
fn laid_out(rgba: &[u8], width: u32, format: PixelFormat, pad: usize) -> Vec<u8> {
    let mut data = Vec::new();
    for row in rgba.chunks_exact(4 * width as usize) {
        for &[r, g, b, a] in row.as_chunks::<4>().0 {
            match format {
                PixelFormat::Rgb8 => data.extend_from_slice(&[r, g, b]),
                PixelFormat::Bgra8 => data.extend_from_slice(&[b, g, r, a]),
                _ => data.extend_from_slice(&[r, g, b, a]),
            }
        }
        data.resize(data.len() + pad, 0xA5);
    }
    data
}

/// RGB8 and BGRA8 pixels, and rows padded past their pixels, spread, with
/// RDO where the build has it: the blocks and the report of the same
/// pixels unpadded on one thread.
#[test]
fn other_pixel_formats_and_padded_rows_write_the_serial_encodes_blocks() {
    let pools = pools();
    let settings = [
        Settings::new(Effort::Fastest),
        standard_rdo(Settings::new(Effort::Default)),
        standard_rdo(
            Settings::new(Effort::Faster)
                .with_threshold(20)
                .with_escalation(Effort::Default)
                .with_alpha_counts(true),
        ),
    ];
    let formats = [PixelFormat::Rgb8, PixelFormat::Bgra8, PixelFormat::Rgba8];
    let mut runs = 0;
    for settings in settings {
        let encoder = Encoder::new(settings);
        for (width, height) in [(68, 21), (33, 70)] {
            let rgba = image(width, height, true);
            for format in formats {
                let row = format.row_bytes(width).unwrap();
                let packed = laid_out(&rgba, width, format, 0);
                let pixels = Pixels::new(&packed, width, height, row, format);
                let (want, report) = serial(&encoder, pixels, None);
                for pad in [0, 5, 12] {
                    let data = laid_out(&rgba, width, format, pad);
                    let pixels = Pixels::new(&data, width, height, row + pad, format);
                    for (k, &spread) in SPREADS.iter().enumerate() {
                        let threads = Threads::Pool(&pools[k % 3]);
                        let mut got = vec![0u8; want.len()];
                        let got_report =
                            encoder.run_spread(threads, spread, &pixels, None, &mut got, None, &[]);
                        let case = format!("{settings:?}, {width}x{height}, {format:?}, pad {pad}");
                        assert_eq!(got_report.unwrap(), report, "{case}, {spread:?}");
                        assert!(got == want, "{case}, {spread:?}");
                        runs += 1;
                    }
                }
            }
        }
    }
    assert_eq!(runs, 3 * 2 * formats.len() * 3 * SPREADS.len());
}

/// Images that make two bands or more at the efforts' own sizes, and
/// RDO's pass, where the build has it, on a small one.
fn public_cases() -> [(Settings, u32, u32); 3] {
    [
        // 130 by 34 blocks: two bands of 32 rows and 2.
        (Settings::new(Effort::Fastest), 520, 136),
        // 75 by 18 blocks: two bands of 14 rows and 4.
        (Settings::new(Effort::Default), 300, 72),
        (standard_rdo(Settings::new(Effort::Default)), 64, 24),
    ]
}

/// Through the public methods, on pools of one thread and more: a pool
/// named, from outside it and from one of its threads; the current pool
/// from one of its threads; rayon's global pool from outside every pool;
/// and the method called last counting.
#[test]
fn job_parallel_and_parallel_in_write_the_serial_encodes_blocks() {
    for (settings, width, height) in public_cases() {
        let encoder = Encoder::new(settings);
        let rgba = image(width, height, false);
        let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
        let (want, report) = serial(&encoder, pixels, None);
        let check = |got: &[u8], spread: Result<Report, crate::Error>, how: &str| {
            assert_eq!(spread.unwrap(), report, "{settings:?}, {how}");
            assert!(got == want, "{settings:?}, {how}");
        };
        let mut got = vec![0u8; want.len()];
        let global = encoder.job(pixels, &mut got).parallel().encode();
        check(&got, global, "the global pool");
        for threads in [1, 2, 16] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let named = encoder.job(pixels, &mut got).parallel_in(&pool).encode();
            check(&got, named, "a pool named, from outside it");
            let inside = pool.install(|| encoder.job(pixels, &mut got).parallel_in(&pool).encode());
            check(&got, inside, "a pool named, from inside it");
            let current = pool.install(|| encoder.job(pixels, &mut got).parallel().encode());
            check(&got, current, "the current pool");
            let last = encoder
                .job(pixels, &mut got)
                .parallel()
                .parallel_in(&pool)
                .encode();
            check(&got, last, "the method called last");
        }
    }
}

/// Encodes nested in a `par_iter` on one pool, each spread over the same
/// pool, as a program encoding many textures at once runs them.
#[test]
fn encodes_nested_in_a_par_iter_write_the_serial_encodes_blocks() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let mut cases: Vec<(Encoder, u32, u32, Vec<u8>)> = Vec::new();
    for round in 0..4 {
        for (settings, width, height) in public_cases() {
            let (width, height) = (width - 4 * round, height + 4 * round);
            cases.push((
                Encoder::new(settings),
                width,
                height,
                image(width, height, round % 2 == 1),
            ));
        }
    }
    let want: Vec<(Vec<u8>, Report)> = cases
        .iter()
        .map(|(encoder, width, height, rgba)| {
            serial(
                encoder,
                Pixels::rgba8(rgba, *width, *height, 4 * *width as usize),
                None,
            )
        })
        .collect();
    let spread: Vec<(Vec<u8>, Report)> = pool.install(|| {
        cases
            .par_iter()
            .enumerate()
            .map(|(n, (encoder, width, height, rgba))| {
                let pixels = Pixels::rgba8(rgba, *width, *height, 4 * *width as usize);
                let len = crate::Format::Bc7.blocks_len(*width, *height).unwrap();
                let mut blocks = vec![0u8; len];
                let job = encoder.job(pixels, &mut blocks);
                let job = if n % 2 == 0 {
                    job.parallel()
                } else {
                    job.parallel_in(&pool)
                };
                let report = job.encode().unwrap();
                (blocks, report)
            })
            .collect()
    });
    assert_eq!(spread.len(), want.len());
    for (n, ((blocks, report), (want_blocks, want_report))) in spread.iter().zip(&want).enumerate()
    {
        assert_eq!(report, want_report, "case {n}");
        assert!(blocks == want_blocks, "case {n}");
    }
}

/// Errors are found before anything is written, as on one thread.
#[test]
fn job_parallel_returns_the_serial_encodes_errors() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let encoder = Encoder::new(Settings::new(Effort::Default));
    let rgba = image(64, 64, false);
    let pixels = Pixels::rgba8(&rgba, 64, 64, 256);
    let mut short = vec![7u8; 16 * 16 * 16 - 16];
    let want = encoder.encode(pixels, &mut short).unwrap_err();
    let current = encoder.job(pixels, &mut short).parallel().encode();
    assert_eq!(current.unwrap_err(), want);
    let named = encoder.job(pixels, &mut short).parallel_in(&pool).encode();
    assert_eq!(named.unwrap_err(), want);
    assert!(short.iter().all(|&byte| byte == 7));
}

/// An encode that escalates is in bands of the slower effort's size, as it
/// may encode every block at that; one that never escalates is not.
#[test]
fn bands_are_sized_by_the_slower_effort() {
    let quick = Settings::new(Effort::Fastest);
    let blocks = |settings| {
        let encoder = Encoder::new(settings);
        encoder.band_blocks(&encoder.passes(false))
    };
    let own = blocks(quick);
    let again = quick.with_escalation(Effort::Reference);
    // Without a threshold no block is encoded again.
    assert_eq!(blocks(again), own);
    assert_eq!(blocks(quick.with_threshold(4)), own);
    assert_eq!(blocks(again.with_threshold(4)), 1);
    // Nor of an encode told its choices.
    let told = Encoder::new(again.with_threshold(4));
    assert_eq!(told.band_blocks(&told.passes(true)), own);
    // Nor do bands grow for an escalation to a quicker effort.
    let slow = Settings::new(Effort::Default).with_threshold(4);
    let back = slow.with_escalation(Effort::Fastest);
    assert_eq!(blocks(back), blocks(slow));
}
