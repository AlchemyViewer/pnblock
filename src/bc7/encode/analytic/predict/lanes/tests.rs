use super::super::super::Holds;
use super::*;
use crate::bc7::encode::perceptual;
use crate::encode::Metric;
use crate::encode::color::check::Limit;
use crate::encode::color::texels::Texels;
use std::vec;
use std::vec::Vec;

/// SplitMix64.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A made-up image of `width` by `height` pixels: ramps, noise, hard
/// edges, flat runs, small steps and alpha of every kind, a kind a row
/// of blocks; where `soft`, alpha's soft edges among them.
fn image(width: usize, height: usize, seed: u64, soft: bool) -> Vec<u8> {
    let mut state = seed;
    let mut rgba = vec![0u8; 4 * width * height];
    for y in 0..height {
        let kind = (y / 4) % 6;
        for x in 0..width {
            let noise = next(&mut state).to_le_bytes();
            let at = 4 * (y * width + x);
            for channel in 0..4 {
                let ramp = ((x * 37 + y * 11 + channel * 53) % 256) as u8;
                rgba[at + channel] = match kind {
                    0 => ramp,
                    1 => noise[channel],
                    2 => {
                        if noise[4] & 1 == 0 {
                            30
                        } else {
                            220
                        }
                    }
                    3 => ramp / 8 + noise[channel] % 3,
                    4 => ramp ^ (noise[channel] & 7),
                    _ => {
                        if noise[6].is_multiple_of(5) {
                            noise[channel]
                        } else {
                            90
                        }
                    }
                };
            }
            match (y / 4 + x / 4) % if soft { 5 } else { 4 } {
                0 => rgba[at + 3] = 255,
                1 => rgba[at + 3] = if noise[5].is_multiple_of(4) { 0 } else { 255 },
                // A soft edge: 0 and 255, and alpha just off them.
                2 if soft => {
                    rgba[at + 3] = match noise[5] % 4 {
                        0 => 0,
                        1 => 255,
                        2 => noise[7] % 6,
                        _ => 255 - noise[7] % 6,
                    };
                }
                _ => {}
            }
        }
    }
    rgba
}

/// The limit of a threshold of `threshold`, the colour of clear pixels left
/// out where `clear_color_ignored`.
#[expect(clippy::unnecessary_wraps, reason = "as an encode takes it")]
fn limit(threshold: u8, clear_color_ignored: bool) -> Option<Limit> {
    Some(Limit {
        threshold,
        clear_color_ignored,
        error_of_shown: false,
        cutoff: 0,
    })
}

/// The image `pixels` encoded a block at a time under `tuning`.
fn by_block(
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    (weigh, tuning, limit): (&Weigh, &Tuning, Option<Limit>),
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    let level = crate::level::best();
    for (n, bytes) in blocks.iter_mut().enumerate() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let fitted = encode_within(level, &mut stats, &texels, weigh, tuning, limit);
        *bytes = fitted.block.bytes();
        report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
    }
    report
}

/// A list in the lanes takes no choice predicted as no number, and
/// keeps the others as though it had not been offered: at every level.
#[test]
fn a_list_takes_no_prediction_of_no_number() {
    for level in crate::level::every_level() {
        fearless_simd::dispatch!(level, simd => no_number_offered(simd));
    }
}

/// [`a_list_takes_no_prediction_of_no_number`] with `simd`'s vectors.
fn no_number_offered<S: Simd>(simd: S) {
    let mut list = Ranked::<S, 2>::new(simd);
    let offers = [
        (1, f32::NAN),
        (2, 5.0),
        (3, f32::NAN),
        (4, 3.0),
        (5, 5.0),
        (6, f32::NAN),
    ];
    for (bits, cost) in offers {
        list.offer(U::splat(simd, bits), F::splat(simd, cost));
    }
    let choices: [[u32; LANES]; 2] = [list.choice[0].into(), list.choice[1].into()];
    let costs: [[f32; LANES]; 2] = [list.cost[0].into(), list.cost[1].into()];
    // The least first, and of two alike the first offered.
    assert_eq!(choices, [[4; LANES], [2; LANES]]);
    assert_eq!(costs, [[3.0; LANES], [5.0; LANES]]);
}

/// The encode with the predictor's blocks and the fit's planes in lanes
/// makes the blocks and the report of the encode a block at a time, at
/// every instruction set the machine has, the scalar fallback included,
/// under several metrics: weights that sum, over their greatest common
/// divisor, to as much as the fit's lanes hold or less; to more, where
/// each block of a batch is fitted alone; with alpha of no weight; with
/// a colour of none, where the image is encoded a block at a time; and
/// the perceptual metric's.
#[test]
fn every_level_makes_fasts_blocks_of_a_block_at_a_time() {
    on_a_large_stack(every_level_alike::<false>);
}

/// [`every_level_makes_fasts_blocks_of_a_block_at_a_time`], as Default
/// encodes.
#[test]
fn every_level_makes_defaults_blocks_of_a_block_at_a_time() {
    on_a_large_stack(every_level_alike::<true>);
}

/// Runs `test` on a thread of a large stack, since the fallback's lanes,
/// one at a time and unoptimised, take far more than a test thread has.
fn on_a_large_stack(test: fn()) {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(test)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn every_level_alike<const LISTED: bool>() {
    let (effort, tuning, exact_tuning) = if LISTED {
        (crate::Effort::Default, &DEFAULT, &DEFAULT_EXACT)
    } else {
        (crate::Effort::Fast, &FAST, &FAST_EXACT)
    };
    let mut brought = 0;
    // One batch with blocks past the image's edges, several, and
    // alpha's soft edges.
    for (width, height, seed, soft) in [
        (37, 29, 7, false),
        (130, 45, 8, false),
        (37, 29, 7, true),
        (130, 45, 8, true),
    ] {
        let rgba = image(width, height, seed, soft);
        let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let count = across * height.div_ceil(4);
        // Read in their unit, as an encode reads them, and an opaque
        // block's apart.
        for weigh in [
            [1; 4],
            [1, 2, 3, 4],
            [1, 1, 1, 7],
            [2, 1, 1, 1],
            // Alpha of no weight, carried in the lanes; a colour of
            // none, encoded a block at a time.
            [1, 1, 1, 0],
            [3, 5, 1, 0],
            [0, 1, 1, 1],
            [1, 0, 1, 1],
            // As much as the lanes hold, and 256 over a divisor of 2.
            [9, 1, 1, 244],
            [200, 30, 20, 6],
            // More than the lanes hold, over a divisor of 1; alpha of
            // no weight among them.
            [65535, 7, 4097, 300],
            [299, 587, 114, 1000],
            [299, 587, 114, 0],
        ]
        .map(Weigh::normalised)
        .into_iter()
        .chain([perceptual::weigh(Metric::Perceptual, effort)])
        {
            // As an encode holds its blocks, and as an escalation does.
            for (exact, tuning, limit) in [
                (false, tuning, None),
                (true, exact_tuning, None),
                (false, tuning, limit(16, false)),
                (true, exact_tuning, limit(6, true)),
            ] {
                let mut first = vec![[0u8; 16]; count];
                let expected = by_block(&pixels, &mut first, across, (&weigh, tuning, limit));
                if limit.is_some() {
                    let mut plain = vec![[0u8; 16]; count];
                    by_block(&pixels, &mut plain, across, (&weigh, tuning, None));
                    brought += plain.iter().zip(&first).filter(|(a, b)| a != b).count();
                }
                for level in crate::level::every_level() {
                    let mut blocks = vec![[0u8; 16]; count];
                    let report = super::super::encode_image::<LISTED>(
                        level,
                        &pixels,
                        &mut blocks,
                        across,
                        &weigh,
                        Holds { exact, limit },
                    );
                    assert!(
                        blocks == first && report == expected,
                        "{level:?}, {weigh:?}, exact {exact}, {limit:?}"
                    );
                }
            }
        }
    }
    assert!(brought > 0, "some blocks are brought within the limit");
}
