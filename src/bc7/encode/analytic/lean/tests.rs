use super::block::encode_by_block;
use super::*;
use crate::bc7::encode::perceptual;
use crate::encode::Metric;
use crate::encode::color::texels::Texels;
use crate::testing::fresh;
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
/// edges, flat runs and alpha of every kind, a kind a row of blocks;
/// where `soft`, alpha's soft edges among them, and blocks clear
/// throughout.
fn image(width: usize, height: usize, seed: u64, soft: bool) -> Vec<u8> {
    let mut state = seed;
    let mut rgba = vec![0u8; 4 * width * height];
    for y in 0..height {
        let kind = (y / 4) % 5;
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
                    _ => ramp ^ (noise[channel] & 7),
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
                // Clear: alpha 0 throughout, over colours of every kind.
                3 if soft => rgba[at + 3] = 0,
                _ => {}
            }
        }
    }
    rgba
}

/// The lean efforts make the same blocks and report at every
/// instruction set the machine has, the scalar fallback included, a
/// block at a time and with blocks in lanes alike: on a thread of a
/// large stack, since the fallback's lanes, one at a time and
/// unoptimised, take far more than a test thread has.
#[test]
fn every_level_makes_the_same_blocks() {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(every_level_alike)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn every_level_alike() {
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
        for lean in [&FASTEST, &FASTER, &FASTEST_EXACT, &FASTER_EXACT] {
            // Weights summing past 2^15 among them, whose errors the
            // lanes take a lane at a time, each read in its unit as an
            // encode reads it, and an opaque block's apart.
            for weights in [
                [1; 4],
                [3, 5, 1, 0],
                [1, 1, 1, 7],
                [2, 1, 1, 1],
                [9000, 30000, 1, 20000],
                // At the limit of the lanes' 32 bits, and one past.
                [4093, 1, 1, 1],
                [4094, 1, 1, 1],
            ]
            .map(Weigh::normalised)
            .into_iter()
            .chain([
                perceptual::weigh(Metric::Perceptual, crate::Effort::Fastest),
                perceptual::weigh(Metric::Perceptual, crate::Effort::Faster),
            ]) {
                let mut first = vec![[0u8; 16]; count];
                let baseline = Level::baseline();
                let expected =
                    encode_by_block(baseline, &pixels, &mut first, across, &weights, lean);
                for level in crate::level::every_level() {
                    for by_block in [false, true] {
                        let mut blocks = vec![[0u8; 16]; count];
                        let report = if by_block {
                            encode_by_block(level, &pixels, &mut blocks, across, &weights, lean)
                        } else {
                            encode_image(level, &pixels, &mut blocks, across, &weights, lean)
                        };
                        assert!(
                            blocks == first && report == expected,
                            "{level:?}, by block {by_block}, weights {weights:?}"
                        );
                    }
                }
            }
        }
    }
}

/// No block with alpha decodes further from its pixels at Faster than at
/// Fastest, with exact extremes or without: Faster fits every choice that
/// Fastest fits ([`Lean::exact_room`]), each as near or nearer.
#[test]
fn faster_is_no_worse_than_fastest_on_a_block_with_alpha() {
    let mut random = fresh(101);
    let (width, height) = (160, 160);
    let across = width / 4;
    let mut nearer = 0;
    for round in 0..24 {
        let rgba = image(width, height, next(&mut random), round % 2 == 0);
        let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
        for weights in [[1; 4], [3, 5, 1, 2]].map(Weigh::normalised) {
            for (fastest, faster) in [(&FASTEST, &FASTER), (&FASTEST_EXACT, &FASTER_EXACT)] {
                let [fastest, faster] = [fastest, faster].map(|lean| {
                    let mut blocks = vec![[0u8; 16]; across * height / 4];
                    let level = Level::baseline();
                    encode_image(level, &pixels, &mut blocks, across, &weights, lean);
                    blocks
                });
                for (n, (fastest, faster)) in fastest.iter().zip(&faster).enumerate() {
                    let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                    if texels.opaque() {
                        continue;
                    }
                    let error = |bytes| {
                        texels.error(&crate::bc7::reference::texels(bytes), &weights.weights)
                    };
                    let (fastest, faster) = (error(fastest), error(faster));
                    assert!(faster <= fastest, "{faster} over {fastest}: {texels:?}");
                    nearer += usize::from(faster < fastest);
                }
            }
        }
    }
    assert!(nearer > 0, "some blocks are nearer at Faster");
}
