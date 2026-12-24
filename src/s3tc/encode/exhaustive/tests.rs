//! The search against ones with fewer short cuts, and against the
//! reference decoder.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::{STEPS, best, found, quick, search};
use crate::bc7::block::tests::Random;
use crate::level::Level;
use crate::s3tc::encode::black;
use crate::s3tc::encode::colors::tests::{
    WEIGHTS, at_an_edge, blocks, decoded_error, format, whole,
};
use crate::s3tc::encode::colors::{Colors, Palette, Palettes};
use crate::s3tc::encode::fit::{Batch, How, Plan};
use crate::s3tc::palette::{BITS, widen};

const EVERY: [Palettes; 3] = [Palettes::Four, Palettes::Either, Palettes::Black];

/// Each pixel's errors by code.
type Errors = [[u64; 4]; 16];

/// Every pair of a channel's endpoints, one order of each where `once`:
/// each pixel's errors by code, and the least of each summed, in its order.
fn pairs(colors: &Colors, palette: Palette, channel: usize, once: bool) -> Vec<(u64, Errors)> {
    let (bits, weight) = (BITS[channel], u64::from(colors.weights()[channel]));
    let mut pairs = Vec::new();
    for a in 0..1 << bits {
        for b in if once { a } else { 0 }..1 << bits {
            let values = palette.values(widen(a, bits), widen(b, bits));
            let mut errors = [[0; 4]; 16];
            for (pixel, color) in colors.counted() {
                errors[pixel] = values.map(|value| {
                    let apart = u64::from(value.abs_diff(u32::from(color[channel])));
                    weight * apart * apart
                });
            }
            pairs.push((sum(&errors), errors));
            if weight == 0 {
                return pairs;
            }
        }
    }
    pairs.sort_unstable_by_key(|pair| pair.0);
    pairs
}

/// The least of each pixel's errors, summed.
fn sum(errors: &Errors) -> u64 {
    errors
        .iter()
        .map(|errors| errors.iter().min().expect("four"))
        .sum()
}

fn added(one: &Errors, other: &Errors) -> Errors {
    core::array::from_fn(|pixel| core::array::from_fn(|code| one[pixel][code] + other[pixel][code]))
}

/// The least error of any block for `colors`, of those under `limit`: every
/// pair of endpoints of each channel with every pair of the others', but
/// where the channels' own errors come to as much.
fn plainly(colors: &Colors, mut limit: u64) -> u64 {
    for &palette in colors.palettes() {
        let [red, green, blue] = [0, 1, 2].map(|c| pairs(colors, palette, c, c == 1));
        for (first, one) in &green {
            if first + red[0].0 + blue[0].0 >= limit {
                break;
            }
            for (second, other) in &red {
                if first + second + blue[0].0 >= limit {
                    break;
                }
                let two = added(one, other);
                let both = sum(&two);
                for (third, last) in &blue {
                    if both + third >= limit {
                        break;
                    }
                    limit = limit.min(sum(&added(&two, last)));
                }
            }
        }
    }
    limit
}

#[test]
fn no_block_at_all_is_better() {
    let mut random = Random(fresh(560));
    for round in 0..4 {
        for texels in blocks(&mut random, 40) {
            let edge = at_an_edge(&mut random, texels);
            for texels in [texels, edge] {
                let weights = WEIGHTS[random.below(WEIGHTS.len() as u64) as usize];
                let colors = Colors::new(&texels, weights, EVERY[round % 3]);
                let (fitted, whole) = search(crate::level::best(), &colors, u64::MAX);
                assert!(whole);
                assert_eq!(
                    plainly(&colors, fitted.error + 1),
                    fitted.error,
                    "{:?} by {weights:?}: {texels:?}",
                    EVERY[round % 3]
                );
            }
        }
    }
}

#[test]
fn no_block_of_two_channels_is_better() {
    // Every pair of red with every pair of blue, and nothing passed over.
    let mut random = Random(fresh(561));
    for palettes in EVERY {
        for texels in blocks(&mut random, 255) {
            let colors = Colors::new(&texels, [7, 0, 3], palettes);
            let mut least = u64::MAX;
            for &palette in colors.palettes() {
                let reds = pairs(&colors, palette, 0, true);
                let blues = pairs(&colors, palette, 2, false);
                for (_, red) in &reds {
                    for (_, blue) in &blues {
                        least = least.min(sum(&added(red, blue)));
                    }
                }
            }
            let (fitted, whole) = search(crate::level::best(), &colors, u64::MAX);
            assert!(whole);
            assert_eq!(fitted.error, least, "{palettes:?}: {texels:?}");
        }
    }
}

#[test]
fn the_error_is_what_the_block_decodes_to() {
    let mut random = Random(fresh(562));
    for round in 0..12 {
        for mut texels in blocks(&mut random, 60) {
            let weights = WEIGHTS[random.below(WEIGHTS.len() as u64) as usize];
            let (colors, threshold, palettes) = if round % 4 == 3 {
                for rgba in &mut texels.rgba {
                    rgba[3] = random.next() as u8;
                }
                (
                    Colors::cut_out(&texels, weights, 128),
                    128,
                    Palettes::Either,
                )
            } else {
                (
                    Colors::new(&texels, weights, EVERY[round % 4]),
                    0,
                    EVERY[round % 4],
                )
            };
            let (fitted, _) = search(crate::level::best(), &colors, 1 << 16);
            let coded = (format(palettes), &fitted.block);
            assert_eq!(
                decoded_error(&texels, weights, threshold, coded),
                fitted.error
            );
        }
    }
}

#[test]
fn a_search_that_ends_early_has_the_best_block_so_far() {
    let mut random = Random(fresh(563));
    for texels in blocks(&mut random, 255) {
        let colors = Colors::new(&texels, [1; 3], Palettes::Either);
        if colors.one().is_some() {
            continue;
        }
        // Even one that ends at once is no worse than a faster effort.
        let how = How {
            weights: [1; 3],
            palettes: Palettes::Either,
            measured: true,
        };
        let mut batch = Batch::new();
        batch.put([&colors]);
        let faster = Plan::EVERY.map(|plan| {
            dispatch!(crate::level::best(), simd => batch.blocks(simd, &plan, &how)).errors[0]
        });
        let mut last = *faster.iter().min().expect("four");
        let quick = quick(crate::level::best(), &colors);
        for steps in [1, 1 << 10, 1 << 14, STEPS >> 4] {
            // More steps never find worse, and the block is no worse than what
            // they find. But it may be worse than the block of fewer steps: the
            // better one can gain less from the last turn at its endpoints.
            let (found, _) = found::<u32>(&colors, &quick, steps);
            assert!(found.error <= last, "{steps} steps: {texels:?}");
            last = found.error;
            let (fitted, _) = search(crate::level::best(), &colors, steps);
            assert!(fitted.error <= last, "{steps} steps: {texels:?}");
            let coded = (format(Palettes::Either), &fitted.block);
            assert_eq!(decoded_error(&texels, [1; 3], 0, coded), fitted.error);
        }
    }
}

#[test]
fn every_level_finds_the_same_block() {
    let mut random = Random(fresh(564));
    for texels in blocks(&mut random, 90) {
        for weights in [[3, 10, 1], [299, 587, 114]] {
            let colors = Colors::new(&texels, weights, Palettes::Either);
            let expected = best(crate::level::best(), &colors);
            for level in Level::available() {
                let level = level.within(crate::level::best()).expect("available");
                assert_eq!(best(level, &colors), expected, "{weights:?}: {texels:?}");
            }
        }
    }
}

#[test]
fn heavy_weights_find_the_block_of_light_ones_of_their_ratios() {
    let mut random = Random(fresh(565));
    for texels in blocks(&mut random, 90) {
        let [light, heavy] = [[3, 10, 1], [768, 2560, 256]].map(|weights| {
            let colors = Colors::new(&texels, weights, Palettes::Either);
            best(crate::level::best(), &colors)
        });
        assert_eq!(heavy.block, light.block, "{texels:?}");
        assert_eq!(heavy.error, 256 * light.error, "{texels:?}");
    }
}

/// Black given to dark pixels too: a search that ends early is no worse than
/// a faster effort with it.
#[test]
fn a_search_that_ends_early_has_the_best_block_with_black() {
    let mut random = Random(fresh(566));
    let how = How {
        weights: [1; 3],
        palettes: Palettes::Black,
        measured: true,
    };
    for _ in 0..40 {
        // Noise over the whole range, a third of it as good as black.
        let texels = whole(core::array::from_fn(|_| {
            let most = if random.below(3) == 0 { 9 } else { 256 };
            [(); 3].map(|()| random.below(most) as u8)
        }));
        let colors = Colors::new(&texels, [1; 3], Palettes::Black);
        let mut batch = Batch::new();
        batch.put([&colors]);
        let quick = Plan::EVERY.map(|plan| {
            let level = crate::level::best();
            dispatch!(level, simd => black::blocks(simd, &batch, &plan, &how)).errors[0]
        });
        let least = *quick.iter().min().expect("four");
        let (fitted, _) = search(crate::level::best(), &colors, 1);
        assert!(
            fitted.error <= least,
            "{} over {least}: {texels:?}",
            fitted.error
        );
    }
}
