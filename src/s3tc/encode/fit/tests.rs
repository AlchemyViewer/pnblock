//! The fits against the reference decoder and the best block there is,
//! against each other, and at every level.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::{Level, dispatch};

use super::{Batch, Fits, How, LANES, Plan};
use crate::bc7::block::tests::Random;
use crate::encode::Effort;
use crate::encode::color::texels::Texels;
use crate::format::Format;
use crate::level::{best as best_level, every_level};
use crate::profile::Profile;
use crate::s3tc::block::{Color, Mode};
use crate::s3tc::encode::colors::tests::{
    WEIGHTS, at_an_edge, blocks, decoded_error, format, whole,
};
use crate::s3tc::encode::colors::{Colors, Palettes};
use crate::s3tc::encode::exhaustive::best;
use crate::s3tc::encode::solid;
use crate::s3tc::reference;

const EVERY: [Palettes; 2] = [Palettes::Four, Palettes::Either];

/// A block as an image gives it: its pixels, and the alpha under which they
/// are to be transparent, or 0 where none is.
#[derive(Clone, Copy, Debug)]
struct Given {
    texels: Texels,
    threshold: u8,
}

impl Given {
    fn colors(&self, weights: [u32; 3], palettes: Palettes) -> Colors {
        if self.threshold == 0 {
            Colors::new(&self.texels, weights, palettes)
        } else {
            Colors::cut_out(&self.texels, weights, self.threshold)
        }
    }
}

/// `count` random blocks of every kind: a fourth at an edge, and where
/// `clear`, as many with transparent pixels.
fn some(random: &mut Random, count: usize, clear: bool) -> Vec<Given> {
    let mut some = Vec::new();
    while some.len() < count {
        let spread = [12, 60, 255][random.below(3) as usize];
        let mut kinds = blocks(random, spread);
        let color = [(); 3].map(|()| random.next() as u8);
        kinds.push(whole([color; 16]));
        for mut texels in kinds {
            let mut threshold = 0;
            match random.below(4) {
                0 => texels = at_an_edge(random, texels),
                1 if clear => {
                    threshold = 128;
                    for rgba in &mut texels.rgba {
                        rgba[3] = [0, 127, 128, 255][random.below(4) as usize];
                    }
                }
                _ => {}
            }
            some.push(Given { texels, threshold });
        }
    }
    some.truncate(count);
    some
}

/// Up to sixteen blocks fitted to `plan`, and measured.
fn fits(level: Level, colors: &[Colors], plan: &Plan, how: &How) -> Fits {
    let mut batch = Batch::new();
    batch.put(colors);
    dispatch!(level, simd => batch.blocks(simd, plan, how))
}

/// Each of `given` as `plan` fits it by `weights`, sixteen at a time.
fn fitted(
    given: &[Given],
    plan: &Plan,
    weights: [u32; 3],
    palettes: Palettes,
) -> Vec<(Color, u64)> {
    let how = How {
        weights,
        palettes,
        measured: true,
    };
    let mut fitted = Vec::new();
    for given in given.chunks(LANES) {
        let colors: Vec<_> = given
            .iter()
            .map(|one| one.colors(weights, palettes))
            .collect();
        let fits = fits(best_level(), &colors, plan, &how);
        for lane in 0..given.len() {
            fitted.push((Color::parse(fits.block(lane)), fits.errors[lane]));
        }
    }
    fitted
}

/// The rounds that have every palette with every weight.
const ROUNDS: usize = EVERY.len() * WEIGHTS.len();

/// The palettes and the weights of `round`.
fn kind(round: usize) -> (Palettes, [u32; 3]) {
    (EVERY[round % 2], WEIGHTS[round / 2 % WEIGHTS.len()])
}

#[test]
fn every_effort_but_the_reference_has_a_plan() {
    let quick = [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
    ];
    let starts = |plan: Plan| (plan.starts.len(), plan.moves.len());
    for (effort, plan) in quick.into_iter().zip(Plan::EVERY) {
        let found = Plan::of(effort).expect("it has one");
        assert_eq!(starts(found), starts(plan), "{effort:?}");
    }
    assert!(Plan::of(Effort::Reference).is_none());
}

#[test]
fn every_level_makes_the_same_blocks() {
    let mut random = Random(fresh(570));
    for round in 0..ROUNDS {
        let (palettes, weights) = kind(round);
        let given = some(&mut random, 4 * LANES, palettes == Palettes::Either);
        for given in given.chunks(LANES) {
            let colors: Vec<_> = given
                .iter()
                .map(|one| one.colors(weights, palettes))
                .collect();
            for plan in &Plan::EVERY {
                for measured in [false, true] {
                    let how = How {
                        weights,
                        palettes,
                        measured,
                    };
                    let expected = fits(best_level(), &colors, plan, &how);
                    for level in every_level() {
                        let found = fits(level, &colors, plan, &how);
                        assert_eq!(
                            (found.halves, found.errors, found.three),
                            (expected.halves, expected.errors, expected.three),
                            "{level:?}, {plan:?}, {how:?}: {given:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_errors_and_modes_reported_are_those_of_the_blocks() {
    let mut random = Random(fresh(571));
    for round in 0..ROUNDS {
        let (palettes, weights) = kind(round);
        let given = some(&mut random, 8 * LANES, palettes == Palettes::Either);
        let how = How {
            weights,
            palettes,
            measured: true,
        };
        for given in given.chunks(LANES) {
            let colors: Vec<_> = given
                .iter()
                .map(|one| one.colors(weights, palettes))
                .collect();
            for plan in &Plan::EVERY {
                let fits = fits(best_level(), &colors, plan, &how);
                for (lane, given) in given.iter().enumerate() {
                    let block = Color::parse(fits.block(lane));
                    let coded = (format(palettes), &block);
                    let error = decoded_error(&given.texels, weights, given.threshold, coded);
                    assert_eq!(fits.errors[lane], error, "{plan:?}, {how:?}: {given:?}");
                    let three = fits.three >> lane & 1 != 0;
                    assert_eq!(block.mode() == Mode::Three, three, "{block:?}: {given:?}");
                }
            }
        }
    }
}

#[test]
fn measuring_changes_no_block() {
    let mut random = Random(fresh(572));
    for round in 0..ROUNDS {
        let (palettes, weights) = kind(round);
        let given = some(&mut random, LANES, palettes == Palettes::Either);
        let colors: Vec<_> = given
            .iter()
            .map(|one| one.colors(weights, palettes))
            .collect();
        for plan in &Plan::EVERY {
            let [with, without] = [true, false].map(|measured| {
                let how = How {
                    weights,
                    palettes,
                    measured,
                };
                fits(best_level(), &colors, plan, &how)
            });
            assert_eq!(with.halves, without.halves, "{plan:?}: {given:?}");
            assert_eq!(without.errors, [0; LANES]);
        }
    }
}

/// Errors by heavy weights are counted apart from those by light ones, and a
/// weight 256 times another is the same but for its error.
#[test]
fn heavy_weights_make_the_blocks_of_light_ones_of_their_ratios() {
    let mut random = Random(fresh(577));
    for palettes in EVERY {
        let given = some(&mut random, 16 * LANES, palettes == Palettes::Either);
        for light in [[3, 10, 1], [1; 3], [2, 0, 5], [100, 100, 55]] {
            let heavy = light.map(|weight| 256 * weight);
            assert!(Colors::light(light) && !Colors::light(heavy));
            for plan in &Plan::EVERY {
                let [light, heavy] =
                    [light, heavy].map(|weights| fitted(&given, plan, weights, palettes));
                for ((light, heavy), given) in light.iter().zip(&heavy).zip(&given) {
                    let expected = (light.0, 256 * light.1);
                    assert_eq!(*heavy, expected, "{plan:?}: {given:?}");
                }
            }
        }
    }
}

#[test]
fn a_block_is_the_same_whatever_lies_beside_it() {
    let mut random = Random(fresh(573));
    for round in 0..ROUNDS {
        let (palettes, weights) = kind(round);
        let given = some(&mut random, LANES, palettes == Palettes::Either);
        for plan in &Plan::EVERY {
            let together = fitted(&given, plan, weights, palettes);
            for (one, expected) in given.iter().zip(&together) {
                let alone = fitted(core::slice::from_ref(one), plan, weights, palettes);
                assert_eq!(alone[0], *expected, "{plan:?}, {weights:?}: {one:?}");
            }
        }
    }
}

#[test]
fn a_pixel_is_transparent_only_where_it_is_to_be() {
    let mut random = Random(fresh(574));
    for weights in WEIGHTS {
        let given = some(&mut random, 8 * LANES, true);
        for plan in &Plan::EVERY {
            let fitted = fitted(&given, plan, weights, Palettes::Either);
            for (given, (block, _)) in given.iter().zip(&fitted) {
                let decoded = reference::texels(Profile::Exact, Format::Bc1Rgba, &block.pack());
                for (pixel, decoded) in decoded.iter().enumerate() {
                    let clear =
                        given.texels.has(pixel) && given.texels.rgba[pixel][3] < given.threshold;
                    let expected = if clear { 0 } else { 255 };
                    assert_eq!(
                        decoded[3], expected,
                        "pixel {pixel}: {given:?} as {block:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_block_of_one_color_is_the_one_looked_up() {
    let mut random = Random(fresh(575));
    let greys = (0..=255).map(|value| [value; 3]);
    let others = (0..512).map(|_| [(); 3].map(|()| random.next() as u8));
    let given: Vec<_> = greys
        .chain(others)
        .map(|color| Given {
            texels: whole([color; 16]),
            threshold: 0,
        })
        .collect();
    for (palettes, weights) in (0..ROUNDS).map(kind) {
        for plan in &Plan::EVERY {
            for (given, found) in given.iter().zip(fitted(&given, plan, weights, palettes)) {
                let [r, g, b, _] = given.texels.rgba[0];
                let expected = solid::block(&given.colors(weights, palettes), [r, g, b]);
                assert_eq!(found, (expected.block, expected.error), "{given:?}");
            }
        }
    }
}

#[test]
fn a_block_with_nothing_to_show_is_transparent() {
    let mut texels = whole([[9, 200, 31]; 16]);
    for rgba in &mut texels.rgba {
        rgba[3] = 0;
    }
    let given = Given {
        texels,
        threshold: 128,
    };
    for plan in &Plan::EVERY {
        let fitted = fitted(&[given], plan, [1; 3], Palettes::Either);
        let (block, error) = fitted[0];
        assert_eq!((block.codes, error), ([3; 16], 0));
        assert_eq!(block.mode(), Mode::Three);
    }
}

/// Two colours far apart in two channels, and as good as the same in the
/// third, whose noise says nothing of how the other two go together.
#[test]
fn a_flat_channel_has_no_say_in_how_the_others_go() {
    let mut random = Random(fresh(229));
    let mut given = Vec::new();
    for round in 0..48 {
        let (flat, against, noise) = (round % 3, round / 3 % 2 == 1, [0, 2, 6][round / 6 % 3]);
        let mut colors = [[30; 3], [220; 3]];
        if against {
            let channel = (flat + 1) % 3;
            (colors[0][channel], colors[1][channel]) = (220, 30);
        }
        let level = 8 + random.below(240) as i32;
        colors[0][flat] = level;
        colors[1][flat] = level;
        let start = random.below(16) as usize;
        let few = 1 + random.below(8) as usize;
        let rgb = core::array::from_fn(|pixel| {
            let color = colors[usize::from((pixel + start) % 16 < few)];
            color.map(|value| (value + random.below(noise + 1) as i32).min(255) as u8)
        });
        given.push(Given {
            texels: whole(rgb),
            threshold: 0,
        });
    }
    // Not by weights that leave the flat channel's noise all that counts.
    let weights = [[1; 3], [3, 10, 1], [2, 0, 5], [299, 587, 114], [65_535; 3]];
    for (palettes, weights) in weights.into_iter().flat_map(|w| EVERY.map(|p| (p, w))) {
        for plan in &Plan::EVERY {
            for (given, (block, error)) in given.iter().zip(fitted(&given, plan, weights, palettes))
            {
                // What the block's average leaves, which a line that runs the
                // wrong way is hardly better than.
                let mut apart = 0.0;
                for (channel, weight) in weights.into_iter().enumerate() {
                    let values = given.texels.rgba.map(|rgba| f64::from(rgba[channel]));
                    let average = values.iter().sum::<f64>() / 16.0;
                    let spread: f64 = values.iter().map(|x| (x - average).powi(2)).sum();
                    apart += spread * f64::from(weight);
                }
                assert!(
                    error as f64 * 8.0 <= apart,
                    "{plan:?} {weights:?}: {error} of {apart}, {block:?} for {given:?}"
                );
            }
        }
    }
}

/// A block that once came out with its red and blue the wrong way: purple and
/// black, whose green differs by a step or two and no way in particular.
#[test]
fn purple_on_black_is_near_its_best() {
    let (purple, black) = ([174, 4, 240], [15, 4, 58]);
    let off = [
        [1, 2, 0],
        [-1, -1, 0],
        [0, 0, -1],
        [-3, 0, -2],
        [0, -1, 1],
        [-1, 2, 1],
        [1, -1, -1],
        [0, 1, -1],
        [-2, -2, 2],
        [1, 2, 0],
        [-3, -2, -1],
        [-1, 1, 0],
        [0, 2, -2],
        [3, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
    ];
    let dark = [4, 7, 9, 11, 13, 15];
    let given = Given {
        texels: whole(core::array::from_fn(|pixel| {
            let color = if dark.contains(&pixel) { black } else { purple };
            [0, 1, 2].map(|channel| (color[channel] + off[pixel][channel]) as u8)
        })),
        threshold: 0,
    };
    let least = best(best_level(), &given.colors([1; 3], Palettes::Either)).error;
    assert_eq!(least, 88);
    for (plan, most) in Plan::EVERY.iter().zip([6_000, 200, 200, 200]) {
        let [(block, error)] = fitted(&[given], plan, [1; 3], Palettes::Either)[..] else {
            unreachable!("one block was given");
        };
        assert!(error <= most, "{plan:?}: {error}, {block:?}");
    }
}

/// How much of the best block's error each plan has over it, of blocks like
/// those of an image, all together. The blocks are chosen ones: `Fast` doesn't
/// try all that `Faster` does, and on a few blocks can come out behind it.
#[test]
fn each_effort_is_nearer_the_best_than_the_one_before() {
    let mut random = Random(576);
    let given: Vec<_> = (0..12)
        .flat_map(|_| {
            let mut kinds = blocks(&mut random, 40);
            kinds.truncate(3);
            kinds
        })
        .map(|texels| Given {
            texels,
            threshold: 0,
        })
        .collect();
    let least: u64 = given
        .iter()
        .map(|one| {
            let colors = one.colors([1; 3], Palettes::Either);
            best(best_level(), &colors).error
        })
        .sum();
    let mut last = u64::MAX;
    for (plan, over) in Plan::EVERY.iter().zip([3.0, 1.5, 1.2, 1.1]) {
        let fitted = fitted(&given, plan, [1; 3], Palettes::Either);
        let error: u64 = fitted.iter().map(|&(_, error)| error).sum();
        assert!(error >= least && error <= last, "{plan:?}: {error}, {last}");
        let share = error as f64 / least as f64;
        assert!(share < over, "{plan:?}: {share} times the least error");
        last = error;
    }
}
