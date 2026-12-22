//! The fits against the best block there is, against each other, and at
//! every level.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::{Batch, LANES, NEVER, Plan, fit};
use crate::bc7::block::tests::Random;
use crate::level::{best as best_level, every_level};
use crate::rgtc::block::{Block, Mode};
use crate::rgtc::encode::exhaustive::best;
use crate::rgtc::encode::exhaustive::tests::{between, blocks, least, weights};
use crate::rgtc::encode::values::tests::SOURCES;
use crate::rgtc::encode::values::{Source, Values};
use crate::rgtc::palette::signed_end;

const PLANS: [Plan; 4] = [Plan::FASTEST, Plan::FASTER, Plan::FAST, Plan::DEFAULT];

/// `count` random blocks of `source`, of every kind the search is tested
/// on, a third of them with weights.
fn some(random: &mut Random, source: Source, count: usize) -> Vec<Values> {
    let mut some = Vec::new();
    while some.len() < count {
        for raw in blocks(random, source) {
            let weights = match random.below(3) {
                0 => weights(random),
                _ => [1; 16],
            };
            some.push(Values::new(source, raw, weights));
        }
    }
    some.truncate(count);
    some
}

/// The blocks `plan` fits to `values`, sixteen at a time.
fn fitted(values: &[Values], plan: &Plan, keep: bool) -> Vec<Block> {
    let batches = values.chunks(LANES).flat_map(|values| {
        let bytes = fit(best_level(), &Batch::of(values), plan, keep);
        bytes.into_iter().take(values.len())
    });
    batches.map(|bytes| Block::parse(&bytes)).collect()
}

/// Holds every value of `values` that counts and is the channel's least or
/// greatest to decoding from `block` as it is.
fn keeps(values: &Values, block: &Block) {
    let scale = values.source().scale();
    let signed = values.source().signed();
    let ends = if signed {
        block.ends.map(signed_end)
    } else {
        block.ends.map(i32::from)
    };
    let palette = scale.palette(block.mode(signed), ends);
    for pixel in 0..16 {
        let value = (values.steps(pixel) * scale.end as f32) as i32;
        if values.weight(pixel) != 0 && (value == scale.least || value == scale.most) {
            let found = palette[usize::from(block.codes[pixel])];
            assert_eq!(found, value, "pixel {pixel} of {values:?} as {block:?}");
        }
    }
}

#[test]
fn every_level_makes_the_same_bytes() {
    let mut random = Random(fresh(530));
    for source in SOURCES {
        for batch in some(&mut random, source, 8 * LANES).chunks(LANES) {
            let batch = Batch::of(batch);
            for plan in &PLANS {
                for keep in [false, true] {
                    let expected = fit(best_level(), &batch, plan, keep);
                    for level in every_level() {
                        let found = fit(level, &batch, plan, keep);
                        assert_eq!(found, expected, "{level:?}, {plan:?}, {keep}: {batch:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_errors_and_modes_reported_are_those_of_the_blocks() {
    let mut random = Random(fresh(539));
    for source in SOURCES {
        for blocks in some(&mut random, source, 16 * LANES).chunks(LANES) {
            // Each value that counts is counted once, whatever its weight.
            let once: Vec<Values> = blocks
                .iter()
                .map(|one| {
                    let weights = core::array::from_fn(|pixel| u8::from(one.weight(pixel) != 0));
                    one.weighed(weights)
                })
                .collect();
            let batch = Batch::of(blocks);
            for plan in &PLANS {
                for keep in [false, true] {
                    for level in every_level() {
                        let fits = dispatch!(level, simd => {
                            super::blocks(simd, &batch, plan, (keep, true), NEVER)
                        });
                        for (lane, values) in once.iter().enumerate() {
                            let block = Block::parse(&fits.bytes[lane]);
                            let what = (level, plan, keep, values, block);
                            assert_eq!(fits.errors[lane], values.error(&block), "{what:?}");
                            let six = block.mode(source.signed()) == Mode::Six;
                            assert_eq!(fits.six >> lane & 1 == 1, six, "{what:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_block_is_the_same_whatever_lies_beside_it() {
    let mut random = Random(fresh(531));
    for source in SOURCES {
        let values = some(&mut random, source, 8 * LANES);
        for plan in &PLANS {
            for keep in [false, true] {
                let together = fitted(&values, plan, keep);
                for (values, together) in values.iter().zip(together) {
                    let alone = fitted(core::slice::from_ref(values), plan, keep);
                    assert_eq!(alone, [together], "{plan:?}, {keep}: {values:?}");
                }
            }
        }
    }
}

#[test]
fn whole_numbers_seven_steps_apart_at_most_are_exact() {
    let mut random = Random(fresh(532));
    for source in [Source::Unorm8, Source::Snorm8] {
        for spread in 0..=7 {
            let values: Vec<Values> = (least(source)..=source.top() - spread)
                .map(|low| {
                    let mut raw = [(); 16].map(|()| low + random.below(spread as u64 + 1) as i32);
                    raw[random.below(8) as usize] = low;
                    raw[8 + random.below(8) as usize] = low + spread;
                    Values::new(source, raw, [1; 16])
                })
                .collect();
            for plan in &PLANS {
                for (values, block) in values.iter().zip(fitted(&values, plan, true)) {
                    assert_eq!(values.error(&block), 0, "{plan:?}: {values:?}");
                    if spread == 0 {
                        assert_eq!(block.ends[0], block.ends[1]);
                        assert_eq!(block.codes, [0; 16]);
                    }
                }
            }
        }
    }
}

#[test]
fn the_least_and_the_greatest_are_kept_where_asked() {
    let mut random = Random(fresh(533));
    for source in SOURCES {
        let mut values = some(&mut random, source, 32 * LANES);
        // A few of either beside values close by, which the mode with both
        // would else take for them.
        values.extend((0..8 * LANES).map(|_| {
            let near = [[0, 12], [244, 256]][random.below(2) as usize];
            let raw = core::array::from_fn(|_| match random.below(4) {
                0 => least(source),
                1 => source.top(),
                _ => between(&mut random, source, near),
            });
            Values::new(source, raw, weights(&mut random))
        }));
        for plan in &PLANS {
            for (values, block) in values.iter().zip(fitted(&values, plan, true)) {
                keeps(values, &block);
            }
        }
    }
}

#[test]
fn every_value_takes_the_nearest_the_block_has() {
    let mut random = Random(fresh(534));
    for source in SOURCES {
        let values = some(&mut random, source, 32 * LANES);
        for plan in &PLANS {
            for (values, block) in values.iter().zip(fitted(&values, plan, false)) {
                let signed = source.signed();
                let ends = if signed {
                    block.ends.map(signed_end)
                } else {
                    block.ends.map(i32::from)
                };
                let palette = source.scale().palette(block.mode(signed), ends);
                // Two as near, to a float's precision, may go either way.
                let least = values.nearest(&palette, false, u64::MAX);
                let least = least.expect("an error") as f64;
                let found = values.error(&block) as f64;
                assert!(
                    found <= least * 1.0001,
                    "{found} for {least}, {plan:?}: {values:?} as {block:?}"
                );
            }
        }
    }
}

#[test]
fn no_fit_is_better_than_the_best_and_each_plan_comes_nearer() {
    let mut random = Random(fresh(535));
    for source in SOURCES {
        let values = some(&mut random, source, 24 * LANES);
        let bests: Vec<u64> = values.iter().map(|one| best(one, false).error).collect();
        let [fastest, faster, fast, default] = PLANS.map(|plan| {
            let blocks = fitted(&values, &plan, false);
            let errors = values.iter().zip(&blocks);
            errors
                .map(|(values, block)| values.error(block))
                .collect::<Vec<u64>>()
        });
        // Each of the first three tries all that the one before it does, so
        // no block is worse, to the precision of the floats they judge by.
        // The last starts elsewhere, and is no worse than the best alone.
        for (before, after) in [
            (&fastest, &faster),
            (&faster, &fast),
            (&fast, &bests),
            (&default, &bests),
        ] {
            for ((values, &before), &after) in values.iter().zip(before).zip(after) {
                assert!(
                    after as f64 <= before as f64 * 1.0001,
                    "{after} after {before}: {values:?}"
                );
            }
        }
        // These are harder blocks than textures have: noise, and clusters
        // far apart.
        let [fast, default, bests] =
            [fast, default, bests].map(|errors| errors.iter().map(|&error| error as f64).sum());
        let (fast, default, bests): (f64, f64, f64) = (fast, default, bests);
        assert!(default < fast, "{source:?}: {default} after {fast}");
        let ratio = default / bests;
        assert!(ratio < 1.2, "{source:?}: {ratio} times the least error");
    }
}

#[test]
fn a_value_that_does_not_count_changes_no_endpoint() {
    let mut random = Random(fresh(536));
    for source in SOURCES {
        let (mut one, mut two) = (Vec::new(), Vec::new());
        for _ in 0..8 {
            for raw in blocks(&mut random, source) {
                let weights = weights(&mut random);
                let other = core::array::from_fn(|pixel| match weights[pixel] {
                    0 => between(&mut random, source, [0, 256]),
                    _ => raw[pixel],
                });
                one.push(Values::new(source, raw, weights));
                two.push(Values::new(source, other, weights));
            }
        }
        // No value counts in the last: any block will do, but the same one.
        one.push(Values::new(source, [0; 16], [0; 16]));
        two.push(Values::new(source, [source.top(); 16], [0; 16]));
        for plan in &PLANS {
            for keep in [false, true] {
                let blocks = [&one, &two].map(|values| fitted(values, plan, keep));
                for (one, two) in blocks[0].iter().zip(&blocks[1]) {
                    assert_eq!(one.ends, two.ends, "{plan:?}, {keep}");
                }
            }
        }
    }
}

#[test]
fn weights_of_one_are_no_weights() {
    let mut random = Random(fresh(537));
    for source in SOURCES {
        let raw: Vec<_> = (0..2).flat_map(|_| blocks(&mut random, source)).collect();
        // Eight times each weight is the same say, and another path.
        let [plain, heavy] = [1, 8].map(|weight| {
            let values = raw
                .iter()
                .map(|&raw| Values::new(source, raw, [weight; 16]));
            values.collect::<Vec<_>>()
        });
        for plan in &PLANS {
            for keep in [false, true] {
                let [plain, heavy] = [&plain, &heavy].map(|values| fitted(values, plan, keep));
                assert_eq!(plain, heavy, "{plan:?}, {keep}");
            }
        }
    }
}

#[test]
fn a_cut_out_uses_the_mode_with_both_extremes() {
    // Noise in the middle beside the channel's least and greatest: six
    // values between endpoints at the extremes are too few for it.
    let mut random = Random(fresh(538));
    for source in SOURCES {
        let raw = core::array::from_fn(|pixel| match pixel {
            0..5 => least(source),
            5..10 => source.top(),
            _ => between(&mut random, source, [110, 150]),
        });
        let values = Values::new(source, raw, [1; 16]);
        for plan in &PLANS[1..] {
            let block = fitted(&[values], plan, false)[0];
            assert_eq!(
                block.mode(source.signed()),
                Mode::Six,
                "{plan:?}: {block:?}"
            );
            keeps(&values, &block);
        }
    }
}
