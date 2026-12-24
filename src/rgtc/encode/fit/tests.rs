//! The fits against the best block there is, against each other, and at
//! every level.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, f32x16, i16x32};

use super::bytes::{ByteBatch, factor, place};
use super::floats::FloatBatch;
use super::{Batch, Begun, Fits, How, LANES, NEVER, Plan, Stage};
use crate::bc7::block::tests::Random;
use crate::level::{best as best_level, every_level};
use crate::rgtc::block::{Block, Mode};
use crate::rgtc::encode::exhaustive::best;
use crate::rgtc::encode::exhaustive::tests::{between, blocks, least, weights};
use crate::rgtc::encode::values::tests::SOURCES;
use crate::rgtc::encode::values::{Source, Values};
use crate::rgtc::palette::signed_end;

const PLANS: [Plan; 4] = [Plan::FASTEST, Plan::FASTER, Plan::FAST, Plan::DEFAULT];

/// Random weights for values of `source`: only whether each counts, for those
/// of 8 bits, which are all that an image gives any.
fn weights_for(random: &mut Random, source: Source) -> [u8; 16] {
    let weights = weights(random);
    if source.whole() {
        weights.map(|weight| weight.min(1))
    } else {
        weights
    }
}

/// `count` random blocks of `source`, of every kind the search is tested
/// on, a third of them with weights.
fn some(random: &mut Random, source: Source, count: usize) -> Vec<Values> {
    let mut some = Vec::new();
    while some.len() < count {
        for raw in blocks(random, source) {
            let weights = match random.below(3) {
                0 => weights_for(random, source),
                _ => [1; 16],
            };
            some.push(Values::new(source, raw, weights));
        }
    }
    some.truncate(count);
    some
}

/// Up to sixteen blocks of `values` fitted to `plan`, as an encode fits them:
/// those of 8 bits as bytes, and those of 16 as floats. Where `least` or more
/// are exact by rule, the others are left.
fn fits(level: Level, values: &[Values], plan: &Plan, how: How, least: u32) -> Fits {
    fn of<B: Batch>(level: Level, values: &[Values], plan: &Plan, how: How, least: u32) -> Fits {
        let mut batch = B::new(values[0].source());
        batch.put(values.iter().copied());
        let stage = Stage::New {
            exact: least,
            second: 0,
            begun: &mut Begun::default(),
        };
        dispatch!(level, simd => batch.blocks(simd, plan, how, stage))
    }
    if values[0].source().whole() {
        of::<ByteBatch>(level, values, plan, how, least)
    } else {
        of::<FloatBatch>(level, values, plan, how, least)
    }
}

/// The bytes of [`fits`].
pub(crate) fn fit(level: Level, values: &[Values], plan: &Plan, keep: bool) -> [[u8; 8]; LANES] {
    let how = How {
        keep,
        measured: false,
    };
    let fits = fits(level, values, plan, how, NEVER);
    core::array::from_fn(|lane| *fits.block(lane))
}

/// The blocks `plan` fits to `values`, sixteen at a time.
fn fitted(values: &[Values], plan: &Plan, keep: bool) -> Vec<Block> {
    let batches = values.chunks(LANES).flat_map(|values| {
        let bytes = fit(best_level(), values, plan, keep);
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
            for plan in &PLANS {
                for keep in [false, true] {
                    let expected = fit(best_level(), batch, plan, keep);
                    for level in every_level() {
                        let found = fit(level, batch, plan, keep);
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
            for plan in &PLANS {
                for keep in [false, true] {
                    let how = How {
                        keep,
                        measured: true,
                    };
                    for level in every_level() {
                        let fits = fits(level, blocks, plan, how, NEVER);
                        assert_eq!(fits.done, u16::MAX);
                        for (lane, values) in once.iter().enumerate() {
                            let block = Block::parse(fits.block(lane));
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
            Values::new(source, raw, weights_for(&mut random, source))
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
                // Two as near may go either way: to a float's precision, or
                // among bytes to a 64th of a part, whose squares are then at
                // most (33 / 31)^2 apart.
                let near = if source.whole() { 1.134 } else { 1.0001 };
                let least = values.nearest(&palette, false, u64::MAX);
                let least = least.expect("an error") as f64;
                let found = values.error(&block) as f64;
                assert!(
                    found <= least * near,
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
                let weights = weights_for(&mut random, source);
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
fn weights_all_alike_are_no_weights() {
    let mut random = Random(fresh(537));
    // An image's own values of 8 bits have no weights but these.
    for source in SOURCES.into_iter().filter(|source| !source.whole()) {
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
        for plan in &PLANS {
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

/// How many times what the best blocks lose of `values` those fitted to each
/// of `plans` do, all together.
fn ratios<const N: usize>(values: &[Values], plans: [Plan; N]) -> [f64; N] {
    let least: u64 = values.iter().map(|one| best(one, false).error).sum();
    plans.map(|plan| {
        let blocks = fitted(values, &plan, false);
        let errors = values.iter().zip(&blocks);
        let error: u64 = errors.map(|(values, block)| values.error(block)).sum();
        error as f64 / least as f64
    })
}

/// A gradient along one axis: four values, a row or a column of each, all
/// but as far from one to the next. They are nearly exact between endpoints
/// well outside them, and far off between any near the first and the last.
#[test]
fn a_gradient_along_an_axis_comes_near_the_best() {
    let mut random = Random(fresh(543));
    for source in SOURCES {
        let step = source.scale().end / source.scale().value;
        let values: Vec<Values> = (0..16 * LANES)
            .map(|_| {
                let first = between(&mut random, source, [70, 100]);
                let apart = step * (4 + random.below(12) as i32);
                let four = [0, 1, 2, 3].map(|n| first + n * apart + random.below(2) as i32);
                let down = random.below(2) == 0;
                let raw =
                    core::array::from_fn(|pixel| four[if down { pixel / 4 } else { pixel % 4 }]);
                Values::new(source, raw, [1; 16])
            })
            .collect();
        // Values of 16 bits lose next to nothing in the best blocks, and
        // endpoints a step off cost them the more for it.
        let most = if source.whole() { 2.0 } else { 6.0 };
        let ratios = ratios(&values, PLANS);
        assert!(
            ratios.iter().all(|&ratio| ratio < most),
            "{source:?}: {ratios:?}"
        );
    }
}

/// Values at the channel's least or its greatest and close by, and one far
/// from both: the second mode has the first and an endpoint for the last,
/// so that its other endpoint is free for those close by.
#[test]
fn values_close_by_an_extreme_get_an_endpoint() {
    let mut random = Random(fresh(544));
    for source in SOURCES {
        let step = source.scale().end / source.scale().value;
        let values: Vec<Values> = (0..16 * LANES)
            .map(|_| {
                let [end, inwards] = match random.below(2) {
                    0 => [least(source), step],
                    _ => [source.top(), -step],
                };
                let raw = core::array::from_fn(|pixel| match pixel {
                    0 => between(&mut random, source, [20, 236]),
                    1..6 => end,
                    _ => end + inwards * random.below(5) as i32,
                });
                Values::new(source, raw, [1; 16])
            })
            .collect();
        let ratios = ratios(&values, [Plan::FAST, Plan::DEFAULT]);
        assert!(
            ratios.iter().all(|&ratio| ratio < 1.2),
            "{source:?}: {ratios:?}"
        );
    }
}

/// A batch told to leave the blocks that aren't exact by rule leaves just
/// those, and makes of the others what a fit of the whole batch does.
#[test]
fn a_batch_leaves_only_what_the_rule_does_not_settle() {
    let mut random = Random(fresh(541));
    let how = How {
        keep: true,
        measured: true,
    };
    for source in SOURCES {
        for _ in 0..40 {
            let spread = 1 + random.below(14) as i32;
            let values: Vec<Values> = (0..LANES)
                .map(|_| {
                    let low = least(source) + random.below(100) as i32;
                    let raw = [(); 16].map(|()| low + random.below(spread as u64 + 1) as i32);
                    Values::new(source, raw, [1; 16])
                })
                .collect();
            let whole = fits(best_level(), &values, &Plan::DEFAULT, how, NEVER);
            for level in every_level() {
                let some = fits(level, &values, &Plan::DEFAULT, how, 1);
                for (lane, values) in values.iter().enumerate() {
                    let steps = (0..16).map(|pixel| values.steps(pixel));
                    let (low, high) = steps.fold((f32::MAX, f32::MIN), |(low, high), step| {
                        (low.min(step), high.max(step))
                    });
                    let settled = source.whole() && high - low <= 7.0;
                    let done = some.done >> lane & 1 == 1;
                    if source.whole() && some.done != u16::MAX {
                        assert_eq!(done, settled, "{values:?}");
                    }
                    if done {
                        assert_eq!(some.block(lane), whole.block(lane), "{values:?}");
                        assert_eq!(some.errors[lane], whole.errors[lane], "{values:?}");
                        assert_eq!(some.six >> lane & 1, whole.six >> lane & 1);
                    }
                }
            }
        }
    }
}

/// Blocks left once the first mode is searched, and gathered with others for
/// the second, come out as they do from one fit.
#[test]
fn a_block_left_for_the_second_mode_comes_out_the_same() {
    fn check<B: Batch>(random: &mut Random, source: Source) {
        let how = How {
            keep: random.below(2) == 0,
            measured: true,
        };
        for plan in &PLANS {
            let values = some(random, source, 6 * LANES);
            let mut left = 0;
            for level in every_level() {
                // Those left, from the last lane down.
                let mut places = Vec::new();
                let (mut gathered, mut found) = (B::new(source), Begun::default());
                let whole: Vec<Fits> = values
                    .chunks(LANES)
                    .map(|values| fits(level, values, plan, how, NEVER))
                    .collect();
                for (n, values) in values.chunks(LANES).enumerate() {
                    let mut batch = B::new(source);
                    batch.put(values.iter().copied());
                    let mut begun = Begun::default();
                    let stage = Stage::New {
                        exact: NEVER,
                        second: [4, NEVER][n % 2],
                        begun: &mut begun,
                    };
                    let some = dispatch!(level, simd => batch.blocks(simd, plan, how, stage));
                    assert_eq!(some.done, !some.begun);
                    for lane in (0..LANES).rev() {
                        if some.done >> lane & 1 == 1 {
                            same(&some, lane, &whole[n], lane);
                        } else if places.len() < LANES {
                            gathered.take(places.len(), &batch, lane);
                            found.take(places.len(), &begun, lane);
                            places.push((n, lane));
                        }
                    }
                }
                left += places.len();
                if places.is_empty() {
                    continue;
                }
                gathered.fill(places.len());
                found.fill(places.len());
                let stage = Stage::Begun(&found);
                let fits = dispatch!(level, simd => gathered.blocks(simd, plan, how, stage));
                assert_eq!((fits.done, fits.begun), (u16::MAX, 0));
                for (at, &(n, lane)) in places.iter().enumerate() {
                    same(&fits, at, &whole[n], lane);
                }
            }
            // A plan that searches nothing leaves nothing.
            assert_eq!(left == 0, plan.starts.is_empty(), "{plan:?}");
        }
    }
    /// Holds the block in lane `a` of `one` to that in lane `b` of `two`.
    fn same(one: &Fits, a: usize, two: &Fits, b: usize) {
        assert_eq!(one.block(a), two.block(b));
        assert_eq!(one.errors[a], two.errors[b]);
        assert_eq!(one.six >> a & 1, two.six >> b & 1);
    }
    let mut random = Random(fresh(542));
    for source in SOURCES {
        if source.whole() {
            check::<ByteBatch>(&mut random, source);
        } else {
            check::<FloatBatch>(&mut random, source);
        }
    }
}

/// Every value between every two endpoints takes its nearest place, or one of
/// two that it is half way between to within a 64th of a part.
#[test]
fn every_byte_between_every_two_endpoints_takes_the_nearest_place() {
    fn places<S: Simd>(simd: S, over: [i16; 32], parts: f32, span: f32) -> [i16; 32] {
        let factor = factor(simd, f32x16::splat(simd, parts), f32x16::splat(simd, span));
        *place(simd, i16x32::load_array(simd, over), factor).as_array()
    }
    for (parts, least) in [(5, 0), (7, 1)] {
        for span in least..=255_i32 {
            for first in (0..=span).step_by(32) {
                let over = core::array::from_fn(|n| (first + n as i32).min(span));
                let found = over.map(|over: i32| over as i16);
                let found = dispatch!(best_level(), simd => {
                    places(simd, found, parts as f32, span as f32)
                });
                for (over, found) in over.into_iter().zip(found) {
                    let what = (parts, span, over, found);
                    assert!((0..=parts).contains(&i32::from(found)), "{what:?}");
                    // Twice how far it is from there, in shares of a part.
                    let apart = 2 * (over * parts - i32::from(found) * span).abs();
                    assert!(32 * apart <= 33 * span, "{what:?}");
                    if over == span && span != 0 {
                        assert_eq!(i32::from(found), parts, "{what:?}");
                    }
                }
            }
        }
    }
}
