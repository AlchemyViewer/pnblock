//! The search against one with none of its short cuts, and what is known
//! of the best block without a search.

use crate::testing::fresh;
use std::vec::Vec;

use super::best;
use crate::bc7::block::tests::Random;
use crate::profile::Profile;
use crate::rgtc::block::Channel;
use crate::rgtc::encode::values::tests::{SOURCES, on_scale};
use crate::rgtc::encode::values::{Source, Values};
use crate::rgtc::palette;
use crate::rgtc::reference;

/// The least value of `source`, not counting the one that means another.
pub(crate) fn least(source: Source) -> i32 {
    if source.signed() { -source.top() } else { 0 }
}

/// A random value of `source`, from `low` to `high` parts in 256 of the
/// way up its range.
pub(crate) fn between(random: &mut Random, source: Source, [low, high]: [u64; 2]) -> i32 {
    let range = (source.top() - least(source)) as u64;
    let [low, high] = [low, high].map(|part| range * part / 256);
    least(source) + (low + random.below(high - low + 1)) as i32
}

/// Blocks of `source` of the kinds that end differently: noise over the
/// whole range, over a part of it and over a sliver, two clusters, and any
/// of these with the least and the greatest value among them.
pub(crate) fn blocks(random: &mut Random, source: Source) -> Vec<[i32; 16]> {
    let mut blocks = Vec::new();
    for ranges in [
        [[0, 256], [0, 256]],
        [[90, 170], [90, 170]],
        [[128, 132], [128, 132]],
        [[20, 40], [200, 230]],
    ] {
        for extremes in [false, true] {
            blocks.push(core::array::from_fn(|_| match random.below(8) {
                0 if extremes => least(source),
                1 if extremes => source.top(),
                n => between(random, source, ranges[n as usize & 1]),
            }));
        }
    }
    blocks
}

/// Sixteen random weights, a quarter of them 0.
pub(crate) fn weights(random: &mut Random) -> [u8; 16] {
    core::array::from_fn(|_| match random.below(4) {
        0 => 0,
        _ => random.next() as u8,
    })
}

/// The least error of any block at all for `raw` by `weights`, and the
/// least distance between the endpoints of a block with it: every pair of
/// bytes, as the reference decoder reads it. The second is of the blocks
/// that keep the least and the greatest value.
fn brute(source: Source, raw: &[i32; 16], weights: &[u8; 16]) -> [(u64, u32); 2] {
    let scale = source.scale();
    let unit = scale.most / source.top();
    let mut found = [(u64::MAX, u32::MAX); 2];
    for ends in (0..=u16::MAX).map(u16::to_le_bytes) {
        let (palette, width) = if source.signed() {
            let [a, b] = ends.map(palette::signed_end);
            (
                palette::signed(Profile::Exact, ends[0], ends[1]),
                a.abs_diff(b),
            )
        } else {
            (
                palette::unsigned(Profile::Exact, ends[0], ends[1]),
                u32::from(ends[0].abs_diff(ends[1])),
            )
        };
        let palette = palette.map(|value| on_scale(source, value));
        let (mut error, mut kept) = (0, true);
        for (&value, &weight) in raw.iter().zip(weights) {
            let apart = palette.map(|entry| u64::from(entry.abs_diff(value * unit)));
            let apart = apart.into_iter().min().expect("eight entries");
            error += u64::from(weight) * apart * apart;
            let extreme = value == least(source) || value == source.top();
            kept &= !extreme || weight == 0 || apart == 0;
        }
        found[0] = found[0].min((error, width));
        if kept {
            found[1] = found[1].min((error, width));
        }
    }
    found
}

/// The distance between the endpoints of `block`.
fn width(source: Source, block: &Channel) -> u32 {
    if source.signed() {
        let [a, b] = block.ends.map(palette::signed_end);
        a.abs_diff(b)
    } else {
        u32::from(block.ends[0].abs_diff(block.ends[1]))
    }
}

#[test]
fn no_block_at_all_is_better() {
    let mut random = Random(fresh(520));
    for source in SOURCES {
        for raw in blocks(&mut random, source) {
            for weights in [[1; 16], weights(&mut random)] {
                let values = Values::new(source, raw, weights);
                let expected = brute(source, &raw, &weights);
                for (exact, expected) in [false, true].into_iter().zip(expected) {
                    let fitted = best(&values, exact);
                    assert_eq!(
                        (fitted.error, width(source, &fitted.block)),
                        expected,
                        "{source:?}, exact {exact}: {raw:?} by {weights:?}"
                    );
                    assert_eq!(values.error(&fitted.block), fitted.error);
                }
            }
        }
    }
}

#[test]
fn a_block_of_one_value_an_endpoint_has_is_its_endpoints() {
    for source in SOURCES {
        // Signed, an endpoint's steps and those of 16 bits meet only at the
        // ends of the range and at 0.
        let step = match source {
            Source::Unorm8 | Source::Snorm8 => 1,
            Source::Unorm16 => 257,
            Source::Snorm16 => 32_767,
        };
        for value in (least(source)..=source.top()).step_by(step) {
            let fitted = best(&Values::new(source, [value; 16], [1; 16]), true);
            assert_eq!(fitted.error, 0, "{value} of {source:?}");
            assert_eq!(width(source, &fitted.block), 0, "{value} of {source:?}");
        }
    }
}

#[test]
fn a_block_of_two_values_of_eight_bits_is_exact() {
    let mut random = Random(fresh(521));
    for source in [Source::Unorm8, Source::Snorm8] {
        for _ in 0..300 {
            let pair = [(); 2].map(|()| between(&mut random, source, [0, 256]));
            let bits = random.next();
            let raw = core::array::from_fn(|pixel| pair[(bits >> pixel) as usize & 1]);
            let fitted = best(&Values::new(source, raw, [1; 16]), false);
            assert_eq!(fitted.error, 0, "{pair:?} of {source:?}");
        }
    }
}

#[test]
fn a_value_that_does_not_count_changes_only_its_own_code() {
    let mut random = Random(fresh(522));
    for source in SOURCES {
        for raw in blocks(&mut random, source) {
            let weights = weights(&mut random);
            let other = core::array::from_fn(|pixel| match weights[pixel] {
                0 => between(&mut random, source, [0, 256]),
                _ => raw[pixel],
            });
            let [one, two] = [raw, other].map(|raw| best(&Values::new(source, raw, weights), true));
            assert_eq!(one.error, two.error);
            assert_eq!(one.block.ends, two.block.ends);
            for (pixel, &weight) in weights.iter().enumerate() {
                assert!(weight == 0 || one.block.codes[pixel] == two.block.codes[pixel]);
            }
        }
        let none = best(&Values::new(source, [0; 16], [0; 16]), true);
        assert_eq!(none.error, 0, "no value counts");
    }
}

#[test]
fn a_signed_block_never_has_an_endpoint_of_minus_128() {
    let mut random = Random(fresh(523));
    for source in [Source::Snorm8, Source::Snorm16] {
        let lowest = -source.top() - 1;
        for near in [0, 1, 40] {
            let raw = core::array::from_fn(|_| {
                let step = source.top() / 127;
                lowest + random.below(near * step as u64 + 1) as i32
            });
            let fitted = best(&Values::new(source, raw, [1; 16]), false);
            assert!(!fitted.block.ends.contains(&0x80), "{raw:?}");
            let decoded = reference::channel(Profile::Exact, true, &fitted.block.pack());
            assert!(decoded.iter().all(|value| value.num >= -value.den));
        }
    }
}
