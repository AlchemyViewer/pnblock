//! The sums against the error they stand for, and against other endpoints.

use super::{Part, Sums};
use crate::bc6h::encode::exhaustive::tests::blocks;
use crate::bc7::block::tests::Random;
use crate::bptc::{ANCHORS2, PARTITIONS2};
use crate::testing::fresh;

/// The parts of `random` blocks, with random weights, each with indices for
/// its pixels.
fn parts(random: &mut Random) -> impl Iterator<Item = (Part, [u8; 16])> {
    blocks(random, 1).into_iter().flat_map(|(mut texels, _)| {
        for weight in texels.weights.as_flattened_mut() {
            *weight = [0.0, 0.25, 1.0, 3.0][random.below(4) as usize];
        }
        let partition = random.below(32) as usize;
        let parts = [
            Part::whole(&texels),
            Part::half(&texels, partition, 0),
            Part::half(&texels, partition, 1),
        ];
        parts.map(|part| {
            let mut shape = [0; 16];
            for index in &mut shape[..part.count] {
                *index = random.below(part.levels.len() as u64) as u8;
            }
            (part, shape)
        })
    })
}

#[test]
fn a_part_has_the_pixels_of_its_subset_and_its_anchor_first() {
    let mut random = Random(fresh(72));
    let (texels, _) = blocks(&mut random, 1)[0];
    for partition in 0..32 {
        let mut all = [0; 16];
        for subset in 0..2 {
            let part = Part::half(&texels, partition, subset);
            let anchor = if subset == 0 { 0 } else { ANCHORS2[partition] };
            assert_eq!(part.pixels[0], anchor);
            for (n, &pixel) in part.pixels[..part.count].iter().enumerate() {
                let pixel = usize::from(pixel);
                assert_eq!(PARTITIONS2[partition][pixel], subset);
                all[pixel] += 1;
                for channel in 0..3 {
                    let value = f64::from(texels.values[channel][pixel]);
                    assert!((part.values[channel][n] - value).abs() < 0.5);
                }
            }
        }
        assert_eq!(all, [1; 16], "partition {partition}");
    }
}

/// The error of `ends` for a channel of `part` by the indices `shape`.
fn error(part: &Part, channel: usize, shape: &[u8; 16], ends: [f64; 2]) -> f64 {
    let weights = &part.weights[channel];
    let none = weights[..part.count].iter().sum::<f64>() <= 0.0;
    (0..part.count)
        .map(|n| {
            let far = f64::from(part.level(shape, n)) / 64.0;
            let d = ends[0] * (1.0 - far) + ends[1] * far - part.values[channel][n];
            // Where no pixel counts all do.
            (if none { 1.0 } else { weights[n] }) * d * d
        })
        .sum()
}

#[test]
fn no_endpoints_are_better_than_the_sums_answers() {
    let mut random = Random(fresh(73));
    let parts: std::vec::Vec<_> = parts(&mut random).collect();
    for (part, shape) in parts {
        for channel in 0..3 {
            let sums = Sums::of(&part, channel, &part.values[channel], &shape);
            let at = |ends| error(&part, channel, &shape, ends);
            let some = at([0.0; 2]);
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (some + 1.0);
            let mut end = || random.below(80_000) as f64 - 40_000.0;
            let (answer, other) = (sums.answer(), [end(), end()]);
            assert!(close(sums.error(other) + some, at(other)));
            assert!(at(answer) <= at(other) + 1e-6 * some + 1e-6);

            let range = [end(), end()];
            let range = [range[0].min(range[1]), range[0].max(range[1])];
            let within = sums.within(range);
            let part_of = |t: f64| range[0] + t * (range[1] - range[0]);
            assert!(within.iter().all(|e| (range[0]..=range[1]).contains(e)));
            let second = sums.second(answer[0], range);
            for _ in 0..8 {
                let t = random.below(1001) as f64 / 1000.0;
                let u = random.below(1001) as f64 / 1000.0;
                let most = |ends| at(ends) + 1e-6 * some + 1e-6;
                assert!(at(within) <= most([part_of(t), part_of(u)]));
                assert!(at([answer[0], second]) <= most([answer[0], part_of(t)]));
            }
        }
    }
}
