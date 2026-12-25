//! Where the fits begin, and what no fit can better.

use std::vec::Vec;

use super::{Starts, off_the_line, shapes};
use crate::bc6h::encode::exhaustive::tests::blocks;
use crate::bc6h::encode::part::Part;
use crate::bc7::block::tests::Random;
use crate::testing::fresh;

const STARTS: Starts = Starts {
    insets: &[-0.1, 0.0, 0.1],
    drawn: 40,
};

#[test]
fn shapes_are_each_once_and_none_betters_how_far_off_the_line_the_values_are() {
    let mut random = Random(fresh(67));
    for (mut texels, name) in blocks(&mut random, 1) {
        for weighed in [false, true] {
            if weighed {
                // A number for each pixel and channel, some of them 0.
                for weight in texels.weights.as_flattened_mut() {
                    *weight = [0.0, 0.01, 0.5, 1.0, 7.0][random.below(5) as usize];
                }
            }
            let partition = random.below(32) as usize;
            for part in [
                Part::whole(&texels),
                Part::half(&texels, partition, 0),
                Part::half(&texels, partition, 1),
            ] {
                let shapes = shapes(&part, &STARTS);
                let kept: Vec<_> = shapes.kept().collect();
                assert_ne!(kept.len(), 0, "{name}");
                assert!(kept.is_sorted_by(|a, b| a.0 <= b.0), "{name}");
                for (n, (_, shape)) in kept.iter().enumerate() {
                    assert!(part.storable(shape));
                    let (own, past) = shape.split_at(part.count);
                    assert!(own.iter().all(|&i| usize::from(i) < part.levels.len()));
                    assert!(past.iter().all(|&i| i == 0));
                    assert!(!kept[..n].iter().any(|(_, other)| other == shape));
                }
                // The shapes of two colours are put first, with no error of
                // their own, and only they may be under what no fit betters.
                let off = off_the_line(&part);
                let least = shapes.error();
                assert!(
                    part.second().is_some() || off <= least * (1.0 + 1e-9) + 1e-6,
                    "{name}: {off} is over {least}"
                );
            }
        }
    }
}
