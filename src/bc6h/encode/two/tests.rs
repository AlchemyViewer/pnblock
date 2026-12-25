//! A channel's four endpoints against every four there are, and what the fit
//! of two subsets promises of any block.

use super::{Halves, beyond, four};
use crate::bc6h::encode::exhaustive::tests::{blocks, checked};
use crate::bc6h::encode::fit::{held, targets};
use crate::bc6h::encode::grid::Grid;
use crate::bc6h::encode::texels::Texels;
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::testing::fresh;

/// The rows of the modes of two subsets.
fn rows() -> impl Iterator<Item = usize> {
    (0..MODES.len()).filter(|&row| MODES[row].subsets() == 2)
}

/// Every first endpoint in a range, with the best of the others that the mode
/// can store beside it: the error of a channel's best four.
fn brute(
    halves: &Halves,
    grid: &Grid,
    shapes: &[[u8; 16]; 2],
    range: core::ops::RangeInclusive<i32>,
) -> f64 {
    let error =
        |half: usize, pair, limit| held(&halves.parts[half], grid, 0, pair, &shapes[half], limit);
    let mut best = f64::INFINITY;
    for first in range.clone() {
        let may = |end: &i32| grid.holds(0, [first, *end]);
        let mut one = f64::INFINITY;
        for end in range.clone().filter(may) {
            one = one.min(error(0, [first, end], one));
        }
        if one >= best {
            continue;
        }
        let mut other = f64::INFINITY;
        for a in range.clone().filter(may) {
            for b in range.clone().filter(may) {
                other = other.min(error(1, [a, b], other));
            }
        }
        best = best.min(one + other);
    }
    best
}

#[test]
fn a_channels_four_endpoints_are_the_best_there_are() {
    let mut random = Random(fresh(74));
    let (mut count, mut best) = (0, 0);
    for signed in [false, true] {
        for row in rows() {
            let grid = Grid::of(&MODES[row], signed);
            for _ in 0..4 {
                // Values some steps of an endpoint apart, near and far from
                // what the mode can store.
                let step = grid.step * if signed { 31.0 / 32.0 } else { 31.0 / 64.0 };
                let wide = (step * (1 + random.below(24)) as f64) as i32;
                let least = if signed { -0x7BFF } else { 0 };
                let from = least + random.below((0x7BFF - least - wide) as u64) as i32;
                let pixels = core::array::from_fn(|_| {
                    [(from + random.below(wide as u64 + 1) as i32) as i16, 0, 0]
                });
                let texels = Texels::uniform(&pixels, signed);
                let halves = Halves::of(&texels, random.below(32) as u8);
                let shapes = halves.parts.each_ref().map(|part| {
                    let mut shape = [0; 16];
                    for index in &mut shape[..part.count] {
                        *index = random.below(8) as u8;
                    }
                    shape
                });
                let near = |value: i32| grid.nearest(grid.middle(f64::from(value)));
                let range = near(from) - 6..=near(from + wide) + 6;
                let least = brute(&halves, &grid, &shapes, range);
                let targets = halves.parts.each_ref().map(|part| targets(part, &grid));
                let ends = four(&halves.parts, &grid, 0, &targets, &shapes);
                let [[first, end], [a, b]] = ends;
                assert!([end, a, b].iter().all(|&end| grid.holds(0, [first, end])));
                let found: f64 = (0..2)
                    .map(|half| {
                        let part = &halves.parts[half];
                        held(part, &grid, 0, ends[half], &shapes[half], f64::INFINITY)
                    })
                    .sum();
                assert!(
                    found <= 1.1 * least + 2.0,
                    "mode {}, signed {signed}: {found} for {least}",
                    MODES[row].number
                );
                count += 1;
                best += usize::from(found <= least);
            }
        }
    }
    assert!(best * 10 >= count * 8, "{best} of {count} are the best");
}

#[test]
fn every_mode_keeps_its_promises_for_any_block() {
    let mut random = Random(fresh(75));
    for (texels, _) in blocks(&mut random, 1) {
        let partition = random.below(32) as u8;
        let halves = Halves::of(&texels, partition);
        let shapes = halves.shapes();
        for row in rows() {
            let bits = MODES[row].endpoint_bits;
            let free = halves.free(&shapes, bits, texels.signed);
            let fitted = halves.mode(&texels, (&shapes, &free), row, f64::INFINITY);
            let fitted = fitted.unwrap();
            assert_eq!(fitted.fields.row, row);
            assert_eq!(fitted.fields.partition, partition);
            checked(&texels, &fitted);
            // None is given that is no better than one there is.
            let none = halves.mode(&texels, (&shapes, &free), row, fitted.error);
            assert!(none.is_none(), "{none:?} for {}", fitted.error);
        }
    }
}

#[test]
fn an_ideal_is_beyond_where_its_root_is() {
    let mut random = Random(fresh(76));
    for _ in 0..10_000 {
        let mut number = || (random.below(1000) as f64).powi(2);
        let (ideal, slack, best) = (number(), number(), number());
        let expected = ideal.sqrt() >= slack.sqrt() + best.sqrt();
        assert_eq!(
            beyond(ideal, slack, best),
            expected,
            "{ideal} {slack} {best}"
        );
    }
}
