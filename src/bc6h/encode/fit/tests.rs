//! The fit of a mode against every pair of endpoints there is, where there
//! are few enough to try, and what it promises of any block.

use std::vec::Vec;

use super::{Grid, Shapes, mode, shapes};
use crate::bc6h::encode::exhaustive::tests::{blocks, checked};
use crate::bc6h::encode::texels::Texels;
use crate::bc6h::palette::{between, value};
use crate::bc6h::tables::{MODES, row};
use crate::bc7::block::tests::Random;
use crate::bptc::WEIGHTS4;
use crate::testing::fresh;

/// The rows of the modes of one subset.
fn rows() -> impl Iterator<Item = usize> {
    [3, 7, 11, 15]
        .into_iter()
        .map(|number| row(number).unwrap())
}

/// Values of red alone that lie within some steps of the endpoints of the
/// mode of `grid`, green and blue counting for nothing.
fn red_alone(random: &mut Random, grid: &Grid) -> Texels {
    let step = grid.step
        * if grid.signed {
            31.0 / 32.0
        } else {
            31.0 / 64.0
        };
    let wide = 1 + (step * (2 + random.below(30)) as f64) as i32;
    let least = if grid.signed { -0x7BFF } else { 0 };
    let first = least + random.below((0x7BFF - least - wide) as u64) as i32;
    let pixels = core::array::from_fn(|_| {
        [first + random.below(wide as u64 + 1) as i32, 0, 0].map(|value| value as i16)
    });
    let mut texels = Texels::uniform(&pixels, grid.signed);
    texels.weights[1] = [0.0; 16];
    texels.weights[2] = [0.0; 16];
    texels
}

/// The least error of any block of the mode of `grid` for the red of
/// `texels`, by every pair of endpoints from as far below the values as they
/// are apart to as far above.
///
/// The best pair may lie further out yet, where a few values fall on places
/// close by each other. The search looks there too, so it may do better.
fn brute(texels: &Texels, grid: &Grid) -> f64 {
    let values = &texels.values[0];
    let end = |value: Option<&i32>| grid.nearest(grid.middle(*value.unwrap()));
    let (least, most) = (end(values.iter().min()), end(values.iter().max()));
    let beyond = 3 + most - least;
    let mut best = f64::INFINITY;
    for first in least - beyond..=most + beyond {
        for second in least - beyond..=most + beyond {
            if !grid.holds(0, [first, second]) {
                continue;
            }
            let wide = [first, second].map(|end| grid.wide(end));
            let decoded = WEIGHTS4.map(|w| value(between(wide, i32::from(w)), grid.signed));
            let mut error = 0.0;
            for (pixel, red) in values.iter().enumerate() {
                // The first pixel's index has no top bit.
                let count = if pixel == 0 { 8 } else { 16 };
                let near = decoded[..count].iter().map(|v| (v - red).abs());
                error += f64::from(near.min().unwrap()).powi(2);
                if error >= best {
                    break;
                }
            }
            best = best.min(error);
        }
    }
    best
}

/// One channel's best endpoints, against every pair. The search promises no
/// more than to be near, so it is held to have the best block of nearly all.
#[test]
fn a_channel_alone_has_the_best_endpoints_there_are() {
    let mut random = Random(fresh(65));
    let (mut count, mut best) = (0, 0);
    for signed in [false, true] {
        for row in rows() {
            let grid = Grid::new(row, signed);
            for _ in 0..6 {
                let texels = red_alone(&mut random, &grid);
                let least = brute(&texels, &grid);
                let found = mode(&texels, row, &shapes(&texels), f64::INFINITY).unwrap();
                assert!(
                    found.error <= 1.25 * least + 2.0,
                    "{} for {least}: {:?}",
                    found.error,
                    texels.values[0]
                );
                count += 1;
                best += usize::from(found.error <= least);
            }
        }
    }
    assert!(best * 10 >= count * 8, "{best} of {count} are the best");
}

#[test]
fn every_mode_keeps_its_promises_for_any_block() {
    let mut random = Random(fresh(66));
    for (texels, _) in blocks(&mut random, 1) {
        let shapes = shapes(&texels);
        for row in rows() {
            let fitted = mode(&texels, row, &shapes, f64::INFINITY).unwrap();
            assert_eq!(fitted.fields.row, row, "mode {}", MODES[row].number);
            checked(&texels, &fitted);
            // None is given that is no better than one there is.
            let none = mode(&texels, row, &shapes, fitted.error);
            assert!(none.is_none(), "{none:?} for {}", fitted.error);
        }
    }
}

#[test]
fn shapes_are_each_once_and_can_be_stored() {
    let mut random = Random(fresh(67));
    for (texels, _) in blocks(&mut random, 1) {
        let Shapes { kept, count } = shapes(&texels);
        let kept: Vec<_> = kept[..count].to_vec();
        assert_ne!(count, 0);
        for (n, shape) in kept.iter().enumerate() {
            assert!(shape[0] < 8 && shape.iter().all(|&index| index < 16));
            assert!(!kept[..n].contains(shape), "{shape:?} twice");
        }
    }
}
