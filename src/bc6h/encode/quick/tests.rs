//! The quick fit against what it promises of any block, and against the
//! search for the best.

use fearless_simd::dispatch;
use std::vec;
use std::vec::Vec;

use super::{Batch, Fits, LANES, Plan, Twos};
use crate::bc6h::encode::exhaustive::tests::{blocks, checked};
use crate::bc6h::encode::part::Part;
use crate::bc6h::encode::shapes::{Starts, shapes};
use crate::bc6h::encode::texels::Texels;
use crate::bc6h::encode::{Fitted, fit, read};
use crate::bc6h::fields::Fields;
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::bptc::PARTITIONS2;
use crate::encode::Effort;
use crate::testing::{fresh, host_levels};

/// The efforts that have a plan.
const EFFORTS: [Effort; 4] = [
    Effort::Fastest,
    Effort::Faster,
    Effort::Fast,
    Effort::Default,
];

/// The quick fit of up to sixteen blocks, all signed or none, at `level`: each
/// one's fields and its error by weights of 1 and 0.
fn quick(level: fearless_simd::Level, effort: Effort, texels: &[Texels]) -> Vec<Fitted> {
    let mut batch = Batch::new();
    for lane in 0..LANES {
        read::put(&texels[lane.min(texels.len() - 1)], lane, &mut batch);
    }
    let plan = Plan::of(effort);
    let mut fits = Fits::new();
    let mut twos = Twos::new();
    let twos = plan.has_two().then_some(&mut twos);
    dispatch!(level, simd => if texels[0].signed {
        batch.blocks::<_, true>(simd, plan, true, &mut fits, twos);
    } else {
        batch.blocks::<_, false>(simd, plan, true, &mut fits, twos);
    });
    (0..texels.len())
        .map(|lane| Fitted {
            fields: Fields::parse(&fits.block(lane)).expect("a mode that is not reserved"),
            error: fits.error(lane) as f64,
        })
        .collect()
}

/// Random blocks of each format, in runs of up to sixteen.
fn runs(random: &mut Random, count: usize) -> Vec<Vec<Texels>> {
    let all = blocks(random, count);
    let mut runs = Vec::new();
    for signed in [false, true] {
        let own: Vec<_> = all
            .iter()
            .map(|(t, _)| *t)
            .filter(|t| t.signed == signed)
            .collect();
        runs.extend(own.chunks(LANES).map(<[_]>::to_vec));
    }
    runs
}

#[test]
fn every_block_keeps_its_promises_and_is_the_same_at_every_level() {
    let mut random = Random(fresh(82));
    for mut run in runs(&mut random, 24) {
        for absent in [false, true] {
            if absent {
                // As at an image's edge.
                for texels in &mut run {
                    let gone = random.below(16) as usize;
                    for weights in &mut texels.weights {
                        weights[gone..].fill(0.0);
                        weights[0] = 1.0;
                    }
                }
            }
            for effort in EFFORTS {
                let mut first: Option<Vec<Fitted>> = None;
                for level in host_levels() {
                    let found = quick(level, effort, &run);
                    for (texels, fitted) in run.iter().zip(&found) {
                        checked(texels, fitted);
                        let subsets = MODES[fitted.fields.row].subsets();
                        assert!(subsets == 1 || effort != Effort::Fastest);
                        if texels.solid().is_some() {
                            assert!(fitted.error <= 0.0, "{texels:?}");
                        }
                    }
                    let first = first.get_or_insert_with(|| found.clone());
                    for (a, b) in first.iter().zip(&found) {
                        assert_eq!(a.fields, b.fields, "{level:?} {effort:?}");
                    }
                }
            }
        }
    }
}

/// A block of one colour, with the channels it can have beside each other: a 0
/// is exact in every mode, and must not make up for what the others are off by.
#[test]
fn every_half_float_alone_is_exact() {
    let level = host_levels()[0];
    for signed in [false, true] {
        let least = if signed { -0x7BFF } else { 0 };
        for beside in 0..4 {
            let mut values = least..=0x7BFF;
            loop {
                let color = |v: i16| match beside {
                    0 => [v, v / 2, (0x7BFF - v.abs()) / 3],
                    1 => [v, 0, 0],
                    2 => [0, v, v],
                    _ => [v / 2, 0, if signed { -v } else { v }],
                };
                let run: Vec<Texels> = values
                    .by_ref()
                    .take(LANES)
                    .map(|v| Texels::uniform(&[color(v); 16], signed))
                    .collect();
                if run.is_empty() {
                    break;
                }
                for effort in [Effort::Fastest, Effort::Faster] {
                    for fitted in quick(level, effort, &run) {
                        assert!(fitted.error <= 0.0, "{fitted:?}");
                    }
                }
            }
        }
    }
}

/// The values of a block all but in one line leave nothing of the other two axes
/// but what rounding does, and the partitions are still told apart.
#[test]
fn a_step_between_two_greys_gets_two_lines() {
    let rows = [
        [22_889, 22_889, 15_246, 15_246],
        [23_180, 23_180, 15_537, 15_537],
        [23_471, 23_471, 15_828, 15_828],
        [23_762, 23_762, 16_119, 16_119],
    ];
    let block: [[i16; 3]; 16] = core::array::from_fn(|n| [rows[n / 4][n % 4]; 3]);
    for level in host_levels() {
        for effort in &EFFORTS[1..] {
            let [found] = quick(level, *effort, &[Texels::uniform(&block, false)])[..] else {
                unreachable!()
            };
            assert!(found.error < 50_000.0, "{effort:?} {found:?}");
        }
    }
}

/// Blocks whose ends are about as far apart as a mode can store them: every
/// difference has to fit its bits, whichever ends are moved at once, or the
/// block decodes to something else than was measured.
#[test]
fn ends_as_far_apart_as_a_mode_can_store_come_out_as_measured() {
    // The first two had such blocks once, which are few.
    for seed in [24, 41, fresh(93)] {
        ends_as_far_apart_as_can_be(seed);
    }
}

fn ends_as_far_apart_as_can_be(seed: u64) {
    let mut random = Random(seed);
    let level = host_levels()[0];
    for n in 0..400u64 {
        let signed = n % 2 == 1;
        // From a few steps to all there are.
        let far = 1i64 << (3 + n % 12);
        let run: Vec<Texels> = (0..LANES)
            .map(|_| {
                let mut corner = || {
                    let least = if signed { -0x7BFF } else { 0 };
                    let from = least + random.below((0x7BFF - least) as u64) as i64;
                    [0, 1, 2].map(|_| {
                        let to = from + random.below(2 * far as u64 + 1) as i64 - far;
                        to.clamp(least, 0x7BFF) as i16
                    })
                };
                let ends = [corner(), corner(), corner()];
                let two = [
                    ends[0],
                    ends[0].map(|v| v.saturating_add(7).min(0x7BFF)),
                    ends[1],
                    ends[2],
                ];
                let block = core::array::from_fn(|pixel| {
                    let half = usize::from(PARTITIONS2[n as usize % 32][pixel]);
                    two[2 * half + pixel % 2]
                });
                Texels::uniform(&block, signed)
            })
            .collect();
        for effort in EFFORTS {
            for (texels, fitted) in run.iter().zip(quick(level, effort, &run)) {
                checked(texels, &fitted);
            }
        }
    }
}

/// A gradient that comes to the top or the bottom of the range is as good as one
/// in the middle: no layout of the indices is taken for an end that a block
/// can't hold.
#[test]
fn a_gradient_to_the_end_of_the_range_is_as_good_as_any() {
    const MOST: i32 = 0x7BFF;
    let gradient = |signed: bool, color: &dyn Fn(i32) -> [i32; 3]| {
        let block = core::array::from_fn(|n| {
            let far = 300 * (n % 4 + n / 4) as i32;
            color(far).map(|value| value as i16)
        });
        Texels::uniform(&block, signed)
    };
    let level = host_levels()[0];
    for effort in &EFFORTS[1..] {
        let error = |texels: Texels| quick(level, *effort, &[texels])[0].error;
        for signed in [false, true] {
            let middle = error(gradient(signed, &|far| [9000 + far; 3]));
            let least = if signed { -MOST } else { 0 };
            for (n, color) in [
                (&|far| [MOST - far; 3]) as &dyn Fn(i32) -> [i32; 3],
                &|far| [MOST - 1800 + far; 3],
                &|far| [least + far; 3],
                &|far| [15_000 + far, 14_000 + far, least + 1800 - far],
                &|far| [MOST - 1800 + far, 9000, least + 1800 - far],
            ]
            .into_iter()
            .enumerate()
            {
                let error = error(gradient(signed, color));
                assert!(
                    error < 1.2 * middle,
                    "{n} {effort:?} {signed}: {error} for {middle}"
                );
            }
        }
    }
}

/// Nearly flat blocks of a signed image, which are nearest in the finest mode
/// though it can't store their ends as far apart as they are.
#[test]
fn a_block_a_little_too_wide_for_the_finest_mode_still_gets_it() {
    // Chosen: the fit is a quick one, and of any blocks this holds as a rule.
    let mut random = Random(94);
    let level = host_levels()[0];
    let run: Vec<Texels> = (0..LANES)
        .map(|_| {
            let base = [0, 1, 2].map(|_| -12_000 - random.below(4000) as i16);
            let block = core::array::from_fn(|pixel| {
                let along = (pixel as i16 * 12) / 15;
                base.map(|value| value + along + random.below(2) as i16)
            });
            Texels::uniform(&block, true)
        })
        .collect();
    for fitted in quick(level, Effort::Fastest, &run) {
        assert!(fitted.error < 250.0, "{fitted:?}");
    }
}

/// A block that is flat but for one pixel is about as near as if the odd one had
/// the others' colour, or nearer: they don't all pay for it.
#[test]
fn one_odd_pixel_does_not_cost_the_others() {
    let odd = |base: [i16; 3], other: [i16; 3], signed| {
        Texels::uniform(
            &core::array::from_fn(|n| if n == 6 { other } else { base }),
            signed,
        )
    };
    let apart = |texels: &Texels| -> f64 {
        let each = texels
            .values
            .map(|values| f64::from(values[6] - values[0]).powi(2));
        each.iter().sum()
    };
    let mut random = Random(fresh(95));
    let mut run = vec![odd([-15_547, -15, -23_606], [-15_571, -15, -23_606], true)];
    for n in 1..320 {
        let signed = n / 16 % 2 == 0;
        let least = if signed { -0x7B00 } else { 0x100 };
        let base = [0, 1, 2].map(|_| least + random.below((0x7B00 - least) as u64) as i64);
        let far = 1 << (1 + random.below(6));
        let other = base.map(|value| value + random.below(2 * far + 1) as i64 - far as i64);
        run.push(odd(base.map(|v| v as i16), other.map(|v| v as i16), signed));
    }
    let level = host_levels()[0];
    for effort in EFFORTS {
        for run in run.chunks(LANES) {
            for (texels, fitted) in run.iter().zip(quick(level, effort, run)) {
                let most = 1.5 * apart(texels) + 12.0 * 16.0;
                assert!(
                    fitted.error <= most,
                    "{effort:?} {fitted:?} {}",
                    apart(texels)
                );
            }
        }
    }
}

/// Only how the weights of a block are to each other counts.
#[test]
fn weights_of_any_size_come_to_the_same() {
    let mut random = Random(fresh(92));
    let level = host_levels()[0];
    for mut run in runs(&mut random, 8) {
        for texels in &mut run {
            for weight in texels.weights.as_flattened_mut() {
                *weight = random.below(8) as f64 / 8.0;
            }
        }
        for effort in EFFORTS {
            let found = quick(level, effort, &run);
            // Powers of 2, by which no weight is rounded.
            for scale in [f64::exp2(-100.0), f64::exp2(100.0)] {
                let mut scaled = run.clone();
                for texels in &mut scaled {
                    for weight in texels.weights.as_flattened_mut() {
                        *weight *= scale;
                    }
                }
                for (a, b) in found.iter().zip(quick(level, effort, &scaled)) {
                    assert_eq!(a.fields, b.fields, "{effort:?}");
                }
            }
        }
    }
}

/// A block is the same beside blocks that lack pixels, and in any lane.
#[test]
fn a_block_is_its_own() {
    let mut random = Random(fresh(90));
    let level = host_levels()[0];
    for run in runs(&mut random, 40) {
        for effort in EFFORTS {
            let alone = quick(level, effort, &run);
            let mut mixed = run.clone();
            mixed.reverse();
            for texels in mixed.iter_mut().step_by(3) {
                for weights in &mut texels.weights {
                    weights[random.below(15) as usize + 1..].fill(0.0);
                }
            }
            let mixed = quick(level, effort, &mixed);
            for (n, (own, other)) in alone.iter().zip(mixed.iter().rev()).enumerate() {
                let lane = run.len() - 1 - n;
                if lane % 3 != 0 {
                    assert_eq!(own.fields, other.fields, "{effort:?} {n}");
                    assert!((own.error - other.error).abs() < 0.5);
                }
            }
        }
    }
}

/// More effort is less error, over many blocks if not in each.
#[test]
fn each_effort_is_better_than_the_last() {
    // Chosen: of any blocks this holds as a rule.
    let mut random = Random(91);
    let level = host_levels()[0];
    let mut errors = [0.0; 4];
    for run in runs(&mut random, 120) {
        for (all, effort) in errors.iter_mut().zip(EFFORTS) {
            // By how much each block is off as a whole, so that no few count
            // for all of it.
            for fitted in quick(level, effort, &run) {
                *all += logarithm(fitted.error);
            }
        }
    }
    assert!(
        errors.windows(2).all(|pair| pair[1] < pair[0]),
        "{errors:?}"
    );
}

/// About the binary logarithm of an error and one more.
fn logarithm(error: f64) -> f64 {
    let bits = (error + 1.0).to_bits();
    (bits >> 52) as f64 + (bits & ((1 << 52) - 1)) as f64 / (1u64 << 52) as f64
}

/// Weights of any kind: what the fit makes of them is held to the best of one
/// subset by the same weights.
#[test]
fn weights_are_what_the_fit_goes_by() {
    for effort in [Effort::Fastest, Effort::Default] {
        weighted(effort);
    }
}

fn weighted(effort: Effort) {
    // Chosen: the fit is a quick one, and of any blocks this holds as a rule.
    let mut random = Random(83);
    let level = host_levels()[0];
    let (mut by, mut alike, mut best) = (0.0, 0.0, 0.0);
    for mut run in runs(&mut random, 6) {
        let uniform = quick(level, effort, &run);
        for texels in &mut run {
            // One channel counts for far more than the others, and one pixel in
            // four for far less.
            let most = random.below(3) as usize;
            for (channel, weights) in texels.weights.iter_mut().enumerate() {
                for (pixel, weight) in weights.iter_mut().enumerate() {
                    *weight = if channel == most { 1.0 } else { 1.0 / 64.0 };
                    *weight *= if pixel % 4 == 1 { 1.0 / 64.0 } else { 1.0 };
                }
            }
        }
        for ((texels, own), uniform) in run.iter().zip(quick(level, effort, &run)).zip(uniform) {
            by += texels.measured(own.fields).error;
            alike += texels.measured(uniform.fields).error;
            best += one_subset(texels);
        }
    }
    assert!(by < 0.8 * alike, "{by} by the weights, {alike} without");
    assert!(by < 2.0 * best, "{by} by the weights, {best} at best");
}

/// The least error of one subset, by the search for it.
fn one_subset(texels: &Texels) -> f64 {
    let part = Part::whole(texels);
    let starts = Starts {
        insets: &[0.0, 0.05],
        drawn: 60,
    };
    let shapes = shapes(&part, &starts);
    let rows = (0..MODES.len()).filter(|&row| MODES[row].subsets() == 1);
    let fits = rows.filter_map(|row| fit::mode(texels, &part, &shapes, row, f64::INFINITY));
    fits.map(|fitted| fitted.error)
        .fold(f64::INFINITY, f64::min)
}
