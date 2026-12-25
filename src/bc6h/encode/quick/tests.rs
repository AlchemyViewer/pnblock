//! The quick fit against what it promises of any block, and against the
//! search for the best.

use fearless_simd::dispatch;
use std::vec::Vec;

use super::{Batch, Fits, LANES, Plan};
use crate::bc6h::encode::exhaustive::tests::{blocks, checked};
use crate::bc6h::encode::part::Part;
use crate::bc6h::encode::shapes::{Starts, shapes};
use crate::bc6h::encode::texels::Texels;
use crate::bc6h::encode::{Fitted, fit, read};
use crate::bc6h::fields::Fields;
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::testing::{fresh, host_levels};

/// The quick fit of up to sixteen blocks, all signed or none, at `level`: each
/// one's fields and its error by weights of 1 and 0.
fn quick(level: fearless_simd::Level, texels: &[Texels]) -> Vec<Fitted> {
    let mut batch = Batch::new();
    for lane in 0..LANES {
        read::put(&texels[lane.min(texels.len() - 1)], lane, &mut batch);
    }
    batch.weighted = texels.iter().any(|texels| texels.weights != [[1.0; 16]; 3]);
    let mut fits = Fits::new();
    dispatch!(level, simd => if texels[0].signed {
        batch.blocks::<_, true>(simd, &Plan::FASTEST, true, &mut fits);
    } else {
        batch.blocks::<_, false>(simd, &Plan::FASTEST, true, &mut fits);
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
    for mut run in runs(&mut random, 40) {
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
            let mut first: Option<Vec<Fitted>> = None;
            for level in host_levels() {
                let found = quick(level, &run);
                for (texels, fitted) in run.iter().zip(&found) {
                    checked(texels, fitted);
                    assert_eq!(MODES[fitted.fields.row].subsets(), 1);
                    if texels.solid().is_some() {
                        assert!(fitted.error <= 0.0, "{texels:?}");
                    }
                }
                let first = first.get_or_insert_with(|| found.clone());
                for (a, b) in first.iter().zip(&found) {
                    assert_eq!(a.fields, b.fields, "{level:?}");
                }
            }
        }
    }
}

#[test]
fn every_half_float_alone_is_exact() {
    let level = host_levels()[0];
    for signed in [false, true] {
        let least = if signed { -0x7BFF } else { 0 };
        let mut values = least..=0x7BFF;
        loop {
            let run: Vec<Texels> = values
                .by_ref()
                .take(LANES)
                .map(|v| Texels::uniform(&[[v, v / 2, (0x7BFF - v.abs()) / 3]; 16], signed))
                .collect();
            if run.is_empty() {
                break;
            }
            for fitted in quick(level, &run) {
                assert!(fitted.error <= 0.0, "{fitted:?}");
            }
        }
    }
}

/// Weights of any kind: what the fit makes of them is held to the best of one
/// subset by the same weights.
#[test]
fn weights_are_what_the_fit_goes_by() {
    // Chosen: the fit is a quick one, and of any blocks this holds as a rule.
    let mut random = Random(83);
    let level = host_levels()[0];
    let (mut by, mut alike, mut best) = (0.0, 0.0, 0.0);
    for mut run in runs(&mut random, 6) {
        let uniform = quick(level, &run);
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
        for ((texels, own), uniform) in run.iter().zip(quick(level, &run)).zip(uniform) {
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
