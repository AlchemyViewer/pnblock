//! The errors of up to sixteen blocks' alpha against what the reference
//! decoder makes of each block alone.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::super::Alphas;
use super::{LANES, errors};
use crate::bc7::block::tests::Random;
use crate::format::Format;
use crate::level::every_level;
use crate::profile::Profile;
use crate::s3tc::block::Explicit;
use crate::s3tc::reference;

/// Holds the errors of `run`, blocks of `format`, against `alphas`, of which the
/// image has those `there`, to what they decode to.
fn holds(format: Format, alphas: &Alphas, there: [usize; 2], run: &[[u8; 16]]) {
    let error = |(n, block): (usize, &[u8; 16])| -> u32 {
        let decoded = reference::texels(Profile::Exact, format, block);
        let own = (0..16).filter(|pixel| pixel / 4 < there[1] && 4 * n + pixel % 4 < there[0]);
        own.map(|pixel| {
            let alpha = alphas.rows[pixel / 4][4 * n + pixel % 4];
            u32::from(alpha.abs_diff(decoded[pixel][3])).pow(2)
        })
        .sum()
    };
    let expected: Vec<u32> = run.iter().enumerate().map(error).collect();
    for level in every_level() {
        let found = dispatch!(level, simd => errors(simd, format, alphas, there, run));
        assert_eq!(
            found[..run.len()],
            expected,
            "{level:?}, {format:?}, {there:?}: {run:?} of {alphas:?}"
        );
    }
}

/// Alphas of any value, 0 past those `there`. The first is far from 0: alphas
/// all alike are taken to be coded exactly, which blocks of any codes are not.
fn alphas(random: &mut Random, there: [usize; 2]) -> Alphas {
    let mut alphas = Alphas::new();
    for (y, row) in alphas.rows.iter_mut().enumerate() {
        for (x, alpha) in row.iter_mut().enumerate() {
            let own = x < there[0] && y < there[1];
            *alpha = if own { random.next() as u8 } else { 0 };
        }
    }
    alphas.rows[0][0] |= 128;
    alphas
}

/// Blocks with the endpoints `ends`, and any codes and colours.
fn blocks(random: &mut Random, ends: impl Iterator<Item = [u8; 2]>) -> Vec<[u8; 16]> {
    ends.map(|ends| {
        let mut block = [0; 16];
        block[..8].copy_from_slice(&random.next().to_le_bytes());
        block[8..].copy_from_slice(&random.next().to_le_bytes());
        block[..2].copy_from_slice(&ends);
        block
    })
    .collect()
}

#[test]
fn every_pair_of_endpoints_is_measured_as_it_decodes() {
    let mut random = Random(fresh(630));
    let whole = [4 * LANES, 4];
    for a in 0..=255 {
        let every = blocks(&mut random, (0..=255).map(|b| [a, b]));
        for run in every.chunks(LANES) {
            holds(Format::Bc3, &alphas(&mut random, whole), whole, run);
        }
    }
}

#[test]
fn every_alpha_of_bc2_is_off_by_what_the_nearest_is() {
    let mut own = Alphas::new();
    for (n, alpha) in own.rows.as_flattened_mut().iter_mut().enumerate() {
        *alpha = n as u8;
    }
    let run: [[u8; 16]; LANES] = core::array::from_fn(|n| {
        let nearest = |pixel: usize| {
            let alpha = own.rows[pixel / 4][4 * n + pixel % 4];
            let near = |code: &u8| alpha.abs_diff(17 * code);
            (0..16).min_by_key(near).expect("sixteen codes")
        };
        let mut block = [0; 16];
        block[..8].copy_from_slice(&Explicit(core::array::from_fn(nearest)).pack());
        block
    });
    holds(Format::Bc2, &own, [4 * LANES, 4], &run);
}

/// Runs of any length, and past an image's edges.
#[test]
fn the_pixels_an_image_lacks_are_left_out() {
    let mut random = Random(fresh(631));
    for across in 1..=4 * LANES {
        for down in 1..=4 {
            let there = [across, down];
            let count = across.div_ceil(4);
            let ends = [random.next() as u8, random.next() as u8];
            let run = blocks(&mut random, core::iter::repeat_n(ends, count));
            holds(Format::Bc3, &alphas(&mut random, there), there, &run);
        }
    }
}
