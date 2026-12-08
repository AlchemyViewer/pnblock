//! [`Effort::Default`](crate::Effort::Default)'s encode with the planes of
//! every choice it checks in vector lanes: what
//! [`super::super::encode_listed`] runs.
//!
//! The predictor lists each block's choices a block at a time, as the
//! encode a block at a time lists them ([`super::super::rank_with`]). The
//! planes of every choice listed for a batch's blocks are then binned by
//! how they are stored and fitted sixteen at a time ([`super::fit`]), and
//! each block is the first of its choices of least error.
//!
//! That is the block the encode a block at a time keeps. There a choice
//! after the first is fitted only while its error may still beat the best
//! so far, and kept only where its error is under the best's; each plane
//! is fitted alone, so a choice fitted whole is the same block whichever
//! way, and its error is under the best's exactly where the one fitted
//! under the bound is.
//!
//! A batch takes blocks until it holds [`BATCH`] or the planes of one more
//! block's choices might not fit in its places. A block of one colour is
//! coded by rule. Under a metric that gives some channel no weight, or
//! whose weights sum to more than the fit's lanes hold, and for a block
//! the image has only some pixels of, the block is encoded a block at a
//! time.

use fearless_simd::Simd;

use crate::block::Mode;
use crate::encode::Report;
use crate::encode::solid;
use crate::encode::texels::Texels;
use crate::pixels::Pixels;

use super::super::super::quick::LANE_WEIGHT;
use super::super::super::stats::{PAIR, Stats};
use super::super::super::{DEFAULT, Tuning, encode_with, mode_6, opaque};
use super::super::{Axes, Candidate, Families, rank_with};
use super::fit::LAYOUTS;
use super::{BATCH, Binned, PLANES, Work, extremes, fit_planes};

/// The tuning's curves, laid out once.
static FAMILIES: Families = Families::of(&Tuning::DEFAULT.model);

/// The most planes a block's choices can have: three each.
const MOST_PLANES: usize = 3 * Tuning::MOST_CHECKED;

// A block is the best of its choices fitted: no weight on alpha's error
// apart from the metric's, no floor of the plainest block, and no block
// coded straight from its extreme pixels.
const _: () = assert!(
    Tuning::DEFAULT.alpha_weight <= 1 && !Tuning::DEFAULT.floor && Tuning::DEFAULT.flat <= 0.0,
    "the best of the choices fitted is the block"
);

/// Encodes the image `pixels` into `blocks`, `across` a row, as
/// [`Effort::Default`](crate::Effort::Default) does a block at a time,
/// with the planes of its choices in the lanes of `simd`'s vectors.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in super::super) fn encode_in<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weights: &[u32; 4],
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    let mut work = Work::new();
    // The fit's lanes hold its numbers where every weight counts and they
    // sum to little.
    let in_lanes = !weights.contains(&0) && weights.iter().sum::<u32>() <= LANE_WEIGHT;
    let mut next = 0;
    while next < blocks.len() {
        let place = Place {
            next,
            across,
            in_lanes,
        };
        next = batch(
            simd,
            &mut work,
            &mut stats,
            pixels,
            blocks,
            place,
            weights,
            &mut report,
        );
    }
    report
}

/// Where a batch starts in its image: the number of its first block, how
/// many blocks a row has, and whether its blocks are fitted in lanes.
#[derive(Clone, Copy)]
struct Place {
    next: usize,
    across: usize,
    in_lanes: bool,
}

/// Encodes a batch of the blocks `blocks` of the image `pixels` from
/// `place` on, in `work`, each block's statistics made in `stats`; the
/// number of the block after the batch's last.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn batch<S: Simd>(
    simd: S,
    work: &mut Work,
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    place: Place,
    weights: &[u32; 4],
    report: &mut Report,
) -> usize {
    // The blocks, each one's choices listed and their planes binned.
    let mut binned = Binned::NONE;
    let mut taken = 0;
    let mut next = place.next;
    let mut axes = Axes::NONE;
    let mut list = [Candidate::NONE; Tuning::MOST_CHECKED];
    while next < blocks.len() && taken < BATCH && binned.jobs + MOST_PLANES <= PLANES {
        let n = next;
        next += 1;
        let across = place.across;
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        if let Some(color) = texels.solid() {
            blocks[n] = solid::bytes(color);
            report.count(Mode::ALL[5], texels.mask.count_ones(), 0);
            continue;
        }
        // A block the image has only some pixels of, or under weights the
        // lanes do not take, a block at a time.
        if !place.in_lanes || texels.mask != u16::MAX {
            let fitted = encode_with(stats, &texels, weights, &DEFAULT, &FAMILIES);
            let packed = fitted.block.bytes();
            debug_assert_eq!(
                crate::encode::fit::pack(&texels, &fitted.block, weights),
                (packed, fitted.error),
                "the fit's account against the decoder's"
            );
            blocks[n] = packed;
            report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
            continue;
        }
        stats.fill(&texels);
        let at = taken;
        taken += 1;
        let opaque = opaque(stats);
        work.texels[at] = texels;
        work.x[at] = stats.x;
        work.moments[at] = stats.whole;
        work.held[at] = opaque;
        work.number[at] = n as u32;
        let size = DEFAULT.checked_for(opaque);
        let out = &mut list[..size];
        let count = rank_with(stats, opaque, weights, &DEFAULT, &FAMILIES, out, &mut axes);
        let extremes = extremes(simd, work, at);
        if count == 0 {
            // No choice listed: mode 6.
            let bits = mode_6().bits();
            work.listed[at][0] = bits;
            work.listed_count[at] = 1;
            binned.add(work, at, bits, extremes);
            continue;
        }
        for (index, candidate) in list[..count].iter().enumerate() {
            let bits = candidate.choice.bits();
            work.listed[at][index] = bits;
            binned.add(work, at, bits, extremes);
        }
        work.listed_count[at] = count as u8;
    }
    fit_planes(simd, work, stats, &binned, weights, &DEFAULT);

    // Each block: of its choices, the first of the least error, its
    // planes' shares and its own bits.
    let mut job = 0;
    for at in 0..taken {
        let held = u16::from(work.held[at]);
        let (mut best, mut best_error, mut best_job) = (0, u64::MAX, job);
        let count = usize::from(work.listed_count[at]);
        for (index, &bits) in work.listed[at][..count].iter().enumerate() {
            let layout = &LAYOUTS[usize::from((bits & 511) << 1 | held)];
            let mut error = 0;
            if layout.opaque {
                // A mode that stores no alpha decodes it to 255: the sum of
                // each pixel's `(255 - a)^2` from the count, the sum and
                // the sum of squares of the block's alpha.
                let whole = &work.moments[at];
                let squares = u64::from(whole.products[PAIR[3][3]]);
                let below = 65_025 * u64::from(whole.n) + squares - 510 * u64::from(whole.sum[3]);
                error = u64::from(weights[3]) * below;
            }
            let planes = usize::from(layout.count);
            for &place in &work.place[job..job + planes] {
                error += u64::from(work.errors[usize::from(place)]);
            }
            // A choice kept only where it is better than the best so far.
            if index == 0 || error < best_error {
                (best, best_error, best_job) = (index, error, job);
            }
            job += planes;
        }
        let bits = work.listed[at][best];
        let layout = &LAYOUTS[usize::from((bits & 511) << 1 | held)];
        let mut packed = layout.header;
        let planes = usize::from(layout.count);
        for &place in &work.place[best_job..best_job + planes] {
            let place = usize::from(place);
            packed |= u128::from(work.low[place]) | u128::from(work.high[place]) << 64;
        }
        let packed = packed.to_le_bytes();
        #[cfg(debug_assertions)]
        check(work, at, weights, (packed, best_error));
        blocks[work.number[at] as usize] = packed;
        report.count(Mode::ALL[usize::from(bits & 7)], 16, best_error);
    }
    next
}

/// Holds the bytes and error made of the `at`th block, `made`, to those of
/// the encode a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check(work: &Work, at: usize, weights: &[u32; 4], made: ([u8; 16], u64)) {
    let texels = &work.texels[at];
    let mut stats = Stats::EMPTY;
    let fitted = encode_with(&mut stats, texels, weights, &DEFAULT, &FAMILIES);
    assert_eq!(
        made,
        (fitted.block.bytes(), fitted.error),
        "the block encoded alone"
    );
    assert_eq!(
        crate::encode::fit::pack(texels, &fitted.block, weights),
        made,
        "the fit's account against the decoder's"
    );
}

#[cfg(test)]
mod tests {
    use super::super::tests::image;
    use super::*;
    use std::vec;

    /// The image `pixels` encoded as [`Effort::Default`](crate::Effort::Default)
    /// encodes a block at a time.
    fn by_block(
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        across: usize,
        weights: &[u32; 4],
    ) -> Report {
        let mut report = Report::default();
        let mut stats = Stats::EMPTY;
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_with(&mut stats, &texels, weights, &DEFAULT, &FAMILIES);
            *bytes = fitted.block.bytes();
            report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
        }
        report
    }

    /// The encode with the planes of the choices checked in lanes makes the
    /// blocks and the report of the encode a block at a time, at every
    /// instruction set the machine has, the scalar fallback included, under
    /// several metrics (weights that sum to as much as the fit's lanes
    /// hold, to more, and of none): on a thread of a large stack, since the
    /// fallback's lanes, one at a time and unoptimised, take far more than a
    /// test thread has.
    #[test]
    fn every_level_makes_the_blocks_of_a_block_at_a_time() {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(every_level_alike)
            .expect("a thread")
            .join()
            .expect("no panic");
    }

    fn every_level_alike() {
        // One batch with blocks past the image's edges, and several.
        for (width, height, seed) in [(37, 29, 7), (130, 45, 8)] {
            let rgba = image(width, height, seed);
            let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
            let across = width.div_ceil(4);
            let count = across * height.div_ceil(4);
            for weights in [
                [1; 4],
                [3, 5, 1, 0],
                [1, 1, 1, 7],
                [2, 1, 1, 1],
                [1, 2, 3, 4],
                [9, 1, 1, 244],
                [200, 30, 20, 6],
            ] {
                let mut first = vec![[0u8; 16]; count];
                let expected = by_block(&pixels, &mut first, across, &weights);
                for level in crate::decode::every_level() {
                    let mut blocks = vec![[0u8; 16]; count];
                    let report = super::super::super::encode_listed(
                        level,
                        &pixels,
                        &mut blocks,
                        across,
                        &weights,
                    );
                    assert!(
                        blocks == first && report == expected,
                        "{level:?}, weights {weights:?}"
                    );
                }
            }
        }
    }
}
