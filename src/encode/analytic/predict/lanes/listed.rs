//! [`Effort::Default`](crate::Effort::Default)'s encode with its
//! predictor's blocks and the planes of every choice it checks in vector
//! lanes: what [`super::super::encode_listed`] runs.
//!
//! A batch of blocks is cut from the image and binned, the opaque blocks
//! and the others, as Fast's are. The predictor's lists are made sixteen
//! blocks at a time ([`rank`]), each block's four choices those
//! [`rank_with`](super::super::rank_with) lists. The planes of every choice
//! listed are then binned by how they are stored and fitted sixteen at a
//! time ([`super::fit`]), and each block is the first of its choices of
//! least error.
//!
//! That is the block the encode a block at a time keeps. There a choice
//! after the first is fitted only while its error may still beat the best
//! so far, and kept only where its error is under the best's; each plane
//! is fitted alone, so a choice fitted whole is the same block whichever
//! way, and its error is under the best's exactly where the one fitted
//! under the bound is. Here the planes are fitted in two sets: every plane
//! of each block's first choice and the plane of most pixels of each of
//! its others, then the rest of those whose first plane leaves them under
//! the first choice's error. A choice whose first plane does not would
//! never be kept, and its other planes are not fitted: a fifth of those of
//! the choices after the first, over the sample.
//!
//! The planes are fitted as many blocks at a time as their places hold. A
//! block of one colour is coded by rule. Under a metric that gives some
//! channel no weight, or whose weights sum to more than the fit's lanes
//! hold, and for a block the image has only some pixels of, the block is
//! encoded a block at a time.

pub(super) mod rank;

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

use crate::block::Mode;
use crate::encode::Report;
use crate::encode::solid;
use crate::encode::texels::Texels;
use crate::pixels::Pixels;

use super::super::super::lean::lanes::{LAYOUTS, Layout};
use super::super::super::quick::LANE_WEIGHT;
use super::super::super::stats::{PAIR, Stats};
use super::super::super::{DEFAULT, Tuning, encode_by, grey_kept};
use super::super::Families;
use super::{BATCH, Binned, LANES, PLANES, Work, cut, extremes, fit_planes, planes_of, tied_of};
use crate::encode::grey::{self, Grey};
use crate::encode::weigh::Weigh;

/// The tuning's curves, laid out once.
static FAMILIES: Families = Families::of(&Tuning::DEFAULT.model);

/// The most planes a block's choices can have: three each.
const MOST_PLANES: usize = 3 * Tuning::MOST_CHECKED;

// A block is the best of its choices fitted: no weight on alpha's error
// apart from the metric's, no floor of the plainest block, and no block
// coded straight from its extreme pixels. The list is the predictor's
// whole: none of its choices left unfitted for being predicted far over
// the best.
const _: () = assert!(
    Tuning::DEFAULT.alpha_weight <= 1
        && !Tuning::DEFAULT.floor
        && Tuning::DEFAULT.flat <= 0.0
        && Tuning::DEFAULT.margin <= 0.0
        && Tuning::DEFAULT.narrow[0] <= 0.0
        && Tuning::DEFAULT.narrow[1] <= 0.0
        && Tuning::DEFAULT.narrow[2] <= 0.0
        && !Tuning::DEFAULT.two_colours,
    "the best of the choices listed is the block"
);

/// The predictor's list for the `at`th block, one the image has only some
/// pixels of, `texels`: its statistics made in `stats` and its moments
/// kept, and its choices listed a block at a time over the pixels it has,
/// as [`super::super::super::encode_by`] lists them. Mode 6 where nothing
/// is listed, as that fits it.
fn listed_alone(stats: &mut Stats, work: &mut Work, at: usize, texels: &Texels, weigh: &Weigh) {
    stats.fill(texels);
    work.moments[at] = stats.whole;
    let weigh = &weigh.at(work.held[at]);
    let opaque = super::super::super::opaque(stats);
    let size = DEFAULT.checked_for(opaque);
    let mut out = [super::super::Candidate::NONE; Tuning::MOST_CHECKED];
    let mut axes = super::super::Axes::NONE;
    let count = super::super::rank_by(
        stats,
        opaque,
        (&weigh.weights, &weigh.floats()),
        &DEFAULT,
        &FAMILIES,
        &mut out[..size],
        &mut axes,
    );
    for (place, candidate) in out[..count].iter().enumerate() {
        work.listed[at][place] = candidate.choice.bits();
        work.listed_cost[at][place] = candidate.predicted;
    }
    work.listed_count[at] = count as u8;
    if count == 0 {
        work.listed[at][0] = super::super::super::mode_6().bits();
        work.listed_count[at] = 1;
    }
}

/// Encodes the image `pixels` into `blocks`, `across` a row, as
/// [`Effort::Default`](crate::Effort::Default) does a block at a time,
/// with its predictor's blocks and the planes of its choices in the lanes
/// of `simd`'s vectors.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in super::super) fn encode_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
) -> Report {
    let weights = &weigh.weights;
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    // The lanes hold the fit's numbers where every weight counts and they
    // sum to little; otherwise a block at a time.
    if weights.contains(&0) || weigh.sum() > LANE_WEIGHT {
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_by(&mut stats, &texels, weigh, &DEFAULT, &FAMILIES);
            let packed = fitted.block.bytes();
            debug_assert_eq!(
                crate::encode::fit::pack(
                    &texels,
                    &fitted.block,
                    &weigh.at(texels.opaque()).weights
                ),
                (packed, fitted.error),
                "the fit's account against the decoder's"
            );
            *bytes = packed;
            report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
        }
        return report;
    }
    let mut start = 0;
    for chunk in blocks.chunks_mut(BATCH) {
        batch(
            simd,
            work,
            &mut stats,
            pixels,
            chunk,
            (start, across),
            weigh,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Encodes the blocks `out` of the image `pixels`, the first of them the
/// `place.0`th of the image, `place.1` a row, in `work`, each block's
/// statistics made in `stats` where they are wanted.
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
    out: &mut [[u8; 16]],
    place: (usize, usize),
    weigh: &Weigh,
    report: &mut Report,
) {
    let weights = &weigh.weights;
    let (start, across) = place;
    let count = out.len();
    // The blocks: of one colour by rule; of only some pixels of the image a
    // block at a time; the rest binned, the opaque and the others.
    let mut held = [0u8; BATCH];
    let mut free = [0u8; BATCH];
    let (mut held_count, mut free_count) = (0, 0);
    let mut texels = Texels {
        rgba: [[0; 4]; 16],
        mask: 0,
    };
    for (at, bytes) in out.iter_mut().enumerate() {
        let n = start + at;
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let (rows, solid) = cut(simd, pixels, left, top, &mut texels);
        work.mask[at] = texels.mask;
        work.ruled[at] = solid.is_some();
        work.grey[at] = u64::MAX;
        work.alone[at] = false;
        let mask = work.mask[at];
        if let Some(color) = solid {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let planes = planes_of(simd, &rows);
        for (plane, x) in planes.iter().zip(work.x[at].iter_mut()) {
            plane.store_slice(x);
        }
        // Opaque, every pixel the image has at an alpha of 255; alpha
        // counts, so it is held.
        let opaque =
            planes[3].simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16 | !mask == u16::MAX;
        if let Some(grey) = Grey::of_planes(simd, &planes, mask) {
            let coded = grey::code(simd, &grey, &weigh.at(opaque).weights);
            *bytes = coded.bytes;
            if coded.error == 0 {
                report.count(Mode::ALL[6], mask.count_ones(), 0);
                work.ruled[at] = true;
                continue;
            }
            if let Some(block) = grey::two(&grey) {
                *bytes = block.bytes();
                report.count(Mode::ALL[3], mask.count_ones(), 0);
                work.ruled[at] = true;
                continue;
            }
            work.grey[at] = coded.error;
        }
        work.held[at] = opaque;
        work.tied[at] = tied_of(&planes, mask);
        if mask != u16::MAX {
            // A block the image has only some pixels of is predicted a
            // block at a time, over those pixels, and its planes fitted in
            // the lanes with the rest.
            listed_alone(stats, work, at, &texels, weigh);
            continue;
        }
        if opaque {
            held[held_count] = at as u8;
            held_count += 1;
        } else {
            free[free_count] = at as u8;
            free_count += 1;
        }
    }
    // In the uniform metric's units, which the estimates' thresholds are
    // in: of the opaque blocks, and of the others.
    let (held_wf, wf) = (weigh.at(true).floats(), weigh.at(false).floats());

    // Each block's list: the whole block's choices, then for those mode 6
    // leaves open every partition into two, and for the opaque ones of
    // those the partitions into three.
    let mut opened = [0u8; BATCH];
    let mut opened_count = 0;
    for group in held[..held_count].chunks(LANES) {
        let settled = rank::whole::<S, true>(simd, work, group, &held_wf);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                opened[opened_count] = at;
                opened_count += 1;
            }
        }
    }
    for group in opened[..opened_count].chunks(LANES) {
        rank::partitions::<S, true>(simd, work, group, &held_wf);
    }
    opened_count = 0;
    for group in free[..free_count].chunks(LANES) {
        let settled = rank::whole::<S, false>(simd, work, group, &wf);
        for (lane, &at) in group.iter().enumerate() {
            if settled >> lane & 1 == 0 {
                opened[opened_count] = at;
                opened_count += 1;
            }
        }
    }
    for group in opened[..opened_count].chunks(LANES) {
        rank::partitions::<S, false>(simd, work, group, &wf);
    }

    #[cfg(debug_assertions)]
    for at in 0..count {
        if !work.ruled[at] && !work.alone[at] {
            stats.set(&work.x[at], work.mask[at], &work.moments[at]);
            check_list(stats, work, at, weigh);
        }
    }

    // The planes of the blocks' choices, fitted as many blocks at a time as
    // their places hold: first every plane of each block's first choice and
    // the plane of most pixels of each of its others, then the rest of those
    // others that are still under the first's error, which the rest could
    // only add to; then each block, of its choices the first of the least
    // error, its planes' shares and its own bits.
    let mut from = 0;
    while from < count {
        let mut binned = Binned::NONE;
        let mut planes = 0;
        let mut to = from;
        // A group's room left past the planes' places.
        while to < count && planes + MOST_PLANES <= PLANES - LANES {
            if !work.ruled[to] && !work.alone[to] {
                let extremes = extremes(simd, work, to);
                let size = usize::from(work.listed_count[to]);
                for place in 0..size {
                    let bits = work.listed[to][place];
                    let layout = layout_of(work, to, bits);
                    planes += usize::from(layout.count);
                    let which = if place == 0 {
                        u8::MAX
                    } else {
                        1 << first_plane(layout)
                    };
                    binned.add_planes(work, to, bits, extremes, which);
                }
            }
            to += 1;
        }
        fit_planes(simd, work, stats, &binned, weigh, &DEFAULT);
        let mut rest = Binned::after(&binned);
        let mut job = 0;
        for at in from..to {
            if work.ruled[at] || work.alone[at] {
                continue;
            }
            let extremes = extremes(simd, work, at);
            let size = usize::from(work.listed_count[at]);
            let mut first_error = 0;
            for place in 0..size {
                let bits = work.listed[at][place];
                let layout = layout_of(work, at, bits);
                let fitted = if place == 0 {
                    usize::from(layout.count)
                } else {
                    1
                };
                let mut error = below_alpha(work, at, layout, weights);
                for &place in &work.place[job..job + fitted] {
                    error += u64::from(work.errors[usize::from(place)]);
                }
                job += fitted;
                if place == 0 {
                    first_error = error;
                } else if layout.count > 1 && error < first_error {
                    let which = !(1 << first_plane(layout));
                    rest.add_planes(work, at, bits, extremes, which);
                }
            }
        }
        fit_planes(simd, work, stats, &rest, weigh, &DEFAULT);
        // Each block from both sets' planes, as they were added.
        let (mut job, mut later) = (0, binned.jobs);
        for (at, bytes) in out.iter_mut().enumerate().take(to).skip(from) {
            if work.ruled[at] || work.alone[at] {
                continue;
            }
            let (mut best, mut best_error, mut best_places) = (0, u64::MAX, [0u16; 3]);
            let mut first_error = 0;
            let size = usize::from(work.listed_count[at]);
            for (index, &bits) in work.listed[at][..size].iter().enumerate() {
                let layout = layout_of(work, at, bits);
                let count = usize::from(layout.count) % 4;
                // The choice's planes' places, in the order of its planes,
                // and its error.
                let mut places = [0u16; 3];
                let mut error = below_alpha(work, at, layout, weights);
                if index == 0 {
                    for (plane, places) in places[..count].iter_mut().enumerate() {
                        *places = work.place[job + plane];
                        error += u64::from(work.errors[usize::from(*places)]);
                    }
                    job += count;
                    first_error = error;
                } else {
                    let first = first_plane(layout);
                    places[first] = work.place[job];
                    error += u64::from(work.errors[usize::from(places[first])]);
                    job += 1;
                    if count > 1 {
                        // Never under the first's error: never kept, and its
                        // other planes not fitted.
                        if error >= first_error {
                            continue;
                        }
                        for (plane, places) in places[..count].iter_mut().enumerate() {
                            if plane != first {
                                *places = work.place[later];
                                error += u64::from(work.errors[usize::from(*places)]);
                                later += 1;
                            }
                        }
                    }
                }
                // A choice kept only where it is better than the best so
                // far.
                if index == 0 || error < best_error {
                    (best, best_error, best_places) = (index, error, places);
                }
            }
            let bits = work.listed[at][best];
            let layout = layout_of(work, at, bits);
            let mut packed = layout.header;
            for &place in &best_places[..usize::from(layout.count)] {
                let place = usize::from(place);
                packed |= u128::from(work.low[place]) | u128::from(work.high[place]) << 64;
            }
            // A grey block's bytes as one channel are written already.
            let grey = work.grey[at];
            let (mode, error) = if grey_kept((bits & 7) as u8, best_error, grey) {
                (6, grey)
            } else {
                *bytes = packed.to_le_bytes();
                (usize::from(bits & 7), best_error)
            };
            #[cfg(debug_assertions)]
            check(work, at, weigh, (*bytes, error));
            report.count(Mode::ALL[mode], work.mask[at].count_ones(), error);
        }
        debug_assert_eq!(
            (job, later),
            (binned.jobs, rest.jobs),
            "every plane fitted once"
        );
        from = to;
    }
}

/// The layout of the choice `bits` of the `at`th block.
#[cfg_attr(not(debug_assertions), inline(always))]
fn layout_of(work: &Work, at: usize, bits: u16) -> &'static Layout {
    &LAYOUTS[usize::from((bits & 511) << 1 | u16::from(work.held[at]))]
}

/// The plane of a choice laid out as `layout` fitted first: the one of most
/// pixels, of two alike the first.
#[cfg_attr(not(debug_assertions), inline(always))]
fn first_plane(layout: &Layout) -> usize {
    let mut first = 0;
    for plane in 1..usize::from(layout.count) % 4 {
        if layout.masks[plane].count_ones() > layout.masks[first].count_ones() {
            first = plane;
        }
    }
    first
}

/// The error of the `at`th block's alpha, under `weights`, where the mode of
/// `layout` stores none and it decodes to 255: the sum of each pixel's
/// `(255 - a)^2` from the count, the sum and the sum of squares of the
/// block's alpha; nothing otherwise.
#[cfg_attr(not(debug_assertions), inline(always))]
fn below_alpha(work: &Work, at: usize, layout: &Layout, weights: &[u32; 4]) -> u64 {
    if !layout.opaque {
        return 0;
    }
    let whole = &work.moments[at];
    let squares = u64::from(whole.products[PAIR[3][3]]);
    let below = 65_025 * u64::from(whole.n) + squares - 510 * u64::from(whole.sum[3]);
    u64::from(weights[3]) * below
}

/// Holds the list made of the `at`th block, whose statistics are `stats`,
/// to the predictor's, a block at a time: the same choices, the same
/// predictions to the bit, in the same order.
#[cfg(debug_assertions)]
fn check_list(stats: &Stats, work: &Work, at: usize, weigh: &Weigh) {
    let weigh = &weigh.at(work.held[at]);
    let weights = &weigh.weights;
    let made = Stats::of(&super::texels_of(work, at));
    assert_eq!(
        (made.x, made.whole, made.mask),
        (stats.x, stats.whole, stats.mask),
        "the statistics a block at a time"
    );
    let opaque = super::super::super::opaque(stats);
    let mut out = [super::super::Candidate::NONE; Tuning::MOST_CHECKED];
    let size = DEFAULT.checked_for(opaque);
    let mut axes = super::super::Axes::NONE;
    let wf = weigh.floats();
    let count = super::super::rank_by(
        stats,
        opaque,
        (weights, &wf),
        &DEFAULT,
        &FAMILIES,
        &mut out[..size],
        &mut axes,
    );
    let mut expected = [(0u16, 0u32); Tuning::MOST_CHECKED];
    for (expected, candidate) in expected.iter_mut().zip(&out[..count]) {
        *expected = (candidate.choice.bits(), candidate.predicted.to_bits());
    }
    let mut made = [(0u16, 0u32); Tuning::MOST_CHECKED];
    let listed = usize::from(work.listed_count[at]);
    for (place, made) in made.iter_mut().enumerate().take(listed) {
        *made = (
            work.listed[at][place],
            work.listed_cost[at][place].to_bits(),
        );
    }
    assert_eq!((listed, made), (count, expected), "the predictor's list");
}

/// Holds the bytes and error made of the `at`th block, `made`, to those of
/// the encode a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check(work: &Work, at: usize, weigh: &Weigh, made: ([u8; 16], u64)) {
    let texels = &super::texels_of(work, at);
    let mut stats = Stats::EMPTY;
    let fitted = encode_by(&mut stats, texels, weigh, &DEFAULT, &FAMILIES);
    assert_eq!(
        made,
        (fitted.block.bytes(), fitted.error),
        "the block encoded alone"
    );
    assert_eq!(
        crate::encode::fit::pack(texels, &fitted.block, &weigh.at(texels.opaque()).weights),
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
        weigh: &Weigh,
    ) -> Report {
        let mut report = Report::default();
        let mut stats = Stats::EMPTY;
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_by(&mut stats, &texels, weigh, &DEFAULT, &FAMILIES);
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
        // One batch with blocks past the image's edges, several, and
        // alpha's soft edges.
        for (width, height, seed, soft) in [
            (37, 29, 7, false),
            (130, 45, 8, false),
            (37, 29, 7, true),
            (130, 45, 8, true),
        ] {
            let rgba = image(width, height, seed, soft);
            let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
            let across = width.div_ceil(4);
            let count = across * height.div_ceil(4);
            // Read in their unit, as an encode reads them, and an opaque
            // block's apart.
            for weigh in [
                [1; 4],
                [3, 5, 1, 0],
                [1, 1, 1, 7],
                [2, 1, 1, 1],
                [1, 2, 3, 4],
                [9, 1, 1, 244],
                [200, 30, 20, 6],
            ]
            .map(Weigh::normalised)
            .into_iter()
            .chain([Weigh::perceptual(crate::Effort::Default)])
            {
                let mut first = vec![[0u8; 16]; count];
                let expected = by_block(&pixels, &mut first, across, &weigh);
                for level in crate::decode::every_level() {
                    let mut blocks = vec![[0u8; 16]; count];
                    let report = super::super::super::encode_listed(
                        level,
                        &pixels,
                        &mut blocks,
                        across,
                        &weigh,
                    );
                    assert!(
                        blocks == first && report == expected,
                        "{level:?}, {weigh:?}"
                    );
                }
            }
        }
    }
}
