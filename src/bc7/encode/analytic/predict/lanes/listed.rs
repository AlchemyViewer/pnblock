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
//! colour no weight, the image is encoded a block at a time; alpha of none
//! is left out of the predictor's planes in the lanes, as a block at a
//! time. Under one whose weights sum to more than the fit's lanes hold,
//! each block's choices are fitted a block at a time ([`fitted_alone`]). A
//! block the image has only some pixels of is predicted a block at a time,
//! over the pixels it has ([`listed_alone`]), and its planes are fitted in
//! the lanes with the rest.

pub(super) mod rank;

use fearless_simd::prelude::*;

use crate::bc7::block::Mode;
use crate::bc7::encode::Report;
use crate::bc7::encode::fit::blockwise;
use crate::bc7::encode::texels::Texels;
use crate::pixels::Pixels;

use super::super::super::bins::Estimates;
use super::super::super::kernel::Room;
use super::super::super::kernel::layout::{LANE_WEIGHT, LAYOUTS, Layout};
use super::super::super::model::Families;
use super::super::super::stats::Stats;
use super::super::super::{
    DEFAULT, DEFAULT_EXACT, IN_ORDER, Tuning, encode_by, fit_under, grey_kept, order,
};
#[cfg(any(feature = "unstable-measure", test))]
use super::Shown;
use super::{BATCH, Binned, LANES, PLANES, Rooms, Work, extremes, fit_planes};
#[cfg(all(debug_assertions, any(feature = "unstable-measure", test)))]
use crate::bc7::encode::visible::Scales;
use crate::bc7::encode::weigh::Weigh;

/// The tuning's curves, laid out once.
static FAMILIES: Families = Families::of(&Tuning::DEFAULT.model);

/// [`Effort::Default`](crate::Effort::Default)'s tuning for the encode
/// `work` is for: with exact extremes where it asks for them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn default_of(work: &Work) -> &'static Tuning {
    if work.exact { &DEFAULT_EXACT } else { &DEFAULT }
}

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
        && !Tuning::DEFAULT.two_colors,
    "the best of the choices listed is the block"
);

/// The predictor's list for the `at`th block, one the image has only some
/// pixels of, `texels`: its statistics made in `stats` and its moments
/// kept, and its choices listed a block at a time over the pixels it has,
/// as [`super::super::super::encode_by`] lists them. Mode 6 where nothing
/// is listed, as that fits it.
pub(super) fn listed_alone(
    stats: &mut Stats,
    work: &mut Work,
    at: usize,
    texels: &Texels,
    weigh: &Weigh,
) {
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
/// of `simd`'s vectors; where colour counts by what shows, which only the
/// measuring hooks ask, each batch's scales made in `shown`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in super::super) fn encode_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] mut shown: Option<&mut Shown>,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    // The predictor's lanes hold the weights where every colour counts;
    // otherwise a block at a time.
    if !super::predicts_in_lanes(weigh) {
        let (level, tuning) = (simd.level(), default_of(work));
        return blockwise(pixels, blocks, (across, weigh, false), |_, texels| {
            encode_by(level, &mut stats, texels, weigh, tuning, &FAMILIES)
        });
    }
    // The fit's lanes hold its numbers where the weights sum to little.
    let in_lanes = weigh.sum() <= LANE_WEIGHT;
    // The groups' arrays of lanes, set up once.
    let mut rooms = Rooms::new(simd);
    let mut start = 0;
    for chunk in blocks.chunks_mut(BATCH) {
        let place = super::Place {
            start,
            across,
            in_lanes,
        };
        super::batch::<S, true>(
            simd,
            (work, &mut rooms),
            &mut stats,
            pixels,
            chunk,
            place,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            shown.as_deref_mut(),
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Default's estimates: each block's list, the whole block's choices,
/// then for those mode 6 leaves open every partition into two, and for the
/// opaque ones of those the partitions into three.
pub(super) struct Listed;

impl Estimates for Listed {
    type Work = Work;
    type Room<S: Simd> = Rooms<S>;
    const CLEARS: bool = false;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn whole<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, rooms): (&mut Work, &mut Rooms<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) -> u64 {
        let room = (work, &mut rooms.lanes);
        super::whole::<S, HELD, { rank::KEPT }, false>(simd, room, group, wf, &Tuning::DEFAULT)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn partitions<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, rooms): (&mut Work, &mut Rooms<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) {
        rank::partitions::<S, HELD>(simd, (work, rooms), group, wf);
    }
}

/// Default's fit of the blocks `out` of a batch, their lists made, each
/// block's statistics made in `stats` where they are wanted, a Scaled
/// block's scales in `shown`: in the lanes where `in_lanes`, and each
/// block's choices alone otherwise.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn blocks<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    stats: &mut Stats,
    out: &mut [[u8; 16]],
    (in_lanes, weigh): (bool, &Weigh),
    #[cfg(any(feature = "unstable-measure", test))] shown: Option<&Shown>,
    report: &mut Report,
) {
    let weights = &weigh.weights;
    let count = out.len();
    #[cfg(debug_assertions)]
    for at in 0..count {
        if !work.ruled[at] && !work.alone[at] {
            stats.set(&work.x[at], work.mask[at], &work.moments[at]);
            check_list(stats, work, at, weigh);
        }
    }
    // Under exact extremes, each block with alpha at 0 or 255 offered
    // modes 5 and 4 with alpha alone.
    if work.exact {
        for at in 0..count {
            if !work.ruled[at] && !work.alone[at] {
                super::offer_exact(simd, work, at, (weigh, default_of(work)));
            }
        }
    }
    // Weights whose numbers the fit's lanes cannot hold: each block's
    // choices fitted alone.
    if !in_lanes {
        for (at, bytes) in out.iter_mut().enumerate() {
            if work.ruled[at] {
                continue;
            }
            let (bits, packed, error) = fitted_alone(stats, work, at, weigh);
            // A grey block's bytes as one channel are written already.
            let grey = work.grey[at];
            let (mode, error) = if grey_kept((bits & 7) as u8, error, grey) {
                (6, grey)
            } else {
                *bytes = packed;
                (usize::from(bits & 7), error)
            };
            #[cfg(debug_assertions)]
            check(simd.level(), work, at, weigh, (*bytes, error));
            report.count(Mode::ALL[mode], work.mask[at].count_ones(), error);
        }
        return;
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
                let extremes = extremes(simd, work, to, weigh);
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
        let tuning = default_of(work);
        fit_planes(
            simd,
            (work, room),
            stats,
            &binned,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            shown,
            tuning,
        );
        let mut rest = Binned::after(&binned);
        let mut job = 0;
        for at in from..to {
            if work.ruled[at] || work.alone[at] {
                continue;
            }
            let extremes = extremes(simd, work, at, weigh);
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
                let mut error = below_alpha(
                    work,
                    at,
                    layout,
                    weights,
                    #[cfg(any(feature = "unstable-measure", test))]
                    shown,
                );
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
        let tuning = default_of(work);
        fit_planes(
            simd,
            (work, room),
            stats,
            &rest,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            shown,
            tuning,
        );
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
                let mut error = below_alpha(
                    work,
                    at,
                    layout,
                    weights,
                    #[cfg(any(feature = "unstable-measure", test))]
                    shown,
                );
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
            #[cfg(all(debug_assertions, any(feature = "unstable-measure", test)))]
            if let Some(shown) = shown
                && work.scaled[at]
            {
                check_scaled(work, at, &shown[at], (*bytes, error));
            } else {
                check(simd.level(), work, at, weigh, (*bytes, error));
            }
            #[cfg(all(debug_assertions, not(any(feature = "unstable-measure", test))))]
            check(simd.level(), work, at, weigh, (*bytes, error));
            // Under colour by what shows, every block counted in 32nds, as
            // the Scaled ones are.
            #[cfg(any(feature = "unstable-measure", test))]
            let error = if work.visible.is_some() && !work.scaled[at] {
                error << (5 - weigh.shift.min(5))
            } else {
                error
            };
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

/// The `at`th block's choices fitted alone, a block at a time, each after
/// the first only while it may still beat the best so far, its planes of
/// most error first, and the first of the least error kept, as the encode
/// a block at a time keeps it: its bits, bytes and error. The fit finds
/// its own axes, as the predictor's would be found again.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_alone(stats: &mut Stats, work: &Work, at: usize, weigh: &Weigh) -> (u16, [u8; 16], u64) {
    let weigh = &weigh.at(work.held[at]);
    let tuning = default_of(work);
    let texels = super::texels_of(work, at);
    stats.set(&work.x[at], work.mask[at], &work.moments[at]);
    let axes = super::super::Axes::NONE;
    let mut best = (0, [0; 16], u64::MAX);
    let count = usize::from(work.listed_count[at]);
    for (place, &bits) in work.listed[at][..count].iter().enumerate() {
        let choice = super::choice_of(bits);
        let (bound, order) = if place == 0 {
            (u64::MAX, IN_ORDER)
        } else {
            (best.2, order(choice, stats, &weigh.weights))
        };
        let fitted = fit_under(&texels, stats, choice, weigh, tuning, bound, &axes, order);
        if place == 0 || fitted.error < best.2 {
            best = (bits, fitted.block.bytes(), fitted.error);
        }
    }
    best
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
/// block's alpha; nothing otherwise. A Scaled block's, each pixel's by its
/// alpha scale in `shown`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn below_alpha(
    work: &Work,
    at: usize,
    layout: &Layout,
    weights: &[u32; 4],
    #[cfg(any(feature = "unstable-measure", test))] shown: Option<&Shown>,
) -> u64 {
    if !layout.opaque {
        return 0;
    }
    #[cfg(any(feature = "unstable-measure", test))]
    if let Some(shown) = shown
        && work.scaled[at]
    {
        let scales = &shown[at];
        let mut below = 0;
        for (&alpha, &scale) in work.x[at][3].iter().zip(&scales.alpha) {
            let d = u64::from(255 - alpha);
            below += u64::from(scale) * d * d;
        }
        return below;
    }
    u64::from(weights[3]) * work.moments[at].below_opaque()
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

/// Holds the error made of the `at`th block, a Scaled one, `made`, to its
/// decode's, each pixel's channels counted by its scales.
#[cfg(all(debug_assertions, any(feature = "unstable-measure", test)))]
fn check_scaled(work: &Work, at: usize, scales: &Scales, made: ([u8; 16], u64)) {
    let (bytes, error) = made;
    let expected = super::scaled::error_of(&bytes, &work.x[at], scales);
    assert_eq!(
        error, expected,
        "the Scaled block's error against its decode"
    );
}

/// Holds the bytes and error made of the `at`th block, `made`, to those of
/// the encode a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check(
    level: fearless_simd::Level,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    made: ([u8; 16], u64),
) {
    let texels = &super::texels_of(work, at);
    let (mut stats, tuning) = (Stats::EMPTY, default_of(work));
    let fitted = encode_by(level, &mut stats, texels, weigh, tuning, &FAMILIES);
    assert_eq!(
        made,
        (fitted.block.bytes(), fitted.error),
        "the block encoded alone"
    );
    assert_eq!(
        crate::bc7::encode::fit::pack(texels, &fitted.block, &weigh.at(texels.opaque()).weights),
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
        (weigh, tuning): (&Weigh, &Tuning),
    ) -> Report {
        let mut report = Report::default();
        let mut stats = Stats::EMPTY;
        let level = crate::decode::best();
        for (n, bytes) in blocks.iter_mut().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let fitted = encode_by(level, &mut stats, &texels, weigh, tuning, &FAMILIES);
            *bytes = fitted.block.bytes();
            report.count(fitted.block.mode, texels.mask.count_ones(), fitted.error);
        }
        report
    }

    /// The encode with the planes of the choices checked in lanes makes the
    /// blocks and the report of the encode a block at a time, at every
    /// instruction set the machine has, the scalar fallback included, under
    /// several metrics: weights that sum, over their greatest common
    /// divisor, to as much as the fit's lanes hold or less; with alpha of no
    /// weight; to more, where each block's choices are fitted alone; with a
    /// colour of none, where the image is encoded a block at a time; and the
    /// perceptual metric's. On a thread of a large stack, since the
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
                [1, 2, 3, 4],
                [1, 1, 1, 7],
                [2, 1, 1, 1],
                // Alpha of no weight, carried in the lanes; a colour of
                // none, encoded a block at a time.
                [1, 1, 1, 0],
                [3, 5, 1, 0],
                [0, 1, 1, 1],
                [1, 0, 1, 1],
                // As much as the lanes hold, and 256 over a divisor of 2.
                [9, 1, 1, 244],
                [200, 30, 20, 6],
                // More than the lanes hold, over a divisor of 1; alpha of
                // no weight among them.
                [65535, 7, 4097, 300],
                [299, 587, 114, 1000],
                [299, 587, 114, 0],
            ]
            .map(Weigh::normalised)
            .into_iter()
            .chain([Weigh::perceptual(crate::Effort::Default)])
            {
                for (exact, tuning) in [(false, &DEFAULT), (true, &DEFAULT_EXACT)] {
                    let mut first = vec![[0u8; 16]; count];
                    let expected = by_block(&pixels, &mut first, across, (&weigh, tuning));
                    for level in crate::decode::every_level() {
                        let mut blocks = vec![[0u8; 16]; count];
                        let report = super::super::super::encode_listed(
                            level,
                            &pixels,
                            &mut blocks,
                            across,
                            &weigh,
                            exact,
                        );
                        assert!(
                            blocks == first && report == expected,
                            "{level:?}, {weigh:?}, exact {exact}"
                        );
                    }
                }
            }
        }
    }
}
