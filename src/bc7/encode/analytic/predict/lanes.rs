//! [`Effort::Fast`](crate::Effort::Fast)'s and
//! [`Effort::Default`](crate::Effort::Default)'s encodes with the predictor's
//! blocks and the fit's planes in vector lanes: what
//! [`super::encode_image`] runs.
//!
//! The driver both efforts share is here, with the room it writes in
//! ([`rooms`]) and the fit a block at a time. What the model makes of whole
//! blocks ([`whole`]), of partitions into three ([`threes`]) and the lists
//! the choices are kept in ([`ranked`]) are shared too. How an effort looks
//! at partitions into two, and how it fits its lists, are its own: [`fast`]
//! has `Fast`'s way and [`listed`] `Default`'s. Blocks told their choices
//! need no lists ([`told`]).
//!
//! The predictor ([`super::rank_by`]) takes a block at a time, and most
//! of its steps are short chains of scalar arithmetic, each waiting on the
//! last. Here a lane is a block instead, sixteen at a time, and the steps
//! the predictor takes are taken for all of them at once. `Fast`'s, under
//! [`Tuning::FAST`]:
//!
//! 1. **The batch.** Up to [`BATCH`] blocks are cut from the image, their
//!    channels laid out as planes. A block of one colour is coded by rule
//!    and goes no further; the rest are put in two bins, the opaque blocks,
//!    whose alpha is held, and the others.
//! 2. **The whole block.** For sixteen blocks of a bin at a time, each
//!    channel's sixteen pixels are turned so that a vector holds one pixel
//!    of every block, and each block's sums, scatter matrix and outlines are
//!    made lane by lane: mode 6's prediction, then each rotation's of modes
//!    5 and 4, offered after mode 6 to a list of as many choices as the
//!    tuning checks ([`Tuning::checked`]), a lane a block.
//! 3. **The partition.** The blocks mode 6 does not settle go into a second
//!    bin. Each one's partition into two nearest the split of its pixels by
//!    which side of their mean they lie on along its axis is found, and
//!    predicted in modes 1 and 3, or 7, sixteen at a time again.
//! 4. **The choices.** An opaque block that nothing so far predicts low is
//!    offered every partition into three, sixteen whole blocks at a time
//!    and a partition each, all sixteen blocks at once, and a block the
//!    image has only some pixels of a block at a time. An opaque block's
//!    second choice is fitted where it is predicted within
//!    [`Tuning::margin`] of the first, and every choice listed for a block
//!    with alpha.
//! 5. **The fit.** Each choice is cut into its planes, and the planes are
//!    binned by how they are stored and fitted sixteen at a time, a plane a
//!    lane, by the quick fit's steps ([`fit_planes`](super::super::quick::lanes::fit_planes)). A block is the first of its
//!    choices of least error: its planes' shares of its bits and its
//!    choice's own.
//!
//! Every lane takes the operations the predictor and the quick fit take for
//! its block, on the same numbers in the same order, so each block's
//! list is the predictor's, and its bytes those of the encode a block at a
//! time, at every instruction set: the tests hold them so. The predictor
//! leaves a channel of no weight out of its planes. Where alpha has none,
//! every block is cut as opaque, with alpha not held; under a metric that
//! gives some colour no weight, the encode is made a block at a time. Under
//! one whose weights sum to more than the fit's lanes hold, the choices are
//! fitted a block at a time. A block the image has only some pixels of is
//! offered its partitions into three a block at a time, but its planes are
//! fitted in the lanes with the rest, over the pixels it has.
//!
//! The larger functions here are inlined into the instruction set's code,
//! save in builds with debug assertions: unoptimised, one frame would hold
//! every value of every function inlined into it.

use fearless_simd::prelude::*;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
use crate::bc7::encode::fit::blockwise;
use crate::bc7::encode::solid;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

use super::super::bins::{self, Bin, Bins};
use super::super::cut;
use super::super::kernel::BATCH;
use super::super::kernel::layout::LANE_WEIGHT;
#[cfg(debug_assertions)]
use super::super::model::Principal;
#[cfg(debug_assertions)]
use super::super::quick::lanes::own_texels_of;
#[cfg(any(feature = "unstable-measure", test))]
use super::super::quick::lanes::{Shown, scaled};
use super::super::quick::lanes::{Work, extremes, shows_better_as, texels_of};
use super::super::stats::Stats;
use super::super::{
    DEFAULT, DEFAULT_EXACT, FAST, FAST_EXACT, IN_ORDER, TWO_COLORS, Tuning, encode_within,
    exact_offers, fit_under, grey_kept, order,
};
#[cfg(debug_assertions)]
use super::Candidate;
pub(crate) use rooms::{KeptRooms, Rooms};
pub(crate) use told::tells_in_lanes;
pub(super) use told::told_in;

mod fast;
pub(super) mod listed;
mod ranked;
mod rooms;
mod threes;
mod told;
mod whole;

// Both efforts fit a block with alpha of two colours as one more choice
// ([`offer_two_colors`]).
const _: () = assert!(
    Tuning::FAST.two_colors && Tuning::DEFAULT.two_colors,
    "a block of two colours in mode 4 as well"
);

/// The tuning of the encode `work` is for, [`Effort::Fast`](crate::Effort::Fast)'s
/// or, where `LISTED`, [`Effort::Default`](crate::Effort::Default)'s: with
/// exact extremes where it asks for them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn tuning_of<const LISTED: bool>(work: &Work) -> &'static Tuning {
    match (LISTED, work.exact) {
        (false, false) => &FAST,
        (false, true) => &FAST_EXACT,
        (true, false) => &DEFAULT,
        (true, true) => &DEFAULT_EXACT,
    }
}

/// [`encode_in`] made for `simd`'s instruction set as a function of its
/// own, which an encode in a scratch's room and one with its room on the
/// stack ([`stacked`]) share: inlined into each, every level's batches
/// would be built twice.
#[inline(never)]
pub(super) fn encode_at<S: Simd, const LISTED: bool>(
    simd: S,
    room: (&mut Work, &mut Rooms<S>),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] shown: Option<&mut Shown>,
) -> Report {
    simd.vectorize(
        #[inline(always)]
        || {
            encode_in::<S, LISTED>(
                simd,
                room,
                pixels,
                blocks,
                across,
                weigh,
                #[cfg(any(feature = "unstable-measure", test))]
                shown,
            )
        },
    )
}

/// [`encode_at`] with the room on the stack: for an encode without a
/// scratch, and one in a scratch that keeps no room at `simd`'s
/// instruction set ([`KeptRooms`]). Out of line, so that a room made here
/// is no part of the frame of an encode that keeps its room elsewhere.
#[inline(never)]
pub(super) fn stacked<S: Simd, const LISTED: bool>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] shown: Option<&mut Shown>,
) -> Report {
    let mut rooms = Rooms::new(simd);
    encode_at::<S, LISTED>(
        simd,
        (work, &mut rooms),
        pixels,
        blocks,
        across,
        weigh,
        #[cfg(any(feature = "unstable-measure", test))]
        shown,
    )
}

/// Encodes the image `pixels` into `blocks`, `across` a row, as Fast does a
/// block at a time or, where `LISTED`, as Default does, with the
/// predictor's blocks and the fit's planes in the lanes of `simd`'s
/// vectors, the groups' arrays of lanes in `rooms`; where colour counts by
/// what shows, which only the measuring hooks ask of Default, each batch's
/// scales made in `shown`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn encode_in<S: Simd, const LISTED: bool>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] mut shown: Option<&mut Shown>,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    // The fit's lanes hold its numbers where the weights sum to little.
    let in_lanes = weigh.sum() <= LANE_WEIGHT;
    // The predictor's lanes hold the weights where every colour counts;
    // otherwise a block at a time, as where the blocks are held to a limit
    // and the fit's lanes don't hold the weights.
    let limit = work.limit;
    if !predicts_in_lanes(weigh) || (limit.is_some() && !in_lanes) {
        let (level, tuning) = (simd.level(), tuning_of::<LISTED>(work));
        return blockwise(pixels, blocks, (across, weigh, false), |_, texels| {
            encode_within(level, &mut stats, texels, weigh, tuning, limit)
        });
    }
    let mut start = 0;
    for chunk in blocks.chunks_mut(BATCH) {
        let place = Place {
            start,
            across,
            in_lanes,
        };
        batch::<S, LISTED>(
            simd,
            (work, rooms),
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

/// Where a batch is in its image: the number of its first block, and how
/// many blocks a row has; and whether its blocks are fitted in lanes.
#[derive(Clone, Copy)]
struct Place {
    start: usize,
    across: usize,
    in_lanes: bool,
}

/// Encodes the blocks `out` of the image at `place` in `work`, each
/// block's statistics made in `stats`, under `weigh` and where colour
/// counts by what shows, with each block's scales in `shown`: as Fast does
/// or, where `LISTED`, as Default does. Each block is cut and coded by rule
/// where a rule codes it; the rest are binned, the opaque and the others,
/// and estimated, and then the choices listed for each are fitted by the
/// effort's own fit, or a block at a time where the fit's lanes don't hold
/// the weights.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn batch<S: Simd, const LISTED: bool>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    out: &mut [[u8; 16]],
    place: Place,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] mut shown: Option<&mut Shown>,
    report: &mut Report,
) {
    let mut bins = Bins::NONE;
    for (at, bytes) in out.iter_mut().enumerate() {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        work.three[at] = false;
        let alpha = alpha_counts(weigh);
        let block = cut::block(simd, pixels, left, top, alpha, &mut work.x[at]);
        work.clear[at] = block.clear;
        let (mask, planes) = (block.mask, block.planes);
        work.mask[at] = mask;
        work.ruled[at] = true;
        work.grey[at] = u64::MAX;
        if let Some(color) = block.solid {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let Some(open) = cut::rules(simd, (&planes, mask), (weigh, false), bytes, report) else {
            continue;
        };
        work.ruled[at] = false;
        work.grey[at] = open.grey;
        // Opaque, every pixel the image has at an alpha of 255; where alpha
        // counts, it is held.
        let opaque = open.opaque;
        work.held[at] = opaque && alpha_counts(weigh);
        // Under colour by what shows, a whole block with alpha whose pixels
        // do not all show in full is fitted with its pixels' scales, one
        // whose colour never shows included; the rest as under the metric.
        #[cfg(any(feature = "unstable-measure", test))]
        {
            work.scaled[at] = false;
            if let Some(visible) = work.visible
                && let Some(shown) = shown.as_deref_mut()
                && !opaque
                && mask == u16::MAX
            {
                let scales = visible.scales(pixels, left, top);
                if !scales.full() {
                    shown[at] = scales;
                    work.scaled[at] = true;
                    // A grey block's bytes as one channel, written already,
                    // are counted by the scales too.
                    if open.grey != u64::MAX {
                        work.grey[at] = scaled::error_of(bytes, &work.x[at], &scales);
                    }
                }
            }
        }
        work.tied[at] = cut::tied_of(&planes, mask);
        work.two[at] = !opaque && cut::two_colors(simd, &work.x[at], &planes, mask);
        if LISTED && mask != u16::MAX {
            // A block the image has only some pixels of is predicted a
            // block at a time, over those pixels, and its planes fitted in
            // the lanes with the rest.
            let texels = cut::texels_of(&work.x[at], mask);
            listed::listed_alone(stats, work, at, &texels, weigh);
            continue;
        }
        bins.add(if opaque { Bin::Held } else { Bin::Free }, at);
    }
    // In the uniform metric's units, which the estimates' thresholds are
    // in: of the opaque blocks, and of the others.
    let (held_wf, wf) = (weigh.at(true).floats(), weigh.at(false).floats());
    if LISTED {
        bins::estimate(simd, &listed::Listed, (work, rooms), &bins, (&held_wf, &wf));
        listed::rank::threes_apart(simd, (work, rooms), out.len(), &held_wf);
    } else {
        bins::estimate(simd, &fast::Quick, (work, rooms), &bins, (&held_wf, &wf));
        fast::listed_of(simd, (work, rooms), stats, out.len(), held_wf);
    }
    for at in 0..out.len() {
        if work.ruled[at] {
            continue;
        }
        #[cfg(debug_assertions)]
        check_list::<LISTED>(stats, work, at, weigh);
        // Each block with alpha of two colours is fitted in mode 4 as well;
        // and under exact extremes, each with alpha at 0 or 255 in modes 5
        // and 4 with alpha alone.
        offer_two_colors(work, at);
        offer_exact(simd, work, at, (weigh, tuning_of::<LISTED>(work)));
    }
    if !place.in_lanes {
        fit_apart::<S, LISTED>(simd, work, stats, out, weigh, report);
    } else if LISTED {
        listed::blocks(
            simd,
            (work, &mut rooms.lanes),
            stats,
            out,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            shown.as_deref(),
            report,
        );
    } else {
        fast::blocks(simd, (work, &mut rooms.lanes), stats, out, weigh, report);
    }
}

/// The blocks `out` of a batch, their choices listed, each fitted a block at
/// a time ([`fitted_alone`]): under weights the fit's lanes don't hold.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fit_apart<S: Simd, const LISTED: bool>(
    simd: S,
    work: &Work,
    stats: &mut Stats,
    out: &mut [[u8; 16]],
    weigh: &Weigh,
    report: &mut Report,
) {
    let tuning = tuning_of::<LISTED>(work);
    for (at, bytes) in out.iter_mut().enumerate() {
        if work.ruled[at] {
            continue;
        }
        let made = fitted_alone(simd, stats, work, at, weigh, tuning);
        let (mode, error) = kept_of(work, at, made, bytes);
        #[cfg(debug_assertions)]
        check_block::<LISTED>(simd.level(), work, at, weigh, (*bytes, error));
        report.count(Mode::ALL[mode], work.mask[at].count_ones(), error);
    }
}

/// Writes in `bytes` the `at`th block as `made`, its choice's bits, its bytes
/// and its error, unless it is grey and its bytes as one channel, written
/// already, are kept ([`grey_kept`]): the mode and the error of what is there.
#[cfg_attr(not(debug_assertions), inline(always))]
fn kept_of(
    work: &Work,
    at: usize,
    (bits, packed, error): (u16, [u8; 16], u64),
    bytes: &mut [u8; 16],
) -> (usize, u64) {
    let grey = work.grey[at];
    if grey_kept((bits & 7) as u8, error, grey) {
        (6, grey)
    } else {
        *bytes = packed;
        (usize::from(bits & 7), error)
    }
}

/// Whether the predictor's lanes take the weights `weigh`: where every
/// colour has some weight. Alpha of none is left out of every plane in the
/// lanes, as the predictor leaves it out a block at a time; a colour of
/// none is not.
pub(super) fn predicts_in_lanes(weigh: &Weigh) -> bool {
    !weigh.weights[..3].contains(&0) && !weigh.opaque[..3].contains(&0)
}

/// Whether alpha counts under the weights `weigh`: where it has some
/// weight. Where it has none, no block's alpha is held, and no pixel at 0
/// or 255 is kept.
#[cfg_attr(not(debug_assertions), inline(always))]
fn alpha_counts(weigh: &Weigh) -> bool {
    weigh.weights[3] != 0
}

/// Adds [`TWO_COLORS`] to the `at`th block's choices where it has alpha and
/// two colours at most and they lack it, as the encode a block at a time
/// adds it ([`Tuning::two_colors`]).
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_two_colors(work: &mut Work, at: usize) {
    let count = usize::from(work.listed_count[at]);
    if work.two[at] && !work.listed[at][..count].contains(&TWO_COLORS.bits()) {
        work.listed[at][count % Tuning::MOST_CHECKED] = TWO_COLORS.bits();
        work.listed_count[at] += 1;
    }
}

/// Adds to the `at`th block's choices those [`exact_offers`] gives under
/// `tuning` where its alpha, not all opaque, is 0 or 255 somewhere and
/// counts under `weigh`: as the encode a block at a time adds them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_exact<S: Simd>(simd: S, work: &mut Work, at: usize, (weigh, tuning): (&Weigh, &Tuning)) {
    if !work.exact || work.held[at] || extremes(simd, work, at, weigh) == (0, 0) {
        return;
    }
    let count = usize::from(work.listed_count[at]);
    let (offers, offered) = exact_offers(tuning, &work.listed[at][..count]);
    for (place, choice) in offers[..offered].iter().enumerate() {
        work.listed[at][(count + place) % Tuning::MOST_CHECKED] = choice.bits();
    }
    work.listed_count[at] += offered as u8;
}

/// The choice whose bits are `bits`, which the predictor offered.
#[cfg_attr(not(debug_assertions), inline(always))]
fn choice_of(bits: u16) -> Choice {
    let Some(choice) = Choice::from_bits(bits) else {
        unreachable!("the predictor offers only choices");
    };
    choice
}

/// The places, from the first to the second, of the `at`th block's choices
/// taken only where the sum of both errors falls too: those of a block with
/// alpha that an opaque block would not be fitted as, under a tuning that
/// asks for it ([`Tuning::shown`]); none where alpha has no weight under
/// `weigh`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn past_of(work: &Work, at: usize, weigh: &Weigh, tuning: &Tuning) -> (usize, usize) {
    let moments = &work.moments[at];
    let held = work.held[at] || !alpha_counts(weigh);
    if !tuning.shown || held || moments.sum[3] == 255 * moments.n {
        return (0, 0);
    }
    let cost = &work.listed_cost[at];
    let listed = tuning.checked_for(false);
    (tuning.plain_of(|place| cost[place], listed), listed)
}

/// The `at`th block's choices fitted alone under `tuning`, a block at a
/// time, each after the first only while it may still beat the best so far,
/// its planes of most error first, and the first of the least error kept,
/// as the encode a block at a time keeps it ([`past_of`]): its bits, bytes
/// and error.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_alone<S: Simd>(
    simd: S,
    stats: &mut Stats,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    tuning: &Tuning,
) -> (u16, [u8; 16], u64) {
    let past = past_of(work, at, weigh, tuning);
    let weigh = &weigh.at(work.held[at]);
    let texels = texels_of(work, at);
    stats.set(&work.x[at], work.mask[at], &work.moments[at]);
    let mut best = (0, [0; 16], u64::MAX);
    let mut other = best;
    let count = usize::from(work.listed_count[at]);
    for (place, &bits) in work.listed[at][..count].iter().enumerate() {
        let past = past.0 <= place && place < past.1;
        let choice = choice_of(bits);
        // A fit given up at the bound is not kept: the same block as the
        // whole fit's, in any order of its planes.
        let (bound, order) = match place {
            0 => (u64::MAX, IN_ORDER),
            _ if past => (best.2.min(other.2), order(choice, stats, &weigh.weights)),
            _ => (best.2, order(choice, stats, &weigh.weights)),
        };
        let fitted = fit_under(&texels, stats, choice, weigh, tuning, bound, order);
        if past {
            if fitted.error < bound {
                other = (bits, fitted.block.bytes(), fitted.error);
            }
        } else if place == 0 || fitted.error < best.2 {
            best = (bits, fitted.block.bytes(), fitted.error);
        }
    }
    if shows_better_as(simd, &work.x[at], &weigh.weights, &best, &other) {
        other
    } else {
        best
    }
}

/// Holds the bytes and error made of the `at`th block, `made`, to those of
/// the encode a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check_block<const LISTED: bool>(
    level: fearless_simd::Level,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    made: ([u8; 16], u64),
) {
    let texels = &own_texels_of(work, at);
    let mut stats = Stats::EMPTY;
    let (tuning, limit) = (tuning_of::<LISTED>(work), work.limit);
    let fitted = encode_within(level, &mut stats, texels, weigh, tuning, limit);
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

/// Holds the statistics kept of the `at`th block, made in `stats`, the choices
/// listed for it, how many are fitted, and, but for a block Default lists
/// a block at a time, the outline found of it to those made a block at a
/// time, to the bit.
#[cfg(debug_assertions)]
fn check_list<const LISTED: bool>(stats: &mut Stats, work: &Work, at: usize, weigh: &Weigh) {
    stats.set(&work.x[at], work.mask[at], &work.moments[at]);
    let tuning = if LISTED { &DEFAULT } else { &FAST };
    let weigh = &weigh.at(work.held[at]);
    let weights = &weigh.weights;
    let made = Stats::of(&texels_of(work, at));
    assert_eq!(
        (made.x, made.whole, made.mask),
        (stats.x, stats.whole, stats.mask),
        "the statistics a block at a time"
    );
    let opaque = super::super::opaque(stats);
    let mut out = [Candidate::NONE; Tuning::MOST_CHECKED];
    let size = tuning.checked_for(opaque);
    let wf = weigh.floats();
    let count = super::rank_by(stats, opaque, (weights, &wf), tuning, &mut out[..size]);
    // The whole list, and how many of it are fitted: Default's every one.
    let size = if LISTED { count } else { size };
    let mut expected = [(0u16, 0u32); Tuning::MOST_CHECKED];
    for (expected, candidate) in expected.iter_mut().zip(&out[..size]) {
        *expected = (candidate.choice.bits(), candidate.predicted.to_bits());
    }
    let mut listed = [(0u16, 0u32); Tuning::MOST_CHECKED];
    for (place, listed) in listed.iter_mut().enumerate().take(size) {
        *listed = (
            work.listed[at][place],
            work.listed_cost[at][place].to_bits(),
        );
    }
    let fitted = usize::from(work.listed_count[at]);
    assert_eq!((fitted, listed), (count, expected), "the predictor's list");
    if LISTED && work.mask[at] != u16::MAX {
        return;
    }
    let whole = &work.whole[at];
    // Mode 6's channels as the predictor reads them: alpha left out where
    // the block is opaque or alpha has no weight.
    let channels: &[usize] = if opaque || !alpha_counts(weigh) {
        &[0, 1, 2]
    } else {
        &[0, 1, 2, 3]
    };
    let outline = super::super::model::principal(&stats.whole, channels, &wf, tuning.model_turns);
    let bits = |outline: &Principal| {
        [
            outline.trace.to_bits(),
            outline.l1.to_bits(),
            outline.axis[0].to_bits(),
            outline.axis[1].to_bits(),
            outline.axis[2].to_bits(),
            outline.axis[3].to_bits(),
        ]
    };
    assert_eq!(bits(whole), bits(&outline), "the predictor's outline");
}

#[cfg(test)]
mod tests;
