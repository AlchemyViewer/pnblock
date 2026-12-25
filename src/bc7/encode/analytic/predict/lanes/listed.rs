//! [`Effort::Default`](crate::Effort::Default)'s encode with its
//! predictor's blocks and the planes of every choice it checks in vector
//! lanes: what [`super::super::encode_image`] runs for it.
//!
//! A batch of blocks is cut from the image and binned, the opaque blocks
//! and the others, as Fast's are. The predictor's lists are made sixteen
//! blocks at a time ([`rank`]), each block's four choices those
//! [`rank_by`](super::super::rank_by) lists. The planes of every choice
//! listed are then binned by how they are stored and fitted sixteen at a
//! time ([`fit_planes`]), and each block is the first of its choices of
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
//! colour no weight, the image is encoded a block at a time; where alpha has
//! none, every block is cut as opaque. Under one whose weights sum to more
//! than the fit's lanes hold, each block's choices are fitted a block at a
//! time ([`super::fitted_alone`]). A block the image has only some pixels of
//! is predicted a block at a time, over the pixels it has
//! ([`listed_alone`]), and its planes are fitted in the lanes with the rest.

pub(super) mod rank;

use fearless_simd::prelude::*;

use crate::bc7::block::Mode;
use crate::bc7::encode::Report;
use crate::encode::color::texels::Texels;

use super::super::super::bins::Estimates;
use super::super::super::kernel::layout::{LAYOUTS, Layout};
use super::super::super::kernel::{LANES, Room};
use super::super::super::quick::lanes::within::held_to;
use super::super::super::quick::lanes::{Binned, PLANES, assembled, extremes, fit_planes};
use super::super::super::stats::Stats;
use super::super::super::{DEFAULT, Tuning};
#[cfg(any(feature = "unstable-measure", test))]
use super::Shown;
#[cfg(debug_assertions)]
use super::check_block;
use super::whole::whole;
use super::{Rooms, Work, kept_of, tuning_of};
#[cfg(all(debug_assertions, any(feature = "unstable-measure", test)))]
use crate::bc7::encode::visible::Scales;
use crate::encode::color::weigh::Weigh;

/// The most planes a block's choices can have: three each.
const MOST_PLANES: usize = 3 * Tuning::MOST_CHECKED;

// The list is the predictor's whole: none of its choices left unfitted for
// being predicted far over the best. A block with alpha has room for those
// offered beside it.
const _: () = assert!(
    Tuning::DEFAULT.margin <= 0.0
        && Tuning::DEFAULT.exact_more >= 1
        && (Tuning::DEFAULT.checked_alpha + Tuning::DEFAULT.exact_more) as usize
            <= Tuning::MOST_CHECKED,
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
    let count = super::super::rank_by(
        stats,
        opaque,
        (&weigh.weights, &weigh.floats()),
        &DEFAULT,
        &mut out[..size],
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

/// Default's estimates: each block's list, the whole block's choices,
/// then for those mode 6 leaves open every partition into two, and which
/// of the opaque ones ask for partitions into three, offered once every
/// block's list is made ([`rank::threes_apart`]).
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
        whole::<S, HELD, { rank::KEPT }>(simd, room, group, wf, &Tuning::DEFAULT)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn partitions<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, rooms): (&mut Work, &mut Rooms<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) {
        rank::partitions_apart::<S, HELD>(simd, (work, rooms), group, wf);
    }
}

/// Default's fit of the blocks `out` of a batch, their choices listed, in
/// the lanes, a Scaled block's scales in `shown`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn blocks<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    stats: &mut Stats,
    out: &mut [[u8; 16]],
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] shown: Option<&Shown>,
    report: &mut Report,
) {
    let weights = &weigh.weights;
    let count = out.len();
    let tuning = tuning_of::<true>(work);
    // The planes of the blocks' choices, fitted as many blocks at a time as
    // their places hold: first every plane of each block's first choice and
    // the plane of most pixels of each of its others, then the rest of those
    // others that are still under the first's error, which the rest could
    // only add to; then each block, of its choices the first of the least
    // error, its planes' shares and its own bits. Where the blocks are held
    // to a limit, every plane is fitted in the first set, as any choice may
    // be the one within it.
    let mut from = 0;
    while from < count {
        let mut binned = Binned::NONE;
        let mut planes = 0;
        let mut to = from;
        // A group's room left past the planes' places.
        while to < count && planes + MOST_PLANES <= PLANES - LANES {
            if !work.ruled[to] {
                let extremes = extremes(simd, work, to, weigh);
                let size = usize::from(work.listed_count[to]);
                for place in 0..size {
                    let bits = work.listed[to][place];
                    let layout = layout_of(work, to, bits);
                    planes += usize::from(layout.count);
                    let which = if place == 0 || work.limit.is_some() {
                        u8::MAX
                    } else {
                        1 << first_plane(layout)
                    };
                    binned.add_planes(work, to, bits, extremes, which);
                }
            }
            to += 1;
        }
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
        if let Some(limit) = work.limit {
            let mut job = 0;
            for (at, bytes) in out.iter_mut().enumerate().take(to).skip(from) {
                if work.ruled[at] {
                    continue;
                }
                let (bits, packed, error, planes) = assembled(work, at, weigh, job);
                let made = ((bits, packed, error), *bytes);
                let (bits, packed, error) = held_to(simd, work, at, weigh, limit, job, made);
                job += planes;
                *bytes = packed;
                #[cfg(debug_assertions)]
                check_block::<true>(simd.level(), work, at, weigh, (*bytes, error));
                let mode = Mode::ALL[usize::from(bits & 7)];
                report.count(mode, work.mask[at].count_ones(), error);
            }
            debug_assert_eq!(job, binned.jobs, "every plane of a block's");
            from = to;
            continue;
        }
        let mut rest = Binned::after(&binned);
        let mut job = 0;
        for at in from..to {
            if work.ruled[at] {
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
            if work.ruled[at] {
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
            let made = (bits, packed.to_le_bytes(), best_error);
            let (mode, error) = kept_of(work, at, made, bytes);
            #[cfg(all(debug_assertions, any(feature = "unstable-measure", test)))]
            if let Some(shown) = shown
                && work.scaled[at]
            {
                check_scaled(work, at, &shown[at], (*bytes, error));
            } else {
                check_block::<true>(simd.level(), work, at, weigh, (*bytes, error));
            }
            #[cfg(all(debug_assertions, not(any(feature = "unstable-measure", test))))]
            check_block::<true>(simd.level(), work, at, weigh, (*bytes, error));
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
