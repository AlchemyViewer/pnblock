//! Blocks told their choices, their planes fitted in the lanes.

use fearless_simd::prelude::*;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::{Report, told};
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

#[cfg(debug_assertions)]
use super::super::super::fit_chosen_by;
use super::super::super::kernel::layout::LANE_WEIGHT;
use super::super::super::kernel::{BATCH, Room};
#[cfg(debug_assertions)]
use super::super::super::quick::lanes::texels_of;
use super::super::super::quick::lanes::{Binned, PLANES, assembled, extremes, fit_planes};
use super::super::super::stats::Stats;
use super::super::super::{Tuning, cut};
#[cfg(debug_assertions)]
use super::choice_of;
use super::{Work, alpha_counts, predicts_in_lanes};

/// [`encode_in`](super::encode_in) for blocks told their choices, `told` a
/// block: each block coded as its choice says, as an encode told its choices
/// codes it a block at a time. Where the choice is a rule's, the rule's block: one
/// colour as the solid block's choice, one channel as mode 6, and two greys
/// as mode 3's first partition. Otherwise the choice's quick fit under
/// `tuning`, its planes fitted in the lanes with the rest, which hold the
/// weights `weigh` ([`tells_in_lanes`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in super::super) fn told_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    (told, blocks): (&[Choice], &mut [[u8; 16]]),
    across: usize,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    // The groups' arrays of lanes, set up once.
    let mut room = Room::new(simd);
    let mut start = 0;
    for (chunk, told) in blocks.chunks_mut(BATCH).zip(told.chunks(BATCH)) {
        let place = (start, across);
        told_batch(
            simd,
            (work, &mut room),
            &mut stats,
            pixels,
            (chunk, told),
            place,
            weigh,
            tuning,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Whether a quick effort's blocks told their choices are fitted in the
/// lanes under the weights `weigh`: where every colour counts and they sum
/// to as much as the lanes hold.
pub(crate) fn tells_in_lanes(weigh: &Weigh) -> bool {
    predicts_in_lanes(weigh) && weigh.sum() <= LANE_WEIGHT
}

/// [`told_in`]'s batch: the blocks `out` of the image at `place`, its first
/// and how many a row, told the choices `told`.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, what it is told, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn told_batch<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    (out, told): (&mut [[u8; 16]], &[Choice]),
    (start, across): (usize, usize),
    weigh: &Weigh,
    tuning: &Tuning,
    report: &mut Report,
) {
    let mut binned = Binned::NONE;
    for (at, (bytes, &choice)) in out.iter_mut().zip(told).enumerate() {
        let n = start + at;
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let alpha = alpha_counts(weigh);
        let block = cut::block(simd, pixels, left, top, alpha, &mut work.x[at]);
        let (mask, solid) = (block.mask, block.solid);
        work.mask[at] = mask;
        work.ruled[at] = true;
        // A block of one colour leaves its planes unwritten: they are
        // written here, for the rules and for its told choice to be fitted.
        if let Some(color) = solid {
            cut::of_one_color(&mut work.x[at], mask, color);
        }
        let texels = cut::texels_of(&work.x[at], mask);
        // The rules, where the choice is theirs.
        if let Some(fitted) = told::ruled(simd.level(), &texels, choice, weigh, true) {
            *bytes = fitted.block.bytes();
            report.count(fitted.block.mode, mask.count_ones(), fitted.error);
            continue;
        }
        let opaque = texels.opaque();
        // The choice's planes, to be fitted in the lanes.
        stats.fill(&texels);
        work.moments[at] = stats.whole;
        work.held[at] = opaque && alpha_counts(weigh);
        work.ruled[at] = false;
        work.listed[at][0] = choice.bits();
        work.listed_count[at] = 1;
        let extremes = extremes(simd, work, at, weigh);
        binned.add(work, at, choice.bits(), extremes);
    }
    debug_assert!(binned.jobs <= PLANES, "at most six planes a block");
    fit_planes(
        simd,
        (work, room),
        stats,
        &binned,
        weigh,
        #[cfg(any(feature = "unstable-measure", test))]
        None,
        tuning,
    );
    let mut job = 0;
    for (at, bytes) in out.iter_mut().enumerate() {
        if work.ruled[at] {
            continue;
        }
        let (bits, packed, error, planes) = assembled(work, at, weigh, job);
        job += planes;
        *bytes = packed;
        #[cfg(debug_assertions)]
        check_told(work, at, (weigh, tuning), (choice_of(bits), packed, error));
        report.count(
            Mode::ALL[usize::from(bits & 7)],
            work.mask[at].count_ones(),
            error,
        );
    }
}

/// Holds the block made of the `at`th block told its choice, its bytes and
/// error, to the fit of that choice a block at a time.
#[cfg(debug_assertions)]
fn check_told(
    work: &Work,
    at: usize,
    (weigh, tuning): (&Weigh, &Tuning),
    (choice, packed, error): (Choice, [u8; 16], u64),
) {
    let texels = texels_of(work, at);
    let stats = Stats::of(&texels);
    let fitted = fit_chosen_by(&texels, &stats, choice, weigh, tuning);
    assert_eq!(
        (packed, error),
        (fitted.block.bytes(), fitted.error),
        "the block a block at a time, told its choice"
    );
}
