//! What [`Effort::Fast`](crate::Effort::Fast) does its own way: one partition
//! into two a block, the one nearest the split of its pixels, and every plane
//! of the choices listed fitted at once.

use fearless_simd::prelude::*;

use crate::bc7::block::Mode;
use crate::bc7::encode::Report;
use crate::encode::color::weigh::Weigh;

use super::super::super::bins::Estimates;
use super::super::super::kernel::assign::{nearest, part, scatter, sums, weighed};
use super::super::super::kernel::load::{gather_in, vector};
use super::super::super::kernel::outline::outline;
use super::super::super::kernel::{F, LANES, Room, U, bit, channels, pick};
use super::super::super::model::lanes::{CURVES, costs};
use super::super::super::quick::lanes::within::held_to;
use super::super::super::quick::lanes::{Binned, PLANES, assembled, extremes, fit_planes, shown};
use super::super::super::stats::{SECOND, Stats};
use super::super::super::{FAST, Tuning};
use super::super::{Candidate, List, Model, threes};
#[cfg(debug_assertions)]
use super::check_block;
use super::ranked::Ranked;
use super::threes::offer_threes;
use super::whole::{mean_of, read, whole};
use super::{Rooms, Work, choice_of, kept_of, past_of, tuning_of};

/// The most choices the tuning fits an opaque block: the first, and a
/// second where it is predicted within [`Tuning::margin`] of the first.
const KEPT: usize = Tuning::FAST.checked as usize;

/// The choices it fits a block with alpha, every one of them.
const KEPT_ALPHA: usize = Tuning::FAST.checked_alpha as usize;

// One choice or two for an opaque block, and as many as are listed for one
// with alpha, the best of them kept as it is fitted.
const _: () = assert!(
    (KEPT == 1 || KEPT == 2) && KEPT_ALPHA >= 1,
    "the best of the choices fitted is the block"
);

// Fast asks for partitions into three by its first choice alone
// ([`partition_of`]): its last is predicted no lower.
const _: () = assert!(
    Tuning::FAST.settle_three >= Tuning::FAST.settle_last,
    "the setting for the last choice met by the first"
);

/// The most planes a block's choices can have: three each of an opaque
/// block's, and two each of one's with alpha, those offered beside its list
/// among them ([`Tuning::two_colors`], [`Tuning::exact_more`]).
const MOST_PLANES: usize = {
    let more = Tuning::FAST.exact_more as usize;
    let alpha = 2 * (KEPT_ALPHA + if more > 1 { more } else { 1 });
    if alpha > 3 * KEPT { alpha } else { 3 * KEPT }
};

const _: () = assert!(
    MOST_PLANES <= PLANES - LANES && MOST_PLANES <= 2 * Tuning::MOST_CHECKED,
    "a block's planes and a group past them"
);

/// Fast's estimates: of the whole block, mode 6's and those of modes 5
/// and 4 offered after it; then the partitions of the blocks mode 6 leaves
/// open.
pub(super) struct Quick;

impl Estimates for Quick {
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
        if HELD {
            whole::<S, HELD, KEPT>(simd, room, group, wf, &FAST)
        } else {
            whole::<S, HELD, KEPT_ALPHA>(simd, room, group, wf, &FAST)
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn partitions<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, rooms): (&mut Work, &mut Rooms<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) {
        partition::<S, HELD>(simd, (work, &mut rooms.lanes), group, wf);
    }
}

/// Fast's lists of the first `count` blocks of a batch, estimated, made
/// whole: the partitions into three offered where they are asked for, the
/// opaque blocks' weights `wf` in the uniform metric's units, and how many
/// of each block's choices are fitted.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn listed_of<S: Simd>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    stats: &mut Stats,
    count: usize,
    wf: [f32; 4],
) {
    // Only opaque blocks are given partitions into three: whole ones'
    // sixteen blocks at a time, and those of a block the image has only some
    // pixels of a block at a time.
    offer_threes::<S, KEPT>(simd, (work, rooms), count, &wf, FAST.model_turns);
    let model = Model {
        tuning: &FAST,
        weight: wf,
        unit: wf.map(f32::to_bits) == [1f32.to_bits(); 4],
    };
    for at in 0..count {
        if work.ruled[at] {
            continue;
        }
        if work.three[at] && work.mask[at] != u16::MAX {
            stats.set(&work.x[at], work.mask[at], &work.moments[at]);
            threes_of(stats, &model, work, at);
        }
        work.listed_count[at] = fitted_of(work, at);
    }
}

/// Fast's fit of the blocks `out` of a batch, their choices listed, in the
/// lanes.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn blocks<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    stats: &mut Stats,
    out: &mut [[u8; 16]],
    weigh: &Weigh,
    report: &mut Report,
) {
    let count = out.len();
    let tuning = tuning_of::<false>(work);
    // As many blocks at a time as their planes' places hold: a batch, but
    // where nearly every block has alpha and as many planes as it can.
    let mut from = 0;
    while from < count {
        let mut binned = Binned::NONE;
        let mut to = from;
        while to < count && binned.jobs + MOST_PLANES <= PLANES - LANES {
            let at = to;
            to += 1;
            if work.ruled[at] {
                continue;
            }
            let extremes = extremes(simd, work, at, weigh);
            for place in 0..usize::from(work.listed_count[at]) {
                binned.add(work, at, work.listed[at][place], extremes);
            }
        }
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

        // The blocks: of each one's choices the first of the least error, its
        // planes' shares and its choice's own bits.
        let mut job = 0;
        for (at, bytes) in out.iter_mut().enumerate().take(to).skip(from) {
            if work.ruled[at] {
                continue;
            }
            let (bits, packed, error, planes) = assembled(work, at, weigh, job);
            let mut made = (bits, packed, error);
            if !work.held[at] {
                let past = past_of(work, at, weigh, tuning);
                if work.listed[at][past.0..past.1].contains(&bits) {
                    made = shown(simd, work, at, weigh, job, past, made);
                }
            }
            let (mode, error) = if let Some(limit) = work.limit {
                let (bits, packed, error) =
                    held_to(simd, work, at, weigh, limit, job, (made, *bytes));
                *bytes = packed;
                (usize::from(bits & 7), error)
            } else {
                kept_of(work, at, made, bytes)
            };
            job += planes;
            #[cfg(debug_assertions)]
            check_block::<false>(simd.level(), work, at, weigh, (*bytes, error));
            report.count(Mode::ALL[mode], work.mask[at].count_ones(), error);
        }
        debug_assert_eq!(job, binned.jobs, "every plane of a block's");
        from = to;
    }
}

/// The partitions into three of the `at`th block, whose statistics are
/// `stats`, offered to its list as the predictor offers them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn threes_of(stats: &Stats, model: &Model<'_>, work: &mut Work, at: usize) {
    let mut out = [Candidate::NONE; KEPT];
    for (place, out) in out.iter_mut().enumerate() {
        out.choice = choice_of(work.listed[at][place]);
        out.predicted = work.listed_cost[at][place];
    }
    let mut list = List {
        out: &mut out,
        count: KEPT,
    };
    threes(stats, model, &[0, 1, 2], &mut list);
    for (place, out) in out.iter().enumerate() {
        work.listed[at][place] = out.choice.bits();
        work.listed_cost[at][place] = out.predicted;
    }
}

/// How many of the `at`th block's choices are fitted, as
/// [`rank_by`](super::super::rank_by) counts them: every one listed for a
/// block with alpha; for an opaque one the first, and each after it while it is
/// predicted within [`Tuning::margin`] times the first's, every one where
/// there is no margin.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_of(work: &Work, at: usize) -> u8 {
    let moments = &work.moments[at];
    if moments.sum[3] != 255 * moments.n {
        return KEPT_ALPHA as u8;
    }
    let cost = &work.listed_cost[at];
    let bar = FAST.margin * cost[0];
    let mut count = 1;
    while count < KEPT && (FAST.margin <= 0.0 || cost[count] <= bar) {
        count += 1;
    }
    count as u8
}

/// The partitions into two of the blocks of `group`, which mode 6 did not
/// settle, predicted and offered: the rest of what the predictor does for
/// them before partitions into three, opaque blocks' where `HELD`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition<S: Simd, const HELD: bool>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
) {
    if HELD {
        partition_in::<S, 3, KEPT>(simd, (work, room), group, wf);
    } else {
        partition_in::<S, 4, KEPT_ALPHA>(simd, (work, room), group, wf);
    }
}

/// [`partition_of`] of the blocks of `group` in their first `C` channels,
/// loaded into `room` and their second subsets' pixels kept there.
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_in<S: Simd, const C: usize, const K: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
) {
    let x = channels::<_, C>(&mut room.x);
    let (masks, n) = gather_in::<S, C>(simd, (&work.x, &work.mask), group, x);
    let kept = channels::<_, C>(&mut room.fit.kept);
    partition_of::<S, C, K>(simd, work, group, wf, x, kept, (masks, n));
}

/// [`partition`] of the blocks of `group` in `C` channels, three where
/// they are opaque: their pixels `x`, which of them the image has,
/// `masks`, and how many, `n`; those of a partition's second subset written
/// in `kept`. Their lists hold `K` choices.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_of<S: Simd, const C: usize, const K: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; C],
    kept: &mut [[F<S>; 16]; C],
    (masks, n): (U<S>, F<S>),
) {
    let held = C == 3;
    let zero = F::splat(simd, 0.0);
    let (sum, products) = sums::<S, C>(x);
    let mut ranked = Ranked::<S, K>::load(simd, work, group);
    let mut channels = [0usize; C];
    for (k, channel) in channels.iter_mut().enumerate() {
        *channel = k;
    }
    let w = weighed(simd, wf, channels);
    // Each pixel's place along the whole block's axis, nothing where the
    // image lacks it, and its side of their mean: the shortlist's.
    let mut axis = [[0f32; LANES]; 4];
    for (lane, &at) in group.iter().enumerate() {
        for (k, axis) in axis.iter_mut().enumerate() {
            axis[lane] = work.whole[usize::from(at)].axis[k];
        }
    }
    let mut scale = [zero; C];
    for k in 0..C {
        scale[k] = w[k] * vector(simd, &axis[k]);
    }
    let mut at = [zero; 16];
    let mut total = zero;
    for (p, at) in at.iter_mut().enumerate() {
        let mut place = scale[0] * x[0][p];
        for k in 1..C {
            place += scale[k] * x[k][p];
        }
        *at = pick(bit(simd, masks, p), place, zero);
        total += *at;
    }
    let mut upper = U::splat(simd, 0);
    for (p, &at) in at.iter().enumerate() {
        let over = (n * at).simd_gt(total);
        upper |= over.select(U::splat(simd, 1 << p), U::splat(simd, 0));
    }
    upper &= masks;
    let partition = nearest(simd, upper, masks);
    // The partition's second subset, and its sums under its mask; the
    // first's are the block's less those.
    let parts: [u32; LANES] = partition.into();
    let mut seconds = [0u32; LANES];
    for lane in 0..LANES {
        seconds[lane] = u32::from(SECOND[(parts[lane] & 63) as usize]);
    }
    let second_mask = U::from_slice(simd, &seconds) & masks;
    for p in 0..16 {
        let has = bit(simd, second_mask, p);
        for (kept, x) in kept.iter_mut().zip(x) {
            kept[p] = pick(has, x[p], zero);
        }
    }
    let (second_sum, second_products) = sums::<S, C>(kept);
    let second_n = second_mask.count_ones().to_float::<F<S>>();
    let mut first_sum = sum;
    let mut first_products = products;
    for c in 0..C {
        first_sum[c] = sum[c] - second_sum[c];
        for d in 0..C {
            first_products[c][d] = products[c][d] - second_products[c][d];
        }
    }
    let first_n = n - second_n;
    let mean = mean_of(wf, &channels);
    let kinds = if held {
        [true, true, false, false]
    } else {
        [false, false, true, false]
    };
    let mut cost = [[zero; 4]; 2];
    for (cost, (count, sum, products)) in cost.iter_mut().zip([
        (first_n, &first_sum, &first_products),
        (second_n, &second_sum, &second_products),
    ]) {
        let s = part(&scatter::<S, C>(count, sum, products), channels);
        let outline = outline::<S, C>(&s, &w, Tuning::FAST.model_turns);
        let parts = costs(
            &CURVES.two,
            count,
            &read(&outline, count, mean),
            mean,
            kinds,
        );
        // A subset of no pixel costs nothing.
        let some = count.simd_ne(zero);
        for (cost, part) in cost.iter_mut().zip(parts) {
            *cost = pick(some, part, zero);
        }
    }
    let partition_bits = partition << 3;
    if held {
        ranked.offer(partition_bits | U::splat(simd, 1), cost[0][0] + cost[1][0]);
        ranked.offer(partition_bits | U::splat(simd, 3), cost[0][1] + cost[1][1]);
    } else {
        ranked.offer(partition_bits | U::splat(simd, 7), cost[0][2] + cost[1][2]);
    }
    ranked.store(work, group);
    // Partitions into three for opaque blocks nothing listed yet predicts
    // under the setting.
    if held {
        let three = ranked.cost[0]
            .simd_ge(F::splat(simd, FAST.settle_three))
            .to_bitmask();
        for (lane, &at) in group.iter().enumerate() {
            work.three[usize::from(at)] = three >> lane & 1 != 0;
        }
    }
}
