//! What the model makes of whole blocks, a lane a block: mode 6, and each
//! rotation of modes 5 and 4.

use fearless_simd::prelude::*;

use super::super::super::Tuning;
use super::super::super::kernel::assign::{part, scatter, sums, weighed};
use super::super::super::kernel::load::gather_in;
use super::super::super::kernel::outline::{Outline, alone, outline, paired};
use super::super::super::kernel::{BATCH, F, LANES, Room, U, channels, pick};
use super::super::super::model::Principal;
use super::super::super::model::lanes::{CURVES, Reading, costs};
use super::super::super::stats::{Moments, PAIR};
use super::super::choice;
use super::Work;
use super::ranked::Ranked;

/// The colours of each rotation of a block with alpha, and the channel it
/// puts alone.
const COLORS: [[usize; 3]; 4] = [[0, 1, 2], [3, 1, 2], [0, 3, 2], [0, 1, 3]];
const ALONE: [usize; 4] = [3, 0, 1, 2];

/// Each kind a family of modes 5 and 4 is read as: mode 5's, and mode 4's
/// with its index selector clear and set.
const FAMILY_KINDS: [bool; 4] = [true, true, true, false];

/// The choices of modes 5 and 4 in the order their predictions are kept,
/// four rotations a family, each as its bits.
const ROTATED: [u16; 12] = {
    let families = [(5, false), (4, false), (4, true)];
    let mut bits = [0; 12];
    let mut at = 0;
    while at < 12 {
        let (mode, selector) = families[at / 4];
        bits[at] = choice(mode, 0, (at % 4) as u8, selector).bits();
        at += 1;
    }
    bits
};

/// The mean weight of `channels`, as the predictor reads it: their
/// weights summed in their order, over their count.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn mean_of(wf: &[f32; 4], channels: &[usize]) -> f32 {
    let mut sum = 0.0;
    for &channel in channels {
        sum += wf[channel & 3];
    }
    sum / channels.len() as f32
}

/// What the model reads of a plane of `n` pixels with the outline
/// `outline`, its channels' mean weight `mean`, as
/// [`Model::read`](super::super::Model::read) reads it: by quotients by the count
/// and its square.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn read<S: Simd>(outline: &Outline<S>, n: F<S>, mean: f32) -> Reading<S> {
    let line = (outline.trace - outline.l1) / n;
    Reading::of(line, outline.l1 / (n * n), mean)
}

/// Mode 6's prediction for the blocks of `group`, then that of modes 5 and
/// 4 offered after it, four rotations a family, to a list of `KEPT` for
/// each block, kept in `work` with each block's moments and its outline in
/// mode 6's channels: what `whole_block` offers a list, opaque blocks'
/// where `HELD` and others' otherwise, by the model's turns and the
/// prediction that settles a block of `tuning`, Fast's or Default's. Whether
/// mode 6 settles each block, a bit a lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn whole<S: Simd, const HELD: bool, const KEPT: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
    tuning: &Tuning,
) -> u64 {
    // Alpha of no weight: every block is cut as opaque, and has its planes
    // made apart, so that every other metric's code is as it was.
    if HELD && wf[3].to_bits() == 0 {
        return colors_whole::<S, KEPT>(simd, (work, room), group, (wf, tuning));
    }
    if HELD {
        let x = channels::<_, 3>(&mut room.x);
        let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 3>(x);
        keep_moments::<S, 3>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 3>(n, &sum, &products);
        held_whole::<S, KEPT, true>(simd, work, group, (wf, tuning), n, &s)
    } else {
        debug_assert!(wf[3].to_bits() != 0, "alpha counts in a block with some");
        let x = channels::<_, 4>(&mut room.x);
        let (_, n) = gather_in::<S, 4>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 4>(x);
        keep_moments::<S, 4>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 4>(n, &sum, &products);
        free_whole::<S, KEPT>(simd, work, group, (wf, tuning), n, &s)
    }
}

/// [`whole`] where alpha has no weight: [`colors_whole_in`] as a function of
/// its own, made for `simd`'s instruction set, so that the code of the
/// encodes that weigh alpha is not made larger by it.
#[inline(never)]
fn colors_whole<S: Simd, const KEPT: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
) -> u64 {
    simd.vectorize(
        #[inline(always)]
        || colors_whole_in::<S, KEPT>(simd, (work, room), group, (wf, tuning)),
    )
}

/// [`whole`] where alpha has no weight: the planes of an opaque block's, but
/// with alpha not held in mode 6.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn colors_whole_in<S: Simd, const KEPT: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
) -> u64 {
    let x = channels::<_, 3>(&mut room.x);
    let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
    let (sum, products) = sums::<S, 3>(x);
    keep_moments::<S, 3>(&mut work.moments, group, n, &sum, &products);
    let s = scatter::<S, 3>(n, &sum, &products);
    held_whole::<S, KEPT, false>(simd, work, group, (wf, tuning), n, &s)
}

/// [`whole`] for opaque blocks, of the scatter matrix `s` of their colours
/// and their counts of pixels `n`, with alpha held in mode 6 where
/// `HELD_SIX`: of blocks whose colours alone count otherwise
/// ([`colors_whole`]).
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_whole<S: Simd, const KEPT: usize, const HELD_SIX: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
    n: F<S>,
    s: &[[F<S>; 3]; 3],
) -> u64 {
    let colors = [0, 1, 2];
    let mean = mean_of(wf, &colors);
    let six = outline::<S, 3>(s, &weighed(simd, wf, colors), tuning.model_turns);
    let reading = read(&six, n, mean);
    let laid = &CURVES;
    // Mode 6's kind, alpha held or not: the first of the family or the
    // second.
    let six_cost = if HELD_SIX {
        costs(&laid.six, n, &reading, mean, [true, false, false, false])[0]
    } else {
        costs(&laid.six, n, &reading, mean, [false, true, false, false])[1]
    };
    let settled = six_cost.simd_lt(F::splat(simd, tuning.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 12];
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held, which is not fitted.
    let color = costs(&laid.color, n, &reading, mean, FAMILY_KINDS);
    for family in 0..3 {
        predicted[4 * family] = color[family];
    }
    for rotation in 1..4 {
        let alone_at = rotation - 1;
        let pair = [[1, 2], [0, 2], [0, 1]][alone_at];
        let two = paired(&part(s, pair), &weighed(simd, wf, pair));
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_two = mean_of(wf, &pair);
        let colors = costs(
            &laid.paired,
            n,
            &read(&two, n, mean_two),
            mean_two,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = colors[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    offer_whole::<S, KEPT>(simd, work, group, (six_cost, &predicted), &six);
    settled.to_bitmask()
}

/// [`whole`] for blocks with alpha, of the scatter matrix `s` of their
/// four channels and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn free_whole<S: Simd, const KEPT: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
    n: F<S>,
    s: &[[F<S>; 4]; 4],
) -> u64 {
    let every = [0, 1, 2, 3];
    let mean = mean_of(wf, &every);
    let turns = tuning.model_turns;
    let six = outline::<S, 4>(s, &weighed(simd, wf, every), turns);
    let laid = &CURVES;
    let six_cost = costs(
        &laid.six,
        n,
        &read(&six, n, mean),
        mean,
        [false, true, false, false],
    )[1];
    let settled = six_cost.simd_lt(F::splat(simd, tuning.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 12];
    for rotation in 0..4 {
        let colors = COLORS[rotation];
        let alone_at = ALONE[rotation];
        let w = weighed(simd, wf, colors);
        let three = outline::<S, 3>(&part(s, colors), &w, turns);
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_three = mean_of(wf, &colors);
        let color = costs(
            &laid.color,
            n,
            &read(&three, n, mean_three),
            mean_three,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = color[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    offer_whole::<S, KEPT>(simd, work, group, (six_cost, &predicted), &six);
    settled.to_bitmask()
}

/// Offers each block of `group` mode 6 at `six_cost`, then modes 5 and 4 at
/// `predicted`, four rotations a family, in that order, to a new list of
/// `KEPT`; keeps the lists, and the outline `six` of each block in mode 6's
/// channels.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_whole<S: Simd, const KEPT: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (six_cost, predicted): (F<S>, &[F<S>; 12]),
    six: &Outline<S>,
) {
    let mut list = Ranked::<S, KEPT>::new(simd);
    let six_bits = U::splat(simd, u32::from(choice(6, 0, 0, false).bits()));
    list.offer(six_bits, six_cost);
    for (&bits, &cost) in ROTATED.iter().zip(predicted) {
        list.offer(U::splat(simd, u32::from(bits)), cost);
    }
    list.store(work, group);
    let trace: [f32; LANES] = six.trace.into();
    let l1: [f32; LANES] = six.l1.into();
    let axes: [[f32; LANES]; 4] = [
        six.axis[0].into(),
        six.axis[1].into(),
        six.axis[2].into(),
        six.axis[3].into(),
    ];
    for (lane, &at) in group.iter().enumerate() {
        let mut axis = [0f32; 4];
        for (axis, axes) in axis.iter_mut().zip(&axes) {
            *axis = axes[lane];
        }
        work.whole[usize::from(at)] = Principal {
            trace: trace[lane],
            l1: l1[lane],
            axis,
        };
    }
}

/// Keeps in `kept` the moments of some pixels of each of the blocks of
/// `group`, their counts `n` and their sums `sum` and `products` in the
/// blocks' first `C` channels: all four, or the colours of opaque blocks,
/// whose alpha's sums are those of 255 at every pixel. Every number is a
/// whole number under 2^24, exact.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_moments<S: Simd, const C: usize>(
    kept: &mut [Moments; BATCH],
    group: &[u8],
    n: F<S>,
    sum: &[F<S>; C],
    products: &[[F<S>; C]; C],
) {
    let simd = n.simd;
    let counts = whole_numbers(n);
    let mut sums = [[0u32; LANES]; 4];
    let mut pairs = [[0u32; LANES]; 10];
    for c in 0..4 {
        sums[c] = if c < C {
            whole_numbers(sum[c])
        } else {
            whole_numbers(F::splat(simd, 255.0) * n)
        };
        for d in c..4 {
            pairs[PAIR[c][d]] = if d < C {
                whole_numbers(products[c % C][d % C])
            } else if c < C {
                whole_numbers(F::splat(simd, 255.0) * sum[c])
            } else {
                whole_numbers(F::splat(simd, 65_025.0) * n)
            };
        }
    }
    for (lane, &at) in group.iter().enumerate() {
        let moments = &mut kept[usize::from(at)];
        moments.n = counts[lane];
        for (sum, sums) in moments.sum.iter_mut().zip(&sums) {
            *sum = sums[lane];
        }
        for (product, pairs) in moments.products.iter_mut().zip(&pairs) {
            *product = pairs[lane];
        }
    }
}

/// `predicted`, four rotations of modes 5 and 4 a family, at infinity, and
/// so never taken, where the rotation would part colours that the block of
/// that lane of `group` has tied ([`Moments::tied`]).
#[cfg_attr(not(debug_assertions), inline(always))]
fn untie<S: Simd, const N: usize>(simd: S, work: &Work, group: &[u8], predicted: &mut [F<S>; N]) {
    let mut tied = [0u32; LANES];
    let mut any = 0;
    for (tied, &at) in tied.iter_mut().zip(group) {
        *tied = u32::from(work.tied[usize::from(at)]);
        any |= *tied;
    }
    if any == 0 {
        return;
    }
    let tied = U::from_slice(simd, &tied);
    let infinity = F::splat(simd, f32::INFINITY);
    for rotation in 1..4 {
        let bit = U::splat(simd, 1 << (rotation - 1));
        let parts = (tied & bit).simd_eq(bit);
        for family in 0..3 {
            let at = 4 * family + rotation;
            predicted[at] = pick(parts, infinity, predicted[at]);
        }
    }
}

/// Each lane of `x`, a whole number under 2^24, as one.
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole_numbers<S: Simd>(x: F<S>) -> [u32; LANES] {
    x.to_int::<U<S>>().into()
}
