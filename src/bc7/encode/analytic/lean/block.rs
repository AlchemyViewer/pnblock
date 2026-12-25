//! The lean path a block at a time: what the tests hold the encodes to,
//! which take blocks in vector lanes ([`lanes`]). The estimates are the
//! lanes' of one block, by the same steps in the same order, and the choices
//! they keep are fitted by [`one`](super::one).

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, f32x16};

use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
use crate::bc7::encode::fit::Fitted;
use crate::bc7::encode::solid;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

use super::super::kernel::load::floats;
use super::super::model::{FITTED, Families, pick, scatter};
use super::super::stats::{SECOND, Stats, nearest, parts};
use super::super::{EXACT_CHOICES, UNLIMITED, extreme, grey_kept, offers_within, opaque};
use super::one::{Known, clear, fit_in, outline, outline_in};
use super::{Best, Count, Lean, THREE, choice, lanes, reading, sign, threes};

/// The model's curves the per-block estimates read, laid out once.
static FAMILIES: Families = Families::of(&FITTED);

impl Best {
    /// Mode 6 estimated at `cost`, and nothing else yet.
    const fn of(cost: f32) -> Self {
        let none = (choice(6, 0, 0, false), f32::INFINITY);
        Self {
            choice: choice(6, 0, 0, false),
            cost,
            next: [none; 2],
        }
    }

    /// The best, and as many of the next as there are of the `checks` asked
    /// for past the first.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn choices(&self, checks: u8) -> Choices {
        let mut more = [None; 2];
        for (at, &(choice, cost)) in self.next.iter().enumerate() {
            if usize::from(checks) > at + 1 && cost < f32::INFINITY {
                more[at] = Some(choice);
            }
        }
        (self.choice, more)
    }
}

/// The choice estimated best, and the next ones to fit as well.
type Choices = (Choice, [Option<Choice>; 2]);

/// [`encode_image`](super::encode_image) a block at a time, each by [`block_in`]: what the
/// tests hold the encode with blocks in lanes to.
pub(super) fn encode_by_block(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    dispatch!(level, simd => encode_in(simd, pixels, blocks, across, weigh, lean))
}

/// [`encode_by_block`] with the vectors of `simd`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn encode_in<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    for (n, bytes) in blocks.iter_mut().enumerate() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let texels = texels.weighed(&weigh.weights);
        let fitted = block_in(simd, &mut stats, &texels, weigh, lean);
        let packed = fitted.block.bytes();
        debug_assert_eq!(
            crate::bc7::encode::fit::pack(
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
    report
}

/// The block for `texels` the lean path makes under `lean`: one of solid
/// colour by rule, or the choice estimated best fitted once. Its statistics
/// are made in `stats`, a place the caller keeps from block to block.
#[cfg_attr(not(debug_assertions), inline(always))]
fn block_in<S: Simd>(
    simd: S,
    stats: &mut Stats,
    texels: &Texels,
    weigh: &Weigh,
    lean: &Lean,
) -> Fitted {
    let weigh = &weigh.at(texels.opaque());
    if let Some(color) = texels.solid() {
        return Fitted {
            block: solid::block(color),
            error: 0,
        };
    }
    // A block of one channel coded exactly as one is settled, and so is a
    // grey one of two values.
    let one = crate::bc7::encode::grey::Grey::of(texels);
    let level = simd.level();
    let grey = one.map(|grey| crate::bc7::encode::grey::fitted(level, &grey, &weigh.weights));
    if let Some((grey, _)) = grey
        && grey.error == 0
    {
        return grey;
    }
    if let Some(block) = one.as_ref().and_then(crate::bc7::encode::grey::two) {
        return Fitted { block, error: 0 };
    }
    if let Some((grey, true)) = grey
        && lean.near
    {
        return grey;
    }
    let own = block_own(simd, stats, texels, weigh, lean, grey.is_none());
    match grey {
        Some((grey, _)) if grey_kept(own.block.mode.number(), own.error, grey.error) => grey,
        _ => own,
    }
}

/// [`block_in`] for a block no rule settles: the choice estimated best
/// fitted once, and mode 6 too on an opaque block with colours tied where
/// `six_too` says, as it does for a block not of one channel.
#[cfg_attr(not(debug_assertions), inline(always))]
fn block_own<S: Simd>(
    simd: S,
    stats: &mut Stats,
    texels: &Texels,
    weigh: &Weigh,
    lean: &Lean,
    six_too: bool,
) -> Fitted {
    let weights = &weigh.weights;
    stats.fill(texels);
    let stats = &*stats;
    let xf = [
        floats(simd, &stats.x[0]),
        floats(simd, &stats.x[1]),
        floats(simd, &stats.x[2]),
        floats(simd, &stats.x[3]),
    ];
    // In the uniform metric's units, which the estimates' thresholds are
    // in.
    let wf = weigh.floats();
    // An opaque block is estimated as one whether its alpha counts, and is
    // held, or not.
    let opaque = opaque(stats);
    let clear = !opaque && clear(stats) && weights[3] != 0;
    let mut known = Known::NONE;
    let six = choice(6, 0, 0, false);
    let (choice, more) = if opaque {
        let best = decide_held(simd, stats, &xf, &wf, lean, false, &mut known);
        let (second, cost) = best.next[0];
        let within = lean.margin > 0.0 && cost <= lean.margin * best.cost;
        (best.choice, [within.then_some(second), None])
    } else if clear {
        // Estimated as held, at 0, and checked as a block with alpha.
        decide_held(simd, stats, &xf, &wf, lean, true, &mut known).choices(lean.checks_alpha)
    } else {
        decide_alpha(simd, stats, &xf, &wf, lean, &mut known)
    };
    // Mode 6 as well on an opaque block with colours tied, estimated best in
    // modes 5 or 4, where there is room.
    let mut more = more;
    if six_too
        && opaque
        && matches!(choice.mode().number(), 4 | 5)
        && stats.whole.tied() != 0
        && choice != six
        && !more.contains(&Some(six))
        && let Some(room) = more.iter_mut().find(|more| more.is_none())
    {
        *room = Some(six);
    }
    // Under exact extremes, a block with alpha at 0 or 255 offered modes 4
    // and 5 with alpha alone, as many as there is room for.
    let mut listed = [choice.bits(); lanes::SLOTS + 1];
    let mut count = 1;
    for more in more.into_iter().flatten() {
        listed[count] = more.bits();
        count += 1;
    }
    let kept = !opaque && !clear && weights[3] != 0 && extreme(stats);
    let (offers, offered) = if lean.price == UNLIMITED && kept {
        offers_within(lean.exact_room(), &listed[..count])
    } else {
        (EXACT_CHOICES, 0)
    };
    let mut fitted = fit_in(simd, stats, &xf, choice, weigh, lean, &known);
    // On a block with alpha, where asked, the next best too, and the one
    // whose error is the least kept, the first of those as good.
    for choice in more
        .into_iter()
        .flatten()
        .chain(offers[..offered].iter().copied())
    {
        let other = fit_in(simd, stats, &xf, choice, weigh, lean, &known);
        if other.error < fitted.error {
            fitted = other;
        }
    }
    fitted
}

/// The choice estimated best for an opaque block: mode 6, its alpha held
/// where it counts and free where it has no weight, mode 5's rotations (and
/// mode 4's where asked), and modes 1 and 3 by one partition, then 0 and 2,
/// where mode 6 does not settle it.
/// For a block whose alpha is held at 0 (`clear`), which the modes that
/// store no alpha would decode to 255: mode 4's as on a block with alpha,
/// and mode 7 by the one partition, its subsets three channels of five
/// bits and a P-bit held, of two bits of index, as mode 2's are, in place
/// of modes 0 to 3.
#[cfg_attr(not(debug_assertions), inline(always))]
fn decide_held<S: Simd>(
    simd: S,
    stats: &Stats,
    xf: &[f32x16<S>; 4],
    wf: &[f32; 4],
    lean: &Lean,
    clear: bool,
    known: &mut Known,
) -> Best {
    let whole = &stats.whole;
    let count = Count::of(whole.n);
    let entries = scatter(whole);
    let tied = whole.tied();
    let colors = [0, 1, 2];
    let mean = (wf[0] + wf[1] + wf[2]) / 3.0;
    let six = outline_in::<3>(&entries, colors, wf, lean.turns);
    known.whole = Some(six.axis);
    let read = reading(&six, count, mean);
    // With alpha held, or free where it has no weight.
    let free = usize::from(wf[3].to_bits() == 0);
    let mut best = Best::of(FAMILIES.six.costs::<false>(count.n, read)[free]);
    let settled = best.cost < lean.settle;
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held.
    let four = if clear { lean.four_alpha } else { lean.four };
    let costs = FAMILIES.color.costs::<false>(count.n, read);
    best.offer(choice(5, 0, 0, false), costs[0]);
    if four {
        best.offer(choice(4, 0, 0, false), costs[1]);
        best.offer(choice(4, 0, 0, true), costs[2]);
    }
    for rotation in 1..4u8 {
        let alone = usize::from(rotation - 1);
        let pair = [[1, 2], [0, 2], [0, 1]][alone];
        let two = outline_in::<2>(&entries, pair, wf, lean.turns);
        let one = outline_in::<1>(&entries, [alone], wf, lean.turns);
        let paired = FAMILIES.paired.costs::<false>(
            count.n,
            reading(&two, count, f32::midpoint(wf[pair[0]], wf[pair[1]])),
        );
        let lone = FAMILIES
            .lone
            .costs::<false>(count.n, reading(&one, count, wf[alone]));
        if parts(tied, usize::from(rotation)) {
            continue;
        }
        best.offer(choice(5, 0, rotation, false), paired[0] + lone[0]);
        if four {
            best.offer(choice(4, 0, rotation, false), paired[1] + lone[1]);
            best.offer(choice(4, 0, rotation, true), paired[2] + lone[2]);
        }
    }
    if settled {
        return best;
    }
    let partition = sign_partition::<S, 3>(simd, stats, xf, colors, wf, &six.axis);
    let second = stats.subset(SECOND[usize::from(partition)]);
    let first = whole.less(&second);
    let outlines = [
        outline::<3>(&first, colors, wf, lean.turns),
        outline::<3>(&second, colors, wf, lean.turns),
    ];
    let mut cost = [0f32; 4];
    let laid = if clear { &THREE } else { &FAMILIES.two };
    for (moments, outline) in [&first, &second].into_iter().zip(&outlines) {
        let count = Count::of(moments.n);
        let costs = laid.costs::<false>(count.n, reading(outline, count, mean));
        for (cost, part) in cost.iter_mut().zip(costs) {
            *cost += pick(moments.n != 0, part, 0.0);
        }
    }
    if clear {
        best.offer(choice(7, partition, 0, false), cost[1]);
    } else {
        best.offer(choice(1, partition, 0, false), cost[0]);
        best.offer(choice(3, partition, 0, false), cost[1]);
    }
    known.partition = Some(partition);
    known.second = second;
    known.axes = [outlines[0].axis, outlines[1].axis];
    if !clear && lean.three && best.cost >= lean.settle_three {
        threes(stats, xf, wf, lean, &six.axis, &mut best);
    }
    best
}

/// The choice estimated best for a block with alpha: mode 6 in four
/// channels, mode 5 with alpha alone (and the other rotations, and mode 4,
/// where asked), and mode 7 by one partition where mode 6 does not settle it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn decide_alpha<S: Simd>(
    simd: S,
    stats: &Stats,
    xf: &[f32x16<S>; 4],
    wf: &[f32; 4],
    lean: &Lean,
    known: &mut Known,
) -> Choices {
    let whole = &stats.whole;
    let count = Count::of(whole.n);
    let entries = scatter(whole);
    let tied = whole.tied();
    let every = [0, 1, 2, 3];
    let mean = (wf[0] + wf[1] + wf[2] + wf[3]) / 4.0;
    let six = outline_in::<4>(&entries, every, wf, lean.turns);
    known.whole = Some(six.axis);
    let mut best = Best::of(
        FAMILIES
            .six
            .costs::<false>(count.n, reading(&six, count, mean))[1],
    );
    let settled = best.cost < lean.settle;
    let rotations = if lean.rotations { 4 } else { 1 };
    for rotation in 0..rotations {
        let alone = (rotation + 3) % 4;
        let mut source = [0usize, 1, 2, 3];
        source.swap(3, alone);
        let three = outline_in::<3>(&entries, [source[0], source[1], source[2]], wf, lean.turns);
        let one = outline_in::<1>(&entries, [alone], wf, lean.turns);
        let colors = FAMILIES.color.costs::<false>(
            count.n,
            reading(
                &three,
                count,
                (wf[source[0]] + wf[source[1]] + wf[source[2]]) / 3.0,
            ),
        );
        let lone = FAMILIES
            .lone
            .costs::<false>(count.n, reading(&one, count, wf[alone]));
        if parts(tied, rotation) {
            continue;
        }
        let rotation = rotation as u8;
        best.offer(choice(5, 0, rotation, false), colors[0] + lone[0]);
        if lean.four_alpha {
            best.offer(choice(4, 0, rotation, false), colors[1] + lone[1]);
            best.offer(choice(4, 0, rotation, true), colors[2] + lone[2]);
        }
    }
    if settled {
        return best.choices(lean.checks_alpha);
    }
    let partition = sign_partition::<S, 4>(simd, stats, xf, every, wf, &six.axis);
    let second = stats.subset(SECOND[usize::from(partition)]);
    let first = whole.less(&second);
    let outlines = [
        outline::<4>(&first, every, wf, lean.turns),
        outline::<4>(&second, every, wf, lean.turns),
    ];
    let mut cost = 0.0;
    for (moments, outline) in [&first, &second].into_iter().zip(&outlines) {
        let count = Count::of(moments.n);
        let part = FAMILIES
            .two
            .costs::<false>(count.n, reading(outline, count, mean))[2];
        cost += pick(moments.n != 0, part, 0.0);
    }
    best.offer(choice(7, partition, 0, false), cost);
    known.partition = Some(partition);
    known.second = second;
    known.axes = [outlines[0].axis, outlines[1].axis];
    best.choices(lean.checks_alpha)
}

/// The partition into two nearest the split of the block's pixels by the
/// side of its mean each lies on along `axis` in `channels` ([`sign`]),
/// either way round.
#[cfg_attr(not(debug_assertions), inline(always))]
fn sign_partition<S: Simd, const N: usize>(
    simd: S,
    stats: &Stats,
    xf: &[f32x16<S>; 4],
    channels: [usize; N],
    wf: &[f32; 4],
    axis: &[f32; 4],
) -> u8 {
    let upper = sign::<S, N>(simd, stats, xf, channels, wf, axis);
    nearest(upper, stats.mask)
}
