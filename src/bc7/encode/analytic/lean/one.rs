//! The lean fit of one block to a choice, with the block's pixels in
//! vector lanes: what the tests and builds with debug assertions hold the
//! encodes to, which fit sixteen blocks at a time
//! ([`lanes`](super::lanes)). A release build has none of it.

use core::hint::select_unpredictable;

use fearless_simd::prelude::*;
#[cfg(debug_assertions)]
use fearless_simd::{Level, dispatch};
use fearless_simd::{f32x16, mask32x16};

use crate::bc7::block::{Block, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::fit::Fitted;
use crate::bc7::encode::scalar::interpolate;
use crate::bptc;
use crate::encode::color::weigh::Weigh;

use super::super::kernel::layout::{ROUND, Shape};
#[cfg(debug_assertions)]
use super::super::kernel::load::floats;
use super::super::model::{Scatter, pick, scatter};
use super::super::quick::ends::{BESIDE, row};
use super::super::stats::{Moments, PAIR, SECOND, Stats, THIRD};
use super::super::{UNLIMITED, bytes_of, opaque, price_in, sqrt};
use super::{Lean, Outline, least};

/// What the estimates found on the way that the fit would find again: the
/// axis of the whole block in mode 6's channels, and the partition into two
/// estimated, with its second subset's sums and both subsets' axes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Known {
    pub(super) whole: Option<[f32; 4]>,
    pub(super) partition: Option<u8>,
    pub(super) second: Moments,
    pub(super) axes: [[f32; 4]; 2],
}

impl Known {
    pub(super) const NONE: Self = Self {
        whole: None,
        partition: None,
        second: Moments {
            n: 0,
            sum: [0; 4],
            products: [0; 10],
        },
        axes: [[0.0; 4]; 2],
    };
}

/// Whether every pixel the image has in the block has an alpha of 0: then
/// alpha is held at 0 where it counts, as an opaque block's is at 255, in
/// the modes that store it.
pub(super) const fn clear(stats: &Stats) -> bool {
    stats.whole.sum[3] == 0
}

/// The block for the pixels of `stats` coded as `choice` as the lean path
/// codes it: what an encode under `lean` makes of the block where it picks
/// that choice. `level` is the instruction set its vector code runs on.
///
/// The encodes fit with blocks in vector lanes; builds with debug
/// assertions check each block told its choice against this fit of one
/// block. A release build of the tests has no use for it, and leaves it out.
#[cfg(debug_assertions)]
pub(super) fn fit_chosen(
    stats: &Stats,
    choice: Choice,
    weigh: &Weigh,
    lean: &Lean,
    level: Level,
) -> Fitted {
    let weigh = &weigh.at(opaque(stats));
    dispatch!(level, simd => {
        let xf = core::array::from_fn(
            #[inline(always)]
            |channel| floats(simd, &stats.x[channel]),
        );
        fit_in(simd, stats, &xf, choice, weigh, lean, &Known::NONE)
    })
}

/// The outline of the scatter matrix of `moments` in `channels`, each
/// channel's unit of error counted as its weight in `wf`: [`outline_in`]
/// of its entries.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn outline<const N: usize>(
    moments: &Moments,
    channels: [usize; N],
    wf: &[f32; 4],
    turns: u8,
) -> Outline {
    outline_in::<N>(&scatter(moments), channels, wf, turns)
}

/// [`super::outline_in`] of any number of channels: one is its own axis, and
/// two have their larger eigenvalue in closed form.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn outline_in<const N: usize>(
    entries: &Scatter,
    channels: [usize; N],
    wf: &[f32; 4],
    turns: u8,
) -> Outline {
    if N > 2 {
        return super::outline_in::<N>(entries, channels, wf, turns);
    }
    // The second of one channel is the first again, and not read.
    let [c, d] = [channels[0] & 3, channels[N - 1] & 3];
    let (a, e) = (wf[c] * entries[PAIR[c][c]], wf[d] * entries[PAIR[d][d]]);
    if N == 1 {
        let some = a > 0.0;
        return Outline {
            trace: pick(some, a, 0.0),
            l1: pick(some, a, 0.0),
            axis: [1.0, 0.0, 0.0, 0.0],
        };
    }
    let apart = entries[PAIR[c][d]];
    let trace = a + e;
    let some = trace > 0.0;
    let half = 0.5 * (a - e);
    let root = sqrt(half * half + wf[c] * wf[d] * apart * apart);
    let l1 = least(0.5 * trace + root, trace);
    let (x, y) = (apart * wf[d], l1 - a);
    let alone = x == 0.0 && y <= 0.0;
    Outline {
        trace: pick(some, trace, 0.0),
        l1: pick(some, l1, 0.0),
        axis: [pick(alone, 1.0, x), pick(alone, 0.0, y), 0.0, 0.0],
    }
}

/// A plane as fitted.
#[derive(Clone, Copy, Debug, Default)]
struct Planed {
    /// Each end's stored value in each of the plane's channels.
    stored: [[u8; 4]; 2],
    /// Each end's P-bit.
    p: [u8; 2],
    /// An index for every pixel of the block.
    indices: [u8; 16],
    /// The squared error of the plane's pixels the image has.
    error: u64,
}

/// The block for the pixels of `stats` coded as `choice`, each plane by the
/// lean fit, with the axes and sums the estimates found in `known`. `xf`
/// are the block's pixels as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn fit_in<S: Simd>(
    simd: S,
    stats: &Stats,
    xf: &[f32x16<S>; 4],
    choice: Choice,
    weigh: &Weigh,
    lean: &Lean,
    known: &Known,
) -> Fitted {
    let weights = &weigh.weights;
    let mode = choice.mode();
    let m = mode.info();
    let mut block = Block::new(mode);
    block.partition = choice.partition();
    block.rotation = choice.rotation();
    block.index_selector = choice.index_selector();
    let held = m.alpha_bits != 0 && opaque(stats) && weights[3] != 0;
    // Alpha held at 0, as at 255 on an opaque block, where every pixel's is
    // 0 and the mode stores it.
    let clear = m.alpha_bits != 0 && !held && clear(stats) && weights[3] != 0;
    let mut error = 0;
    if m.alpha_bits == 0 {
        // A mode that stores no alpha decodes it to 255.
        error = u64::from(weights[3]) * stats.whole.below_opaque();
    }
    let _ = simd;
    let wf = weigh.floats();
    let pass = Pass {
        stats,
        xf,
        weights,
        wf: &wf,
        shift: weigh.shift,
        lean,
        held_p: u8::from(!clear),
    };
    let held = held || clear;
    if m.index_bits2 != 0 {
        error += dual(&pass, &mut block, choice, held, known);
    } else {
        error += subsets(&pass, &mut block, choice, held, known);
    }
    debug_assert!(
        {
            let mut ordered = block;
            ordered.order_anchors();
            ordered == block
        },
        "every anchor's top bit is clear"
    );
    Fitted { block, error }
}

/// What every plane of a block's fit reads: its statistics, its pixels as
/// floats, the metric and the effort, and what alpha is held at.
struct Pass<'a, S: Simd> {
    stats: &'a Stats,
    xf: &'a [f32x16<S>; 4],
    weights: &'a [u32; 4],
    /// The weights in the uniform metric's units.
    wf: &'a [f32; 4],
    /// How many times a squared error in `weights`' units is halved to be
    /// in the uniform metric's, which the effort's price is in.
    shift: u8,
    lean: &'a Lean,
    /// What alpha is held at, where it is, as its P-bits and its ends'
    /// stored values say: 1 and the greatest on an opaque block, 0 and 0
    /// where every pixel's alpha is 0.
    held_p: u8,
}

/// The planes of a mode of one set of indices, a subset each, fitted into
/// `block`; their error.
#[cfg_attr(not(debug_assertions), inline(always))]
fn subsets<S: Simd>(
    pass: &Pass<'_, S>,
    block: &mut Block,
    choice: Choice,
    held: bool,
    known: &Known,
) -> u64 {
    let stats = pass.stats;
    let mode = choice.mode();
    let m = mode.info();
    let partition = choice.partition();
    let shape = Shape {
        bits: m.color_bits,
        p: mode.p_bits(),
        held,
        index_bits: m.index_bits,
    };
    // Each subset's pixels and sums.
    let mut masks = [u16::MAX, 0, 0];
    let mut moments = [Moments::default(); 3];
    let mut axes = [None; 3];
    match m.subsets {
        1 => {
            moments[0] = stats.whole;
            axes[0] = known.whole;
        }
        2 => {
            let second = SECOND[usize::from(partition & 63)];
            masks = [!second, second, 0];
            let given = known.partition == Some(partition);
            moments[1] = if given {
                known.second
            } else {
                stats.subset(second)
            };
            debug_assert_eq!(moments[1], stats.subset(second));
            moments[0] = stats.whole.less(&moments[1]);
            if given {
                axes = [Some(known.axes[0]), Some(known.axes[1]), None];
            }
        }
        _ => {
            let [one, two] = THIRD[usize::from(partition & 63)];
            masks = [!(one | two), one, two];
            moments[1] = stats.subset(one);
            moments[2] = stats.subset(two);
            moments[0] = stats.whole.less(&moments[1]).less(&moments[2]);
        }
    }
    let anchors = bptc::anchors(m.subsets, partition);
    let colors = m.alpha_bits == 0 || held;
    let mut error = 0;
    for subset in 0..usize::from(m.subsets) {
        let (mask, moments) = (masks[subset], &moments[subset]);
        let axis = axes[subset];
        let planed = if colors {
            plane::<S, 3>(pass, moments, mask, [0, 1, 2], shape, axis)
        } else {
            plane::<S, 4>(pass, moments, mask, [0, 1, 2, 3], shape, axis)
        };
        if held {
            // The greatest value stored widens to 255, and 0 to 0.
            let most = held_end(m.alpha_bits, pass.held_p);
            block.endpoints[subset][0][3] = most;
            block.endpoints[subset][1][3] = most;
        }
        let slots: &[usize] = if colors { &[0, 1, 2] } else { &[0, 1, 2, 3] };
        let anchor = usize::from(anchors[subset % 3] & 15);
        put(
            block,
            subset % 3,
            slots,
            &planed,
            &shape,
            anchor,
            mask,
            false,
        );
        error += planed.error;
    }
    error
}

/// The two planes of modes 4 and 5, the colours and the lone channel,
/// fitted into `block`; their error.
#[cfg_attr(not(debug_assertions), inline(always))]
fn dual<S: Simd>(
    pass: &Pass<'_, S>,
    block: &mut Block,
    choice: Choice,
    held: bool,
    known: &Known,
) -> u64 {
    let mode = choice.mode();
    let m = mode.info();
    let rotation = usize::from(choice.rotation());
    // The channel each slot holds: under a rotation, alpha and a colour
    // change places.
    let mut source = [0usize, 1, 2, 3];
    if rotation != 0 {
        source.swap(3, rotation - 1);
    }
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let (narrow, wide) = (m.index_bits, m.index_bits2);
    let swapped = choice.index_selector();
    let color_shape = Shape {
        bits: m.color_bits,
        p: PBits::None,
        held: false,
        index_bits: if swapped { wide } else { narrow },
    };
    let lone_shape = Shape {
        bits: m.alpha_bits,
        p: PBits::None,
        held: false,
        index_bits: if swapped { narrow } else { wide },
    };
    let whole = &pass.stats.whole;
    let mut error = 0;
    // The colours: three slots, less alpha where it is held there.
    if held && alpha != 3 {
        let most = held_end(m.color_bits, pass.held_p);
        block.endpoints[0][0][alpha] = most;
        block.endpoints[0][1][alpha] = most;
        let slots: [usize; 2] = match alpha {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        let channels = [source[slots[0]], source[slots[1]]];
        let planed = plane::<S, 2>(pass, whole, u16::MAX, channels, color_shape, None);
        put(
            block,
            0,
            &slots,
            &planed,
            &color_shape,
            0,
            u16::MAX,
            swapped,
        );
        error += planed.error;
    } else {
        let channels = [source[0], source[1], source[2]];
        let axis = if held { known.whole } else { None };
        let planed = plane::<S, 3>(pass, whole, u16::MAX, channels, color_shape, axis);
        put(
            block,
            0,
            &[0, 1, 2],
            &planed,
            &color_shape,
            0,
            u16::MAX,
            swapped,
        );
        error += planed.error;
    }
    // The lone channel, unless it is alpha held.
    if held && alpha == 3 {
        let most = held_end(m.alpha_bits, pass.held_p);
        block.endpoints[0][0][3] = most;
        block.endpoints[0][1][3] = most;
    } else {
        let planed = plane::<S, 1>(pass, whole, u16::MAX, [source[3]], lone_shape, None);
        put(block, 0, &[3], &planed, &lone_shape, 0, u16::MAX, !swapped);
        error += planed.error;
    }
    error
}

/// The value stored of `bits` bits that alpha is held at: the greatest,
/// which widens to 255, where `held_p` is 1, and 0 where it is 0.
const fn held_end(bits: u8, held_p: u8) -> u8 {
    if held_p == 0 {
        0
    } else {
        ((1u16 << bits) - 1) as u8
    }
}

/// Puts the plane `planed` of `subset` into `block`: its endpoints in
/// `slots`, its P-bits, and its indices of the pixels of `mask`, into the
/// secondary indices where `secondary`. Where the anchor's index has its
/// top bit set, the ends change places and every index turns about, which
/// decodes the same.
#[expect(
    clippy::too_many_arguments,
    reason = "a plane and where each of its parts goes"
)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn put(
    block: &mut Block,
    subset: usize,
    slots: &[usize],
    planed: &Planed,
    shape: &Shape,
    anchor: usize,
    mask: u16,
    secondary: bool,
) {
    let top = 1u8 << (shape.index_bits - 1);
    let turn = planed.indices[anchor & 15] & top != 0;
    let flip = select_unpredictable(turn, 2 * top - 1, 0);
    let [low, high] = planed.stored.map(u32::from_le_bytes);
    let first = select_unpredictable(turn, high, low).to_le_bytes();
    let second = select_unpredictable(turn, low, high).to_le_bytes();
    let ends = &mut block.endpoints[subset];
    for (channel, &slot) in slots.iter().enumerate() {
        ends[0][slot & 3] = first[channel];
        ends[1][slot & 3] = second[channel];
    }
    if shape.p != PBits::None {
        let [p0, p1] = planed.p;
        block.p_bits[subset] = select_unpredictable(turn, [p1, p0], [p0, p1]);
    }
    let indices = if secondary {
        &mut block.indices2
    } else {
        &mut block.indices
    };
    let own = u128::from(bytes_of(mask as u8)) | u128::from(bytes_of((mask >> 8) as u8)) << 64;
    let turned = u128::from_le_bytes(planed.indices) ^ u128::from_le_bytes([flip; 16]);
    *indices = ((u128::from_le_bytes(*indices) & !own) | (turned & own)).to_le_bytes();
}

/// The alpha a plane's ends must decode to where its subset holds pixels
/// at 0 or 255 ([`super::Extremes::Ends`]): an end of alpha is pinned to
/// each extreme the subset holds, the end of higher alpha to 255 and the
/// other to 0, or both to the one value every pixel has.
#[derive(Clone, Copy, Debug)]
struct Pins {
    /// Alpha's place among the plane's channels; 4 where nothing is pinned.
    at: usize,
    high: bool,
    low: bool,
    every: bool,
}

impl Pins {
    const NONE: Self = Self {
        at: 4,
        high: false,
        low: false,
        every: false,
    };

    /// What each end must decode to, the second the end of higher alpha
    /// where `turned` is false.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn wanted(&self, high: usize) -> [Option<u8>; 2] {
        let mut wanted = [None; 2];
        if self.every {
            let value = if self.high { 255 } else { 0 };
            return [Some(value); 2];
        }
        if self.high {
            wanted[high & 1] = Some(255);
        }
        if self.low {
            wanted[(high & 1) ^ 1] = Some(0);
        }
        wanted
    }
}

/// The lean fit of one plane: the pixels of `mask` that the image has, in
/// `channels`, whose sums are `moments`, stored as `shape` says.
///
/// The pixels are spread over the levels along `axis` (or the plane's own,
/// [`outline`], where none is given): each pixel's place between the least
/// and the greatest place, by one multiplication and a rounding. The
/// endpoints are the least-squares ones of that spread, each channel's
/// rounded to the nearest value stored, under the P-bit of each end that
/// leaves its channels nearest in sum. The last indices are each pixel's
/// place on the line between the endpoints as stored, again by one
/// multiplication and a rounding, and their error is measured once.
///
/// Every pass over the pixels is sixteen lanes of 32-bit floats that hold
/// whole numbers, or numbers of a few bits past the point, exactly: a
/// rounding is by adding and taking away a float whose last bit is a unit,
/// and a sum of whole numbers is exact in any order. So every instruction
/// set makes the same numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn plane<S: Simd, const N: usize>(
    pass: &Pass<'_, S>,
    moments: &Moments,
    mask: u16,
    channels: [usize; N],
    shape: Shape,
    axis: Option<[f32; 4]>,
) -> Planed {
    let (stats, wf, weights) = (pass.stats, pass.wf, pass.weights);
    let simd = pass.xf[0].simd;
    let present = mask & stats.mask;
    let n = moments.n;
    let mut planed = Planed {
        p: if shape.held { [pass.held_p; 2] } else { [0, 0] },
        ..Planed::default()
    };
    if n == 0 {
        return planed;
    }
    let top = f32::from((1u16 << shape.index_bits) - 1);
    let turns = pass.lean.turns;
    let axis = match axis {
        Some(axis) => axis,
        None => outline::<N>(moments, channels, wf, turns).axis,
    };
    debug_assert!(
        N < 3
            || axis.map(f32::to_bits)
                == outline::<N>(moments, channels, wf, turns)
                    .axis
                    .map(f32::to_bits),
        "the axis given is the plane's own"
    );
    let keep = mask32x16::<S>::from_bitmask(simd, u64::from(present));
    let zero = f32x16::splat(simd, 0.0);
    let round = f32x16::splat(simd, ROUND);
    // Each pixel's place along the axis, and the least and greatest of
    // those the plane fits.
    let mut at = zero;
    for (index, &channel) in channels.iter().enumerate() {
        let scale = wf[channel & 3] * axis[index];
        at += pass.xf[channel & 3] * scale;
    }
    let low = keep
        .select(at, f32x16::splat(simd, f32::INFINITY))
        .reduce_min();
    let high = keep
        .select(at, f32x16::splat(simd, f32::NEG_INFINITY))
        .reduce_max();
    // The first indices: the levels spread evenly over the span, and each
    // pixel's weight, nothing for a pixel the plane does not fit.
    let span = high - low;
    let scale = if span > 0.0 { top / span } else { 0.0 };
    let t = ((at - low) * scale).max(zero).min(f32x16::splat(simd, top));
    let level = (t + round) - round;
    let w = keep.select((level * (64.0 / top) + round) - round, zero);
    // The sums of the spread: of the weights, of their squares, and of
    // each by each channel. Whole numbers under 2^24, exact.
    let w1 = w.reduce_sum() as i32;
    let w2 = (w * w).reduce_sum() as i32;
    let mut wx = [0i32; N];
    for (wx, &channel) in wx.iter_mut().zip(&channels) {
        *wx = (w * pass.xf[channel & 3]).reduce_sum() as i32;
    }
    // The least-squares endpoints: the mean and a step from it along the
    // line, in code values.
    let n = n as i32;
    let divisor = n * w2 - w1 * w1;
    let each = 1.0 / n as f32;
    let over = if divisor == 0 {
        0.0
    } else {
        1.0 / (n * divisor) as f32
    };
    let mut targets = [[0f32; N]; 2];
    for c in 0..N {
        let sum = moments.sum[channels[c] & 3] as i32;
        let mean = sum as f32 * each;
        let q = (n * wx[c] - sum * w1) as f32;
        let (first, second) = if divisor == 0 {
            (mean, mean)
        } else {
            (
                mean - (q * w1 as f32) * over,
                mean + (q * (64 * n - w1) as f32) * over,
            )
        };
        targets[0][c] = first.clamp(0.0, 255.0);
        targets[1][c] = second.clamp(0.0, 255.0);
    }
    // Alpha's ends pinned where the subset holds 0 or 255.
    let pins = pins_of::<N>(stats, present, channels, weights);
    let wanted = if pins.at < N {
        pins.wanted(usize::from(targets[0][pins.at] <= targets[1][pins.at]))
    } else {
        [None; 2]
    };
    let ends = round_ends::<N>(
        &targets,
        channels,
        wf,
        (shape, pass.held_p),
        pins.at,
        wanted,
        divisor == 0,
    );
    planed.stored = ends.0;
    planed.p = ends.2;
    let corrected = pass.lean.corrects(&shape);
    let (mut indices, mut error) = if weights.iter().all(|&weight| weight == 1) {
        last::<S, N, true>(pass, channels, &ends.1, (top, corrected), keep)
    } else {
        last::<S, N, false>(pass, channels, &ends.1, (top, corrected), keep)
    };
    if pass.lean.price != 0 {
        error = priced::<N>(
            stats,
            channels,
            &ends.1,
            shape.index_bits,
            weights,
            present,
            price_in(pass.lean.price, pass.shift),
            &mut indices,
            error,
        );
    }
    planed.indices = indices;
    planed.error = error;
    planed
}

/// Each pixel of `present` whose alpha is 0 or 255 and decodes to
/// something else under the widened `ends` with `indices`, moved to the
/// level nearest it of those that keep its alpha, where that costs no more
/// than `price` in squared error, each channel's by its weight; and
/// `error`, the plane's, with what that moved. A plane without alpha, or
/// whose alpha counts nothing, has nothing to keep.
#[expect(
    clippy::too_many_arguments,
    reason = "the plane, its ends and indices, and its error"
)]
fn priced<const N: usize>(
    stats: &Stats,
    channels: [usize; N],
    ends: &[[i32; N]; 2],
    index_bits: u8,
    weights: &[u32; 4],
    present: u16,
    price: u32,
    indices: &mut [u8; 16],
    error: u64,
) -> u64 {
    let Some(at) = channels.iter().position(|&channel| channel & 3 == 3) else {
        return error;
    };
    if weights[3] == 0 {
        return error;
    }
    let levels = bptc::weights(index_bits);
    let mut error = error;
    for (pixel, index) in indices.iter_mut().enumerate() {
        let alpha = stats.x[3][pixel];
        if present >> pixel & 1 == 0 || (alpha != 0 && alpha != 255) {
            continue;
        }
        let (mut current, mut kept) = (0u64, false);
        let mut best: Option<(u8, u64)> = None;
        for (level, &w) in levels.iter().enumerate() {
            let w = i32::from(w);
            let mut cost = 0;
            let mut exact = true;
            for (c, &channel) in channels.iter().enumerate() {
                let decoded = interpolate(ends[0][c], ends[1][c], w);
                exact &= c != at || decoded == i32::from(alpha);
                let off = u64::from(decoded.abs_diff(i32::from(stats.x[channel & 3][pixel])));
                cost += u64::from(weights[channel & 3]) * off * off;
            }
            if level == usize::from(*index) {
                (current, kept) = (cost, exact);
            }
            if exact && best.is_none_or(|(_, least)| cost < least) {
                best = Some((level as u8, cost));
            }
        }
        if let Some((level, cost)) = best
            && !kept
            && (price == UNLIMITED || cost <= current + u64::from(price))
        {
            *index = level;
            error = error - current + cost;
        }
    }
    error
}

/// What alpha's ends must keep in a plane of `channels` over the pixels
/// `present`: nothing unless alpha is among them and counts.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pins_of<const N: usize>(
    stats: &Stats,
    present: u16,
    channels: [usize; N],
    weights: &[u32; 4],
) -> Pins {
    let Some(at) = channels.iter().position(|&channel| channel == 3) else {
        return Pins::NONE;
    };
    if weights[3] == 0 {
        return Pins::NONE;
    }
    let (mut at_high, mut at_low) = (0u16, 0u16);
    for (pixel, &alpha) in stats.x[3].iter().enumerate() {
        at_high |= u16::from(alpha == 255) << pixel;
        at_low |= u16::from(alpha == 0) << pixel;
    }
    let (at_high, at_low) = (at_high & present, at_low & present);
    let (high, low) = (at_high != 0, at_low != 0);
    if !high && !low {
        return Pins::NONE;
    }
    let other = present & !(at_high | at_low) != 0;
    Pins {
        at,
        high,
        low,
        every: !other && high != low,
    }
}

/// The endpoints nearest `targets` as `shape` stores them: as stored, as
/// they widen, and their P-bits. Each end's P-bit is the one that leaves its
/// channels nearest, each channel's distance by its weight, summed (both
/// ends together where a subset shares one); alpha's ends are those
/// `wanted` where it is at `at`. Where `shape` holds the P-bits, both are
/// `held_p`. Where `flat` says every pixel took one level, the first end
/// rounds down and the second up, so that the levels between them can
/// reach the mean.
#[cfg_attr(not(debug_assertions), inline(always))]
fn round_ends<const N: usize>(
    targets: &[[f32; N]; 2],
    channels: [usize; N],
    wf: &[f32; 4],
    (shape, held_p): (Shape, u8),
    at: usize,
    wanted: [Option<u8>; 2],
    flat: bool,
) -> ([[u8; 4]; 2], [[i32; N]; 2], [u8; 2]) {
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let most = ((1u16 << shape.bits) - 1) as u8;
    let mut stored = [[0u8; 4]; 2];
    let mut wide = [[0i32; N]; 2];
    if !paired || shape.held {
        // One row of values: no P-bits, or both held, at `held_p`.
        let p = if paired { held_p & 1 } else { 0 };
        let row = &BESIDE[usize::from(row(precision, paired, p)) % BESIDE.len()];
        for end in 0..2 {
            for c in 0..N {
                let (code, value, _) = code(row, targets[end][c], flat && end == 1, flat);
                stored[end][c] = code;
                wide[end][c] = value;
            }
            if at < N
                && let Some(value) = wanted[end]
            {
                stored[end][at] = if value == 255 { most } else { 0 };
                wide[end][at] = i32::from(value);
            }
        }
        return (stored, wide, [p; 2]);
    }
    // Two rows, a P-bit each: each end under each, and its distance.
    let rows = [
        &BESIDE[usize::from(row(precision, true, 0)) % BESIDE.len()],
        &BESIDE[usize::from(row(precision, true, 1)) % BESIDE.len()],
    ];
    let mut codes = [[[0u8; 4]; 2]; 2];
    let mut values = [[[0i32; N]; 2]; 2];
    let mut distance = [[0f32; 2]; 2];
    for p in 0..2 {
        for end in 0..2 {
            let mut far = 0.0;
            for c in 0..N {
                let (code, value, off) = code(rows[p], targets[end][c], flat && end == 1, flat);
                codes[p][end][c] = code;
                values[p][end][c] = value;
                let lift = if channels[c] == 3 { 4.0 } else { 1.0 };
                far += lift * wf[channels[c] & 3] * off * off;
            }
            distance[p][end] = far;
        }
    }
    let mut reachable = [[true; 2]; 2];
    if at < N {
        for end in 0..2 {
            if let Some(value) = wanted[end] {
                // 255 is the greatest value stored over a P-bit of 1, and 0
                // the least over 0.
                let p = usize::from(value == 255);
                reachable[p ^ 1][end] = false;
                codes[p][end][at] = if value == 255 { most } else { 0 };
                values[p][end][at] = i32::from(value);
            }
        }
    }
    let p = if shape.p == PBits::Subset {
        let one = distance[1][0] + distance[1][1] < distance[0][0] + distance[0][1];
        [u8::from(one); 2]
    } else {
        let one = |end: usize| {
            !reachable[0][end] || reachable[1][end] && distance[1][end] < distance[0][end]
        };
        [u8::from(one(0)), u8::from(one(1))]
    };
    let (p0, p1) = (usize::from(p[0] & 1), usize::from(p[1] & 1));
    (
        [codes[p0][0], codes[p1][1]],
        [values[p0][0], values[p1][1]],
        p,
    )
}

/// The value of `row` nearest `target`, of the two beside it: as stored, as
/// it widens, and its distance. Where `forced`, the one over it is taken
/// where `up`, and the one under otherwise.
#[cfg_attr(not(debug_assertions), inline(always))]
fn code(row: &[[u8; 4]; 256], target: f32, up: bool, forced: bool) -> (u8, i32, f32) {
    let entry = row[target as u8 as usize];
    let (under, over) = (target - f32::from(entry[1]), f32::from(entry[3]) - target);
    let up = if forced { up } else { over < under };
    if up {
        (entry[2], i32::from(entry[3]), over)
    } else {
        (entry[0], i32::from(entry[1]), under)
    }
}

/// Each pixel's index on the line between the endpoints `ends`, widened, in
/// `channels`: its place on the line, by one multiplication and a
/// rounding, as though the levels were evenly spaced; and the squared
/// error of the pixels `keep` marks as they then decode, each channel's by
/// its weight. `UNIT` says every weight is 1. `top` is the greatest index;
/// where `corrected`, each index is then the next level on the side of the
/// pixel's place wherever that decodes nearer ([`Lean::corrected`]).
///
/// The decode is the format's, `e0 + ((w * (e1 - e0) + 32) >> 6)`, in
/// floats: the product and the sum are whole numbers, the shift a division
/// by 64, exact, and a rounding down.
#[cfg_attr(not(debug_assertions), inline(always))]
fn last<S: Simd, const N: usize, const UNIT: bool>(
    pass: &Pass<'_, S>,
    channels: [usize; N],
    ends: &[[i32; N]; 2],
    (top, corrected): (f32, bool),
    keep: mask32x16<S>,
) -> ([u8; 16], u64) {
    let weights = pass.weights;
    let simd = pass.xf[0].simd;
    let mut step = [0f32; N];
    let mut from = [0f32; N];
    let mut coefficient = [0f32; N];
    let mut length = 0f32;
    for c in 0..N {
        let d = (ends[1][c] - ends[0][c]) as f32;
        step[c] = d;
        from[c] = ends[0][c] as f32;
        let weighted = if UNIT {
            d
        } else {
            weights[channels[c] & 3] as f32 * d
        };
        coefficient[c] = weighted;
        length += weighted * d;
    }
    let scale = if length > 0.0 { top / length } else { 0.0 };
    let zero = f32x16::splat(simd, 0.0);
    let round = f32x16::splat(simd, ROUND);
    let mut along = zero;
    for c in 0..N {
        along += (pass.xf[channels[c] & 3] - from[c]) * coefficient[c];
    }
    let t = (along * scale).max(zero).min(f32x16::splat(simd, top));
    let level = t + round;
    let index = level - round;
    let w = (index * (64.0 / top) + round) - round;
    // The index is the low bits of the rounded float.
    let (a, b) = level.to_bits().split();
    let (c, d) = a.narrow(b).split();
    let mut indices = c.narrow(d).to_array();
    let mut offs = offsets_at(pass, channels, (&from, &step), w);
    if corrected {
        // The next level on the side of each pixel's place, kept where it
        // decodes nearer: where what it changes, each channel by its
        // weight, summed in the channels' order, is below nothing, as the
        // vector lanes take it. Where every weight is 1, whole numbers
        // under 2^24, the order of the two totals they compare.
        let next = t
            .simd_gt(index)
            .select(index + 1.0, index - 1.0)
            .max(zero)
            .min(f32x16::splat(simd, top));
        let others = offsets_at(
            pass,
            channels,
            (&from, &step),
            (next * (64.0 / top) + round) - round,
        );
        let mut more = zero;
        for c in 0..N {
            let change = others[c] * others[c] - offs[c] * offs[c];
            more += if UNIT {
                change
            } else {
                weights[channels[c] & 3] as f32 * change
            };
        }
        let nearer = more.simd_lt(zero);
        for c in 0..N {
            offs[c] = nearer.select(others[c], offs[c]);
        }
        let (a, b) = (next + round).to_bits().split();
        let (c, d) = a.narrow(b).split();
        let next = c.narrow(d).to_array();
        let taken = nearer.to_bitmask();
        for (pixel, index) in indices.iter_mut().enumerate() {
            if taken >> pixel & 1 != 0 {
                *index = next[pixel];
            }
        }
    }
    let mut error = 0u64;
    let mut squares = zero;
    for (c, &off) in offs.iter().enumerate() {
        if UNIT {
            squares += off * off;
        } else {
            let sum = keep.select(off * off, zero).reduce_sum();
            error += u64::from(weights[channels[c] & 3]) * sum as u64;
        }
    }
    if UNIT {
        error = keep.select(squares, zero).reduce_sum() as u64;
    }
    (indices, error)
}

/// Each channel's distance from what each pixel decodes to at the level
/// of weight `w`, on the line from `from` by `step`: whole numbers, exact.
/// A plain function, not a closure, which would be built without the
/// caller's instruction set.
#[cfg_attr(not(debug_assertions), inline(always))]
fn offsets_at<S: Simd, const N: usize>(
    pass: &Pass<'_, S>,
    channels: [usize; N],
    (from, step): (&[f32; N], &[f32; N]),
    w: f32x16<S>,
) -> [f32x16<S>; N] {
    let simd = w.simd;
    let round = f32x16::splat(simd, ROUND);
    let mut offsets = [f32x16::splat(simd, 0.0); N];
    for (c, offset) in offsets.iter_mut().enumerate() {
        let y = (w * step[c] + 32.0) * (1.0 / 64.0);
        let near = (y + round) - round;
        let down = near.simd_gt(y).select(near - 1.0, near);
        *offset = (down + from[c]) - pass.xf[channels[c] & 3];
    }
    offsets
}
