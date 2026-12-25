//! The lean path: what [`Effort::Fastest`](crate::Effort::Fastest) and
//! [`Effort::Faster`](crate::Effort::Faster) run.
//!
//! Where the other analytical efforts rank their choices and fit them by a
//! fit that decodes as it goes, this path decides from a few closed-form
//! estimates and fits each choice it keeps once, deciding nothing by a
//! decode:
//!
//! - **Estimates.** The block's scatter matrix gives mode 6's estimate,
//!   and the planes of each rotation of modes 5 and 4 are parts of the same
//!   matrix. Where mode 6 is not estimated under [`Lean::settle`], one
//!   partition into two is found by bits: each pixel by the side of the
//!   block's mean it lies on along the block's axis, matched to the nearest
//!   of the 64 partitions. Its subsets' sums are taken under its mask, and
//!   modes 1 and 3 (or 7, on a block with alpha) are estimated from them.
//!   Each estimate is the model's ([`super::model`]): what no line reaches,
//!   and a cost a pixel read from a curve of the spread.
//! - **The fits.** The choice estimated best is fitted, and a few more
//!   where the block asks for them, five at most: on a block with alpha,
//!   the next estimated best ([`Lean::checks_alpha`]); where
//!   [`Lean::margin`] asks, an opaque block's second where it is estimated
//!   near its first; mode 6 on an opaque block whose colours tie
//!   ([`Moments::tied`](super::stats::Moments::tied)); and under exact
//!   extremes, the choices that keep them. Each is fitted once: each
//!   plane's pixels spread over the levels along its axis, one
//!   least-squares solve for the endpoints, each rounded to the nearest
//!   value stored, and each index by one multiplication and a rounding of
//!   the pixel's place on the line between the endpoints as stored.
//! - **The error.** Each fit's squared error is measured from the indices
//!   it keeps, and the block of the least is written, its error going to
//!   the [report](crate::bc7::Report).
//!
//! Every block is what `one::fit_chosen` makes of the choice it was coded by,
//! so an encode's own choices make its blocks again.
//!
//! # Vectors
//!
//! An encode runs with blocks in vector lanes, sixteen at a time
//! ([`lanes`]), blocks told their choices included. The same path a block
//! at a time, with the block's pixels in the lanes, is for the tests and
//! builds with debug assertions alone, which hold the two alike: `one` fits
//! a block to a choice, and `block` decides which. All are vector code of
//! 32-bit floats through `fearless_simd`, at the best instruction set the
//! machine has. A sum of whole numbers under 2^24 is exact in any order, and a
//! rounding is by adding and taking away a float whose last bit is a unit.
//! What is not a whole number, an axis or a pixel's place along it, is made
//! by the same operations in the same order in every lane, none fused, so
//! it rounds alike. So every instruction set, and the scalar fallback,
//! makes the same numbers and the same blocks. Where a sum is not of whole
//! numbers, it is made from sums that are, in scalar code in a fixed order.

use core::hint::select_unpredictable;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, f32x16};

use crate::bc7::block::{Mode, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
use crate::bc7::encode::fit::planes::Shape;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

use super::UNLIMITED;
use super::kernel::load::floats;
use super::model::{FITTED, Laid, M0, M2, Place, Scatter, pick, scatter, something};
use super::predict::KeptRooms;
use super::stats::{Moments, PAIR, Stats, THIRD, matched};

#[cfg(test)]
mod block;
pub(super) mod lanes;
#[cfg(any(test, debug_assertions))]
mod one;
#[cfg(test)]
mod tests;

pub(crate) use lanes::Work;

/// What a lean effort estimates and how.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lean {
    /// Whether modes 0 and 2 are estimated, each with one partition.
    pub(crate) three: bool,
    /// Whether mode 4 is estimated, with both index selections, on an
    /// opaque block.
    pub(crate) four: bool,
    /// Whether it is on a block with alpha.
    pub(crate) four_alpha: bool,
    /// Whether every rotation of modes 4 and 5 is estimated on a block with
    /// alpha, or only the one that leaves alpha alone.
    pub(crate) rotations: bool,
    /// Mode 6's estimated error under which no partition is estimated.
    pub(crate) settle: f32,
    /// The best estimated error under which no partition into three is.
    pub(crate) settle_three: f32,
    /// How many times a vector is multiplied by a scatter matrix to find
    /// its axis: 1 or more.
    pub(crate) turns: u8,
    /// How many of the choices a block with alpha, or whose alpha is held at
    /// 0, is estimated best at it is fitted as, the one whose error is the
    /// least kept: 1 to 3.
    pub(crate) checks_alpha: u8,
    /// Where an opaque block has its second choice estimated at no more than
    /// this many times its first, both are fitted and the one whose error is
    /// the less kept, the first of two alike; nothing past the first is
    /// fitted at 0.
    pub(crate) margin: f32,
    /// What it costs, in squared error, for a pixel whose alpha is 0 or 255
    /// to decode to anything else: each such pixel is moved to the level
    /// nearest it of those that keep its alpha, where that costs no more
    /// than this. 0 for none.
    pub(crate) price: u32,
    /// Whether a block of one channel coded as one within a few units of
    /// error, none of its values 0, is settled so, without its own block's
    /// estimate and fit.
    pub(crate) near: bool,
    /// Whether a pixel's index, its nearest along the line, is then the
    /// next level on the side of its place wherever that decodes nearer,
    /// each channel by its weight, on the planes where nearly all of what
    /// that gains is: mode 6's, whose indices have sixteen levels, and mode
    /// 1's, whose subsets share their P-bit.
    pub(crate) corrected: bool,
}

impl Lean {
    /// Whether a plane stored as `shape` has its indices corrected
    /// ([`Lean::corrected`]).
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) const fn corrects(&self, shape: &Shape) -> bool {
        self.corrected && (shape.index_bits == 4 || matches!(shape.p, PBits::Subset))
    }

    /// How many choices a block with alpha at 0 or 255 is fitted as under
    /// exact extremes, at most: those it is fitted as without them, and two
    /// of the choices that keep them ([`offers_within`](super::offers_within)).
    ///
    /// Such a block has five choices here: modes 6 and 7, mode 5, and mode
    /// 4 with each index selection. An effort that checks one more than
    /// another has the other's among its own, whichever it adds, so it
    /// tries every choice the other tries.
    #[cfg_attr(not(debug_assertions), inline(always))]
    const fn exact_room(&self) -> usize {
        self.checks_alpha as usize + 2
    }
}

/// What [`Effort::Fastest`](crate::Effort::Fastest) uses.
pub(crate) static FASTEST: Lean = FASTEST_LEAN;

/// What [`Effort::Fastest`](crate::Effort::Fastest) uses with exact
/// extremes ([`Settings::with_exact_extremes`](crate::bc7::Settings::with_exact_extremes)):
/// every pixel at 0 or 255 moved to a level that keeps it, at any price.
pub(crate) static FASTEST_EXACT: Lean = Lean {
    price: UNLIMITED,
    ..FASTEST_LEAN
};

/// [`FASTEST`].
const FASTEST_LEAN: Lean = Lean {
    three: false,
    four: true,
    four_alpha: true,
    rotations: false,
    settle: 256.0,
    settle_three: f32::INFINITY,
    turns: 1,
    checks_alpha: 2,
    margin: 0.0,
    price: 16,
    near: true,
    corrected: false,
};

/// What [`Effort::Faster`](crate::Effort::Faster) uses.
pub(crate) static FASTER: Lean = FASTER_LEAN;

/// What [`Effort::Faster`](crate::Effort::Faster) uses with exact
/// extremes: as [`FASTEST_EXACT`].
pub(crate) static FASTER_EXACT: Lean = Lean {
    price: UNLIMITED,
    ..FASTER_LEAN
};

/// [`FASTER`].
const FASTER_LEAN: Lean = Lean {
    three: true,
    four: true,
    four_alpha: true,
    rotations: false,
    settle: 64.0,
    settle_three: 1280.0,
    turns: 1,
    checks_alpha: 3,
    margin: 1.5,
    price: 16,
    near: false,
    corrected: true,
};

/// The curves of a subset of modes 0 and 2, laid out.
static THREE: Laid = Laid::of(&FITTED, [M0, M2, M0, M2]);

/// A plane's scatter matrix in outline: its trace and largest eigenvalue,
/// each channel's part by its weight, times the pixels' count, and the
/// axis the fit spreads the pixels along.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Outline {
    trace: f32,
    l1: f32,
    axis: [f32; 4],
}

/// The outline of the scatter matrix of `moments` in `channels`, each
/// channel's unit of error counted as its weight in `wf`: [`outline_in`]
/// of its entries.
#[cfg_attr(not(debug_assertions), inline(always))]
fn outline<const N: usize>(
    moments: &Moments,
    channels: [usize; N],
    wf: &[f32; 4],
    turns: u8,
) -> Outline {
    outline_in::<N>(&scatter(moments), channels, wf, turns)
}

/// The outline of the scatter matrix `s` in `channels`, each channel's
/// unit of error counted as its weight in `wf`.
///
/// Three channels or four are multiplied `turns` times from the column of
/// the channel whose row is greatest in sum, the eigenvalue read from the
/// last vector before the last multiplication and the axis the last vector.
/// Every step is in 32-bit floats in the order written here.
#[cfg_attr(not(debug_assertions), inline(always))]
fn outline_in<const N: usize>(
    entries: &Scatter,
    channels: [usize; N],
    wf: &[f32; 4],
    turns: u8,
) -> Outline {
    let mut w = [0f32; N];
    for (w, &channel) in w.iter_mut().zip(&channels) {
        *w = wf[channel & 3];
    }
    let mut s = [[0f32; N]; N];
    for i in 0..N {
        for j in 0..N {
            s[i][j] = entries[PAIR[channels[i] & 3][channels[j] & 3]];
        }
    }
    let mut trace = 0.0;
    let mut first = 0;
    let mut most = -1.0;
    for i in 0..N {
        trace += w[i] * s[i][i];
        let mut total = w[0] * s[i][0].abs();
        for k in 1..N {
            total += w[k] * s[i][k].abs();
        }
        let total = w[i] * total;
        let more = total > most;
        most = if more { total } else { most };
        first = if more { i } else { first };
    }
    if !something(trace) {
        return Outline::default();
    }
    let scale = 1.0 / trace;
    for row in &mut s {
        for entry in row {
            *entry *= scale;
        }
    }
    let times = |v: &[f32; N]| -> [f32; N] {
        let mut scaled = [0f32; N];
        for k in 0..N {
            scaled[k] = w[k] * v[k];
        }
        let mut out = [0f32; N];
        for i in 0..N {
            let mut total = s[i][0] * scaled[0];
            for k in 1..N {
                total += s[i][k] * scaled[k];
            }
            out[i] = total;
        }
        out
    };
    let mut vector = [0f32; N];
    for i in 0..N {
        vector[i] = s[i][first];
    }
    let mut next = times(&vector);
    for _ in 1..turns {
        vector = next;
        next = times(&vector);
    }
    let (mut over, mut under) = (0.0, 0.0);
    for k in 0..N {
        over += w[k] * vector[k] * next[k];
        under += w[k] * vector[k] * vector[k];
    }
    let l1 = if under > 0.0 {
        least(trace * (over / under), trace)
    } else {
        0.0
    };
    let mut axis = [0f32; 4];
    axis[..N].copy_from_slice(&next);
    Outline { trace, l1, axis }
}

/// The lesser of `a` and `b`, `b` where `a` is no number.
#[cfg_attr(not(debug_assertions), inline(always))]
fn least(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// What a block's estimates divide by, made once: its count of pixels, as
/// a float and as the reciprocals of it and of its square.
#[derive(Clone, Copy, Debug)]
struct Count {
    n: f32,
    each: f32,
    square: f32,
}

impl Count {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(n: u32) -> Self {
        let n = n as f32;
        let each = 1.0 / n;
        Self {
            n,
            each,
            square: each * each,
        }
    }
}

/// What the model reads of a plane of `count` pixels with the outline
/// `outline`, its channels' mean weight `mean`: what no line reaches over
/// the count, the mean weight, and where its curves are read.
#[cfg_attr(not(debug_assertions), inline(always))]
fn reading(outline: &Outline, count: Count, mean: f32) -> (f32, f32, Place) {
    let line = (outline.trace - outline.l1) * count.each;
    let spread = outline.l1 * count.square;
    let spread = if mean.to_bits() == 1f32.to_bits() {
        spread
    } else {
        spread / mean
    };
    (line, mean, Place::of(spread))
}

/// The choice estimated best so far, and its estimate, and the next two:
/// of two alike, the first offered first.
#[derive(Clone, Copy, Debug)]
struct Best {
    choice: Choice,
    cost: f32,
    /// The second and third best, and their estimates.
    next: [(Choice, f32); 2],
}

impl Best {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: Choice, cost: f32) {
        let [second, third] = self.next;
        let (best, over_second, over_third) = (cost < self.cost, cost < second.1, cost < third.1);
        self.next[1] = select_unpredictable(
            over_second,
            second,
            select_unpredictable(over_third, (choice, cost), third),
        );
        self.next[0] = select_unpredictable(
            best,
            (self.choice, self.cost),
            select_unpredictable(over_second, (choice, cost), second),
        );
        self.choice = select_unpredictable(best, choice, self.choice);
        self.cost = pick(best, cost, self.cost);
    }
}

/// The choice of `mode` with these fields, which the caller knows it has.
const fn choice(mode: u8, partition: u8, rotation: u8, selector: bool) -> Choice {
    let Some(mode) = Mode::new(mode) else {
        unreachable!()
    };
    match Choice::new(mode, partition, rotation, selector) {
        Some(choice) => choice,
        None => unreachable!(),
    }
}

/// Encodes the image `pixels` into `blocks` under `lean`, `across` blocks a
/// row, in vector code of `level`'s instruction set: what
/// [`Encoder::encode`](crate::bc7::Encoder::encode) does with a lean effort.
/// The blocks are those `block::encode_by_block` makes, made with blocks in
/// vector lanes ([`lanes`]). Never inlined, for the reason
/// [`predict::encode_image`](super::predict::encode_image) gives.
#[inline(never)]
pub(crate) fn encode_image(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut work = Work::new();
    dispatch!(level, simd => lanes::stacked(simd, &mut work, pixels, blocks, across, weigh, lean))
}

/// Encodes the image `pixels` into `blocks`, `across` a row, each block as
/// its choice in `told` says, as an encode told its choices does a block at
/// a time (`one::fit_chosen`), under `lean`, with planes in vector lanes at
/// `level`. Never inlined, for the reason
/// [`predict::encode_image`](super::predict::encode_image) gives.
#[inline(never)]
pub(crate) fn encode_told(
    level: Level,
    pixels: &Pixels<'_>,
    (told, blocks): (&[Choice], &mut [[u8; 16]]),
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut work = Work::new();
    dispatch!(level, simd => lanes::told_in(simd, &mut work, pixels, (told, blocks), across, weigh, lean))
}

/// [`encode_image`] in `work` and the room `rooms` keeps, a scratch's,
/// which an earlier encode may have left as it will: each batch of blocks
/// writes what it reads of them.
pub(crate) fn encode_image_in(
    level: Level,
    (work, rooms): (&mut Work, &mut KeptRooms),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    dispatch!(level, simd => match rooms.at(simd) {
        Some(rooms) => lanes::encode_at(simd, (work, &mut rooms.lanes), pixels, blocks, across, weigh, lean),
        None => lanes::stacked(simd, work, pixels, blocks, across, weigh, lean),
    })
}

/// Each pixel the image has by the side of the block's mean it lies on
/// along `axis` in `channels`, a bit each.
///
/// A pixel's place is a lane's sum of products. The mean's, times the
/// count, is made from the channels' sums in a fixed order, so that no sum
/// of lanes, whose order the instruction set would set, decides.
#[cfg_attr(not(debug_assertions), inline(always))]
fn sign<S: Simd, const N: usize>(
    simd: S,
    stats: &Stats,
    xf: &[f32x16<S>; 4],
    channels: [usize; N],
    wf: &[f32; 4],
    axis: &[f32; 4],
) -> u16 {
    let mut at = f32x16::splat(simd, 0.0);
    let mut total = 0.0;
    for (index, &channel) in channels.iter().enumerate() {
        let scale = wf[channel & 3] * axis[index];
        at += xf[channel & 3] * scale;
        total += scale * stats.whole.sum[channel & 3] as f32;
    }
    let n = stats.whole.n as f32;
    let upper = (at * n).simd_gt(f32x16::splat(simd, total)).to_bitmask() as u16;
    upper & stats.mask
}

/// Modes 0 and 2 offered to `best`, each with the one partition into three
/// found by splitting the block twice: at the mean along `axis`, and the
/// half of greater spread again between its darkest and brightest pixels.
#[cfg_attr(not(debug_assertions), inline(always))]
fn threes<S: Simd>(
    stats: &Stats,
    xf: &[f32x16<S>; 4],
    wf: &[f32; 4],
    lean: &Lean,
    axis: &[f32; 4],
    best: &mut Best,
) {
    let simd = xf[0].simd;
    let colors = [0, 1, 2];
    let present = stats.mask;
    let upper = sign::<S, 3>(simd, stats, xf, colors, wf, axis);
    let lower = present & !upper;
    if upper == 0 || lower == 0 {
        return;
    }
    let spread = |moments: &Moments| {
        let mut sum = 0.0;
        for channel in colors {
            sum += wf[channel] * moments.scatter(channel, channel) as f32;
        }
        sum / moments.n as f32
    };
    let up = stats.subset(upper);
    let down = stats.whole.less(&up);
    let half = if spread(&up) > spread(&down) {
        upper
    } else {
        lower
    };
    if half.count_ones() < 2 {
        return;
    }
    let mut bright = [0u32; 16];
    for channel in colors {
        for (bright, &x) in bright.iter_mut().zip(&stats.x[channel]) {
            *bright += u32::from(x);
        }
    }
    let (mut dark, mut light) = (u32::MAX, 0);
    for (pixel, &bright) in bright.iter().enumerate() {
        let key = bright << 4 | pixel as u32;
        let inside = half >> pixel & 1 != 0;
        dark = dark.min(if inside { key } else { u32::MAX });
        light = light.max(if inside { key } else { 0 });
    }
    let (dark, light) = ((dark & 15) as usize, (light & 15) as usize);
    if dark == light {
        return;
    }
    let mut near_light = 0u16;
    for pixel in 0..16 {
        let (mut to_light, mut to_dark) = (0.0, 0.0);
        for channel in colors {
            let x = &stats.x[channel];
            let (a, b) = (
                f32::from(x[pixel]) - f32::from(x[light]),
                f32::from(x[pixel]) - f32::from(x[dark]),
            );
            to_light += wf[channel] * a * a;
            to_dark += wf[channel] * b * b;
        }
        near_light |= u16::from(to_light <= to_dark) << pixel;
    }
    near_light &= half;
    let parts = [present & !half, half & !near_light, near_light];
    let (zero, two) = matched(parts, present);
    let mean = (wf[0] + wf[1] + wf[2]) / 3.0;
    for (mode, partition, lane) in [(0u8, zero, 0usize), (2, two, 1)] {
        let masks = THIRD[usize::from(partition & 63)];
        let one = stats.subset(masks[0]);
        let two = stats.subset(masks[1]);
        let zero = stats.whole.less(&one).less(&two);
        let mut cost = 0.0;
        for moments in [&zero, &one, &two] {
            let outline = outline::<3>(moments, colors, wf, lean.turns);
            let count = Count::of(moments.n);
            let part = THREE.costs::<false>(count.n, reading(&outline, count, mean))[lane];
            cost += pick(moments.n != 0, part, 0.0);
        }
        best.offer(choice(mode, partition, 0, false), cost);
    }
}
