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
//!   where the block asks for them, four at most: on a block with alpha,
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
//!   the [report](crate::Report).
//!
//! Every block is what [`fit_chosen`] makes of the choice it was coded by,
//! so an encode's own choices make its blocks again.
//!
//! # Vectors
//!
//! An encode runs with blocks in vector lanes, sixteen at a time
//! ([`lanes`]), blocks told their choices included; this module's own
//! passes, with a block's pixels in the lanes, fit one block to a choice
//! ([`fit_chosen`]), and the tests and builds with debug assertions hold
//! the two alike. Both are vector code of 32-bit floats through
//! `fearless_simd`, at the best instruction set the machine has. A sum of
//! whole numbers under 2^24 is exact in any order, and a rounding is by
//! adding and taking away a float whose last bit is a unit. What is not a
//! whole number, an axis or a pixel's place along it, is made by the same
//! operations in the same order in every lane, none fused, so it rounds
//! alike. So every instruction set, and the scalar fallback, makes the same
//! numbers and the same blocks. Where a sum is not of whole numbers, it is
//! made from sums that are, in scalar code in a fixed order.

use core::hint::select_unpredictable;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, f32x16, mask32x16};

use crate::bc7::block::{Block, Mode, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
use crate::bc7::encode::fit::Fitted;
#[cfg(test)]
use crate::bc7::encode::solid;
#[cfg(test)]
use crate::bc7::encode::texels::Texels;
use crate::bc7::encode::weigh::Weigh;
use crate::pixels::Pixels;
use crate::tables;

use super::kernel::load::floats;
use super::model::{Laid, Place, Scatter, pick, scatter, something};
use super::predict;
use super::quick::{BESIDE, row};
use super::stats::{Moments, PAIR, SECOND, Stats};
use super::{UNLIMITED, bytes_of, opaque, price_in, sqrt};

pub(super) mod lanes;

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
    /// Where an opaque block whose alpha is held has its second choice
    /// estimated at no more than this many times its first, both are fitted
    /// and the one whose error is the less kept, the first of two alike;
    /// nothing past the first is fitted at 0.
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
}

/// What [`Effort::Fastest`](crate::Effort::Fastest) uses.
pub(crate) static FASTEST: Lean = FASTEST_LEAN;

/// What [`Effort::Fastest`](crate::Effort::Fastest) uses with exact
/// extremes ([`Settings::with_exact_extremes`](crate::Settings::with_exact_extremes)):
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

/// The model's curves the per-block estimates read, laid out once.
#[cfg(test)]
static FAMILIES: predict::Families = predict::Families::of(&predict::FITTED);

/// The curves of a subset of modes 0 and 2, laid out.
static THREE: Laid = Laid::of(
    &predict::FITTED,
    [predict::M0, predict::M2, predict::M0, predict::M2],
);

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
/// One channel is its own axis. Two have their larger eigenvalue in closed
/// form. Three or four are multiplied `turns` times from the column of the
/// channel whose row is greatest in sum, the eigenvalue read from the last
/// vector before the last multiplication and the axis the last vector.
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
    if N == 1 {
        let trace = w[0] * s[0][0];
        let some = trace > 0.0;
        return Outline {
            trace: pick(some, trace, 0.0),
            l1: pick(some, trace, 0.0),
            axis: [1.0, 0.0, 0.0, 0.0],
        };
    }
    if N == 2 {
        let (a, e) = (w[0] * s[0][0], w[1] * s[1][1]);
        let trace = a + e;
        let some = trace > 0.0;
        let half = 0.5 * (a - e);
        let root = sqrt(half * half + w[0] * w[1] * s[0][1] * s[0][1]);
        let l1 = least(0.5 * trace + root, trace);
        let (x, y) = (s[0][1] * w[1], l1 - a);
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "both tests are made, so that neither is a branch"
        )]
        let alone = (x == 0.0) & (y <= 0.0);
        return Outline {
            trace: pick(some, trace, 0.0),
            l1: pick(some, l1, 0.0),
            axis: [pick(alone, 1.0, x), pick(alone, 0.0, y), 0.0, 0.0],
        };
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
    /// Mode 6 estimated at `cost`, and nothing else yet.
    #[cfg(test)]
    const fn of(cost: f32) -> Self {
        let none = (choice(6, 0, 0, false), f32::INFINITY);
        Self {
            choice: choice(6, 0, 0, false),
            cost,
            next: [none; 2],
        }
    }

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

    /// The best, and as many of the next as there are of the `checks` asked
    /// for past the first.
    #[cfg(test)]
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
#[cfg(test)]
type Choices = (Choice, [Option<Choice>; 2]);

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

/// What the estimates found on the way that the fit would find again: the
/// axis of the whole block in mode 6's channels, and the partition into two
/// estimated, with its second subset's sums and both subsets' axes.
#[derive(Clone, Copy, Debug)]
struct Known {
    whole: Option<[f32; 4]>,
    partition: Option<u8>,
    second: Moments,
    axes: [[f32; 4]; 2],
}

impl Known {
    const NONE: Self = Self {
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

/// Encodes the image `pixels` into `blocks` under `lean`, `across` blocks a
/// row, in vector code of `level`'s instruction set: what
/// [`Encoder::encode`](crate::Encoder::encode) does with a lean effort.
/// The blocks are those `encode_by_block` makes, made with blocks in
/// vector lanes ([`lanes`]).
pub(crate) fn encode_image(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    let mut work = Work::new();
    encode_image_in(level, &mut work, pixels, blocks, across, weigh, lean)
}

/// Encodes the image `pixels` into `blocks`, `across` a row, each block as
/// its choice in `told` says, as an encode told its choices does a block at
/// a time ([`fit_chosen`]), under `lean`, with planes in vector lanes at
/// `level`.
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

/// [`encode_image`] in `work`, which an earlier encode may have left as it
/// will: each batch of blocks writes what it reads of it.
pub(crate) fn encode_image_in(
    level: Level,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    lean: &Lean,
) -> Report {
    dispatch!(level, simd => lanes::encode_in(simd, work, pixels, blocks, across, weigh, lean))
}

/// [`encode_image`] a block at a time, each by [`block_in`]: what the
/// tests hold the encode with blocks in lanes to.
#[cfg(test)]
pub(crate) fn encode_by_block(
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
#[cfg(test)]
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
#[cfg(test)]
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
    let grey = one.map(|grey| crate::bc7::encode::grey::fitted(&grey, &weigh.weights));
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
        Some((grey, _)) if super::grey_kept(own.block.mode.number(), own.error, grey.error) => grey,
        _ => own,
    }
}

/// [`block_in`] for a block no rule settles: the choice estimated best
/// fitted once, and mode 6 too on an opaque block with colours tied where
/// `six_too` says, as it does for a block not of one channel.
#[cfg(test)]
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
    let held = opaque(stats) && weights[3] != 0;
    let clear = !held && clear(stats) && weights[3] != 0;
    let mut known = Known::NONE;
    let six = choice(6, 0, 0, false);
    let (choice, more) = if held {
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
        && held
        && matches!(choice.mode().number(), 4 | 5)
        && stats.whole.tied() != 0
        && choice != six
        && !more.contains(&Some(six))
        && let Some(room) = more.iter_mut().find(|more| more.is_none())
    {
        *room = Some(six);
    }
    // Under exact extremes, a block with alpha at 0 or 255 offered modes 4
    // and 5 with alpha alone, as many as four choices hold.
    let mut listed = [choice.bits(); 4];
    let mut count = 1;
    for more in more.into_iter().flatten() {
        listed[count] = more.bits();
        count += 1;
    }
    let kept = !held && !clear && weights[3] != 0 && super::extreme(stats);
    let (offers, offered) = if lean.price == UNLIMITED && kept {
        super::offers_within(4, &listed[..count])
    } else {
        (super::EXACT_CHOICES, 0)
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

/// Whether every pixel the image has in the block has an alpha of 0: then
/// alpha is held at 0 where it counts, as an opaque block's is at 255, in
/// the modes that store it.
const fn clear(stats: &Stats) -> bool {
    stats.whole.sum[3] == 0
}

/// The moments of the pixels of `mask` that the image has.
#[cfg_attr(not(debug_assertions), inline(always))]
fn subset<S: Simd>(stats: &Stats, xf: &[f32x16<S>; 4], mask: u16) -> Moments {
    let _ = xf;
    stats.subset(mask)
}

/// The choice estimated best for an opaque block whose alpha is held at
/// 255: mode 6, mode 5's rotations (and mode 4's where asked), and modes 1
/// and 3 by one partition, then 0 and 2, where mode 6 does not settle it.
/// For a block whose alpha is held at 0 (`clear`), which the modes that
/// store no alpha would decode to 255: mode 4's as on a block with alpha,
/// and mode 7 by the one partition, its subsets three channels of five
/// bits and a P-bit held, of two bits of index, as mode 2's are, in place
/// of modes 0 to 3.
#[cfg(test)]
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
    let colours = [0, 1, 2];
    let mean = (wf[0] + wf[1] + wf[2]) / 3.0;
    let six = outline_in::<3>(&entries, colours, wf, lean.turns);
    known.whole = Some(six.axis);
    let read = reading(&six, count, mean);
    let mut best = Best::of(FAMILIES.six.costs::<false>(count.n, read)[0]);
    let settled = best.cost < lean.settle;
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held.
    let four = if clear { lean.four_alpha } else { lean.four };
    let costs = FAMILIES.colour.costs::<false>(count.n, read);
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
        if super::stats::parts(tied, usize::from(rotation)) {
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
    let partition = sign_partition::<S, 3>(simd, stats, xf, colours, wf, &six.axis);
    let second = subset(stats, xf, SECOND[usize::from(partition)]);
    let first = whole.less(&second);
    let outlines = [
        outline::<3>(&first, colours, wf, lean.turns),
        outline::<3>(&second, colours, wf, lean.turns),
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

/// The choice estimated best for a block with alpha, or whose alpha is
/// free: mode 6 in four channels, mode 5 with alpha alone (and the other
/// rotations, and mode 4, where asked), and mode 7 by one partition where
/// mode 6 does not settle it.
#[cfg(test)]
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
        let colours = FAMILIES.colour.costs::<false>(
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
        if super::stats::parts(tied, rotation) {
            continue;
        }
        let rotation = rotation as u8;
        best.offer(choice(5, 0, rotation, false), colours[0] + lone[0]);
        if lean.four_alpha {
            best.offer(choice(4, 0, rotation, false), colours[1] + lone[1]);
            best.offer(choice(4, 0, rotation, true), colours[2] + lone[2]);
        }
    }
    if settled {
        return best.choices(lean.checks_alpha);
    }
    let partition = sign_partition::<S, 4>(simd, stats, xf, every, wf, &six.axis);
    let second = subset(stats, xf, SECOND[usize::from(partition)]);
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

/// The partition into two nearest the split of the block's pixels by the
/// side of its mean each lies on along `axis` in `channels` ([`sign`]),
/// either way round.
#[cfg(test)]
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
    predict::nearest(upper, stats.mask)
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
    let colours = [0, 1, 2];
    let present = stats.mask;
    let upper = sign::<S, 3>(simd, stats, xf, colours, wf, axis);
    let lower = present & !upper;
    if upper == 0 || lower == 0 {
        return;
    }
    let spread = |moments: &Moments| {
        let mut sum = 0.0;
        for channel in colours {
            sum += wf[channel] * moments.scatter(channel, channel) as f32;
        }
        sum / moments.n as f32
    };
    let up = subset(stats, xf, upper);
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
    for channel in colours {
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
        for channel in colours {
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
    let (zero, two) = predict::matched(parts, present);
    let mean = (wf[0] + wf[1] + wf[2]) / 3.0;
    for (mode, partition, lane) in [(0u8, zero, 0usize), (2, two, 1)] {
        let masks = predict::THIRD[usize::from(partition & 63)];
        let one = subset(stats, xf, masks[0]);
        let two = subset(stats, xf, masks[1]);
        let zero = stats.whole.less(&one).less(&two);
        let mut cost = 0.0;
        for moments in [&zero, &one, &two] {
            let outline = outline::<3>(moments, colours, wf, lean.turns);
            let count = Count::of(moments.n);
            let part = THREE.costs::<false>(count.n, reading(&outline, count, mean))[lane];
            cost += pick(moments.n != 0, part, 0.0);
        }
        best.offer(choice(mode, partition, 0, false), cost);
    }
}

/// The block for the pixels of `stats` coded as `choice` as the lean path
/// codes it: what an encode under `lean` makes of the block where it picks
/// that choice. `level` is the instruction set its vector code runs on.
pub(crate) fn fit_chosen(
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

/// How a mode stores one plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Shape {
    /// The bits stored of each channel of an endpoint.
    pub(super) bits: u8,
    /// The P-bits.
    pub(super) p: PBits,
    /// Whether the P-bits are held at 1, as under an opaque block's alpha.
    pub(super) held: bool,
    /// The bits of an index.
    pub(super) index_bits: u8,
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
fn fit_in<S: Simd>(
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
        let whole = &stats.whole;
        let squares = u64::from(whole.products[9]);
        let below = 65_025 * u64::from(whole.n) + squares - 510 * u64::from(whole.sum[3]);
        error = u64::from(weights[3]) * below;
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
            let [one, two] = predict::THIRD[usize::from(partition & 63)];
            masks = [!(one | two), one, two];
            moments[1] = stats.subset(one);
            moments[2] = stats.subset(two);
            moments[0] = stats.whole.less(&moments[1]).less(&moments[2]);
        }
    }
    let anchors = tables::anchors(m.subsets, partition);
    let colours = m.alpha_bits == 0 || held;
    let mut error = 0;
    for subset in 0..usize::from(m.subsets) {
        let (mask, moments) = (masks[subset], &moments[subset]);
        let axis = axes[subset];
        let planed = if colours {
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
        let slots: &[usize] = if colours { &[0, 1, 2] } else { &[0, 1, 2, 3] };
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
    let colour_shape = Shape {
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
        let planed = plane::<S, 2>(pass, whole, u16::MAX, channels, colour_shape, None);
        put(
            block,
            0,
            &slots,
            &planed,
            &colour_shape,
            0,
            u16::MAX,
            swapped,
        );
        error += planed.error;
    } else {
        let channels = [source[0], source[1], source[2]];
        let axis = if held { known.whole } else { None };
        let planed = plane::<S, 3>(pass, whole, u16::MAX, channels, colour_shape, axis);
        put(
            block,
            0,
            &[0, 1, 2],
            &planed,
            &colour_shape,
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
    let levels = tables::weights(index_bits);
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
                let decoded = ((64 - w) * ends[0][c] + w * ends[1][c] + 32) >> 6;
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

/// 1.5 times 2^23: a float of that size has a unit for its last bit, so a
/// number under 2^22 added to it is rounded to a whole one, of two as near
/// the even.
pub(in crate::bc7::encode::analytic) const ROUND: f32 = 12_582_912.0;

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// SplitMix64.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A made-up image of `width` by `height` pixels: ramps, noise, hard
    /// edges, flat runs and alpha of every kind, a kind a row of blocks;
    /// where `soft`, alpha's soft edges among them, and blocks clear
    /// throughout.
    fn image(width: usize, height: usize, seed: u64, soft: bool) -> Vec<u8> {
        let mut state = seed;
        let mut rgba = vec![0u8; 4 * width * height];
        for y in 0..height {
            let kind = (y / 4) % 5;
            for x in 0..width {
                let noise = next(&mut state).to_le_bytes();
                let at = 4 * (y * width + x);
                for channel in 0..4 {
                    let ramp = ((x * 37 + y * 11 + channel * 53) % 256) as u8;
                    rgba[at + channel] = match kind {
                        0 => ramp,
                        1 => noise[channel],
                        2 => {
                            if noise[4] & 1 == 0 {
                                30
                            } else {
                                220
                            }
                        }
                        3 => ramp / 8 + noise[channel] % 3,
                        _ => ramp ^ (noise[channel] & 7),
                    };
                }
                match (y / 4 + x / 4) % if soft { 5 } else { 4 } {
                    0 => rgba[at + 3] = 255,
                    1 => rgba[at + 3] = if noise[5].is_multiple_of(4) { 0 } else { 255 },
                    // A soft edge: 0 and 255, and alpha just off them.
                    2 if soft => {
                        rgba[at + 3] = match noise[5] % 4 {
                            0 => 0,
                            1 => 255,
                            2 => noise[7] % 6,
                            _ => 255 - noise[7] % 6,
                        };
                    }
                    // Clear: alpha 0 throughout, over colours of every kind.
                    3 if soft => rgba[at + 3] = 0,
                    _ => {}
                }
            }
        }
        rgba
    }

    /// The lean efforts make the same blocks and report at every
    /// instruction set the machine has, the scalar fallback included, a
    /// block at a time and with blocks in lanes alike: on a thread of a
    /// large stack, since the fallback's lanes, one at a time and
    /// unoptimised, take far more than a test thread has.
    #[test]
    fn every_level_makes_the_same_blocks() {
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
            for lean in [&FASTEST, &FASTER] {
                // Weights summing past 2^15 among them, whose errors the
                // lanes take a lane at a time, each read in its unit as an
                // encode reads it, and an opaque block's apart.
                for weights in [
                    [1; 4],
                    [3, 5, 1, 0],
                    [1, 1, 1, 7],
                    [2, 1, 1, 1],
                    [9000, 30000, 1, 20000],
                    // At the limit of the lanes' 32 bits, and one past.
                    [4093, 1, 1, 1],
                    [4094, 1, 1, 1],
                ]
                .map(Weigh::normalised)
                .into_iter()
                .chain([
                    Weigh::perceptual(crate::Effort::Fastest),
                    Weigh::perceptual(crate::Effort::Faster),
                ]) {
                    let mut first = vec![[0u8; 16]; count];
                    let baseline = Level::baseline();
                    let expected =
                        encode_by_block(baseline, &pixels, &mut first, across, &weights, lean);
                    for level in crate::decode::every_level() {
                        for by_block in [false, true] {
                            let mut blocks = vec![[0u8; 16]; count];
                            let report = if by_block {
                                encode_by_block(level, &pixels, &mut blocks, across, &weights, lean)
                            } else {
                                encode_image(level, &pixels, &mut blocks, across, &weights, lean)
                            };
                            assert!(
                                blocks == first && report == expected,
                                "{level:?}, by block {by_block}, weights {weights:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
