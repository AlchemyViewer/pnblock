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
//! Every block is what `fit_chosen` makes of the choice it was coded by,
//! so an encode's own choices make its blocks again.
//!
//! # Vectors
//!
//! An encode runs with blocks in vector lanes, sixteen at a time
//! ([`lanes`]), blocks told their choices included; the passes of `one`,
//! with a block's pixels in the lanes, fit one block to a choice
//! (`fit_chosen`), built only for the tests and builds with debug
//! assertions, which hold the two alike. Both are vector code of 32-bit
//! floats through `fearless_simd`, at the best instruction set the machine
//! has. A sum of whole numbers under 2^24 is exact in any order, and a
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
#[cfg(test)]
use crate::bc7::encode::fit::Fitted;
#[cfg(test)]
use crate::bc7::encode::solid;
#[cfg(test)]
use crate::bc7::encode::texels::Texels;
use crate::bc7::encode::weigh::Weigh;
use crate::pixels::Pixels;

use super::kernel::load::floats;
use super::model::{Laid, Place, Scatter, pick, scatter, something};
#[cfg(test)]
use super::opaque;
use super::predict;
#[cfg(test)]
use super::stats::SECOND;
use super::stats::{Moments, PAIR, Stats};
use super::{UNLIMITED, sqrt};

pub(super) mod lanes;
#[cfg(any(test, debug_assertions))]
mod one;

pub(crate) use lanes::Work;
#[cfg(any(test, debug_assertions))]
pub(crate) use one::fit_chosen;
#[cfg(test)]
use one::{Known, clear, fit_in};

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
/// a time (`fit_chosen`), under `lean`, with planes in vector lanes at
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

/// 1.5 times 2^23: a float of that size has a unit for its last bit, so a
/// number under 2^22 added to it is rounded to a whole one, of two as near
/// the even.
pub(in crate::bc7::encode::analytic) const ROUND: f32 = 12_582_912.0;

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
