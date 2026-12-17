//! Rate-distortion choice of blocks, for a compressor that runs after the
//! encoder: an encode's blocks are rewritten in rows from the top, each so
//! that more of its bytes repeat those of the block before it or the block
//! above, where the error that adds is worth the bytes it saves.
//!
//! A block is chosen among candidates made from its two neighbours,
//! already final, under three heads (a block's fields but for its
//! indices):
//!
//! - a neighbour's head, with this block's pixels at their nearest
//!   indices;
//! - a neighbour's indices, with this block's endpoints fitted to them by
//!   least squares;
//! - the block's own head, at its nearest indices;
//!
//! and each of these with a run of the neighbour's bytes: from a byte to
//! the end, or from the first byte wholly of indices to a byte, the head's
//! bytes staying the candidate's where the heads differ. A run that covers
//! the whole block is the neighbour itself.
//!
//! Each candidate's error is exact. The error of every index of every
//! pixel under a head is laid out once in a table, sixteen pixels to a
//! vector, and a candidate's is the sum of its indices' there, kept by byte
//! so that each run's comes from sums across the bytes. Its size is a model
//! of the compressor, worked out for sixteen candidates to a vector: a byte
//! costs [`Rdo::literal_bits`] unless it is in a run of at least
//! [`Rdo::min_match`] bytes equal to the same bytes of the block before or
//! above, and each stretch of such runs costs [`Rdo::match_bits`], or
//! nothing where it goes on from the run the block before ended with. The
//! least error plus [`Rdo::lambda`] times size wins, the lambda scaled down
//! where a block's pixels vary little ([`Rdo::smooth`]). The errors, the
//! sizes and the tables are whole numbers. A few steps are in 64-bit
//! floats: the refit's least squares and the rounding of its endpoints,
//! the smoothing, the allowances of the slack and of [`Rdo::guard`], and
//! the last weighing. Those are scalar code, so every instruction set
//! makes the same choices.
//!
//! The larger functions are inlined into the instruction set's code save in
//! builds with debug assertions: unoptimised, one frame would hold every
//! table of every function inlined into it.
//!
//! A candidate is never taken where it decodes a pixel whose alpha is 0 or
//! 255, which the block decoded exactly, to anything else, nor where a
//! channel decodes further from the pixels than [`Rdo::cap`] allows, nor
//! where a channel's error passes the budget [`Rdo::slack`] gives it, nor
//! where the block's error passes what [`Rdo::guard`] allows. The slack is
//! checked by decoding the candidate, only where it would be taken. A row
//! of blocks given that each decode with no error is left as it is, and so
//! is a block of one colour, which the encode codes by rule, exactly. A
//! block whose alpha is under 255 anywhere takes no neighbour's head of a
//! mode that stores no alpha (modes 0 to 3), which would decode its alpha
//! at 255.
//!
//! Each block's error is counted as the encoder counts it: by the weights
//! of its metric at its effort, those of an opaque block where its pixels
//! are all opaque. The lambda, the smoothing and the guard's floor are in
//! the uniform metric's units, and are read in the weights' units as the
//! efforts read their thresholds.
//!
//! An encode runs it for [`Settings::with_rdo`](super::Settings::with_rdo);
//! its settings and counts are exported for the cache's measuring tool.
#![cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "the settings and counts are exported only with the `unstable-measure` feature"
    )
)]

use fearless_simd::prelude::*;
use fearless_simd::{Level, mask16x16, mask32x16, u8x16, u16x16, u32x8, u32x16};

use crate::bc7::block::Block;
use crate::bc7::encode::scalar;
use crate::bc7::encode::texels::Texels;
use crate::bc7::encode::weigh::Weigh;
use crate::bc7::tables;
use crate::bptc;
use crate::pixels::Pixels;

/// How [`rdo`](super::measure::rdo) weighs error against size.
///
/// An encode's pass smooths nothing, gives no slack, starts each row
/// afresh and takes the guard's mean of the row's own blocks: the
/// settings that do otherwise are built for the measuring tool and the
/// tests alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rdo {
    /// The squared error, each channel's by its weight, that a bit saved
    /// is worth in a busy block, in the uniform metric's units.
    pub lambda: f64,
    /// The variance of a block's pixels, each channel's by its weight and
    /// summed, at which the lambda is halved: it is scaled by the variance
    /// over the variance plus this. Zero holds it the same everywhere. In
    /// the uniform metric's units.
    #[cfg(any(feature = "unstable-measure", test))]
    pub smooth: f64,
    /// What a stretch of repeated bytes costs, in bits: at most
    /// [`MOST_BITS`].
    pub match_bits: u32,
    /// What a byte not repeated costs, in bits: at most [`MOST_BITS`].
    pub literal_bits: u32,
    /// The fewest bytes that make a run. Under 1 it is 1, and over a
    /// block's 16 bytes no run is made.
    pub min_match: u8,
    /// Where set, no channel of a pixel may decode further from the pixels
    /// than this, or than the block given did where that is further: a
    /// block within it stays within it, and one past it goes no further.
    /// Only the channels the weights count are held, as a threshold counts
    /// them, and of a pixel whose alpha is 0 only alpha where
    /// [`Rdo::clear_color_ignored`] is set.
    pub cap: Option<u8>,
    /// Whether [`Rdo::cap`] leaves out the colour of pixels whose alpha is
    /// 0.
    pub clear_color_ignored: bool,
    /// Where set, no channel's error in a block may grow past its error in
    /// the block given by more than this share of it: a channel given with
    /// no error keeps none. A channel of weight 0 is free. A share so large
    /// that the limit passes what a `u64` holds sets it at that.
    #[cfg(any(feature = "unstable-measure", test))]
    pub slack: Option<f64>,
    /// Where set, how far a block's error may grow.
    pub guard: Option<Guard>,
    /// Whether each row of blocks starts afresh: its first block has no
    /// block before it and no run to go on from, so a row depends on the
    /// row above alone, as where rows are encoded a band at a time.
    #[cfg(any(feature = "unstable-measure", test))]
    pub afresh: bool,
    /// The blocks whose mean error [`Guard::mean`] is of.
    #[cfg(any(feature = "unstable-measure", test))]
    pub mean_of: MeanOf,
}

/// The blocks given whose mean error [`Guard::mean`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(feature = "unstable-measure", test))]
pub enum MeanOf {
    /// Every block of the image.
    Image,
    /// The blocks of the block's own row.
    Row,
    /// The blocks of the rows from the top to the block's own.
    Rows,
}

/// How far [`Rdo::guard`] lets a block's error grow: to the most of its
/// error in the block given and [`Guard::growth`] times that more,
/// [`Guard::floor`], and [`Guard::mean`] times the mean error of the blocks
/// given.
///
/// An image's error then grows at most `1 + growth + mean` times, and by
/// the floor a block more, so an image the encode made nearly lossless
/// keeps most of its margin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guard {
    /// The share of the error of the block given that its may grow by. A
    /// share so large that the limit passes what a `u64` holds sets it at
    /// that.
    pub growth: f64,
    /// The error, each channel's by its weight, that any block may reach,
    /// in the uniform metric's units. Read in the weights' units, it is
    /// held at what a `u64` holds.
    pub floor: u64,
    /// The share of the mean error of the blocks given that any block may
    /// reach.
    pub mean: f64,
}

impl Rdo {
    /// The settings with `lambda`, no smoothing and no cap, runs of four
    /// bytes or more, and a byte's bits and a stretch's priced at 8 and 16.
    #[must_use]
    pub const fn new(lambda: f64) -> Self {
        Self {
            lambda,
            #[cfg(any(feature = "unstable-measure", test))]
            smooth: 0.0,
            match_bits: 16,
            literal_bits: 8,
            min_match: 4,
            cap: None,
            clear_color_ignored: false,
            #[cfg(any(feature = "unstable-measure", test))]
            slack: None,
            guard: None,
            #[cfg(any(feature = "unstable-measure", test))]
            afresh: false,
            #[cfg(any(feature = "unstable-measure", test))]
            mean_of: MeanOf::Image,
        }
    }
}

/// What [`rdo`](super::measure::rdo) chose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// The blocks looked at.
    pub blocks: u64,
    /// The blocks of each kind kept, as [`KEPT`] to [`WHOLE_ABOVE`] number
    /// them.
    pub kinds: [u64; CANDIDATE_KINDS],
    /// The squared error of the blocks given, each channel's by its weight,
    /// in the metric's own units as an encode reports it.
    pub error_before: u64,
    /// The same of the blocks written.
    pub error_after: u64,
    /// The squared error of the block written that has most, likewise.
    pub worst_after: u64,
    /// The blocks written other than they were given.
    pub rewritten: u64,
}

impl Tally {
    /// Adds `other`'s counts to these.
    #[cfg_attr(
        not(feature = "unstable-measure"),
        expect(dead_code, reason = "for the measuring tool's bands")
    )]
    pub fn merge(&mut self, other: &Self) {
        self.blocks += other.blocks;
        for (kind, more) in self.kinds.iter_mut().zip(&other.kinds) {
            *kind += more;
        }
        self.error_before += other.error_before;
        self.error_after += other.error_after;
        self.worst_after = self.worst_after.max(other.worst_after);
        self.rewritten += other.rewritten;
    }
}

/// The block given, kept.
pub const KEPT: usize = 0;
/// The block before's head (its fields but for its indices), with this
/// block's pixels at their nearest indices under it, or with a run of the
/// block before's bytes.
pub const LEFT: usize = 1;
/// The block above's, likewise.
pub const ABOVE: usize = 2;
/// The block given with a run of the block before's bytes.
pub const OWN_LEFT: usize = 3;
/// The block given with a run of the block above's bytes.
pub const OWN_ABOVE: usize = 4;
/// The block before's indices with endpoints fitted to them, or with a run
/// of its bytes.
pub const REFIT_LEFT: usize = 5;
/// The block above's, likewise.
pub const REFIT_ABOVE: usize = 6;
/// The block before, whole.
pub const WHOLE_LEFT: usize = 7;
/// The block above, whole.
pub const WHOLE_ABOVE: usize = 8;
/// How many kinds there are.
pub const CANDIDATE_KINDS: usize = 9;

/// The most bits [`Rdo::literal_bits`] and [`Rdo::match_bits`] may be: a
/// block's size in bits then fits in 32, as sixteen bytes and eight
/// stretches at most.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "the measuring hooks hold their settings to it")
)]
pub const MOST_BITS: u32 = 1 << 24;

/// The longest run a block can hold: its sixteen bytes. A
/// [`Rdo::min_match`] past it is read as a byte past it, which finds no
/// run.
const LONGEST_RUN: u8 = 16;

/// The most the metric's weights may sum to for a block to be rewritten:
/// a pixel's squared error over its channels then fits in 24 bits, and a
/// block's under [`BARRED`].
pub(crate) const LANE_WEIGHT: u32 = 255;

/// What an index that a candidate may not take costs: more than any
/// block's error, and summed sixteen times over still a whole number.
const BARRED: u32 = 1 << 30;

type U<S> = u32x16<S>;
type M<S> = mask32x16<S>;
type H<S> = u16x16<S>;

/// Rewrites `blocks`, an encode of `pixels` whose sizes the caller has
/// checked, in rows from the top, counting each block's squared error as
/// `weigh` counts it, with `level`'s instruction set. Weights that sum past
/// [`LANE_WEIGHT`] leave the blocks as they are.
#[cfg(any(feature = "unstable-measure", test))]
pub(crate) fn rewrite(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    weigh: &Weigh,
    rdo: &Rdo,
) -> Tally {
    rewrite_below(level, pixels, blocks, &[], weigh, rdo)
}

/// [`rewrite`], the first row of `blocks` lying below `above`, a row of
/// blocks already final, or nothing where it is empty.
pub(crate) fn rewrite_below(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    above: &[[u8; 16]],
    weigh: &Weigh,
    rdo: &Rdo,
) -> Tally {
    debug_assert!(above.is_empty() || above.len() == (pixels.width as usize).div_ceil(4));
    let mut tally = if weigh.sum() > LANE_WEIGHT {
        let across = (pixels.width as usize).div_ceil(4);
        let mut tally = Tally::default();
        for (n, block) in blocks.iter().enumerate() {
            let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
            let weights = weigh.at(texels.opaque()).weights;
            let error = texels.error(&crate::bc7::reference::texels(block), &weights);
            tally.blocks += 1;
            tally.kinds[KEPT] += 1;
            tally.error_before += error;
            tally.error_after += error;
            tally.worst_after = tally.worst_after.max(error);
        }
        tally
    } else {
        // The settings in the weights' units.
        let unit = f64::from(1u32 << weigh.shift);
        let rdo = Rdo {
            lambda: rdo.lambda * unit,
            #[cfg(any(feature = "unstable-measure", test))]
            smooth: rdo.smooth * unit,
            guard: rdo.guard.map(|guard| Guard {
                floor: guard.floor.saturating_mul(1 << weigh.shift),
                ..guard
            }),
            ..*rdo
        };
        fearless_simd::dispatch!(level, simd => rewrite_in(simd, pixels, blocks, above, weigh, &rdo))
    };
    // The error in the metric's own units.
    let factor = u64::from(weigh.factor);
    tally.error_before = tally.error_before.saturating_mul(factor);
    tally.error_after = tally.error_after.saturating_mul(factor);
    tally.worst_after = tally.worst_after.saturating_mul(factor);
    tally
}

/// [`rewrite`] with `simd`'s instruction set.
#[inline(always)]
fn rewrite_in<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    above: &[[u8; 16]],
    weigh: &Weigh,
    rdo: &Rdo,
) -> Tally {
    let across = (pixels.width as usize).div_ceil(4);
    // The error of the blocks given from `n` to `end`, each by its weights.
    let given =
        |blocks: &[[u8; 16]], span: (usize, usize)| given_error(simd, pixels, weigh, blocks, span);
    let meant = rdo.guard.is_some_and(|guard| guard.mean > 0.0);
    // Each row afresh, as an encode's pass always is; the measuring tool
    // may carry a row's last run into the next.
    #[cfg(any(feature = "unstable-measure", test))]
    let afresh = rdo.afresh;
    #[cfg(not(any(feature = "unstable-measure", test)))]
    let afresh = true;
    #[cfg(any(feature = "unstable-measure", test))]
    let image = (meant && rdo.mean_of == MeanOf::Image).then(|| given(blocks, (0, blocks.len())));
    // The error and the blocks of the rows so far, for a running mean.
    #[cfg(any(feature = "unstable-measure", test))]
    let mut so_far = (0u64, 0usize);
    let mut guard = None;
    let mut tally = Tally::default();
    let mut carry = None;
    let mut exact = false;
    let mut tables = Tables::new();
    for n in 0..blocks.len() {
        // The guard's growth, and the error it allows any block of this
        // row, from the blocks given before the row is rewritten; and
        // whether the encode made every block of the row exact.
        if n % across == 0 {
            let end = (n + across).min(blocks.len());
            exact = (n..end).all(|k| given(blocks, (k, k + 1)) == 0);
            // The mean of the row's own blocks, as an encode's pass takes
            // it, or, for the measuring tool, of every block or the rows so
            // far.
            #[cfg(not(any(feature = "unstable-measure", test)))]
            let (sum, count) = if meant {
                (given(blocks, (n, end)), end - n)
            } else {
                (0, 1)
            };
            #[cfg(any(feature = "unstable-measure", test))]
            let (sum, count) = match (meant, rdo.mean_of, image) {
                (false, ..) => (0, 1),
                (true, MeanOf::Image, Some(sum)) => (sum, blocks.len()),
                (true, MeanOf::Rows, _) => {
                    so_far = (so_far.0 + given(blocks, (n, end)), so_far.1 + end - n);
                    so_far
                }
                (true, ..) => (given(blocks, (n, end)), end - n),
            };
            guard = rdo.guard.map(|guard| {
                let mean = sum as f64 / count.max(1) as f64;
                (guard.growth, guard.floor.max((mean * guard.mean) as u64))
            });
            if afresh {
                carry = None;
            }
        }
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let weights = weigh.at(texels.opaque()).weights;
        let first = afresh && n % across == 0;
        let window = Window {
            left: n
                .checked_sub(1)
                .filter(|_| !first)
                .map(|k| u128::from_le_bytes(blocks[k])),
            above: match n.checked_sub(across) {
                Some(k) => Some(u128::from_le_bytes(blocks[k])),
                None => above.get(n).map(|&row| u128::from_le_bytes(row)),
            },
            carry,
        };
        // A row made exact stays as given, and so does a block of one
        // colour, which the encode made by rule: it decodes to its colour
        // exactly, as the same bytes wherever it lies. Its error is read
        // through `given`, which keeps the decode out of this function's
        // frame.
        let solid = !exact && texels.solid().is_some();
        let kept = if solid { given(blocks, (n, n + 1)) } else { 0 };
        let given = blocks[n];
        if exact || solid {
            let (left, above) = window.same(u128::from_le_bytes(given));
            carry = source(size(left, above, window.carry, rdo).1);
            tally.error_before += kept;
            tally.error_after += kept;
            tally.worst_after = tally.worst_after.max(kept);
            tally.blocks += 1;
            tally.kinds[KEPT] += 1;
            continue;
        }
        let chosen = choose(
            simd,
            &texels,
            &weights,
            (rdo, guard),
            given,
            &window,
            &mut tables,
        );
        blocks[n] = chosen.bits.to_le_bytes();
        carry = chosen.trail;
        tally.blocks += 1;
        tally.kinds[chosen.kind] += 1;
        tally.error_before += chosen.before;
        tally.error_after += chosen.error;
        tally.worst_after = tally.worst_after.max(chosen.error);
        tally.rewritten += u64::from(blocks[n] != given);
    }
    tally
}

/// The error of the blocks given from `n` to `end`, each by its weights.
/// Out of line, built for `simd`'s instruction set inside
/// [`Simd::vectorize`]: it keeps the decode out of [`rewrite_in`]'s frame.
#[inline(never)]
fn given_error<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    weigh: &Weigh,
    blocks: &[[u8; 16]],
    span: (usize, usize),
) -> u64 {
    simd.vectorize(
        #[inline(always)]
        || given_error_in(simd, pixels, weigh, blocks, span),
    )
}

/// [`given_error`] in its caller's instruction set. Its decodes are plain
/// statements, not a closure, which would be built without it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn given_error_in<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    weigh: &Weigh,
    blocks: &[[u8; 16]],
    (n, end): (usize, usize),
) -> u64 {
    let across = (pixels.width as usize).div_ceil(4);
    let mut sum = 0u64;
    for (n, block) in (n..end).zip(&blocks[n..end]) {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let weights = weigh.at(texels.opaque()).weights;
        let errors = held(simd, block, &texels, ALL).errors;
        sum += (0..4)
            .map(|c| u64::from(weights[c]) * errors[c])
            .sum::<u64>();
    }
    sum
}

/// The neighbour a run of bytes repeats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Left,
    Above,
}

/// The bytes before a block that the model of the compressor sees.
struct Window {
    left: Option<u128>,
    above: Option<u128>,
    /// The neighbour whose run the block before ended in.
    carry: Option<Source>,
}

impl Window {
    /// A bit for each byte of `bits` equal to the same byte of the block
    /// before, and of the block above.
    fn same(&self, bits: u128) -> (u32, u32) {
        (
            self.left.map_or(0, |l| same(bits, l)),
            self.above.map_or(0, |a| same(bits, a)),
        )
    }
}

/// A bit for each byte of `a` equal to the same byte of `b`.
fn same(a: u128, b: u128) -> u32 {
    /// The high bit of each byte of `z` that is 0, gathered.
    fn zeros(z: u64) -> u32 {
        const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
        let nonzero = (((z & LOW) + LOW) | z) & !LOW;
        let zero = !nonzero & !LOW;
        ((zero >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32
    }
    let z = a ^ b;
    zeros(z as u64) | zeros((z >> 64) as u64) << 8
}

/// The size of a block whose bytes equal to the block before's are `left`
/// and to the block above's are `above`, a bit a byte, after the block
/// before ended in a run from `carry`: in bits, and the neighbour whose
/// run it ends in (1 the block before, 2 the block above, 0 none).
///
/// A run is at least [`Rdo::min_match`] equal bytes from one neighbour; a
/// stretch is runs that touch or overlap, and the bytes from the start of
/// the block that go on from the run the block before ended in. Each
/// stretch costs [`Rdo::match_bits`], but one that goes on, and each byte
/// in none [`Rdo::literal_bits`]. [`sizes`] gives the same in lanes.
fn size(left: u32, above: u32, carry: Option<Source>, rdo: &Rdo) -> (u32, u32) {
    // A run asked to be longer than a block is asked to be a byte longer,
    // which no block holds, so every shift stays within a lane's 32 bits.
    let k = u32::from(rdo.min_match.clamp(1, LONGEST_RUN + 1));
    let cover = |m: u32| {
        let mut run = m;
        for s in 1..k {
            run &= m >> s;
        }
        let mut covered = run;
        for s in 1..k {
            covered |= run << s;
        }
        covered & 0xFFFF
    };
    let (cl, ca) = (cover(left), cover(above));
    // The bytes from the start that each neighbour repeats.
    let head = |m: u32| m & !(m + 1);
    let (hl, ha) = match carry {
        Some(Source::Left) => (head(left), 0),
        Some(Source::Above) => (0, head(above)),
        None => (0, 0),
    };
    let covered = cl | ca | hl | ha;
    let starts = covered & !(covered << 1);
    let free = (hl | ha) & 1;
    let bits = rdo.literal_bits * (16 - covered.count_ones())
        + rdo.match_bits * (starts.count_ones() - free);
    let (l_end, a_end) = ((cl | hl) >> 15 & 1, (ca | ha) >> 15 & 1);
    let trail = if l_end == 1 { 1 } else { 2 * a_end };
    (bits, trail)
}

/// [`size`] of sixteen candidates, a lane each.
#[cfg_attr(not(debug_assertions), inline(always))]
fn sizes<S: Simd>(
    simd: S,
    left: U<S>,
    above: U<S>,
    carry: Option<Source>,
    rdo: &Rdo,
) -> (U<S>, U<S>) {
    let k = u32::from(rdo.min_match.clamp(1, LONGEST_RUN + 1));
    let (zero, one) = (U::splat(simd, 0), U::splat(simd, 1));
    let (cl, ca) = (cover(left, k), cover(above, k));
    let (hl, ha) = match carry {
        Some(Source::Left) => (head(left, one), zero),
        Some(Source::Above) => (zero, head(above, one)),
        None => (zero, zero),
    };
    let covered = cl | ca | hl | ha;
    let starts = covered & !(covered << 1);
    let free = (hl | ha) & one;
    let bits = U::splat(simd, rdo.literal_bits)
        * (U::splat(simd, 16) - simd.count_ones_u32x16(covered))
        + U::splat(simd, rdo.match_bits) * (simd.count_ones_u32x16(starts) - free);
    let (l_end, a_end) = ((cl | hl) >> 15 & one, (ca | ha) >> 15 & one);
    let trail = l_end.simd_eq(one).select(one, a_end + a_end);
    (bits, trail)
}

/// The bits of `m`, sixteen candidates' bytes a lane, that lie in runs of
/// at least `k`, for [`sizes`]. This and [`head`] are functions, not
/// closures, which would be built without their caller's instruction set.
#[cfg_attr(not(debug_assertions), inline(always))]
fn cover<S: Simd>(m: U<S>, k: u32) -> U<S> {
    let mut run = m;
    for s in 1..k {
        run &= m >> s;
    }
    let mut covered = run;
    for s in 1..k {
        covered |= run << s;
    }
    covered & 0xFFFF
}

/// The bytes of `m`, a bit each and sixteen candidates a lane, that a
/// neighbour repeats from the start of the block on, for [`sizes`]; `one`
/// is 1 in every lane.
#[cfg_attr(not(debug_assertions), inline(always))]
fn head<S: Simd>(m: U<S>, one: U<S>) -> U<S> {
    m & !(m + one)
}

/// The neighbour [`size`] names.
fn source(trail: u32) -> Option<Source> {
    match trail {
        1 => Some(Source::Left),
        2 => Some(Source::Above),
        _ => None,
    }
}

/// Where a block's indices lie, for one mode and partition.
#[derive(Clone, Copy, Debug)]
struct Layout {
    /// The first bit of the indices.
    start: u8,
    /// Each index's first bit and width, by its name, `16 * set + pixel`:
    /// an anchor's a bit short, and of width 0 in a set the mode lacks.
    places: [(u8, u8); 32],
    /// The width of each set's indices; 0 for a set the mode lacks.
    widths: [u8; 2],
    /// The pixels that are anchors, a bit each.
    anchors: u16,
    /// For each byte, the indices wholly in it, a bit a name.
    inside: [u32; 16],
    /// For each bit `8 * k`, the name of the index that has bits on both
    /// sides of it, or [`NONE`].
    across: [u8; 16],
}

/// No index.
const NONE: u8 = 0xFF;

/// Each mode's first layout in [`LAYOUTS`], its partitions in order.
const FIRST: [usize; 8] = [0, 16, 80, 144, 208, 209, 210, 211];

/// The layout of each mode and partition.
static LAYOUTS: [Layout; 275] = {
    let empty = Layout {
        start: 0,
        places: [(0, 0); 32],
        widths: [0; 2],
        anchors: 0,
        inside: [0; 16],
        across: [NONE; 16],
    };
    let mut all = [empty; 275];
    let mut mode = 0;
    while mode < 8 {
        let partitions = 1usize << tables::MODES[mode].partition_bits;
        let mut partition = 0;
        while partition < partitions {
            all[FIRST[mode] + partition] = layout(mode, partition as u8);
            partition += 1;
        }
        mode += 1;
    }
    all
};

/// The layout of `mode`'s `partition`.
const fn layout(mode: usize, partition: u8) -> Layout {
    let m = &tables::MODES[mode];
    let subset_of = bptc::partition(m.subsets, partition);
    let anchor_of = bptc::anchors(m.subsets, partition);
    let mut anchors = 0u16;
    let mut subset = 0;
    while subset < m.subsets {
        let pixel = anchor_of[subset as usize];
        if subset_of[pixel as usize] == subset {
            anchors |= 1 << pixel;
        }
        subset += 1;
    }
    let start = tables::LAYOUTS[mode].indices;
    let widths = [m.index_bits, m.index_bits2];
    let mut places = [(0u8, 0u8); 32];
    let mut inside = [0u32; 16];
    let mut across = [NONE; 16];
    let mut at = start;
    let mut name = 0;
    while name < 32 {
        let (set, pixel) = (name / 16, name % 16);
        if widths[set] != 0 {
            let width = widths[set] - (anchors >> pixel & 1) as u8;
            places[name] = (at, width);
            let (low, high) = (at / 8, (at + width - 1) / 8);
            if low == high {
                inside[low as usize] |= 1 << name;
            } else {
                across[high as usize] = name as u8;
            }
            at += width;
        }
        name += 1;
    }
    Layout {
        start,
        places,
        widths,
        anchors,
        inside,
        across,
    }
}

impl Layout {
    /// The layout of `block`'s mode and partition.
    fn of(block: &Block) -> &'static Self {
        let mode = usize::from(block.mode.number());
        let partitions = (1usize << block.mode.info().partition_bits) - 1;
        &LAYOUTS[FIRST[mode] + (usize::from(block.partition) & partitions)]
    }

    /// The value of each index of `bits`, by name.
    fn indices(&self, bits: u128) -> [u32; 32] {
        core::array::from_fn(|name| field(bits, self.places[name]) as u32)
    }
}

/// The value of the field `(first, width)` of `bits`.
fn field(bits: u128, (first, width): (u8, u8)) -> usize {
    if width == 0 {
        return 0;
    }
    ((bits >> first) as u32 & ((1 << width) - 1)) as usize
}

/// The indices of `block` by name: as [`Layout::indices`] reads them from
/// its bytes.
fn indices_of(block: &Block) -> [u32; 32] {
    core::array::from_fn(|name| {
        let set = if name < 16 {
            &block.indices
        } else {
            &block.indices2
        };
        u32::from(set[name % 16])
    })
}

/// The bits of each byte a bit of `mask` names, the lowest the first.
fn bytes(mask: u32) -> u128 {
    let mut wide = 0;
    for byte in 0..16 {
        if mask >> byte & 1 != 0 {
            wide |= 0xFF << (8 * byte);
        }
    }
    wide
}

/// What a block's pixels are held to, in lanes: a pixel a lane.
struct Target<S: Simd> {
    /// Each channel of the pixels.
    x: [H<S>; 4],
    /// Each channel's weight.
    w: [H<S>; 4],
    /// Whether every weight is 1.
    unit: bool,
    /// The pixels whose alpha must decode to what it is.
    exact: mask16x16<S>,
    /// The furthest each channel may decode at each pixel, where any is
    /// closer than 255.
    limit: Option<[H<S>; 4]>,
    /// Every bit set in the lanes of the pixels the image has, the first
    /// eight and the last.
    present: [u32x8<S>; 2],
    /// The pixels the image has.
    has: mask16x16<S>,
}

impl<S: Simd> Target<S> {
    /// The pixels of `texels` held to `weights`, the alpha of those in
    /// `exact` to what it is, and each channel of each pixel to `limit`,
    /// by channel and pixel, where it is given.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(
        simd: S,
        texels: &Texels,
        weights: &[u32; 4],
        exact: u16,
        limit: Option<&[[u8; 16]; 4]>,
    ) -> Self {
        // The vectors are made in plain statements: a closure, as
        // `from_fn` or `map` takes, would be built without the caller's
        // instruction set. The scalar lanes come from closures.
        let zero = H::splat(simd, 0);
        let mut x = [zero; 4];
        for (c, x) in x.iter_mut().enumerate() {
            let channel: [u16; 16] = core::array::from_fn(|p| u16::from(texels.rgba[p][c]));
            *x = H::from_slice(simd, &channel);
        }
        let mut w = [zero; 4];
        for (w, &weight) in w.iter_mut().zip(weights) {
            *w = H::splat(simd, weight as u16);
        }
        let limit = match limit {
            Some(limit) => {
                let mut lanes = [zero; 4];
                for (c, lanes) in lanes.iter_mut().enumerate() {
                    let limit: [u16; 16] = core::array::from_fn(|p| u16::from(limit[c][p]));
                    *lanes = H::from_slice(simd, &limit);
                }
                Some(lanes)
            }
            None => None,
        };
        let present: [u32; 16] = core::array::from_fn(|p| if texels.has(p) { u32::MAX } else { 0 });
        Self {
            x,
            w,
            unit: weights == &[1; 4],
            exact: mask16x16::from_bitmask(simd, u64::from(exact)),
            limit,
            present: [
                u32x8::from_slice(simd, &present[..8]),
                u32x8::from_slice(simd, &present[8..]),
            ],
            has: mask16x16::from_bitmask(simd, u64::from(texels.mask)),
        }
    }
}

/// The head of a block (its fields but for its indices) and what each
/// index of each pixel costs under it.
struct Table {
    /// The head, its indices 0.
    head: u128,
    layout: &'static Layout,
    /// The error of each index of each pixel, `[set][index][pixel]`:
    /// [`BARRED`] added where a candidate may not take it, 0 for a pixel
    /// the image lacks. Only the levels of the sets the layout has are
    /// read, and index 0 of a set it lacks, which is 0; [`Table::fill`]
    /// writes those and leaves the rest as they were.
    cost: [[[u32; 16]; 16]; 2],
}

/// The tables a block's search makes, kept from block to block and filled
/// in place: a table is 2 KB, which a value of its own would set to zeros
/// and copy for every block.
struct Tables {
    /// The block's own head.
    own: Table,
    /// The block before's head.
    left: Table,
    /// The block above's head, where it is not the block before's.
    above: Table,
    /// A neighbour's indices with endpoints fitted to the block.
    fitted: Table,
    /// The nearest indices under the head a search is at.
    nearest: Nearest,
}

impl Tables {
    fn new() -> Self {
        Self {
            own: Table::empty(),
            left: Table::empty(),
            above: Table::empty(),
            fitted: Table::empty(),
            nearest: Nearest::empty(),
        }
    }
}

/// The nearest indices under a head, and their error. Only the indices of
/// the sets the head's layout has are read; [`Table::nearest`] writes those
/// and leaves the rest as they were.
struct Nearest {
    bits: u128,
    /// The error, or [`BARRED`] or more where some pixel has no index a
    /// candidate may take.
    error: u64,
    indices: [u32; 32],
    /// Each index's error, by name.
    costs: [u32; 32],
}

impl Nearest {
    /// No indices, at nothing.
    fn empty() -> Self {
        Self {
            bits: 0,
            error: 0,
            indices: [0; 32],
            costs: [0; 32],
        }
    }
}

impl Table {
    /// A table of no head, every cost 0.
    fn empty() -> Self {
        Self {
            head: 0,
            layout: &LAYOUTS[0],
            cost: [[[0; 16]; 16]; 2],
        }
    }

    /// The table of the head of `block`, whose bits are `bits`, for
    /// `target`, every cost it does not read 0.
    #[cfg(test)]
    fn new<S: Simd>(simd: S, block: &Block, bits: u128, target: &Target<S>) -> Self {
        let mut table = Self::empty();
        table.fill(simd, block, bits, target);
        table
    }

    /// Makes this the table of the head of `block`, whose bits are `bits`,
    /// for `target`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn fill<S: Simd>(&mut self, simd: S, block: &Block, bits: u128, target: &Target<S>) {
        let m = block.mode.info();
        let layout = Layout::of(block);

        // The channels each set interpolates, as the decoder lays them out
        // before its rotation, and where the rotation puts each.
        let rotation = usize::from(block.rotation & 3);
        let moved = |stored: usize| match rotation {
            0 => stored,
            r if stored == 3 => r - 1,
            r if stored == r - 1 => 3,
            _ => stored,
        };
        let (color_set, alpha_set) = if m.index_bits2 == 0 {
            (0, 0)
        } else if block.index_selector {
            (1, 0)
        } else {
            (0, 1)
        };
        // Each stored channel's two ends at each pixel, by its subset.
        let subset_of = u8x16::from_slice(simd, bptc::partition(m.subsets, block.partition & 63));
        let ends: [[[u8; 4]; 2]; 3] =
            core::array::from_fn(|subset| [block.endpoint(subset, 0), block.endpoint(subset, 1)]);
        let zero = H::splat(simd, 0);
        let (mut low, mut high) = ([zero; 4], [zero; 4]);
        for (c, (low, high)) in low.iter_mut().zip(&mut high).enumerate() {
            *low = spread(simd, &ends, subset_of, 0, c);
            *high = spread(simd, &ends, subset_of, 1, c);
        }

        let (round, flag) = (H::splat(simd, 32), H::splat(simd, 0x4000));
        let cost = &mut self.cost;
        for (set, &width) in layout.widths.iter().enumerate() {
            if width == 0 {
                // A block of one set has 0 for every index of the second,
                // whose cost is none.
                cost[set][0] = [0; 16];
                continue;
            }
            let interpolated = (0..4).filter(|&c| {
                if c < 3 {
                    color_set == set
                } else {
                    alpha_set == set
                }
            });
            for (index, &w) in bptc::weights(width).iter().enumerate() {
                let (w, v) = (
                    H::splat(simd, u16::from(w)),
                    H::splat(simd, 64 - u16::from(w)),
                );
                let mut sum = (u32x8::splat(simd, 0), u32x8::splat(simd, 0));
                let mut barred = mask16x16::from_bitmask(simd, 0);
                for stored in interpolated.clone() {
                    let channel = moved(stored);
                    let value = (low[stored] * v + high[stored] * w + round) >> 6;
                    let x = target.x[channel];
                    let d = simd.max_u16x16(x, value) - simd.min_u16x16(x, value);
                    if let Some(limit) = &target.limit {
                        barred |= d.simd_gt(limit[channel]);
                    }
                    if channel == 3 {
                        barred |= target.exact & d.simd_ne(zero);
                    }
                    let (p, q) = if target.unit {
                        simd.widen_u16x16(d * d)
                    } else {
                        simd.widening_mul_u16x16(d * d, target.w[channel])
                    };
                    sum = (sum.0 + p, sum.1 + q);
                }
                let (fp, fq) = simd.widen_u16x16(barred.select(flag, zero));
                let cost = &mut cost[set][index];
                ((sum.0 | fp << 16) & target.present[0]).store_slice(&mut cost[..8]);
                ((sum.1 | fq << 16) & target.present[1]).store_slice(&mut cost[8..]);
            }
        }
        self.head = bits & ((1u128 << layout.start) - 1);
        self.layout = layout;
    }

    /// The error of index `name` at `value`.
    fn at(&self, name: usize, value: u32) -> u64 {
        // A name is under 32 and a value under 16: the masks change
        // neither, and spare a check of each.
        u64::from(self.cost[name / 16 % 2][value as usize & 15][name % 16])
    }

    /// The error of the indices `indices`, by name.
    fn sum(&self, indices: &[u32; 32]) -> u64 {
        (0..32).map(|name| self.at(name, indices[name])).sum()
    }

    /// The error of the index `name` as `bits` has it.
    fn of(&self, name: usize, bits: u128) -> u64 {
        self.at(name, field(bits, self.layout.places[name]) as u32)
    }

    /// The error of the block whose bits are `bits`, under this head.
    #[cfg(test)]
    fn error(&self, bits: u128) -> u64 {
        (0..32).map(|name| self.of(name, bits)).sum()
    }

    /// Makes `out` the head with each pixel at its nearest index, or at
    /// its index in `toward` (by name) where that is as near, as `toward`
    /// has it for a pixel the image lacks: filled in place, as a value of
    /// its own would be copied out for every head.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn nearest<S: Simd>(&self, simd: S, toward: &[u32; 32], out: &mut Nearest) {
        let layout = self.layout;
        out.bits = self.head;
        out.error = 0;
        let anchors = M::from_bitmask(simd, u64::from(layout.anchors));
        let most = U::splat(simd, u32::MAX);
        for (set, &width) in layout.widths.iter().enumerate() {
            if width == 0 {
                continue;
            }
            let wanted = U::from_slice(simd, &toward[16 * set..16 * set + 16]);
            let costs = &self.cost[set][..1 << width];
            let mut best = most;
            for (index, cost) in costs.iter().enumerate() {
                let cost = U::from_slice(simd, cost);
                best = wanted
                    .simd_eq(U::splat(simd, index as u32))
                    .select(cost, best);
            }
            let mut chosen = wanted;
            for (index, cost) in costs.iter().enumerate() {
                let mut cost = U::from_slice(simd, cost);
                // An anchor's index has no top bit.
                if index >= costs.len() / 2 {
                    cost = anchors.select(most, cost);
                }
                let less = cost.simd_lt(best);
                best = less.select(cost, best);
                chosen = less.select(U::splat(simd, index as u32), chosen);
            }
            // Sixteen errors, each under 2^24, sum under 2^32 where none
            // is barred.
            out.error += if simd.reduce_max_u32x16(best) >= BARRED {
                u64::from(BARRED)
            } else {
                u64::from(simd.reduce_sum_u32x16(best))
            };
            chosen.store_slice(&mut out.indices[16 * set..16 * set + 16]);
            best.store_slice(&mut out.costs[16 * set..16 * set + 16]);
        }
        for (name, &(first, width)) in layout.places.iter().enumerate() {
            if width != 0 {
                out.bits |= u128::from(out.indices[name]) << first;
            }
        }
    }
}

/// End `e` of stored channel `c` at each pixel, of the pixel's subset, from
/// `ends`, by subset, and `subset_of`, each pixel's subset, for
/// [`Table::fill`]: a function, not a closure, which would be built without
/// its caller's instruction set.
#[cfg_attr(not(debug_assertions), inline(always))]
fn spread<S: Simd>(
    simd: S,
    ends: &[[[u8; 4]; 2]; 3],
    subset_of: u8x16<S>,
    e: usize,
    c: usize,
) -> H<S> {
    let mut by_subset = [0u8; 16];
    for (to, from) in by_subset.iter_mut().zip(ends) {
        *to = from[e][c];
    }
    let spread = simd.swizzle_dyn_u8x16(u8x16::from_slice(simd, &by_subset), subset_of);
    let (a, b) = simd.widen_u8x16(spread);
    simd.combine_u16x8(a, b)
}

/// A candidate as good as any so far.
#[derive(Clone, Copy, Debug)]
struct Chosen {
    bits: u128,
    /// The error plus the lambda times the size.
    cost: f64,
    size: u32,
    error: u64,
    /// The error of the block given.
    before: u64,
    /// The most error a candidate may have.
    budget: u64,
    trail: Option<Source>,
    kind: usize,
}

impl Chosen {
    /// Whether a candidate of `error` and `size` would be taken.
    fn takes(&self, error: u64, size: u32, lambda: f64) -> bool {
        if error >= u64::from(BARRED) || error > self.budget {
            return false;
        }
        let cost = error as f64 + lambda * f64::from(size);
        cost < self.cost || cost <= self.cost && size < self.size
    }

    /// Takes the candidate `bits`, which [`Chosen::takes`].
    fn take(&mut self, bits: u128, error: u64, size: u32, lambda: f64, trail: u32, kind: usize) {
        self.bits = bits;
        self.cost = error as f64 + lambda * f64::from(size);
        self.size = size;
        self.error = error;
        self.trail = source(trail);
        self.kind = kind;
    }
}

/// The variance of `texels`' pixels the image has, each channel's by its
/// weight, summed over the channels.
#[cfg(any(feature = "unstable-measure", test))]
fn variance(texels: &Texels, weights: &[u32; 4]) -> f64 {
    let n = f64::from(texels.mask.count_ones());
    let mut sum = [0.0f64; 4];
    let mut squares = [0.0f64; 4];
    for texel in texels.present() {
        for channel in 0..4 {
            let x = f64::from(texel[channel]);
            sum[channel] += x;
            squares[channel] += x * x;
        }
    }
    (0..4)
        .map(|c| f64::from(weights[c]) * (squares[c] / n - (sum[c] / n) * (sum[c] / n)).max(0.0))
        .sum()
}

/// The lambda for `texels`: [`Rdo::lambda`], scaled down where the pixels
/// vary little where [`Rdo::smooth`] says so.
#[cfg(any(feature = "unstable-measure", test))]
fn lambda_of(rdo: &Rdo, texels: &Texels, weights: &[u32; 4]) -> f64 {
    if rdo.smooth > 0.0 {
        let variance = variance(texels, weights);
        rdo.lambda * variance / (variance + rdo.smooth)
    } else {
        rdo.lambda
    }
}

/// The bytes of a row of four pixels that the image has, for each four
/// bits of a block's mask.
const PRESENT: [[u8; 16]; 16] = {
    let mut all = [[0u8; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut byte = 0;
        while byte < 16 {
            if mask >> (byte / 4) & 1 != 0 {
                all[mask][byte] = 0xFF;
            }
            byte += 1;
        }
        mask += 1;
    }
    all
};

/// Every byte of a block's pixels, a bit each ([`counted`]).
const ALL: u64 = u64::MAX;

/// The bytes of `texels`' pixels, a bit each in the order of the pixels'
/// channels, that [`Rdo::cap`] holds: those of the channels `weights`
/// count, and of a pixel whose alpha is 0 only alpha where
/// `clear_color_ignored`.
fn counted(texels: &Texels, weights: &[u32; 4], clear_color_ignored: bool) -> u64 {
    let mut bits = 0;
    for (p, pixel) in texels.rgba.iter().enumerate() {
        for (c, &weight) in weights.iter().enumerate() {
            let clear = clear_color_ignored && c < 3 && pixel[3] == 0;
            if weight != 0 && !clear {
                bits |= 1 << (4 * p + c);
            }
        }
    }
    bits
}

/// How far each channel of each pixel may decode, by channel and pixel:
/// `limit` for the bytes `counted` holds, and anything for the rest.
fn limits(limit: u8, counted: u64) -> [[u8; 16]; 4] {
    core::array::from_fn(|c| {
        core::array::from_fn(|p| {
            if counted >> (4 * p + c) & 1 != 0 {
                limit
            } else {
                u8::MAX
            }
        })
    })
}

/// What a block decodes to, against the pixels the image has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    /// The pixels whose alpha, 0 or 255, it decodes to exactly, a bit
    /// each.
    exact: u16,
    /// The furthest any channel decodes from the pixels, of the bytes
    /// counted.
    furthest: u8,
    /// Each channel's squared error, unweighted.
    errors: [u64; 4],
}

/// What the block `given` decodes to against `texels`, the furthest of the
/// bytes of the pixels that `counted` has a bit for ([`counted`]).
#[inline(always)]
fn held<S: Simd>(simd: S, given: &[u8; 16], texels: &Texels, counted: u64) -> Held {
    let rows = crate::bc7::fast::block(simd, given);
    let pixels = texels.rgba.as_flattened();
    let (zero, full) = (u8x16::splat(simd, 0), u8x16::splat(simd, 255));
    let (mut exact, mut furthest) = (0u16, 0u8);
    let mut squares = (u32x8::splat(simd, 0), u32x8::splat(simd, 0));
    for (r, row) in rows.iter().enumerate() {
        let source = u8x16::from_slice(simd, &pixels[16 * r..16 * r + 16]);
        let present = (texels.mask >> (4 * r)) & 0xF;
        let d = (simd.saturating_sub_u8x16(source, *row) | simd.saturating_sub_u8x16(*row, source))
            & u8x16::from_slice(simd, &PRESENT[usize::from(present)]);
        let held = if counted == ALL {
            d
        } else {
            let bits = counted >> (16 * r);
            let mask: [u8; 16] = core::array::from_fn(|b| 0u8.wrapping_sub((bits >> b & 1) as u8));
            d & u8x16::from_slice(simd, &mask)
        };
        furthest = furthest.max(simd.reduce_max_u8x16(held));
        let same = (source.simd_eq(zero) | source.simd_eq(full)) & d.simd_eq(zero);
        // The alpha bytes, the fourth of each pixel, to a bit a pixel.
        let alpha = same.to_bitmask() as u16;
        let four = (alpha >> 3 & 1) | (alpha >> 6 & 2) | (alpha >> 9 & 4) | (alpha >> 12 & 8);
        exact |= (four & present) << (4 * r);
        // Four rows of squares under 2^16 sum under 2^18 in each lane.
        let (low, high) = simd.widen_u8x16(d);
        let d = simd.combine_u16x8(low, high);
        let (p, q) = simd.widen_u16x16(d * d);
        squares = (squares.0 + p, squares.1 + q);
    }
    // Each half holds two pixels' channels in order.
    let (p, q): ([u32; 8], [u32; 8]) = (squares.0.into(), squares.1.into());
    let errors = core::array::from_fn(|c| u64::from(p[c] + p[c + 4] + q[c] + q[c + 4]));
    Held {
        exact,
        furthest,
        errors,
    }
}

/// The block for `texels` among those made from `given` and its
/// neighbours in `window`, under `rdo` and its guard's growth and floor
/// here, its tables made in `tables`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn choose<S: Simd>(
    simd: S,
    texels: &Texels,
    weights: &[u32; 4],
    (rdo, guard): (&Rdo, Option<(f64, u64)>),
    given: [u8; 16],
    window: &Window,
    tables: &mut Tables,
) -> Chosen {
    let bits = u128::from_le_bytes(given);
    let (left, above) = window.same(bits);
    let (size, trail) = size(left, above, window.carry, rdo);
    #[cfg(any(feature = "unstable-measure", test))]
    let lambda = lambda_of(rdo, texels, weights);
    // An encode's pass smooths nothing.
    #[cfg(not(any(feature = "unstable-measure", test)))]
    let lambda = rdo.lambda;
    let given_as = |before: u64, budget: u64| Chosen {
        bits,
        cost: before as f64 + lambda * f64::from(size),
        size,
        error: before,
        before,
        budget,
        trail: source(trail),
        kind: KEPT,
    };
    // A reserved block, which no encode writes, is left as it is.
    let Some(parsed) = Block::parse(&given) else {
        let before = texels.error(&crate::bc7::reference::texels(&given), weights);
        return given_as(before, before);
    };
    // What the block given decodes to says what a candidate must keep.
    let counted = rdo
        .cap
        .map(|_| counted(texels, weights, rdo.clear_color_ignored));
    let given_held = held(simd, &given, texels, counted.unwrap_or(ALL));
    let caps = rdo.cap.zip(counted).and_then(|(cap, counted)| {
        let limit = cap.max(given_held.furthest);
        (limit < u8::MAX).then(|| limits(limit, counted))
    });
    let target = Target::new(simd, texels, weights, given_held.exact, caps.as_ref());
    let Tables {
        own,
        left,
        above,
        fitted,
        nearest,
    } = tables;
    own.fill(simd, &parsed, bits, &target);
    // The block given is never barred: its error is the table's.
    let before = own.sum(&indices_of(&parsed));
    // Each channel's budget, and their sum, which bounds the whole error:
    // none in an encode's pass, which gives no slack.
    #[cfg(any(feature = "unstable-measure", test))]
    let limits = rdo.slack.map(|slack| -> [u64; 4] {
        core::array::from_fn(|c| {
            let error = u64::from(weights[c]) * given_held.errors[c];
            error.saturating_add((error as f64 * slack) as u64)
        })
    });
    #[cfg(any(feature = "unstable-measure", test))]
    let budget = limits.map_or(u64::MAX, |limits| {
        limits
            .iter()
            .fold(0, |sum: u64, &limit| sum.saturating_add(limit))
    });
    #[cfg(not(any(feature = "unstable-measure", test)))]
    let budget = u64::MAX;
    let budget = guard.map_or(budget, |(growth, floor)| {
        budget.min(
            before
                .saturating_add((before as f64 * growth) as u64)
                .max(floor),
        )
    });
    let mut chosen = given_as(before, budget);

    let search = Search {
        window,
        rdo,
        lambda,
        texels,
        #[cfg(any(feature = "unstable-measure", test))]
        weights,
        #[cfg(any(feature = "unstable-measure", test))]
        limits,
    };
    // The block before, and then the block above, unless it is the same;
    // the head of the block before is kept for the block above where
    // theirs is the same.
    let mut left_made = false;
    if let Some(theirs) = window.left
        && let Some(block) = Block::parse(&theirs.to_le_bytes())
    {
        left.fill(simd, &block, theirs, &target);
        search.neighbour(
            simd,
            (&block, &*left, theirs),
            Source::Left,
            (&*own, &mut *fitted, &mut *nearest),
            &target,
            &mut chosen,
        );
        left_made = true;
    }
    if let Some(theirs) = window.above.filter(|&a| Some(a) != window.left)
        && let Some(block) = Block::parse(&theirs.to_le_bytes())
    {
        let table = if left_made && left.head == theirs & ((1u128 << left.layout.start) - 1) {
            &*left
        } else {
            above.fill(simd, &block, theirs, &target);
            &*above
        };
        search.neighbour(
            simd,
            (&block, table, theirs),
            Source::Above,
            (&*own, &mut *fitted, &mut *nearest),
            &target,
            &mut chosen,
        );
    }
    chosen
}

/// What every search of a block shares.
struct Search<'a> {
    window: &'a Window,
    rdo: &'a Rdo,
    lambda: f64,
    texels: &'a Texels,
    #[cfg(any(feature = "unstable-measure", test))]
    weights: &'a [u32; 4],
    /// Each channel's most error, by its weight, where [`Rdo::slack`] is
    /// set.
    #[cfg(any(feature = "unstable-measure", test))]
    limits: Option<[u64; 4]>,
}

impl Search<'_> {
    /// Whether the candidate `bits` keeps each channel's error within its
    /// budget.
    #[cfg(any(feature = "unstable-measure", test))]
    #[inline(always)]
    fn within<S: Simd>(&self, simd: S, bits: u128) -> bool {
        let Some(limits) = self.limits else {
            return true;
        };
        let errors = held(simd, &bits.to_le_bytes(), self.texels, ALL).errors;
        (0..4).all(|c| u64::from(self.weights[c]) * errors[c] <= limits[c])
    }

    /// Offers `chosen` the candidates made with a neighbour, `source`: its
    /// parsed block, the table of its head and its bits; this block's own
    /// head `own`; and its indices with endpoints fitted to `target`, whose
    /// table is made in `fitted_table`. The nearest indices under each head
    /// are made in `nearest`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn neighbour<S: Simd>(
        &self,
        simd: S,
        (block, table, theirs): (&Block, &Table, u128),
        source: Source,
        (own, fitted_table, nearest): (&Table, &mut Table, &mut Nearest),
        target: &Target<S>,
        chosen: &mut Chosen,
    ) {
        let their = indices_of(block);
        let (head, mine, refitted, whole) = match source {
            Source::Left => (LEFT, OWN_LEFT, REFIT_LEFT, WHOLE_LEFT),
            Source::Above => (ABOVE, OWN_ABOVE, REFIT_ABOVE, WHOLE_ABOVE),
        };
        // Their head, refitted or not, codes this block in their mode: not
        // one that stores no alpha, which decodes every alpha at 255, where
        // any of this block's is under it.
        let headed = self.texels.opaque() || block.mode.alpha_bits() != 0;
        // Their head, and their bytes or this block's indices.
        if headed {
            let found = (&mut *chosen, &mut *nearest);
            self.run(simd, table, (theirs, &their), true, (head, whole), found);
        }
        // This block's head with runs of their bytes, unless the heads are
        // one.
        if own.head != table.head {
            let their_here = own.layout.indices(theirs);
            let theirs = (theirs, &their_here);
            let found = (&mut *chosen, &mut *nearest);
            self.run(simd, own, theirs, false, (mine, whole), found);
        }
        if !headed {
            return;
        }
        // Their indices with endpoints fitted to them: a block whose fields
        // fit its mode.
        let fitted = refit(simd, block, target);
        let fitted_bits = u128::from_le_bytes(fitted.bytes());
        // A head that is theirs or this block's has been searched.
        let keep = (1u128 << table.layout.start) - 1;
        if fitted_bits & keep == theirs & keep || fitted_bits & keep == own.head {
            return;
        }
        fitted_table.fill(simd, &fitted, fitted_bits, target);
        self.run(
            simd,
            fitted_table,
            (theirs, &their),
            false,
            (refitted, whole),
            (chosen, nearest),
        );
    }

    /// Offers `chosen` the candidates of `table`'s head beside `theirs`, a
    /// neighbour's bits and its indices as the table lays them out: the
    /// head at its nearest indices (ties to theirs), and
    /// that with their bytes from a byte to the end, or from the first
    /// byte of indices to a byte. Where `shared` the head is theirs and a
    /// run may start in the head's bytes; otherwise at the first byte
    /// wholly of indices, so the head stays the table's. `kinds` names the
    /// candidates, and theirs whole. The nearest indices are made in
    /// `nearest`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run<S: Simd>(
        &self,
        simd: S,
        table: &Table,
        (theirs, their): (u128, &[u32; 32]),
        shared: bool,
        (kind, whole): (usize, usize),
        (chosen, nearest): (&mut Chosen, &mut Nearest),
    ) {
        let layout = table.layout;
        let from = usize::from(if shared {
            layout.start / 8
        } else {
            layout.start.div_ceil(8)
        });
        if from >= 16 {
            return;
        }
        table.nearest(simd, their, nearest);
        let nearest = &*nearest;
        let least = nearest.error;
        if least >= u64::from(BARRED) || least > chosen.budget || least as f64 >= chosen.cost {
            return;
        }
        let near = nearest.bits;
        // Each index's error at the nearest and as theirs, by the byte it
        // lies in; and of the index across each byte's start, at the
        // nearest, as theirs, and with the nearest's bits below the byte
        // and theirs above, and the other way about.
        let mut byte = [[0u64; 17]; 2];
        let mut cross = [[0u64; 17]; 2];
        let mut mixed = [[0u64; 17]; 2];
        for (j, &inside) in layout.inside.iter().enumerate() {
            let mut rest = inside;
            while rest != 0 {
                let name = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                byte[0][j] += u64::from(nearest.costs[name]);
                byte[1][j] += table.at(name, their[name]);
            }
        }
        for (k, &name) in layout.across.iter().enumerate() {
            if name == NONE {
                continue;
            }
            let name = usize::from(name);
            let low = (1u128 << (8 * k)) - 1;
            cross[0][k] = u64::from(nearest.costs[name]);
            cross[1][k] = table.at(name, their[name]);
            mixed[0][k] = table.of(name, (near & low) | (theirs & !low));
            mixed[1][k] = table.of(name, (theirs & low) | (near & !low));
        }
        // Below a byte at the nearest, and from a byte on as theirs or at
        // the nearest: what runs of bytes add up to.
        let mut below = [0u64; 17];
        for a in 1..=16 {
            below[a] = below[a - 1] + byte[0][a - 1] + cross[0][a - 1];
        }
        let (mut theirs_on, mut near_on) = ([0u64; 17], [0u64; 17]);
        for a in (0..16).rev() {
            theirs_on[a] = theirs_on[a + 1] + byte[1][a] + cross[1][a + 1];
            near_on[a] = near_on[a + 1] + byte[0][a] + cross[0][a + 1];
        }

        // The candidates: the bytes taken from theirs, a bit a byte, and
        // the error.
        let mut take = [0u32; 32];
        let mut errors = [u64::MAX; 32];
        errors[0] = least;
        let mut count = 1;
        // At most 1 + 16 + 15 candidates: the count masked by 31, which
        // changes none, spares a check of each.
        for a in from..16 {
            take[count & 31] = 0xFFFF & !((1 << a) - 1);
            errors[count & 31] = below[a] + theirs_on[a] + mixed[0][a];
            count += 1;
        }
        for c in from + 1..16 {
            take[count & 31] = ((1 << c) - 1) & !((1 << from) - 1);
            let run = theirs_on[from] - theirs_on[c] - cross[1][c];
            errors[count & 31] = below[from] + mixed[0][from] + run + mixed[1][c] + near_on[c];
            count += 1;
        }
        if errors[..count]
            .iter()
            .all(|&e| e as f64 >= chosen.cost || e > chosen.budget)
        {
            return;
        }

        let (near_left, near_above) = self.window.same(near);
        let (their_left, their_above) = self.window.same(theirs);
        for (half, takes) in take.as_chunks::<16>().0.iter().enumerate() {
            if 16 * half >= count {
                break;
            }
            let t = U::from_slice(simd, takes);
            let left = (U::splat(simd, near_left) & !t) | (U::splat(simd, their_left) & t);
            let above = (U::splat(simd, near_above) & !t) | (U::splat(simd, their_above) & t);
            let (size, trail) = sizes(simd, left, above, self.window.carry, self.rdo);
            let (size, trail): ([u32; 16], [u32; 16]) = (size.into(), trail.into());
            for lane in 0..16 {
                let n = 16 * half + lane;
                if n >= count {
                    break;
                }
                if !chosen.takes(errors[n], size[lane], self.lambda) {
                    continue;
                }
                let wide = bytes(takes[lane]);
                let bits = (near & !wide) | (theirs & wide);
                #[cfg(any(feature = "unstable-measure", test))]
                if !self.within(simd, bits) {
                    continue;
                }
                let kind = if bits == theirs { whole } else { kind };
                chosen.take(bits, errors[n], size[lane], self.lambda, trail[lane], kind);
            }
        }
    }
}

/// `block` with its endpoints fitted to `target`'s pixels by least squares
/// under its indices, cut to the bits the mode stores, and its P-bits
/// those that give the least error. A subset with none of the image's
/// pixels keeps its endpoints.
///
/// The least squares' terms are whole sums over the pixels, a pixel a
/// lane, of each pixel's weight of 64, its square, its value and the two's
/// product; the fit is exact as binary fractions, as a pixel at a time
/// gives it ([`refit_ends`] in the tests).
#[cfg_attr(not(debug_assertions), inline(always))]
fn refit<S: Simd>(simd: S, block: &Block, target: &Target<S>) -> Block {
    let m = block.mode.info();
    let mut out = *block;
    let rotation = usize::from(block.rotation & 3);
    let moved = |stored: usize| match rotation {
        0 => stored,
        r if stored == 3 => r - 1,
        r if stored == r - 1 => 3,
        _ => stored,
    };
    let zero = H::splat(simd, 0);
    // Each set's weight of 64 at each pixel.
    let first = weights_of(simd, &block.indices, m.index_bits);
    let second = if m.index_bits2 == 0 {
        first
    } else {
        weights_of(simd, &block.indices2, m.index_bits2)
    };
    // Whether the first set interpolates a stored channel.
    let firsts = |stored: usize| m.index_bits2 == 0 || (stored < 3) != block.index_selector;
    let (a, b) = simd.widen_u8x16(u8x16::from_slice(
        simd,
        bptc::partition(m.subsets, block.partition & 63),
    ));
    let subset_of = simd.combine_u16x8(a, b);
    for subset in 0..usize::from(m.subsets) {
        let members = if m.subsets == 1 {
            target.has
        } else {
            target.has & subset_of.simd_eq(H::splat(simd, subset as u16))
        };
        let n = members.to_bitmask().count_ones();
        if n == 0 {
            continue;
        }
        // The sums of the weights and of their squares, a set at a time.
        let (first_sums, second_sums) = (
            weight_sums(simd, members.select(first, zero)),
            weight_sums(simd, members.select(second, zero)),
        );
        // The two ends of each stored channel, unrounded.
        let mut ends = [[0.0f64; 4]; 2];
        for stored in 0..4 {
            if m.channel_bits(stored) == 0 {
                continue;
            }
            let (w, (sw, sww)) = if firsts(stored) {
                (first, first_sums)
            } else {
                (second, second_sums)
            };
            let x = members.select(target.x[moved(stored)], zero);
            let sx = u32::from(simd.reduce_sum_u16x16(x));
            let swx = sum32(simd, simd.widening_mul_u16x16(w, x));
            // With t a weight over 64: the sums of (1 - t)^2, (1 - t) t,
            // t^2, (1 - t) x and t x, each exact as a binary fraction.
            let [n, w, ww, x, wx] = [n, sw, sww, sx, swx].map(f64::from);
            let aa = (4096.0 * n - 128.0 * w + ww) / 4096.0;
            let ab = (64.0 * w - ww) / 4096.0;
            let bb = ww / 4096.0;
            let ax = (64.0 * x - wx) / 64.0;
            let bx = wx / 64.0;
            let det = aa * bb - ab * ab;
            let (low, high) = if det.abs() < 1e-9 {
                (x / n, x / n)
            } else {
                ((bb * ax - ab * bx) / det, (aa * bx - ab * ax) / det)
            };
            ends[0][stored] = low.clamp(0.0, 255.0);
            ends[1][stored] = high.clamp(0.0, 255.0);
        }
        // Each choice of P-bits, the ends rounded under it; with one, its
        // error is not needed.
        let choices: &[[u8; 2]] = if !m.has_p_bits() {
            &[[0, 0]]
        } else if m.shared_p_bits != 0 {
            &[[0, 0], [1, 1]]
        } else {
            &[[0, 0], [0, 1], [1, 0], [1, 1]]
        };
        let mut best = (u32::MAX, [[0u8; 4]; 2], [0u8; 2]);
        for &p in choices {
            let mut stored = [[0u8; 4]; 2];
            let mut wide = [[255u8; 4]; 2];
            for end in 0..2 {
                for channel in 0..4 {
                    let width = m.channel_bits(channel);
                    if width == 0 {
                        continue;
                    }
                    let p = m.has_p_bits().then_some(p[end]);
                    let (s, w) = round(ends[end][channel], width, p);
                    stored[end][channel] = s;
                    wide[end][channel] = w;
                }
            }
            if choices.len() == 1 {
                best = (0, stored, p);
                break;
            }
            // A channel the mode stores none of decodes alike under every
            // choice, and is left out.
            let mut sum = (u32x8::splat(simd, 0), u32x8::splat(simd, 0));
            for stored_channel in (0..4).filter(|&c| m.channel_bits(c) != 0) {
                let w = if firsts(stored_channel) {
                    first
                } else {
                    second
                };
                let (lo, hi) = (
                    H::splat(simd, u16::from(wide[0][stored_channel])),
                    H::splat(simd, u16::from(wide[1][stored_channel])),
                );
                let value = (lo * (H::splat(simd, 64) - w) + hi * w + H::splat(simd, 32)) >> 6;
                let channel = moved(stored_channel);
                let x = target.x[channel];
                let d = members.select(simd.max_u16x16(x, value) - simd.min_u16x16(x, value), zero);
                let (a, b) = if target.unit {
                    simd.widen_u16x16(d * d)
                } else {
                    simd.widening_mul_u16x16(d * d, target.w[channel])
                };
                sum = (sum.0 + a, sum.1 + b);
            }
            let error = sum32(simd, sum);
            if error < best.0 {
                best = (error, stored, p);
            }
        }
        for end in 0..2 {
            for channel in 0..4 {
                if m.channel_bits(channel) != 0 {
                    out.endpoints[subset][end][channel] = best.1[end][channel];
                }
            }
        }
        if m.has_p_bits() {
            out.p_bits[subset] = best.2;
        }
    }
    out
}

/// The weight of 64 of each pixel's index in `indices`, of `bits` bits,
/// for [`refit`]. This and the two below are functions, not closures,
/// which would be built without their caller's instruction set.
#[cfg_attr(not(debug_assertions), inline(always))]
fn weights_of<S: Simd>(simd: S, indices: &[u8; 16], bits: u8) -> H<S> {
    // A row of sixteen, where a copy of the width's own weights would be a
    // copy of a length known only as the code runs.
    let by_index = match bits {
        2 => &WEIGHTS_BY_INDEX[0],
        3 => &WEIGHTS_BY_INDEX[1],
        _ => &WEIGHTS_BY_INDEX[2],
    };
    let picked = simd.swizzle_dyn_u8x16(
        u8x16::from_slice(simd, by_index),
        u8x16::from_slice(simd, indices),
    );
    let (a, b) = simd.widen_u8x16(picked);
    simd.combine_u16x8(a, b)
}

/// The weights of indices of 2, 3 and 4 bits
/// ([`bptc::weights`]), each row filled with 0 to sixteen.
static WEIGHTS_BY_INDEX: [[u8; 16]; 3] = {
    let mut all = [[0; 16]; 3];
    let mut bits = 2;
    while bits <= 4 {
        let weights = bptc::weights(bits as u8);
        let mut index = 0;
        while index < weights.len() {
            all[bits - 2][index] = weights[index];
            index += 1;
        }
        bits += 1;
    }
    all
};

/// The sum of the lanes of two halves.
#[cfg_attr(not(debug_assertions), inline(always))]
fn sum32<S: Simd>(simd: S, (p, q): (u32x8<S>, u32x8<S>)) -> u32 {
    simd.reduce_sum_u32x8(p) + simd.reduce_sum_u32x8(q)
}

/// The sums of the weights `w` and of their squares.
#[cfg_attr(not(debug_assertions), inline(always))]
fn weight_sums<S: Simd>(simd: S, w: H<S>) -> (u32, u32) {
    (
        u32::from(simd.reduce_sum_u16x16(w)),
        sum32(simd, simd.widen_u16x16(w * w)),
    )
}

/// `block` with its endpoints fitted to `texels` by least squares under
/// its indices, cut to the bits the mode stores, and its P-bits those that
/// give the least error, a pixel at a time: what [`refit`] is held to.
#[cfg(test)]
fn refit_ends(block: &Block, texels: &Texels, weights: &[u32; 4]) -> Block {
    let m = block.mode.info();
    let mut out = *block;
    let rotation = usize::from(block.rotation & 3);
    let moved = |stored: usize| match rotation {
        0 => stored,
        r if stored == 3 => r - 1,
        r if stored == r - 1 => 3,
        _ => stored,
    };
    // The indices that interpolate each stored channel, and their width.
    let set = |stored: usize| -> (&[u8; 16], u8) {
        if m.index_bits2 == 0 || (stored < 3) != block.index_selector {
            (&block.indices, m.index_bits)
        } else {
            (&block.indices2, m.index_bits2)
        }
    };
    // For each subset and stored channel, sums over the pixels the image
    // has of 1, each pixel's weight of 64, its square, the pixel and the
    // two's product: the least squares' terms times 4096 or 64, whole.
    let subset_of = bptc::partition(m.subsets, block.partition & 63);
    let mut sums = [[[0u32; 5]; 4]; 3];
    let mut members = [0u16; 3];
    for p in (0..16).filter(|&p| texels.has(p)) {
        let subset = usize::from(subset_of[p]);
        members[subset] |= 1 << p;
        for (stored, sums) in sums[subset].iter_mut().enumerate() {
            let (indices, bits) = set(stored);
            let w = u32::from(bptc::weights(bits)[usize::from(indices[p])]);
            let x = u32::from(texels.rgba[p][moved(stored)]);
            for (sum, term) in sums.iter_mut().zip([1, w, w * w, x, w * x]) {
                *sum += term;
            }
        }
    }
    for subset in 0..usize::from(m.subsets) {
        let members = members[subset];
        if members == 0 {
            continue;
        }
        // The two ends of each stored channel, unrounded.
        let mut ends = [[0.0f64; 4]; 2];
        for stored in 0..4 {
            if m.channel_bits(stored) == 0 {
                continue;
            }
            // With t a weight over 64: the sums of (1 - t)^2, (1 - t) t,
            // t^2, (1 - t) x and t x, each exact as a binary fraction.
            let [n, w, ww, x, wx] = sums[subset][stored].map(f64::from);
            let aa = (4096.0 * n - 128.0 * w + ww) / 4096.0;
            let ab = (64.0 * w - ww) / 4096.0;
            let bb = ww / 4096.0;
            let ax = (64.0 * x - wx) / 64.0;
            let bx = wx / 64.0;
            let det = aa * bb - ab * ab;
            let (low, high) = if det.abs() < 1e-9 {
                (x / n, x / n)
            } else {
                ((bb * ax - ab * bx) / det, (aa * bx - ab * ax) / det)
            };
            ends[0][stored] = low.clamp(0.0, 255.0);
            ends[1][stored] = high.clamp(0.0, 255.0);
        }
        // Each choice of P-bits, the ends rounded under it.
        let choices: &[[u8; 2]] = if !m.has_p_bits() {
            &[[0, 0]]
        } else if m.shared_p_bits != 0 {
            &[[0, 0], [1, 1]]
        } else {
            &[[0, 0], [0, 1], [1, 0], [1, 1]]
        };
        let mut best = (u64::MAX, [[0u8; 4]; 2], [0u8; 2]);
        for &p in choices {
            let mut stored = [[0u8; 4]; 2];
            let mut wide = [[255u8; 4]; 2];
            for end in 0..2 {
                for channel in 0..4 {
                    let width = m.channel_bits(channel);
                    if width == 0 {
                        continue;
                    }
                    let p = m.has_p_bits().then_some(p[end]);
                    let (s, w) = round(ends[end][channel], width, p);
                    stored[end][channel] = s;
                    wide[end][channel] = w;
                }
            }
            // With one choice, its error is not needed.
            let mut error = 0u64;
            for pixel in (0..16).filter(|&p| choices.len() > 1 && members >> p & 1 != 0) {
                for stored_channel in 0..4 {
                    let (indices, bits) = set(stored_channel);
                    let w = u32::from(bptc::weights(bits)[usize::from(indices[pixel])]);
                    let (lo, hi) = (
                        u32::from(wide[0][stored_channel]),
                        u32::from(wide[1][stored_channel]),
                    );
                    let value = (((64 - w) * lo + w * hi + 32) >> 6) as u8;
                    let channel = moved(stored_channel);
                    let d = u64::from(texels.rgba[pixel][channel].abs_diff(value));
                    error += u64::from(weights[channel]) * d * d;
                }
            }
            if error < best.0 {
                best = (error, stored, p);
            }
        }
        for end in 0..2 {
            for channel in 0..4 {
                if m.channel_bits(channel) != 0 {
                    out.endpoints[subset][end][channel] = best.1[end][channel];
                }
            }
        }
        if m.has_p_bits() {
            out.p_bits[subset] = best.2;
        }
    }
    out
}

/// The stored value of `width` bits, over the P-bit `p` where the mode has
/// one, that widens nearest `value`, and what it widens to.
fn round(value: f64, width: u8, p: Option<u8>) -> (u8, u8) {
    let widen = |s: u8| {
        let (code, precision) = match p {
            Some(p) => (u32::from(s) << 1 | u32::from(p), width + 1),
            None => (u32::from(s), width),
        };
        scalar::widen(code, precision) as u8
    };
    let most = (1u16 << width) - 1;
    // Rounded half up: the value is never negative.
    let guess = (value / 255.0 * f64::from(most) + 0.5) as u16;
    let mut best = (u8::MAX, 0u8, f64::MAX);
    for s in guess.saturating_sub(1)..=(guess + 1).min(most) {
        let wide = widen(s as u8);
        let distance = (f64::from(wide) - value).abs();
        if distance < best.2 {
            best = (s as u8, wide, distance);
        }
    }
    (best.0, best.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bc7::encode::{Effort, Encoder, Settings};

    /// An image of soft gradients and noise, with an alpha of 0 and 255
    /// in parts.
    fn image(width: usize, height: usize) -> std::vec::Vec<u8> {
        let mut seed = 0x2545_F491_u32;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 9) as u8
        };
        let mut out = std::vec::Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let alpha = match (x / 8 + y / 8) % 3 {
                    0 => 255,
                    1 => 0,
                    _ => (x * 7 + y) as u8,
                };
                out.extend([
                    (x * 3) as u8 + noise(),
                    (y * 2) as u8 + noise(),
                    ((x + y) * 2) as u8,
                    alpha,
                ]);
            }
        }
        out
    }

    fn encoded(pixels: &Pixels<'_>, effort: Effort) -> std::vec::Vec<[u8; 16]> {
        let count = (pixels.width as usize).div_ceil(4) * (pixels.height as usize).div_ceil(4);
        let mut blocks = std::vec![0u8; 16 * count];
        let encoder = Encoder::new(Settings::new(effort));
        encoder.encode(*pixels, &mut blocks).unwrap();
        blocks.as_chunks::<16>().0.to_vec()
    }

    #[test]
    fn the_tally_is_the_blocks_error() {
        let (width, height) = (37, 30);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let weights = [1; 4];
        for lambda in [0.0, 20.0, 400.0] {
            let mut blocks = encoded(&pixels, Effort::Fast);
            let given = blocks.clone();
            let rdo = Rdo {
                cap: Some(24),
                ..Rdo::new(lambda)
            };
            let level = crate::decode::best();
            let tally = rewrite(level, &pixels, &mut blocks, &Weigh::weights(weights), &rdo);
            let across = width.div_ceil(4);
            let (mut before, mut after) = (0, 0);
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let (old, new) = (
                    crate::bc7::reference::texels(old),
                    crate::bc7::reference::texels(new),
                );
                before += texels.error(&old, &weights);
                after += texels.error(&new, &weights);
                // Alpha decoded exactly stays so, and no channel goes past
                // the cap or the block's own furthest.
                for pixel in (0..16).filter(|&p| texels.has(p)) {
                    let source = texels.rgba[pixel];
                    if matches!(source[3], 0 | 255) && old[pixel][3] == source[3] {
                        assert_eq!(new[pixel][3], source[3], "block {n} pixel {pixel}");
                    }
                }
                let furthest = |d: &[[u8; 4]; 16]| {
                    (0..16)
                        .filter(|&p| texels.has(p))
                        .flat_map(|p| (0..4).map(move |c| texels.rgba[p][c].abs_diff(d[p][c])))
                        .max()
                        .unwrap_or(0)
                };
                assert!(furthest(&new) <= furthest(&old).max(24), "block {n}");
            }
            assert_eq!((tally.error_before, tally.error_after), (before, after));
            assert_eq!(tally.kinds.iter().sum::<u64>(), tally.blocks);
            if lambda > 0.0 {
                assert!(tally.kinds[KEPT] < tally.blocks, "some blocks change");
            } else {
                assert!(after <= before, "no lambda, no more error");
            }
        }
    }

    #[test]
    fn no_channel_passes_its_slack() {
        let (width, height) = (41, 26);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        for (weights, slack) in [([1; 4], 0.0), ([3, 5, 1, 0], 0.0), ([1; 4], 0.5)] {
            let mut blocks = encoded(&pixels, Effort::Fastest);
            let given = blocks.clone();
            let rdo = Rdo {
                slack: Some(slack),
                ..Rdo::new(1e6)
            };
            let tally = rewrite(
                crate::decode::best(),
                &pixels,
                &mut blocks,
                &Weigh::weights(weights),
                &rdo,
            );
            assert!(tally.kinds[KEPT] < tally.blocks, "some blocks change");
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let (old, new) = (
                    crate::bc7::reference::texels(old),
                    crate::bc7::reference::texels(new),
                );
                for c in 0..4 {
                    let error = |d: &[[u8; 4]; 16]| {
                        let sum: u64 = (0..16)
                            .filter(|&p| texels.has(p))
                            .map(|p| u64::from(texels.rgba[p][c].abs_diff(d[p][c])).pow(2))
                            .sum();
                        u64::from(weights[c]) * sum
                    };
                    let most = error(&old) + (error(&old) as f64 * slack) as u64;
                    assert!(error(&new) <= most, "block {n} channel {c}");
                }
            }
        }
    }

    #[test]
    fn no_block_passes_its_guard() {
        let (width, height) = (38, 29);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let weights = [2, 1, 1, 3];
        let guards = [
            Guard {
                growth: 0.5,
                floor: 40,
                mean: 0.0,
            },
            Guard {
                growth: 1.0,
                floor: 0,
                mean: 0.25,
            },
        ];
        for (guard, mean_of) in [
            (guards[0], MeanOf::Image),
            (guards[1], MeanOf::Image),
            (guards[1], MeanOf::Row),
            (guards[1], MeanOf::Rows),
        ] {
            let mut blocks = encoded(&pixels, Effort::Fast);
            let given = blocks.clone();
            let rdo = Rdo {
                guard: Some(guard),
                mean_of,
                ..Rdo::new(1e6)
            };
            let tally = rewrite(
                crate::decode::best(),
                &pixels,
                &mut blocks,
                &Weigh::weights(weights),
                &rdo,
            );
            assert!(tally.kinds[KEPT] < tally.blocks, "some blocks change");
            let error = |n: usize, block: &[u8; 16]| {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                texels.error(&crate::bc7::reference::texels(block), &weights)
            };
            // The mean each row reads, of the blocks given.
            let rows = given.len() / across;
            let row = |y: usize| -> u64 {
                (across * y..across * (y + 1))
                    .map(|n| error(n, &given[n]))
                    .sum()
            };
            let means: std::vec::Vec<f64> = (0..rows)
                .map(|y| match mean_of {
                    MeanOf::Image => tally.error_before as f64 / given.len() as f64,
                    MeanOf::Row => row(y) as f64 / across as f64,
                    MeanOf::Rows => {
                        (0..=y).map(row).sum::<u64>() as f64 / (across * (y + 1)) as f64
                    }
                })
                .collect();
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let floor = guard.floor.max((means[n / across] * guard.mean) as u64);
                let before = error(n, old);
                let most = (before + (before as f64 * guard.growth) as u64).max(floor);
                assert!(error(n, new) <= most, "{mean_of:?} block {n}");
            }
        }
    }

    #[test]
    fn the_cap_holds_only_what_a_threshold_counts() {
        // Green weighs nothing, and the colour of clear pixels is left out:
        // neither is held, and every other byte keeps a block within the
        // cap or no further past it.
        let (width, height) = (37, 26);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let weights = [2, 0, 1, 1];
        for clear_color_ignored in [false, true] {
            let mut blocks = encoded(&pixels, Effort::Fast);
            let given = blocks.clone();
            let rdo = Rdo {
                cap: Some(10),
                clear_color_ignored,
                ..Rdo::new(1e6)
            };
            let level = crate::decode::best();
            let tally = rewrite(level, &pixels, &mut blocks, &Weigh::weights(weights), &rdo);
            assert!(tally.kinds[KEPT] < tally.blocks, "some blocks change");
            let mut past = 0;
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let held = counted(&texels, &weights, clear_color_ignored);
                let (old, new) = (
                    crate::bc7::reference::texels(old),
                    crate::bc7::reference::texels(new),
                );
                let furthest = |d: &[[u8; 4]; 16], mask: u64| {
                    (0..16)
                        .filter(|&p| texels.has(p))
                        .flat_map(|p| (0..4).map(move |c| (p, c)))
                        .filter(|&(p, c)| mask >> (4 * p + c) & 1 != 0)
                        .map(|(p, c)| texels.rgba[p][c].abs_diff(d[p][c]))
                        .max()
                        .unwrap_or(0)
                };
                assert!(
                    furthest(&new, held) <= furthest(&old, held).max(10),
                    "block {n}"
                );
                past +=
                    u32::from(furthest(&new, ALL & !held) > furthest(&old, ALL & !held).max(10));
            }
            assert!(past > 0, "bytes the cap leaves out go past it");
        }
    }

    #[test]
    fn weights_alike_in_finer_units_choose_as_the_uniform_metric() {
        // Every weight 32 in 32nds of the unit: the lambda, the floor and
        // the errors all count 32 times as much, and the same blocks win.
        let (width, height) = (33, 21);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let finer = Weigh {
            weights: [32; 4],
            opaque: [32; 4],
            shift: 5,
            factor: 1,
        };
        let rdo = Rdo {
            guard: Some(Guard {
                growth: 1.0,
                floor: 4,
                mean: 1.0,
            }),
            ..Rdo::new(0.25)
        };
        let level = crate::decode::best();
        let mut uniform = encoded(&pixels, Effort::Fast);
        let mut fine = uniform.clone();
        let a = rewrite(level, &pixels, &mut uniform, &Weigh::weights([1; 4]), &rdo);
        let b = rewrite(level, &pixels, &mut fine, &finer, &rdo);
        assert_eq!(uniform, fine);
        assert_eq!(a.kinds, b.kinds);
        assert_eq!(32 * a.error_after, b.error_after);
    }

    #[test]
    fn opaque_blocks_count_by_their_own_weights() {
        // Under the perceptual metric an opaque block's error is counted
        // by its colours' weights, any other block's by 32 a channel.
        let (width, height) = (40, 24);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        for effort in [
            Effort::Fastest,
            Effort::Faster,
            Effort::Fast,
            Effort::Default,
        ] {
            let weigh = Weigh::perceptual(effort);
            let mut blocks = encoded(&pixels, effort);
            let given = blocks.clone();
            let level = crate::decode::best();
            let tally = rewrite(level, &pixels, &mut blocks, &weigh, &Rdo::new(0.25));
            let (mut before, mut after, mut opaque) = (0, 0, 0);
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let weights = weigh.at(texels.opaque()).weights;
                opaque += u32::from(texels.opaque());
                before += texels.error(&crate::bc7::reference::texels(old), &weights);
                after += texels.error(&crate::bc7::reference::texels(new), &weights);
            }
            assert!(
                opaque > 0 && opaque < tally.blocks as u32,
                "both kinds of block"
            );
            assert_eq!(
                (tally.error_before, tally.error_after),
                (before, after),
                "{effort:?}"
            );
        }
    }

    #[test]
    fn every_level_writes_the_same_blocks() {
        let (width, height) = (45, 22);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        for effort in [Effort::Fastest, Effort::Fast] {
            for rdo in [
                Rdo::new(2.0),
                Rdo {
                    min_match: 3,
                    cap: Some(12),
                    slack: Some(0.5),
                    ..Rdo::new(50.0)
                },
                Rdo {
                    guard: Some(Guard {
                        growth: 1.0,
                        floor: 4,
                        mean: 1.0,
                    }),
                    ..Rdo::new(8.0)
                },
                Rdo {
                    guard: Some(Guard {
                        growth: 1.0,
                        floor: 4,
                        mean: 1.0,
                    }),
                    afresh: true,
                    mean_of: MeanOf::Rows,
                    ..Rdo::new(8.0)
                },
            ] {
                let mut first: Option<std::vec::Vec<[u8; 16]>> = None;
                for level in crate::decode::every_level() {
                    let mut blocks = encoded(&pixels, effort);
                    rewrite(
                        level,
                        &pixels,
                        &mut blocks,
                        &Weigh::weights([1, 2, 3, 1]),
                        &rdo,
                    );
                    match &first {
                        None => first = Some(blocks),
                        Some(first) => assert_eq!(first, &blocks, "{level:?}"),
                    }
                }
            }
        }
    }

    /// The rewrite fits in half the stack of a Windows program's main
    /// thread at every level, unoptimised too, where each function has a
    /// frame of its own; at the fallback level, twice that, as the
    /// efforts' vector code does.
    #[test]
    fn a_rewrite_fits_half_a_main_threads_stack() {
        const HALF_MAIN_STACK: usize = 512 * 1024;
        let (width, height) = (21, 13);
        let data = image(width, height);
        for level in crate::decode::every_level() {
            let fallback = matches!(level, fearless_simd::Level::Fallback(_));
            let data = &data;
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .stack_size(HALF_MAIN_STACK * if fallback { 2 } else { 1 })
                    .spawn_scoped(scope, move || {
                        let pixels = Pixels::rgba8(data, width as u32, height as u32, 4 * width);
                        let mut blocks = encoded(&pixels, Effort::Fast);
                        rewrite(
                            level,
                            &pixels,
                            &mut blocks,
                            &Weigh::weights([1; 4]),
                            &Rdo::new(5.0),
                        );
                    })
                    .expect("a thread starts")
                    .join()
                    .expect("the rewrite fits the stack");
            });
        }
    }

    #[test]
    fn a_row_afresh_takes_nothing_from_the_row_before() {
        // An image a block wide: every block is the first of its row, so
        // afresh none is made from the block before it, and without that
        // some are, as the block before is the block above.
        let (width, height) = (4, 64);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let left = [LEFT, OWN_LEFT, REFIT_LEFT, WHOLE_LEFT];
        for afresh in [false, true] {
            let mut blocks = encoded(&pixels, Effort::Fast);
            let rdo = Rdo {
                afresh,
                ..Rdo::new(1e6)
            };
            let level = crate::decode::best();
            let tally = rewrite(level, &pixels, &mut blocks, &Weigh::weights([1; 4]), &rdo);
            let from_left: u64 = left.iter().map(|&kind| tally.kinds[kind]).sum();
            assert_eq!(from_left == 0, afresh, "{tally:?}");
            assert!(tally.kinds[KEPT] < tally.blocks);
        }
    }

    #[test]
    fn a_row_made_exact_is_left_as_it_is() {
        // Blocks of one colour, every other one with a pixel a code value
        // off, which the encode makes exact: at a lambda that prices a
        // byte above any error the second would be a neighbour's, but not
        // in a row all exact. A block of noise lets the pass at its row.
        let (width, height) = (16, 8);
        let mut data = std::vec![0u8; 4 * width * height];
        for y in 0..height {
            for x in 0..width {
                let block = x / 4 + y / 4 * 4;
                let off = u8::from(block % 2 == 1 && x % 4 == 1 && y % 4 == 2);
                data[4 * (y * width + x)..][..4].copy_from_slice(&[120 + off, 64, 200, 255]);
            }
        }
        let level = crate::decode::best();
        let weigh = Weigh::weights([1; 4]);
        for noisy in [false, true] {
            if noisy {
                for y in 4..8 {
                    for x in 12..16 {
                        let v = (x * 37 + y * 91) as u8;
                        data[4 * (y * width + x)..][..3].copy_from_slice(&[
                            v,
                            v ^ 0x5A,
                            v.wrapping_mul(3),
                        ]);
                    }
                }
            }
            let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
            let given = encoded(&pixels, Effort::Fast);
            let mut blocks = given.clone();
            let tally = rewrite(level, &pixels, &mut blocks, &weigh, &Rdo::new(1e9));
            assert_eq!(tally.error_before == 0, !noisy, "{tally:?}");
            // The first row is exact either way; the second, with the
            // block of noise, is not.
            assert_eq!(blocks[..4], given[..4]);
            assert_eq!(blocks[4..] == given[4..], !noisy, "{tally:?}");
            // Its blocks of one colour stay as given all the same.
            assert_eq!([blocks[4], blocks[6]], [given[4], given[6]]);
        }
    }

    #[test]
    fn a_block_beside_its_twin_repeats_it() {
        // Two blocks of nearly the same pixels side by side: at a lambda
        // that prices a byte above any error, the second is written as the
        // first's bytes.
        let mut data = std::vec![0u8; 8 * 4 * 4];
        for y in 0..4 {
            for x in 0..8 {
                let near = 6 * u8::from(x >= 4 && (x + y) % 3 == 0);
                let px = [(x % 4 * 40) as u8 + near, (y * 50) as u8, 90 - near, 255];
                data[(y * 8 + x) * 4..][..4].copy_from_slice(&px);
            }
        }
        let pixels = Pixels::rgba8(&data, 8, 4, 32);
        let mut blocks = encoded(&pixels, Effort::Fast);
        assert_ne!(blocks[0], blocks[1]);
        let level = crate::decode::best();
        rewrite(
            level,
            &pixels,
            &mut blocks,
            &Weigh::weights([1; 4]),
            &Rdo::new(1e9),
        );
        assert_eq!(blocks[0], blocks[1]);
    }

    /// The table a pixel and an index at a time, as the decoder works.
    fn reference(
        block: &Block,
        texels: &Texels,
        weights: &[u32; 4],
        exact: u16,
        limit: u8,
    ) -> [[[u32; 16]; 16]; 2] {
        let m = block.mode.info();
        let mut cost = [[[0; 16]; 16]; 2];
        let rotation = usize::from(block.rotation & 3);
        let moved = |stored: usize| match rotation {
            0 => stored,
            r if stored == 3 => r - 1,
            r if stored == r - 1 => 3,
            _ => stored,
        };
        let (color_set, alpha_set) = if m.index_bits2 == 0 {
            (0, 0)
        } else if block.index_selector {
            (1, 0)
        } else {
            (0, 1)
        };
        for pixel in (0..16).filter(|&p| texels.has(p)) {
            let source = texels.rgba[pixel];
            let subset = block.subset(pixel);
            let (low, high) = (block.endpoint(subset, 0), block.endpoint(subset, 1));
            for (set, bits) in [(0, m.index_bits), (1, m.index_bits2)] {
                if bits == 0 {
                    continue;
                }
                for (index, &w) in bptc::weights(bits).iter().enumerate() {
                    let w = u32::from(w);
                    let (mut error, mut barred) = (0, false);
                    for stored in 0..4 {
                        let ours = if stored < 3 { color_set } else { alpha_set };
                        if ours != set {
                            continue;
                        }
                        let (lo, hi) = (u32::from(low[stored]), u32::from(high[stored]));
                        let value = (((64 - w) * lo + w * hi + 32) >> 6) as u8;
                        let channel = moved(stored);
                        let d = source[channel].abs_diff(value);
                        barred |= d > limit || channel == 3 && exact >> pixel & 1 != 0 && d != 0;
                        error += weights[channel] * u32::from(d) * u32::from(d);
                    }
                    cost[set][index][pixel] = error | if barred { BARRED } else { 0 };
                }
            }
        }
        cost
    }

    #[test]
    fn tables_in_lanes_are_a_pixel_at_a_times() {
        let (width, height) = (24, 16);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width / 4;
        for level in crate::decode::every_level() {
            fearless_simd::dispatch!(level, simd => {
                for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
                    for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                        let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                        let block = Block::parse(given).unwrap();
                        let weights = [3, 1, 2, 5];
                        let (exact, limit) = ((n as u16).wrapping_mul(0x9E37), [255, 9][n % 2]);
                        let all = (limit < u8::MAX).then_some([[limit; 16]; 4]);
                        let target = Target::new(simd, &texels, &weights, exact, all.as_ref());
                        let table = Table::new(simd, &block, u128::from_le_bytes(*given), &target);
                        let want = reference(&block, &texels, &weights, exact, limit);
                        assert_eq!(table.cost, want, "{level:?} {effort:?} block {n}");
                    }
                }
            });
        }
    }

    #[test]
    fn a_tables_error_is_the_decoders() {
        // Every block of an encode, its indices replaced by noise: the
        // table of its head gives the error a decode does.
        let (width, height) = (24, 16);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let across = width / 4;
        let level = crate::decode::best();
        fearless_simd::dispatch!(level, simd => {
            for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
                for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                    let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                    let block = Block::parse(given).unwrap();
                    let bits = u128::from_le_bytes(*given);
                    let target = Target::new(simd, &texels, &[1, 2, 3, 4], 0, None);
                    let table = Table::new(simd, &block, bits, &target);
                    for _ in 0..8 {
                        let tail = u128::from(noise()) << 64 | u128::from(noise());
                        let candidate = table.head | (tail & !0u128 << table.layout.start);
                        let decoded = crate::bc7::reference::texels(&candidate.to_le_bytes());
                        let error = texels.error(&decoded, &[1, 2, 3, 4]);
                        assert_eq!(table.error(candidate), error, "{effort:?} block {n}");
                    }
                }
            }
        });
    }

    #[test]
    fn a_table_filled_again_reads_as_a_new_one() {
        // Every block of three encodes, one after another into one table
        // and one set of nearest indices, as the pass fills them: each
        // candidate's error and the nearest indices are a new table's,
        // whatever block came before, of one set of indices or two.
        let (width, height) = (24, 16);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let mut seed = 0x0123_4567_89AB_CDEF_u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let across = width / 4;
        for level in crate::decode::every_level() {
            fearless_simd::dispatch!(level, simd => {
                let (mut table, mut nearest) = (Table::empty(), Nearest::empty());
                for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
                    for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                        let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                        let block = Block::parse(given).unwrap();
                        let bits = u128::from_le_bytes(*given);
                        let target = Target::new(simd, &texels, &[2, 1, 3, 1], 0, None);
                        let new = Table::new(simd, &block, bits, &target);
                        table.fill(simd, &block, bits, &target);
                        let own = indices_of(&block);
                        assert_eq!(table.sum(&own), new.sum(&own), "{level:?} {effort:?} block {n}");
                        for _ in 0..8 {
                            let tail = u128::from(noise()) << 64 | u128::from(noise());
                            let candidate = new.head | (tail & !0u128 << new.layout.start);
                            assert_eq!(table.error(candidate), new.error(candidate), "block {n}");
                        }
                        let mut fresh = Nearest::empty();
                        new.nearest(simd, &own, &mut fresh);
                        table.nearest(simd, &own, &mut nearest);
                        assert_eq!((nearest.bits, nearest.error), (fresh.bits, fresh.error), "block {n}");
                    }
                }
            });
        }
    }

    #[test]
    fn layouts_read_indices_as_the_parser_does() {
        let (width, height) = (24, 16);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let mut seed = 0x5851_F42D_4C95_7F2D_u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
            for given in encoded(&pixels, effort) {
                let bits = u128::from_le_bytes(given);
                let layout = Layout::of(&Block::parse(&given).unwrap());
                // Any bits after the head are some block's indices.
                for _ in 0..8 {
                    let tail = u128::from(noise()) << 64 | u128::from(noise());
                    let keep = (1u128 << layout.start) - 1;
                    let other = (bits & keep) | (tail & !keep);
                    let block = Block::parse(&other.to_le_bytes()).unwrap();
                    assert_eq!(layout.indices(other), indices_of(&block));
                }
            }
        }
    }

    #[test]
    fn held_is_the_decoders() {
        // Blocks of encodes, at the image's edges too, and blocks of noise.
        let (width, height) = (27, 18);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for level in crate::decode::every_level() {
            fearless_simd::dispatch!(level, simd => {
                for effort in [Effort::Fastest, Effort::Fast] {
                    for (n, given) in encoded(&pixels, effort).iter().enumerate() {
                        let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                        let mut noisy = (u128::from(noise()) << 64 | u128::from(noise())).to_le_bytes();
                        noisy[0] |= 1 << (n % 8);
                        // Every byte, and those a cap holds with a channel
                        // of no weight and clear colour left out.
                        let some = counted(&texels, &[1, 0, 2, 1], true);
                        for bytes in [*given, noisy] {
                            for mask in [ALL, some] {
                                let decoded = crate::bc7::reference::texels(&bytes);
                                let (mut exact, mut furthest, mut errors) = (0u16, 0u8, [0u64; 4]);
                                for p in (0..16).filter(|&p| texels.has(p)) {
                                    let (source, out) = (texels.rgba[p], decoded[p]);
                                    if matches!(source[3], 0 | 255) && out[3] == source[3] {
                                        exact |= 1 << p;
                                    }
                                    for c in 0..4 {
                                        let d = source[c].abs_diff(out[c]);
                                        if mask >> (4 * p + c) & 1 != 0 {
                                            furthest = furthest.max(d);
                                        }
                                        errors[c] += u64::from(d) * u64::from(d);
                                    }
                                }
                                let expected = Held { exact, furthest, errors };
                                assert_eq!(held(simd, &bytes, &texels, mask), expected, "{level:?} {n}");
                            }
                        }
                    }
                }
            });
        }
    }

    /// At every level, for runs of any length a byte can give and bits up
    /// to [`MOST_BITS`], where a run longer than a block or a shift past a
    /// lane's width could let the lanes and the scalar code part.
    #[test]
    fn sizes_in_lanes_are_size() {
        let mut seed = 0x0123_4567_89AB_CDEF_u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let prices = [
            (16, 8),
            (MOST_BITS, MOST_BITS),
            (MOST_BITS, 1),
            (1, MOST_BITS),
        ];
        for level in crate::decode::every_level() {
            for min_match in (0..=17).chain([31, 32, 33, 64, 200, u8::MAX]) {
                for (match_bits, literal_bits) in prices {
                    let rdo = Rdo {
                        match_bits,
                        literal_bits,
                        min_match,
                        ..Rdo::new(1.0)
                    };
                    fearless_simd::dispatch!(level, simd => {
                        for carry in [None, Some(Source::Left), Some(Source::Above)] {
                            for _ in 0..16 {
                                // Runs are likelier than noise gives them.
                                let masks: [[u32; 16]; 2] = core::array::from_fn(|_| {
                                    core::array::from_fn(|_| {
                                        let (a, b) = (noise(), noise());
                                        ((a | b | (a >> 16)) & 0xFFFF) as u32
                                    })
                                });
                                let (bits, trails) = sizes(
                                    simd,
                                    U::from_slice(simd, &masks[0]),
                                    U::from_slice(simd, &masks[1]),
                                    carry,
                                    &rdo,
                                );
                                let (bits, trails): ([u32; 16], [u32; 16]) =
                                    (bits.into(), trails.into());
                                for lane in 0..16 {
                                    let want = size(masks[0][lane], masks[1][lane], carry, &rdo);
                                    assert_eq!(
                                        (bits[lane], trails[lane]),
                                        want,
                                        "{level:?} {rdo:?}"
                                    );
                                }
                            }
                        }
                    });
                }
            }
        }
    }

    #[test]
    fn size_counts_runs() {
        let rdo = Rdo::new(1.0);
        // Nothing repeated: sixteen bytes.
        assert_eq!(size(0, 0, None, &rdo), (128, 0));
        // The block before whole: one run, to the end.
        assert_eq!(size(0xFFFF, 0, None, &rdo), (16, 1));
        // That going on from the block before's run costs nothing.
        assert_eq!(size(0xFFFF, 0, Some(Source::Left), &rdo), (0, 1));
        // Three bytes are short of a run but for going on from one.
        assert_eq!(size(0b111, 0, None, &rdo), (128, 0));
        assert_eq!(size(0b111, 0, Some(Source::Left), &rdo), (13 * 8, 0));
        // Runs from both neighbours that touch are one stretch.
        assert_eq!(size(0x00FF, 0xFF00, None, &rdo), (16, 2));
    }

    #[test]
    fn refits_in_lanes_are_a_pixel_at_a_times() {
        let (width, height) = (26, 17);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let across = width.div_ceil(4);
        for level in crate::decode::every_level() {
            fearless_simd::dispatch!(level, simd => {
                for (effort, weights) in [(Effort::Fastest, [1; 4]), (Effort::Fast, [3, 1, 2, 5]), (Effort::Default, [1; 4])] {
                    let blocks = encoded(&pixels, effort);
                    for n in 0..blocks.len() {
                        // A neighbour's fields, fitted to this block's pixels.
                        let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                        let theirs = Block::parse(&blocks[(n * 7 + 3) % blocks.len()]).unwrap();
                        let target = Target::new(simd, &texels, &weights, 0, None);
                        let want = refit_ends(&theirs, &texels, &weights);
                        assert_eq!(refit(simd, &theirs, &target), want, "{level:?} {effort:?} {n}");
                    }
                }
            });
        }
    }

    #[test]
    fn refit_reaches_the_least_squares_of_exact_indices() {
        // A block of mode 6 that decodes exactly is refitted to itself.
        let mut block = Block::new(crate::bc7::block::Mode::new(6).unwrap());
        block.endpoints[0] = [[10, 20, 30, 127], [100, 90, 80, 127]];
        block.p_bits[0] = [1, 1];
        for (pixel, index) in block.indices.iter_mut().enumerate() {
            *index = (pixel as u8 * 5) % 8;
        }
        let texels = Texels {
            rgba: block.decode(),
            mask: u16::MAX,
        };
        let fitted = refit_ends(&block, &texels, &[1; 4]);
        assert_eq!(texels.error(&fitted.decode(), &[1; 4]), 0);
        let level = crate::decode::best();
        fearless_simd::dispatch!(level, simd => {
            let target = Target::new(simd, &texels, &[1; 4], 0, None);
            assert_eq!(refit(simd, &block, &target), fitted);
        });
    }

    #[test]
    fn same_finds_equal_bytes() {
        let a = u128::from_le_bytes(*b"abcdefghijklmnop");
        let b = u128::from_le_bytes(*b"abXdefghijkXmnoX");
        assert_eq!(same(a, b), 0b0111_0111_1111_1011);
        assert_eq!(same(a, a), 0xFFFF);
    }
}
