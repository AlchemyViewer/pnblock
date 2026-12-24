//! The fits: the colours of sixteen blocks at a time, a block a lane, to a
//! [`Plan`] of how much is tried.
//!
//! What a lane comes to never depends on another, and nothing here is fused
//! or approximate, so a block comes out the same whatever lies beside it and
//! at every level.
//!
//! # The search
//!
//! A block's colours lie between two endpoints, and each pixel takes one of
//! the *places* along the way: 0 to 3, or 0 to 2 in a block of three colours.
//!
//! 1. **The box.** The least and the greatest value of each channel are the
//!    corners of a box around the colours. Of its four diagonals the colours
//!    lie along one, by the signs of the channels' covariances.
//! 2. **Starts.** Each start draws the ends of that diagonal in, or puts them
//!    further out, so that the colours fall on places further in. The nearest
//!    places to the colours follow, and the endpoints that best fit those,
//!    by least squares. A plan without moves does that once more from the best.
//! 3. **One colour.** The average of a block is tried too, by
//!    [the table](super::solid) of the endpoints that decode nearest to it.
//!    Where a block's colours lie within a few steps of each other, that is
//!    better than any line that fits them.
//! 4. **Moves.** From the best so far, an end moves a step along the line in
//!    all three channels at once. The places change, and the endpoints that
//!    best fit those are often better than any a step away.
//!
//! The starts and the average are ranked by what least squares says of them,
//! which needs no look at the pixels. The best of them, and every move, is
//! measured: its error is exact, in whole numbers, by what the reference
//! decoder makes of the block.
//!
//! A block that may have three colours is searched so too, by plans that try
//! both, and has them where they are nearer. One with transparent pixels
//! can't have four. No opaque pixel takes the black that comes with three,
//! whatever the [`Palettes`] allow: [`black`](super::black) gives it to them.
//!
//! # How near the best
//!
//! Measured against [the best block there is](super::exhaustive) on 27 colour
//! maps and 19 normal maps of materials, in the mean over the maps of each
//! kind of what their PSNR loses:
//!
//! | Plan | Colour | Normals |
//! |---|---|---|
//! | [`Plan::FASTEST`] | 2.3 dB | 2.1 dB |
//! | [`Plan::FASTER`] | 0.65 dB | 0.7 dB |
//! | [`Plan::FAST`] | 0.27 dB | 0.25 dB |
//! | [`Plan::DEFAULT`] | 0.13 dB | 0.12 dB |

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i16x32, i32x16, mask32x16, u8x16, u8x64, u16x32, u32x16};

use super::colors::{Colors, Palette, Palettes};
use super::solid;
use crate::encode::Effort;
use crate::s3tc::palette::BITS;

/// The blocks fitted at once.
pub(crate) const LANES: usize = 16;

/// 1.5 times 2^23: a float of that size has a unit for its last bit. A number
/// under 2^22 added to it is rounded to a whole one, of two as near the even,
/// and the sum's low bits are that number's.
const ROUND: f32 = 12_582_912.0;

/// A colour's place is found by a product in 16 bits, this many of them after
/// the point. That leaves the places from -8 to 8, and no colour the search
/// asks about lies further out but by endpoints that fit nothing.
const PLACES: u32 = 12;

/// How far the box's diagonal is drawn in at each end where one start is all
/// there is.
const INSET: f32 = 1.0 / 16.0;

/// How many of a heavy weight's bits, the lowest, an error's low part is by.
const PART: u32 = 8;

/// How much of the search a fit makes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    /// How far each start draws in the ends of the box's diagonal, as parts
    /// of the way between them; under 0, how far out it puts them. Without
    /// any, the diagonal drawn in is the block's, and nothing is searched.
    starts: &'static [[f32; 2]],
    /// The moves from the best so far, two at a time: the steps each end goes
    /// along the line, from the first towards the second.
    moves: &'static [[f32; 2]],
    /// How many times more the best of the starts is refitted, each to the
    /// places its own endpoints give.
    rounds: usize,
    /// Whether every block that may have three colours is searched so too,
    /// from the first start and without moves. Those that can't have four
    /// always are, and with the moves.
    both: bool,
}

impl Plan {
    /// The search `effort` makes, or none for the reference, which tries
    /// every pair.
    pub(crate) const fn of(effort: Effort) -> Option<Self> {
        match effort {
            Effort::Fastest => Some(Self::FASTEST),
            Effort::Faster => Some(Self::FASTER),
            Effort::Fast => Some(Self::FAST),
            Effort::Default => Some(Self::DEFAULT),
            Effort::Reference => None,
        }
    }

    /// The plan of every effort that has one.
    pub(crate) const EVERY: [Self; 4] = [Self::FASTEST, Self::FASTER, Self::FAST, Self::DEFAULT];

    /// The box's diagonal, drawn in, as it is.
    pub(crate) const FASTEST: Self = Self {
        starts: &[],
        moves: &[],
        rounds: 0,
        both: false,
    };
    /// One start, refitted twice, and the average.
    pub(crate) const FASTER: Self = Self {
        starts: STARTS.split_at(1).0,
        moves: &[],
        rounds: 1,
        both: false,
    };
    /// Two starts, the average, and each end moved out; and three colours.
    pub(crate) const FAST: Self = Self {
        starts: STARTS.split_at(2).0,
        moves: MOVES.split_at(2).0,
        rounds: 0,
        both: true,
    };
    /// Six starts, the average, and each end moved out and then in; and three
    /// colours. More starts, more moves or a longer search with three colours
    /// gain next to nothing.
    pub(crate) const DEFAULT: Self = Self {
        starts: &STARTS,
        moves: &MOVES,
        rounds: 0,
        both: true,
    };
}

/// The starts: the box's diagonal; the colours on the places between the
/// ends, and on those and one end; and at three quarters of it.
const STARTS: [[f32; 2]; 6] = [
    [INSET, INSET],
    [-1.0, -1.0],
    [0.0, -0.5],
    [-0.5, 0.0],
    [0.25, 0.0],
    [0.0, 0.25],
];

/// An end moved out, then in.
const MOVES: [[f32; 2]; 4] = [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]];

/// What a fit does beside its plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct How {
    /// What a unit of squared error counts for in each channel, of 16 bits.
    pub(crate) weights: [u32; 3],
    /// The palettes a block may have. [`Palettes::Black`] is as
    /// [`Palettes::Either`] is.
    pub(crate) palettes: Palettes,
    /// Whether to measure each block's error.
    pub(crate) measured: bool,
}

/// The colours of sixteen blocks, ready for the fits: aligned as the widest
/// vectors are, and first in the struct, so that no vector of them straddles
/// two lines of the cache.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Batch {
    /// Red, green and blue: each the blocks' four rows, one block's four
    /// pixels after another's.
    pub(in crate::s3tc::encode) rows: [[[u8; 4 * LANES]; 4]; 3],
    /// For each of a channel's, 255 where the pixel counts, and 0 where not.
    pub(in crate::s3tc::encode) counts: [[u8; 4 * LANES]; 4],
    /// Each block's transparent pixels, both bits of a pixel's code.
    pub(in crate::s3tc::encode) clear: [u32; LANES],
    /// Whether any pixel doesn't count.
    pub(in crate::s3tc::encode) weighted: bool,
}

impl Batch {
    /// Sixteen blocks of black.
    pub(crate) const fn new() -> Self {
        Self {
            rows: [[[0; 4 * LANES]; 4]; 3],
            counts: [[255; 4 * LANES]; 4],
            clear: [0; LANES],
            weighted: false,
        }
    }

    /// Puts up to sixteen blocks in the lanes, the first of them standing in
    /// for those there are too few of. Their weights and palettes are the
    /// fit's to say ([`How`]).
    pub(crate) fn put<'a>(&mut self, blocks: impl IntoIterator<Item = &'a Colors>) {
        let mut count = 0;
        self.weighted = false;
        for (lane, block) in blocks.into_iter().take(LANES).enumerate() {
            self.clear[lane] = 0;
            for (pixel, color) in block.rgb.iter().enumerate() {
                let at = 4 * lane + pixel % 4;
                for (rows, &value) in self.rows.iter_mut().zip(color) {
                    rows[pixel / 4][at] = value;
                }
                let counts = block.counts(pixel);
                self.counts[pixel / 4][at] = if counts { 255 } else { 0 };
                self.weighted |= !counts;
                self.clear[lane] |= (u32::from(block.clear >> pixel & 1) * 3) << (2 * pixel);
            }
            count = lane + 1;
        }
        self.fill(count);
    }

    /// Says that every pixel counts and none is transparent, of the blocks to
    /// be put here next.
    #[inline(always)]
    pub(crate) fn all_count(&mut self) {
        if self.weighted {
            self.counts = [[255; 4 * LANES]; 4];
            self.clear = [0; LANES];
            self.weighted = false;
        }
    }

    /// Says that of the row `y` of the first `count` blocks, the image has only
    /// the first `there` pixels: the rest don't count, and aren't transparent.
    pub(crate) fn absent(&mut self, y: usize, there: usize, count: usize) {
        self.counts[y][there..4 * count].fill(0);
        self.weighted |= there < 4 * count;
        for (lane, clear) in self.clear.iter_mut().enumerate() {
            let own = there.saturating_sub(4 * lane).min(4) as u32;
            let absent = 0xFF & !((1u32 << (2 * own)) - 1);
            *clear &= !(absent << (8 * y as u32));
        }
    }

    /// How many pixels of the first `count` blocks are transparent.
    #[inline(always)]
    pub(crate) fn transparent(&self, count: usize) -> u32 {
        if !self.weighted {
            return 0;
        }
        let codes: u32 = self.clear[..count].iter().map(|c| c.count_ones()).sum();
        codes / 2
    }

    /// Puts the first block in every lane from `count` on.
    pub(crate) fn fill(&mut self, count: usize) {
        let rows = self.rows.iter_mut().flatten();
        for row in rows.chain(&mut self.counts) {
            let (blocks, _) = row.as_chunks_mut::<4>();
            let first = blocks[0];
            blocks[count..].fill(first);
        }
        let first = self.clear[0];
        self.clear[count..].fill(first);
    }

    /// Each block fitted to `plan`.
    #[inline(always)]
    pub(crate) fn blocks<S: Simd>(&self, simd: S, plan: &Plan, how: &How) -> Fits {
        let mut fits = Fits::NONE;
        self.blocks_into(simd, plan, how, &mut fits);
        fits
    }

    /// The same into `fits`, whose errors are left as they are where `how`
    /// doesn't measure them: for the quickest plan, making and moving them
    /// is a part of the time.
    #[inline(always)]
    pub(crate) fn blocks_into<S: Simd>(&self, simd: S, plan: &Plan, how: &How, fits: &mut Fits) {
        if plan.starts.is_empty() {
            self.boxes(simd, how, fits);
        } else {
            self.searches(simd, plan, how, fits);
        }
    }

    /// [`Batch::blocks`] by the plan that searches nothing, and so needs far
    /// less of the stack than the rest.
    #[inline(never)]
    fn boxes<S: Simd>(&self, simd: S, how: &How, fits: &mut Fits) {
        simd.vectorize(
            #[inline(always)]
            || {
                if self.weighted {
                    boxed::<S, true>(simd, self, how, fits);
                } else {
                    boxed::<S, false>(simd, self, how, fits);
                }
            },
        );
    }

    /// [`Batch::blocks`] by a plan that searches.
    #[inline(never)]
    fn searches<S: Simd>(&self, simd: S, plan: &Plan, how: &How, fits: &mut Fits) {
        simd.vectorize(
            #[inline(always)]
            || {
                if self.weighted {
                    fitted::<S, true>(simd, self, plan, how, fits);
                } else {
                    fitted::<S, false>(simd, self, plan, how, fits);
                }
            },
        );
    }
}

/// Sixteen blocks as fitted.
#[derive(Clone, Debug)]
pub(crate) struct Fits {
    /// The blocks' bytes, eight blocks and then the rest.
    halves: [[u8; 4 * LANES]; 2],
    /// The weighted squared error of each, of the pixels that count; or 0
    /// where it isn't measured.
    pub(crate) errors: [u64; LANES],
    /// The blocks that BC1 reads in the mode of three colours, a bit each:
    /// those whose first endpoint is not the greater, with those of equal
    /// endpoints among them.
    pub(crate) three: u16,
}

/// Both bits of the code of each pixel of a row that `which` has at 255, and
/// not at 0, in each block's lowest byte.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::s3tc::encode) fn codes<S: Simd>(simd: S, which: u8x64<S>) -> u32x16<S> {
    // Two bits to each of a block's four bytes, and then all of them in the
    // highest: a sum of bits none of which meet.
    const CODES: [u8; 16] = [
        3, 12, 48, 192, 3, 12, 48, 192, 3, 12, 48, 192, 3, 12, 48, 192,
    ];
    let codes = which & u8x64::block_splat(u8x16::load_array_ref(simd, &CODES));
    let codes = codes.bitcast::<u32x16<S>>() * u32x16::splat(simd, 0x0101_0101);
    codes >> 24
}

impl Fits {
    /// Those of nothing.
    pub(crate) const NONE: Self = Self {
        halves: [[0; 4 * LANES]; 2],
        errors: [0; LANES],
        three: 0,
    };

    /// All sixteen blocks' bytes, eight blocks and then the rest.
    #[inline(always)]
    pub(crate) const fn bytes(&self) -> &[[u8; 4 * LANES]; 2] {
        &self.halves
    }

    /// Takes the block in `lane` of `other`, of `error`, in place of its own.
    #[inline(always)]
    pub(crate) fn take(&mut self, lane: usize, other: &Self, error: u64) {
        let block = *other.block(lane);
        self.halves[lane / 8].as_chunks_mut::<8>().0[lane % 8] = block;
        self.errors[lane] = error;
        let bit = 1 << lane;
        self.three = self.three & !bit | other.three & bit;
    }

    /// The bytes of the block in `lane`.
    #[inline(always)]
    pub(crate) fn block(&self, lane: usize) -> &[u8; 8] {
        &self.halves[lane / 8].as_chunks::<8>().0[lane % 8]
    }
}

type F<S> = f32x16<S>;
type W<S> = i32x16<S>;
type M<S> = mask32x16<S>;
/// Two 16-bit numbers for each block.
type I<S> = i16x32<S>;

/// A block's endpoints a lane, each channel's two as the values they decode
/// to: whole numbers.
type Ends<S> = [[F<S>; 2]; 3];

/// The greatest endpoint of each channel, as it is stored.
const TOP: [f32; 3] = [31.0, 63.0, 31.0];

/// A batch's colours in halves of rows, as the loops take them: a row's first
/// and third pixels, and then its second and fourth, so that nothing crosses
/// a lane. A loop or two takes them from the bytes as it goes, and a search
/// has them [`Split`] once.
trait Halves<S: Simd>: Copy {
    /// The `half` of `channel`, of eight.
    fn half(self, simd: S, channel: usize, half: usize) -> I<S>;
}

impl<S: Simd> Halves<S> for &Batch {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn half(self, simd: S, channel: usize, half: usize) -> I<S> {
        let row = u8x64::load_array_ref(simd, &self.rows[channel][half / 2]);
        halves(simd, row)[half % 2]
    }
}

/// Every half of a batch.
struct Split<S: Simd>([[I<S>; 8]; 3]);

impl<S: Simd> Halves<S> for &Split<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn half(self, _: S, channel: usize, half: usize) -> I<S> {
        self.0[channel][half]
    }
}

/// A batch's colours in vectors, and how the channels weigh.
#[derive(Clone, Copy)]
struct Lanes<'a, S: Simd, H> {
    batch: &'a Batch,
    halves: H,
    /// What a unit of squared error counts for in each channel.
    weights: [F<S>; 3],
}

/// How many of each block's pixels count, and each channel's sum over them.
struct Totals<S: Simd> {
    n: F<S>,
    sums: [F<S>; 3],
}

/// What least squares needs of the places of a block's pixels: the sums of
/// the places, of their squares, and of each channel's values times them.
#[derive(Clone, Copy)]
struct Sums<S: Simd> {
    k: F<S>,
    kk: F<S>,
    kx: [F<S>; 3],
}

/// How a line gives a colour its place.
#[derive(Clone, Copy)]
struct Line<S: Simd> {
    /// What each channel is multiplied by, of [`PLACES`] bits after the point.
    by: [I<S>; 3],
    /// What is added, a half for rounding with it.
    bias: I<S>,
    /// The last place.
    last: I<S>,
}

/// The low sixteen bits of each of `x`, as both of a block's 16-bit numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn both<S: Simd>(simd: S, x: W<S>) -> I<S> {
    const TWICE: [u8; 16] = [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13];
    let twice = u8x64::block_splat(u8x16::load_array_ref(simd, &TWICE));
    let x = x.bitcast::<u8x64<S>>().swizzle_dyn_within_blocks(twice);
    x.bitcast()
}

/// The sum of each block's two 16-bit numbers, as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn added<S: Simd>(x: I<S>) -> F<S> {
    F::float_from(x.pairwise_widening_add())
}

/// The first and third bytes of each four of `row`, and the second and fourth.
#[cfg_attr(not(debug_assertions), inline(always))]
fn halves<S: Simd>(simd: S, row: u8x64<S>) -> [I<S>; 2] {
    let pairs = row.bitcast::<u16x32<S>>();
    let even = pairs & u16x32::splat(simd, 0xFF);
    [even.bitcast(), (pairs >> 8).bitcast()]
}

/// The [`halves`] of a channel's four `rows`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn split<S: Simd>(simd: S, rows: &[[u8; 4 * LANES]; 4]) -> [I<S>; 8] {
    let [a, b] = halves(simd, u8x64::load_array_ref(simd, &rows[0]));
    let [c, d] = halves(simd, u8x64::load_array_ref(simd, &rows[1]));
    let [e, f] = halves(simd, u8x64::load_array_ref(simd, &rows[2]));
    let [g, h] = halves(simd, u8x64::load_array_ref(simd, &rows[3]));
    [a, b, c, d, e, f, g, h]
}

/// Each block's four bytes of `x` moved `by` bits towards its first.
#[cfg_attr(not(debug_assertions), inline(always))]
fn along<S: Simd>(x: u8x64<S>, by: u32) -> u8x64<S> {
    (x.bitcast::<u32x16<S>>() >> by).bitcast()
}

/// What the endpoint `stored` of `channel` decodes to: its bits, and its
/// highest again below them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn decoded<S: Simd>(simd: S, channel: usize, stored: F<S>) -> F<S> {
    let by = if BITS[channel] == 5 {
        33.0 / 4.0
    } else {
        65.0 / 16.0
    };
    (stored * F::splat(simd, by)).floor()
}

/// The nearest endpoint of `channel` to the value `x`, as it decodes. It is
/// the nearest by scale: here and there the one beside it is a little nearer.
#[cfg_attr(not(debug_assertions), inline(always))]
fn nearest<S: Simd>(simd: S, channel: usize, x: F<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    let x = (x * F::splat(simd, TOP[channel] / 255.0))
        .max(F::splat(simd, 0.0))
        .min(F::splat(simd, TOP[channel]));
    decoded(simd, channel, (x + unit) - unit)
}

/// How many parts the way between the endpoints has.
const fn parts<const HALF: bool>() -> f32 {
    if HALF { 2.0 } else { 3.0 }
}

impl<S: Simd> Line<S> {
    /// The line between `ends` with `parts` between them, by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S, ends: &Ends<S>, weights: &[F<S>; 3], parts: F<S>) -> Self {
        let red = (ends[0][1] - ends[0][0]) * weights[0];
        let green = (ends[1][1] - ends[1][0]) * weights[1];
        let blue = (ends[2][1] - ends[2][0]) * weights[2];
        let long = red * (ends[0][1] - ends[0][0])
            + green * (ends[1][1] - ends[1][0])
            + blue * (ends[2][1] - ends[2][0]);
        let whole = F::splat(simd, (1 << PLACES) as f32);
        let scale = parts * whole / long.max(F::splat(simd, 1.0));
        // Added to it, a number is rounded to a whole one, whose low sixteen
        // bits the sum then has.
        let unit = F::splat(simd, ROUND);
        let (red, green, blue) = (
            red * scale + unit,
            green * scale + unit,
            blue * scale + unit,
        );
        let half = F::splat(simd, ROUND + (1 << (PLACES - 1)) as f32);
        let bias = (half - ends[0][0] * (red - unit))
            - (ends[1][0] * (green - unit) + ends[2][0] * (blue - unit));
        Self {
            by: [
                both(simd, red.bitcast()),
                both(simd, green.bitcast()),
                both(simd, blue.bitcast()),
            ],
            bias: both(simd, bias.bitcast()),
            last: both(simd, parts.to_int::<W<S>>()),
        }
    }

    /// The places of the pixels in the `half` of `halves`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn places<H: Halves<S>>(&self, simd: S, halves: H, half: usize) -> I<S> {
        let red = halves.half(simd, 0, half) * self.by[0];
        let green = halves.half(simd, 1, half) * self.by[1];
        let blue = halves.half(simd, 2, half) * self.by[2];
        let sum = (red + self.bias) + (green + blue);
        (sum >> PLACES).max(I::splat(simd, 0)).min(self.last)
    }

    /// Two bits for each pixel's place, the first pixel's the lowest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn words<H: Halves<S>>(&self, simd: S, halves: H) -> u32x16<S> {
        let mut words = u32x16::splat(simd, 0);
        for row in 0..4 {
            let even = self.places(simd, halves, 2 * row);
            let odd = self.places(simd, halves, 2 * row + 1);
            words |= packed_places(simd, even, odd) << (8 * row as u32);
        }
        words
    }
}

/// The places of a row's pixels, its first and third and its second and
/// fourth, two bits each in the lowest byte of a block's lane.
#[cfg_attr(not(debug_assertions), inline(always))]
fn packed_places<S: Simd>(simd: S, even: I<S>, odd: I<S>) -> u32x16<S> {
    // Two pixels of two bits in each 16, and then four in eight.
    let pairs = (even | (odd << 2)).bitcast::<u32x16<S>>();
    (pairs | (pairs >> 12)) & u32x16::splat(simd, 0xFF)
}

/// The channels' weights, as errors are counted by them.
#[derive(Clone, Copy)]
struct Weights {
    /// The weights, or of heavy ones, the lowest bits, [`PART`] of them.
    low: [u32; 3],
    /// The bits over those, where a block's error by the weights may not fit
    /// 32 bits.
    high: Option<[u32; 3]>,
}

impl Weights {
    fn of(weights: [u32; 3]) -> Self {
        if Colors::light(weights) {
            return Self {
                low: weights,
                high: None,
            };
        }
        Self {
            low: weights.map(|weight| weight & ((1 << PART) - 1)),
            high: Some(weights.map(|weight| weight >> PART)),
        }
    }
}

/// The error of a block a lane, exact.
///
/// By light weights `low` is all of it. By heavy ones it is `low`, under
/// 2^[`PART`], and `high` times that, so that neither is over 32 bits.
#[derive(Clone, Copy)]
struct Error<S: Simd> {
    low: W<S>,
    high: W<S>,
}

impl<S: Simd> Error<S> {
    /// No error.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn none(simd: S) -> Self {
        let zero = W::splat(simd, 0);
        Self {
            low: zero,
            high: zero,
        }
    }

    /// The error `all`, by `weights` and in 32 bits.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn small(simd: S, all: W<S>, weights: &Weights) -> Self {
        let mut error = Self::none(simd);
        error.low = all;
        error.carried(simd, weights)
    }

    /// What the squared errors of the channels, `sums`, come to by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, sums: &[W<S>; 3], weights: &Weights) -> Self {
        // A sum is of sixteen squares, 20 bits, and eight more and two for
        // the three of them still fit.
        let mut error = Self::none(simd);
        for channel in 0..3 {
            error.low += sums[channel] * W::splat(simd, weights.low[channel] as i32);
        }
        if let Some(high) = weights.high {
            for channel in 0..3 {
                error.high += sums[channel] * W::splat(simd, high[channel] as i32);
            }
        }
        error.carried(simd, weights)
    }

    /// The same error, by heavy weights with all of `low` that is over its
    /// bits in `high`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn carried(mut self, simd: S, weights: &Weights) -> Self {
        if weights.high.is_some() {
            self.high += self.low >> PART;
            self.low &= W::splat(simd, (1 << PART) - 1);
        }
        self
    }

    /// Where this is less than `other`, both by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn under(&self, other: &Self, weights: &Weights) -> M<S> {
        let low = self.low.simd_lt(other.low);
        if weights.high.is_some() {
            self.high.simd_lt(other.high) | (self.high.simd_eq(other.high) & low)
        } else {
            low
        }
    }

    /// This in the lanes of `which`, and `other` in the rest, both by
    /// `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn or(&self, which: M<S>, other: &Self, weights: &Weights) -> Self {
        let mut error = *other;
        error.low = which.select(self.low, other.low);
        if weights.high.is_some() {
            error.high = which.select(self.high, other.high);
        }
        error
    }

    /// The errors as numbers, by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn numbers(&self, weights: &Weights) -> [u64; LANES] {
        let mut low = [0; LANES];
        self.low.bitcast::<u32x16<S>>().store_array(&mut low);
        let mut errors = low.map(u64::from);
        if weights.high.is_some() {
            let mut high = [0; LANES];
            self.high.bitcast::<u32x16<S>>().store_array(&mut high);
            for (error, high) in errors.iter_mut().zip(high) {
                *error += u64::from(high) << PART;
            }
        }
        errors
    }
}

/// What a pair of endpoints comes to: its error, exact, and the places its
/// pixels take, as [`Line::words`] gives them.
#[derive(Clone, Copy)]
struct Measured<S: Simd> {
    error: Error<S>,
    words: u32x16<S>,
}

impl<'a, S: Simd, H: Halves<S>> Lanes<'a, S, H> {
    /// The lanes of `batch`, whose `halves` those are, by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, batch: &'a Batch, halves: H, weights: [u32; 3]) -> Self {
        Self {
            batch,
            halves,
            weights: [
                F::splat(simd, weights[0] as f32),
                F::splat(simd, weights[1] as f32),
                F::splat(simd, weights[2] as f32),
            ],
        }
    }

    /// All ones for the pixels in the `half` that count, and 0 for the rest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn counts(&self, simd: S, half: usize) -> I<S> {
        let row = u8x64::load_array_ref(simd, &self.batch.counts[half / 2]).bitcast::<I<S>>();
        // The byte wanted, to the top, and down again with its sign.
        if half.is_multiple_of(2) {
            (row << 8) >> 8
        } else {
            row >> 8
        }
    }

    /// The totals of the pixels that count.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn totals<const WEIGHTED: bool>(&self, simd: S) -> Totals<S> {
        let zero = I::splat(simd, 0);
        let mut sums = [zero; 3];
        for (channel, sum) in sums.iter_mut().enumerate() {
            for half in 0..8 {
                let mut x = self.halves.half(simd, channel, half);
                if WEIGHTED {
                    x &= self.counts(simd, half);
                }
                *sum += x;
            }
        }
        let mut n = F::splat(simd, 16.0);
        if WEIGHTED {
            let mut counted = zero;
            for half in 0..8 {
                counted -= self.counts(simd, half);
            }
            n = added(counted);
        }
        Totals {
            n,
            sums: [added(sums[0]), added(sums[1]), added(sums[2])],
        }
    }

    /// The channels that fall as green rises, by the signs of the channels'
    /// covariances about the middle of the box between `bounds`. Half of the
    /// pixels say so nearly as well as all: every other one, like the black
    /// fields of a chessboard. A block with pixels that don't count is asked
    /// for all of its pixels, as a cut-out may have those on just the black
    /// fields; one without isn't, whatever blocks are beside it.
    ///
    /// The signs of three pairs of channels are one more than it takes, and
    /// can contradict each other: a channel that is as good as flat goes with
    /// either of the others by chance. The pair that varies together the
    /// least then has no say. Nor has a channel that `weights` don't count.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn falling<const WEIGHTED: bool>(
        &self,
        simd: S,
        bounds: &[[W<S>; 2]; 3],
        weights: [u32; 3],
    ) -> [M<S>; 3] {
        // Twice how far each colour is from there, which is a whole number.
        let middle = [
            both(simd, bounds[0][0] + bounds[0][1]),
            both(simd, bounds[1][0] + bounds[1][1]),
            both(simd, bounds[2][0] + bounds[2][1]),
        ];
        let black = self.together::<WEIGHTED>(simd, [0, 3, 4, 7], &middle);
        let [mut red_green, mut green_blue, mut blue_red] = black;
        if WEIGHTED {
            let white = self.together::<true>(simd, [1, 2, 5, 6], &middle);
            let some = self.some_uncounted(simd);
            red_green += white[0] & some;
            green_blue += white[1] & some;
            blue_red += white[2] & some;
        }
        let zero = W::splat(simd, 0);
        if weights[0] == 0 {
            (red_green, blue_red) = (zero, zero);
        }
        if weights[1] == 0 {
            (red_green, green_blue) = (zero, zero);
        }
        if weights[2] == 0 {
            (green_blue, blue_red) = (zero, zero);
        }
        let red = red_green.simd_lt(zero);
        let blue = green_blue.simd_lt(zero);
        let odd = red ^ blue ^ blue_red.simd_lt(zero);
        // How much each pair varies together, whichever way.
        let red_green = red_green.max(zero - red_green);
        let green_blue = green_blue.max(zero - green_blue);
        let blue_red = blue_red.max(zero - blue_red);
        let red_by_blue = red_green.simd_le(green_blue) & red_green.simd_lt(blue_red);
        let blue_by_red = green_blue.simd_lt(red_green) & green_blue.simd_lt(blue_red);
        [
            red ^ (odd & red_by_blue),
            // Green, by which the others go.
            zero.simd_lt(zero),
            blue ^ (odd & blue_by_red),
        ]
    }

    /// How red and green, green and blue, and blue and red vary together over
    /// the pixels of `halves` that count, each colour taken from `middle`,
    /// twice the middle of the block's box.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn together<const WEIGHTED: bool>(
        &self,
        simd: S,
        halves: [usize; 4],
        middle: &[I<S>; 3],
    ) -> [W<S>; 3] {
        let [mut red_green, mut green_blue, mut blue_red] = [W::splat(simd, 0); 3];
        for half in halves {
            let [red, green, blue] = [
                self.halves.half(simd, 0, half),
                self.halves.half(simd, 1, half),
                self.halves.half(simd, 2, half),
            ];
            let red = (red + red) - middle[0];
            let mut green = (green + green) - middle[1];
            let mut blue = (blue + blue) - middle[2];
            if WEIGHTED {
                let counts = self.counts(simd, half);
                green &= counts;
                blue &= counts;
            }
            red_green += red.pairwise_dot_product(green);
            green_blue += green.pairwise_dot_product(blue);
            blue_red += red.pairwise_dot_product(blue);
        }
        [red_green, green_blue, blue_red]
    }

    /// All ones for the blocks with a pixel that doesn't count, and 0 for the
    /// rest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn some_uncounted(&self, simd: S) -> W<S> {
        let [first, second, third, last] = &self.batch.counts;
        let rows = (u8x64::load_array_ref(simd, first) & u8x64::load_array_ref(simd, second))
            & (u8x64::load_array_ref(simd, third) & u8x64::load_array_ref(simd, last));
        let (none, all) = (W::splat(simd, 0), W::splat(simd, -1));
        rows.bitcast::<W<S>>().simd_eq(all).select(none, all)
    }

    /// What least squares needs of the places between each of `ends`.
    ///
    /// For one pair of endpoints this is a long chain of steps, each waiting
    /// for the last. Several side by side wait together, and so take less
    /// time than one after another.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn placed<const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &self,
        simd: S,
        ends: &[Ends<S>; N],
    ) -> [Sums<S>; N] {
        let lines = self.lines::<HALF, N>(simd, ends);
        let zero = I::splat(simd, 0);
        let mut sum_k = [zero; N];
        let mut sum_kk = [zero; N];
        let mut sum_kx = [[zero; 3]; N];
        for half in 0..8 {
            for n in 0..N {
                let mut k = lines[n].places(simd, self.halves, half);
                if WEIGHTED {
                    k &= self.counts(simd, half);
                }
                sum_k[n] += k;
                sum_kk[n] += k * k;
                for (channel, sum) in sum_kx[n].iter_mut().enumerate() {
                    *sum += k * self.halves.half(simd, channel, half);
                }
            }
        }
        let none = F::splat(simd, 0.0);
        let mut sums = [Sums {
            k: none,
            kk: none,
            kx: [none; 3],
        }; N];
        for n in 0..N {
            sums[n].k = added(sum_k[n]);
            sums[n].kk = added(sum_kk[n]);
            for channel in 0..3 {
                sums[n].kx[channel] = added(sum_kx[n][channel]);
            }
        }
        sums
    }

    /// The line between each of `ends`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn lines<const HALF: bool, const N: usize>(
        &self,
        simd: S,
        ends: &[Ends<S>; N],
    ) -> [Line<S>; N] {
        let parts = F::splat(simd, parts::<HALF>());
        let mut lines = [Line::new(simd, &ends[0], &self.weights, parts); N];
        for n in 1..N {
            lines[n] = Line::new(simd, &ends[n], &self.weights, parts);
        }
        lines
    }

    /// The endpoints that best fit the places behind `sums`: the first
    /// rounded, and the second to suit it. With `SCORE`, also what that error
    /// is, less the block's own spread about its average. And where every
    /// pixel has one place, which no line fits.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn solved<const HALF: bool, const SCORE: bool>(
        &self,
        simd: S,
        totals: &Totals<S>,
        sums: &Sums<S>,
    ) -> (Ends<S>, F<S>, M<S>) {
        let zero = F::splat(simd, 0.0);
        let one = F::splat(simd, 1.0);
        let count = F::splat(simd, parts::<HALF>());
        let n = totals.n;
        let divisor = n * sums.kk - sums.k * sums.k;
        let one_place = divisor.simd_le(zero);
        let share = one / one_place.select(one, divisor);
        // What moving each end off its best costs, and both: the sums of the
        // squares of the parts of the way to it, times the square of `count`.
        let last = sums.kk;
        let cross = count * sums.k - sums.kk;
        let first = count * (count * n - sums.k) - cross;
        let suits = cross / one_place.select(one, last);
        let mut ends = [[zero; 2]; 3];
        let mut score = zero;
        for channel in 0..3 {
            let (x, kx) = (totals.sums[channel], sums.kx[channel]);
            let rise = (n * kx - sums.k * x) * share;
            let a = (sums.kk * x - sums.k * kx) * share;
            let b = a + rise * count;
            let from = nearest(simd, channel, a);
            let p = from - a;
            let to = nearest(simd, channel, b - suits * p);
            ends[channel] = [from, to];
            if SCORE {
                let q = to - b;
                let part = 1.0 / parts::<HALF>();
                let cost = first * p * p + (last * q + (cross + cross) * p) * q;
                let gain = rise * rise * divisor / n;
                let cost = cost * F::splat(simd, part * part) - gain;
                score += self.weights[channel] * cost;
            }
        }
        (ends, score, one_place)
    }

    /// The weighted squared error between each of `ends`, exact, and the places
    /// it is of.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn measured<const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &self,
        simd: S,
        ends: &[Ends<S>; N],
        weights: &Weights,
    ) -> [Measured<S>; N] {
        const BLOCKS: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        let lines = self.lines::<HALF, N>(simd, ends);
        let blocks = u8x64::block_splat(u8x16::load_array_ref(simd, &BLOCKS));
        let mut palettes = [[blocks; 3]; N];
        for n in 0..N {
            for channel in 0..3 {
                palettes[n][channel] = palette::<S, HALF>(simd, ends[n][channel]);
            }
        }
        let zero = W::splat(simd, 0);
        let mut sums = [[zero; 3]; N];
        let mut measured = [Measured {
            error: Error::none(simd),
            words: u32x16::splat(simd, 0),
        }; N];
        for row in 0..4 {
            for n in 0..N {
                let even = lines[n].places(simd, self.halves, 2 * row);
                let odd = lines[n].places(simd, self.halves, 2 * row + 1);
                measured[n].words |= packed_places(simd, even, odd) << (8 * row as u32);
                let places = (even | (odd << 8)).bitcast::<u8x64<S>>() | blocks;
                for channel in 0..3 {
                    let values = palettes[n][channel].swizzle_dyn_within_blocks(places);
                    for (half, &value) in halves(simd, values).iter().enumerate() {
                        let x = self.halves.half(simd, channel, 2 * row + half);
                        let mut off = x - value;
                        if WEIGHTED {
                            off &= self.counts(simd, 2 * row + half);
                        }
                        sums[n][channel] += off.pairwise_dot_product(off);
                    }
                }
            }
        }
        for n in 0..N {
            measured[n].error = Error::of(simd, &sums[n], weights);
        }
        measured
    }
}

/// Each block's values of a channel between the ends `a` and `b`, by place, a
/// byte each: [`exact`](crate::s3tc::palette::exact), in lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn palette<S: Simd, const HALF: bool>(simd: S, [a, b]: [F<S>; 2]) -> u8x64<S> {
    let (a, b) = (a.to_int::<W<S>>(), b.to_int::<W<S>>());
    let sum = a + b + W::splat(simd, 1);
    let values = if HALF {
        a | ((sum >> 1) << 8) | (b << 16)
    } else {
        // A third, of numbers up to 766, in the third byte of the product.
        let third = W::splat(simd, 21_846);
        let near = (((sum + a) * third) >> 8) & W::splat(simd, 0xFF00);
        let far = ((sum + b) * third) & W::splat(simd, 0xFF_0000);
        (a | near) | (far | (b << 24))
    };
    values.bitcast()
}

/// The least and the greatest value of each channel, of the pixels of `batch`
/// that count. Where none does, the first is the greater.
#[cfg_attr(not(debug_assertions), inline(always))]
fn bounds<S: Simd, const WEIGHTED: bool>(simd: S, batch: &Batch) -> [[W<S>; 2]; 3] {
    let byte = u32x16::splat(simd, 0xFF);
    let mut bounds = [[W::splat(simd, 0); 2]; 3];
    for channel in 0..3 {
        let (mut least, mut most) = (u8x64::splat(simd, 255), u8x64::splat(simd, 0));
        for row in 0..4 {
            let x = u8x64::load_array_ref(simd, &batch.rows[channel][row]);
            let (mut under, mut over) = (x, x);
            if WEIGHTED {
                let counts = u8x64::load_array_ref(simd, &batch.counts[row]);
                under |= !counts;
                over &= counts;
            }
            least = least.min(under);
            most = most.max(over);
        }
        // Across each block's four columns.
        least = least.min(along(least, 16));
        least = least.min(along(least, 8));
        most = most.max(along(most, 16));
        most = most.max(along(most, 8));
        bounds[channel] = [
            (least.bitcast::<u32x16<S>>() & byte).bitcast(),
            (most.bitcast::<u32x16<S>>() & byte).bitcast(),
        ];
    }
    bounds
}

/// The ends of the box's diagonal that the colours lie along: each channel's
/// least first, or its greatest where it `falls`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn diagonal<S: Simd>(bounds: &[[W<S>; 2]; 3], falls: [M<S>; 3]) -> [[W<S>; 2]; 3] {
    let mut ends = *bounds;
    for channel in 0..3 {
        let [low, high] = bounds[channel];
        ends[channel] = [
            falls[channel].select(high, low),
            falls[channel].select(low, high),
        ];
    }
    ends
}

/// The endpoints nearest to the ends of `line` drawn in by [`INSET`] parts of
/// the way between them, by scale: [`start`], where neither end can come to
/// lie outside the channel's range.
#[cfg_attr(not(debug_assertions), inline(always))]
fn drawn_in<S: Simd>(simd: S, line: &[[W<S>; 2]; 3]) -> Ends<S> {
    let unit = F::splat(simd, ROUND);
    let mut ends = [[F::splat(simd, 0.0); 2]; 3];
    for channel in 0..3 {
        let (a, b) = (
            F::float_from(line[channel][0]),
            F::float_from(line[channel][1]),
        );
        let steps = TOP[channel] / 255.0;
        let own = F::splat(simd, steps * (1.0 - INSET));
        let other = F::splat(simd, steps * INSET);
        let first = (a * own + b * other + unit) - unit;
        let last = (b * own + a * other + unit) - unit;
        ends[channel] = [decoded(simd, channel, first), decoded(simd, channel, last)];
    }
    ends
}

/// The endpoints nearest to the ends of `line` drawn in by `inset` parts of
/// the way between them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn start<S: Simd>(simd: S, line: &Ends<S>, inset: [f32; 2]) -> Ends<S> {
    let mut ends = *line;
    for channel in 0..3 {
        let [a, b] = line[channel];
        let way = b - a;
        let first = a + way * F::splat(simd, inset[0]);
        let last = b - way * F::splat(simd, inset[1]);
        ends[channel] = [nearest(simd, channel, first), nearest(simd, channel, last)];
    }
    ends
}

/// `ends` with each moved by `by` steps along the line, in every channel that
/// changes along it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn moved<S: Simd>(simd: S, ends: &Ends<S>, by: [f32; 2]) -> Ends<S> {
    let (zero, one) = (F::splat(simd, 0.0), F::splat(simd, 1.0));
    let mut moved = *ends;
    for channel in 0..3 {
        let [a, b] = ends[channel];
        let way = (b - a).max(-one).min(one);
        let top = F::splat(simd, TOP[channel]);
        // Its bits as they are stored are the highest of the value's.
        let step = F::splat(simd, (TOP[channel] + 1.0) / 256.0);
        for end in 0..2 {
            let stored = (ends[channel][end] * step).floor();
            let stored = stored + way * F::splat(simd, by[end]);
            moved[channel][end] = decoded(simd, channel, stored.max(zero).min(top));
        }
    }
    moved
}

/// `one`'s endpoints in the lanes of `which`, and `other`'s in the rest.
#[cfg_attr(not(debug_assertions), inline(always))]
fn picked<S: Simd>(which: M<S>, one: &Ends<S>, other: &Ends<S>) -> Ends<S> {
    let mut ends = *one;
    for channel in 0..3 {
        for end in 0..2 {
            ends[channel][end] = which.select(one[channel][end], other[channel][end]);
        }
    }
    ends
}

/// The endpoints [the table](solid) has for a colour a lane.
struct Tabled<S: Simd> {
    ends: Ends<S>,
    /// What each channel is at place 1.
    values: [W<S>; 3],
    /// How far off each is by the vendor's rounding furthest off.
    furthest: [W<S>; 3],
}

/// The endpoints whose value at place 1 is nearest to `colors`, whole numbers
/// of eight bits, for four colours or for `HALF`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn tabled<S: Simd, const HALF: bool>(simd: S, colors: &[W<S>; 3]) -> Tabled<S> {
    let table = solid::nearest(if HALF { Palette::Half } else { Palette::Thirds });
    let byte = u32x16::splat(simd, 0xFF);
    let mut found = Tabled {
        ends: [[F::splat(simd, 0.0); 2]; 3],
        values: [W::splat(simd, 0); 3],
        furthest: [W::splat(simd, 0); 3],
    };
    for channel in 0..3 {
        let table = &table[(BITS[channel] - 5) as usize];
        let mut words = [0; LANES];
        colors[channel]
            .bitcast::<u32x16<S>>()
            .store_array(&mut words);
        for word in &mut words {
            *word = table[(*word & 0xFF) as usize].word();
        }
        let words = u32x16::load_array_ref(simd, &words);
        found.ends[channel] = [
            F::float_from(words & byte),
            F::float_from((words >> 8) & byte),
        ];
        found.values[channel] = ((words >> 16) & byte).bitcast();
        found.furthest[channel] = (words >> 24).bitcast();
    }
    found
}

/// The best endpoints a search finds, and what they come to: where it is
/// measured, their error, and where it is and nothing moved after, the places.
struct Found<S: Simd> {
    ends: Ends<S>,
    is: Measured<S>,
}

/// The best that `plan` finds with four colours, from the box's diagonal and
/// the blocks' averages; or with `HALF`, what the first start and the average
/// find with three, and of the blocks in `must`, which can't have four, the
/// moves from it too.
#[cfg_attr(not(debug_assertions), inline(always))]
fn searched<S: Simd, H: Halves<S>, const HALF: bool, const WEIGHTED: bool>(
    simd: S,
    colors: &Lanes<'_, S, H>,
    (line, totals, averages): (&Ends<S>, &Totals<S>, &[W<S>; 3]),
    (plan, must): (&Plan, M<S>),
    (weights, measured): (&Weights, bool),
) -> Found<S> {
    let Tabled { ends, values, .. } = tabled::<S, HALF>(simd, averages);
    // The average's error, less the block's own spread.
    let mut score = F::splat(simd, 0.0);
    for channel in 0..3 {
        let off = F::float_from(values[channel]) * totals.n - totals.sums[channel];
        score += colors.weights[channel] * (off * off / totals.n);
    }
    let mut found = Tried { ends, score };
    // Three colours have one start, and moves where some block can't have
    // four, which only one of a batch with pixels that don't count can't.
    let starts = if HALF {
        STARTS.split_at(1).0
    } else {
        plan.starts
    };
    let moves = if HALF && !(WEIGHTED && must.any_true()) {
        &[]
    } else {
        plan.moves
    };
    let (pairs, one) = starts.as_chunks::<2>();
    for insets in pairs {
        found.start::<_, HALF, WEIGHTED, 2>(simd, colors, (line, totals), insets);
    }
    if let [inset] = one {
        found.start::<_, HALF, WEIGHTED, 1>(simd, colors, (line, totals), &[*inset]);
    }
    for _ in 0..plan.rounds {
        found.refit::<_, HALF, WEIGHTED, 1>(simd, colors, totals, &[found.ends]);
    }
    let mut ends = found.ends;
    if !measured && moves.is_empty() {
        let none = Measured {
            error: Error::none(simd),
            words: u32x16::splat(simd, 0),
        };
        return Found { ends, is: none };
    }
    let [mut is] = colors.measured::<HALF, WEIGHTED, 1>(simd, &[ends], weights);
    for by in moves.as_chunks::<2>().0 {
        let from = [moved(simd, &ends, by[0]), moved(simd, &ends, by[1])];
        let sums = colors.placed::<HALF, WEIGHTED, 2>(simd, &from);
        let (one, _, no_one) = colors.solved::<HALF, false>(simd, totals, &sums[0]);
        let (other, _, no_other) = colors.solved::<HALF, false>(simd, totals, &sums[1]);
        let tried = colors.measured::<HALF, WEIGHTED, 2>(simd, &[one, other], weights);
        for (found, tried, one_place) in [(one, tried[0], no_one), (other, tried[1], no_other)] {
            let mut better = tried.error.under(&is.error, weights) & !one_place;
            if HALF {
                better &= must;
            }
            ends = picked(better, &found, &ends);
            is.error = tried.error.or(better, &is.error, weights);
        }
    }
    Found { ends, is }
}

/// The best endpoints of the starts tried so far.
struct Tried<S: Simd> {
    ends: Ends<S>,
    /// Their error, less the block's own spread about its average.
    score: F<S>,
}

impl<S: Simd> Tried<S> {
    /// Tries the starts that draw the ends of `line` in by each of `insets`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn start<H: Halves<S>, const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &mut self,
        simd: S,
        colors: &Lanes<'_, S, H>,
        (line, totals): (&Ends<S>, &Totals<S>),
        insets: &[[f32; 2]; N],
    ) {
        let mut from = [*line; N];
        for n in 0..N {
            from[n] = start(simd, line, insets[n]);
        }
        self.refit::<_, HALF, WEIGHTED, N>(simd, colors, totals, &from);
    }

    /// Tries the endpoints that best fit the places between each of `from`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn refit<H: Halves<S>, const HALF: bool, const WEIGHTED: bool, const N: usize>(
        &mut self,
        simd: S,
        colors: &Lanes<'_, S, H>,
        totals: &Totals<S>,
        from: &[Ends<S>; N],
    ) {
        let sums = colors.placed::<HALF, WEIGHTED, N>(simd, from);
        for sums in &sums {
            let (found, less, one_place) = colors.solved::<HALF, true>(simd, totals, sums);
            let better = less.simd_lt(self.score) & !one_place;
            self.ends = picked(better, &found, &self.ends);
            self.score = better.select(less, self.score);
        }
    }
}

/// Blocks as the fits leave them: their endpoints and what else says how
/// their pixels are coded.
struct Coded<S: Simd> {
    ends: Ends<S>,
    /// Those of three colours.
    three: M<S>,
    /// Those of one colour, at place 1.
    alone: M<S>,
    error: Error<S>,
    /// The places of the pixels of the rest, two bits each, where they are
    /// known.
    words: Option<u32x16<S>>,
}

impl<S: Simd> Coded<S> {
    /// Looks up the blocks of one colour, which is the last of their `bounds`,
    /// or black where no pixel counts: with the palette that is nearest, and
    /// of two as near the one that the vendors' roundings stray less from.
    /// Those in `must` can't have four colours.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn look_up<const WEIGHTED: bool>(
        &mut self,
        simd: S,
        batch: &Batch,
        (bounds, must): (&[[W<S>; 2]; 3], M<S>),
        (how, weights): (&How, &Weights),
    ) {
        let colors = [bounds[0][1], bounds[1][1], bounds[2][1]];
        let four = tabled::<S, false>(simd, &colors);
        let half = tabled::<S, true>(simd, &colors);
        let zero = W::splat(simd, 0);
        // The error of a pixel by each, and the most that it is by a vendor's.
        // They are a few steps off, which fits by any weights.
        let [mut four_off, mut half_off, mut four_most, mut half_most] = [zero; 4];
        for channel in 0..3 {
            let weight = W::splat(simd, how.weights[channel] as i32);
            let off = four.values[channel] - colors[channel];
            four_off += off * off * weight;
            let off = half.values[channel] - colors[channel];
            half_off += off * off * weight;
            let most = four.furthest[channel];
            four_most += most * most * weight;
            let most = half.furthest[channel];
            half_most += most * most * weight;
        }
        let mut three = must;
        if how.palettes != Palettes::Four {
            three |= half_off.simd_lt(four_off);
            three |= half_off.simd_eq(four_off) & half_most.simd_lt(four_most);
        }
        let ends = picked(three, &half.ends, &four.ends);
        self.ends = picked(self.alone, &ends, &self.ends);
        self.three |= self.alone & three;
        if how.measured {
            let mut n = u32x16::splat(simd, 16);
            if WEIGHTED {
                n = u32x16::splat(simd, 0);
                for row in &batch.counts {
                    let row = u8x64::load_array_ref(simd, row).bitcast::<u32x16<S>>();
                    n += row & u32x16::splat(simd, 0x0101_0101);
                }
                n = (n * u32x16::splat(simd, 0x0101_0101)) >> 24;
            }
            let error = three.select(half_off, four_off) * n.bitcast::<W<S>>();
            let error = Error::small(simd, error, weights);
            self.error = error.or(self.alone, &self.error, weights);
        }
    }

    /// The blocks' bytes, those with `clear` pixels giving them code 3.
    ///
    /// They are `PLAIN` where every one is of four colours and has more than
    /// one.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn packed<H: Halves<S>, const PLAIN: bool>(
        &self,
        simd: S,
        colors: &Lanes<'_, S, H>,
        clear: u32x16<S>,
        (weights, measured): (&Weights, bool),
        fits: &mut Fits,
    ) {
        let (three, alone) = if PLAIN {
            (M::splat(simd, false), M::splat(simd, false))
        } else {
            (self.three, self.alone)
        };
        let low = u32x16::splat(simd, 0x5555_5555);
        let mut words = if let Some(words) = self.words {
            words
        } else {
            let parts = three.select(F::splat(simd, 2.0), F::splat(simd, 3.0));
            let line = Line::new(simd, &self.ends, &colors.weights, parts);
            line.words(simd, colors.halves)
        };
        words = alone.select(low, words);
        let (first, second) = (number(&self.ends, 0), number(&self.ends, 1));
        // Endpoints in the other mode's order change places.
        let mut swap = first.simd_lt(second);
        let same = first.simd_eq(second);
        if !PLAIN {
            // Endpoints that are the same have one colour, which is code 0.
            words = same.select(u32x16::splat(simd, 0), words);
            swap = (swap ^ three) & !same;
        }
        // Place 0 is code 0 and the last is 1, and the places between follow.
        // In bits, the high one and the low one of a place are `h` and `l`:
        // of four colours a code's are `h ^ l` and `h`, and of three, `l` and
        // `h`.
        words = (swap & !three).select(!words, words);
        let (h, l) = ((words >> 1) & low, words & low);
        let mut codes = ((h ^ l) << 1) | h;
        if !PLAIN {
            let turned = swap.select(low & !(h | l), h);
            codes = three.select((l << 1) | turned, codes) | clear;
        }
        let front = swap.select(second, first) | (swap.select(first, second) << 16);
        let (start, rest) = front.bitcast::<u32x16<S>>().interleave(codes);
        fits.three = (three | same).to_bitmask() as u16;
        start.bitcast::<u8x64<S>>().store_array(&mut fits.halves[0]);
        rest.bitcast::<u8x64<S>>().store_array(&mut fits.halves[1]);
        if measured {
            fits.errors = self.error.numbers(weights);
        }
    }
}

/// The first or the second `end` of each block, as the number it is stored as.
#[cfg_attr(not(debug_assertions), inline(always))]
fn number<S: Simd>(ends: &Ends<S>, end: usize) -> W<S> {
    // Its bits are the highest of the value's.
    let simd = ends[0][end].token();
    let red = ends[0][end].to_int::<W<S>>() & W::splat(simd, 0xF8);
    let green = ends[1][end].to_int::<W<S>>() & W::splat(simd, 0xFC);
    let blue = ends[2][end].to_int::<W<S>>() >> 3;
    (red << 8) | (green << 3) | blue
}

/// The blocks of `batch` that can't have four colours, its transparent
/// pixels, and those of more colours than one, between `bounds`, in the
/// channels that have one of `weights`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn kinds<S: Simd, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    bounds: &[[W<S>; 2]; 3],
    weights: [u32; 3],
) -> (M<S>, u32x16<S>, M<S>) {
    let zero = u32x16::splat(simd, 0);
    let mut apart = M::splat(simd, false);
    for channel in 0..3 {
        if weights[channel] != 0 {
            let [low, high] = bounds[channel];
            apart |= high.simd_gt(low);
        }
    }
    if WEIGHTED {
        let clear = u32x16::load_array_ref(simd, &batch.clear);
        (clear.simd_gt(zero), clear, apart)
    } else {
        (M::splat(simd, false), zero, apart)
    }
}

/// The endpoint of `channel` beside the one nearest to the middle of
/// `bounds`, or that one again: the one that puts the value a third of the
/// way to it nearest to the middle, or in the blocks of `must`, the value
/// halfway.
#[cfg_attr(not(debug_assertions), inline(always))]
fn beside<S: Simd>(simd: S, channel: usize, bounds: &[W<S>; 2], must: M<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    let middle = F::float_from(bounds[0] + bounds[1]) * F::splat(simd, TOP[channel] / 510.0);
    let near = (middle + unit) - unit;
    // Half a step off at most, whichever way it goes, so that three times
    // that, or here a little less, is a step at most.
    let parts = must.select(F::splat(simd, 2.0), F::splat(simd, 2.9));
    let step = ((middle - near) * parts + unit) - unit;
    decoded(simd, channel, near + step)
}

/// [`Batch::blocks`] of `batch`, `WEIGHTED` or not, by the plan that searches
/// nothing.
#[cfg_attr(not(debug_assertions), inline(always))]
fn boxed<S: Simd, const WEIGHTED: bool>(simd: S, batch: &Batch, how: &How, fits: &mut Fits) {
    let bounds = bounds::<S, WEIGHTED>(simd, batch);
    let (must, clear, apart) = kinds::<S, WEIGHTED>(simd, batch, &bounds, how.weights);
    let colors = Lanes::of(simd, batch, batch, how.weights);
    let weights = &Weights::of(how.weights);
    let falls = colors.falling::<WEIGHTED>(simd, &bounds, how.weights);
    let mut ends = drawn_in(simd, &diagonal(&bounds, falls));
    // Where the ends come out the same but the colours are not, the middle of
    // the box is nearer to a colour between that end and the one beside it.
    let same = ends[0][0].simd_eq(ends[0][1])
        & ends[1][0].simd_eq(ends[1][1])
        & ends[2][0].simd_eq(ends[2][1]);
    if (same & apart).any_true() {
        for channel in 0..3 {
            let last = beside(simd, channel, &bounds[channel], must);
            ends[channel][1] = same.select(last, ends[channel][1]);
        }
    }
    let mut coded = Coded {
        ends,
        three: must,
        alone: !apart,
        error: Error::none(simd),
        words: None,
    };
    if how.measured {
        let [mut is] = colors.measured::<false, WEIGHTED, 1>(simd, &[ends], weights);
        if WEIGHTED && must.any_true() {
            let [three] = colors.measured::<true, WEIGHTED, 1>(simd, &[ends], weights);
            is.error = three.error.or(must, &is.error, weights);
            is.words = must.select(three.words, is.words);
        }
        coded.error = is.error;
        coded.words = Some(is.words);
    }
    if !apart.all_true() {
        coded.look_up::<WEIGHTED>(simd, batch, (&bounds, must), (how, weights));
    }
    if apart.all_true() && !coded.three.any_true() {
        coded.packed::<_, true>(simd, &colors, clear, (weights, how.measured), fits);
    } else {
        coded.packed::<_, false>(simd, &colors, clear, (weights, how.measured), fits);
    }
}

/// [`Batch::blocks`] of `batch`, `WEIGHTED` or not, by a plan that searches.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted<S: Simd, const WEIGHTED: bool>(
    simd: S,
    batch: &Batch,
    plan: &Plan,
    how: &How,
    fits: &mut Fits,
) {
    let zero = F::splat(simd, 0.0);
    let bounds = bounds::<S, WEIGHTED>(simd, batch);
    let (must, clear, apart) = kinds::<S, WEIGHTED>(simd, batch, &bounds, how.weights);
    let split = Split([
        split(simd, &batch.rows[0]),
        split(simd, &batch.rows[1]),
        split(simd, &batch.rows[2]),
    ]);
    let colors = Lanes::of(simd, batch, &split, how.weights);
    let weights = &Weights::of(how.weights);
    let mut coded = Coded {
        ends: [[zero; 2]; 3],
        three: must,
        alone: !apart,
        error: Error::none(simd),
        words: None,
    };
    if apart.any_true() {
        let totals = colors.totals::<WEIGHTED>(simd);
        let falls = colors.falling::<WEIGHTED>(simd, &bounds, how.weights);
        let ends = diagonal(&bounds, falls);
        let mut line = [[zero; 2]; 3];
        let mut averages = [W::splat(simd, 0); 3];
        let (n, half) = (totals.n.max(F::splat(simd, 1.0)), F::splat(simd, 0.5));
        for channel in 0..3 {
            let [a, b] = ends[channel];
            line[channel] = [F::float_from(a), F::float_from(b)];
            averages[channel] = (totals.sums[channel] / n + half).to_int();
        }
        let from = (&line, &totals, &averages);
        let measured = (weights, how.measured || plan.both);
        let both = plan.both && how.palettes != Palettes::Four;
        let mut words = u32x16::splat(simd, 0);
        if !(WEIGHTED && must.all_true()) {
            let found =
                searched::<S, _, false, WEIGHTED>(simd, &colors, from, (plan, must), measured);
            (coded.ends, coded.error) = (found.ends, found.is.error);
            words = found.is.words;
        }
        if both || WEIGHTED && must.any_true() {
            let found =
                searched::<S, _, true, WEIGHTED>(simd, &colors, from, (plan, must), measured);
            if both {
                coded.three |= found.is.error.under(&coded.error, weights);
            }
            coded.ends = picked(coded.three, &found.ends, &coded.ends);
            coded.error = found.is.error.or(coded.three, &coded.error, weights);
            words = coded.three.select(found.is.words, words);
        }
        if measured.1 && plan.moves.is_empty() {
            coded.words = Some(words);
        }
    }
    if !apart.all_true() {
        // Of a block the searches took, only this says how many colours it has.
        coded.three = (coded.three & apart) | must;
        coded.look_up::<WEIGHTED>(simd, batch, (&bounds, must), (how, weights));
    }
    if apart.all_true() && !coded.three.any_true() {
        coded.packed::<_, true>(simd, &colors, clear, (weights, how.measured), fits);
    } else {
        coded.packed::<_, false>(simd, &colors, clear, (weights, how.measured), fits);
    }
}
