//! Blocks of one channel: grey ones, red, green and blue equal on every
//! pixel the image has; ones of one colour that varies, the other two each
//! one odd value on every pixel, as in maps that pack a channel or two of
//! constants; and greys with a tint, red and blue each one distance from
//! green on every pixel, as metals and plasters often are. Every pixel is
//! opaque. They are coded as one channel in mode 6: a grey block's three
//! colours given the same endpoints, so that they decode grey, a constant
//! colour the same value at both ends, and a tinted block's colours the
//! channel's ends moved by their distances.
//!
//! Ends being odd, a tinted block's colours an even distance apart move
//! exactly with one another, and those an odd distance from them cannot:
//! their ends are the odd values nearest the moved ones that decode
//! nearest. The channel searched is of the colours, of the two kinds, that
//! weigh more, so that the error falls in those that weigh less.
//!
//! Mode 6 stores seven bits of each channel of an endpoint and a P-bit
//! under all four: an endpoint is eight bits whose lowest is the P-bit. An
//! opaque block's alpha of 255 needs the P-bit set at both ends, so the
//! ends are odd values, and alpha decodes 255 at every pixel, as does an
//! odd constant. The sixteen levels lie between the two ends by the
//! format's weights, a pixel takes the level nearest it, and two pixels of
//! one value take the same level: grey in, grey out.
//!
//! # The search
//!
//! The ends are found among few pairs, each scored exactly by the levels
//! the decoder makes:
//!
//! - Four pairs from the block's least and most values: the odd value at
//!   or under the least, and the one two under it, against the odd value
//!   at or over the most, and the one two over it. Between two ends up to
//!   fifteen apart every whole number is a level, so a block whose values
//!   span that little is coded exactly by the first.
//! - Where none of the four is exact, four more from one round of least
//!   squares: the ends that best fit the pixels at the indices of the best
//!   pair so far, each rounded to the odd value under it and the one over.
//! - Where none of those is exact either, a step from the best pair so far:
//!   each end moved to the next odd value down and up, the other held.
//!
//! The first pair of the least error is kept, the search stopping at an
//! exact one. A grey block of two values that mode 6 does not code exactly,
//! as one of 0 and 1 is not, is coded exactly in mode 3 ([`two`]). Scoring a pair is a few dozen operations on sixteen bytes:
//! each pixel's level is found by halving among the midpoints between the
//! levels, and its error is the square of its distance to it. All of it is
//! whole numbers, so every SIMD level makes the same bytes.

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, mask8x64, mask16x32, u8x16, u8x64, u16x8, u16x32};

use crate::bc7::block::{Block, Mode};
use crate::bc7::encode::fit::Fitted;
use crate::bc7::encode::scalar::interpolate;
use crate::bc7::encode::texels::Texels;

/// The weights of mode 6's sixteen indices, of 64.
const WEIGHTS: [u8; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// The most squared error, in the channel's units, of a block of one
/// channel coded as one that the quickest effort settles where it is not
/// exact: its own block would better a few units at the cost of a whole
/// estimate and fit. Not a block with a value of 0, which no level between
/// odd ends is: its own block may code it exactly. Over it, and at the
/// other efforts, an effort keeps its own block where that is better and of
/// another mode.
const NEAR: u32 = 16;

/// [`WEIGHTS`] in sixteen bits, twice: two pairs' worth.
const WIDE: [u16; 32] = {
    let mut wide = [0; 32];
    let mut at = 0;
    while at < 32 {
        wide[at] = WEIGHTS[at % 16] as u16;
        at += 1;
    }
    wide
};

/// For each byte of sixteen, the next's place, the last's its own: four
/// times.
const NEXT: [u8; 64] = {
    let mut next = [0; 64];
    let mut at = 0;
    while at < 64 {
        next[at] = if at % 16 == 15 {
            15
        } else {
            (at % 16 + 1) as u8
        };
        at += 1;
    }
    next
};

/// A block of one channel: the channel's value at each pixel, the pixels
/// the image has, a bit each, the colours that take it, a bit each, the
/// seven bits stored of each other colour, its one value halved, and how
/// far each colour lies from the channel on every pixel, of a grey with a
/// tint.
#[derive(Clone, Copy)]
pub(crate) struct Grey {
    pub(crate) x: [u8; 16],
    pub(crate) mask: u16,
    channels: u8,
    fixed: [u8; 3],
    shift: [i16; 3],
}

impl Grey {
    /// `texels` as a block of one channel, where it is one, opaque.
    pub(crate) fn of(texels: &Texels) -> Option<Self> {
        let mut planes = [[0u8; 16]; 4];
        for pixel in 0..16 {
            for (channel, plane) in planes.iter_mut().enumerate() {
                plane[pixel] = texels.rgba[pixel][channel];
            }
        }
        dispatch!(Level::baseline(), simd => Self::of_planes(
            simd,
            &planes.map(|plane| u8x16::from_slice(simd, &plane)),
            texels.mask,
        ))
    }

    /// The block whose channels are `planes`, the pixels of `mask` those
    /// the image has, as a block of one channel, where it is one, opaque.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn of_planes<S: Simd>(simd: S, planes: &[u8x16<S>; 4], mask: u16) -> Option<Self> {
        // No closure over vectors: it would be built without the caller's
        // instruction set.
        let lacking = !mask;
        let opaque = planes[3].simd_eq(u8x16::splat(simd, 255)).to_bitmask() as u16;
        if opaque | lacking != u16::MAX {
            return None;
        }
        let red_green = planes[0].simd_eq(planes[1]).to_bitmask() as u16;
        let green_blue = planes[1].simd_eq(planes[2]).to_bitmask() as u16;
        let mut x = [[0u8; 16]; 3];
        planes[0].store_slice(&mut x[0]);
        if red_green & green_blue | lacking == u16::MAX {
            return Some(Self {
                x: x[0],
                mask,
                channels: 0b111,
                fixed: [0; 3],
                shift: [0; 3],
            });
        }
        planes[1].store_slice(&mut x[1]);
        planes[2].store_slice(&mut x[2]);
        // A grey with a tint: red and blue each one distance from green on
        // every pixel. Alike modulo 256 first, in vectors, which few blocks
        // are; then as numbers.
        let first = mask.trailing_zeros() as usize & 15;
        let red_apart = planes[0] - planes[1];
        let blue_apart = planes[2] - planes[1];
        let alike = red_apart
            .simd_eq(u8x16::splat(simd, x[0][first].wrapping_sub(x[1][first])))
            .to_bitmask() as u16
            & blue_apart
                .simd_eq(u8x16::splat(simd, x[2][first].wrapping_sub(x[1][first])))
                .to_bitmask() as u16;
        let apart = |channel: usize| i16::from(x[channel][first]) - i16::from(x[1][first]);
        let (red, blue) = (apart(0), apart(2));
        let tinted = alike | lacking == u16::MAX
            && (0..16).all(|pixel| {
                mask >> pixel & 1 == 0
                    || i16::from(x[0][pixel]) - i16::from(x[1][pixel]) == red
                        && i16::from(x[2][pixel]) - i16::from(x[1][pixel]) == blue
            });
        if tinted {
            return Some(Self {
                x: x[1],
                mask,
                channels: 0b111,
                fixed: [0; 3],
                shift: [red, 0, blue],
            });
        }
        // One colour that varies, the other two each one odd value.
        let first = mask.trailing_zeros() as usize;
        let mut fixed = [0u8; 3];
        let mut varying = None;
        for (channel, fixed) in fixed.iter_mut().enumerate() {
            let x = x[channel];
            let value = x[first & 15];
            let same = planes[channel]
                .simd_eq(u8x16::splat(simd, value))
                .to_bitmask() as u16;
            if same | lacking == u16::MAX {
                if value & 1 == 0 {
                    return None;
                }
                *fixed = value >> 1;
            } else if varying.replace((channel, x)).is_some() {
                return None;
            }
        }
        let (channel, x) = varying?;
        Some(Self {
            x,
            mask,
            channels: 1 << channel,
            fixed,
            shift: [0; 3],
        })
    }
}

/// A grey block coded: its bytes, and its error, each colour's by its
/// weight; and its ends and indices as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Coded {
    pub(crate) bytes: [u8; 16],
    pub(crate) error: u64,
    /// Whether the rule settles the block: its error within [`NEAR`], and
    /// none of its values 0.
    pub(crate) near: bool,
    ends: [[u8; 4]; 2],
    indices: [u8; 16],
}

impl Coded {
    /// The block's fields.
    pub(crate) fn block(&self) -> Block {
        let mut block = Block::new(Mode::ALL[6]);
        block.endpoints[0] = self.ends;
        block.p_bits[0] = [1, 1];
        block.indices = self.indices;
        block
    }
}

/// A grey block of exactly two values coded exactly in mode 3, by the
/// partition into two of its first choice: each subset's ends the two
/// values, each stored as its seven high bits and its P-bit, and each pixel
/// at the end of its own value. Mode 6's ends are odd, and an even value
/// only its levels between them reach.
pub(crate) fn two(grey: &Grey) -> Option<Block> {
    if grey.channels != 0b111 || grey.shift != [0; 3] {
        return None;
    }
    let (mut least, mut most) = (u8::MAX, 0);
    for pixel in 0..16 {
        if grey.mask >> pixel & 1 != 0 {
            least = least.min(grey.x[pixel]);
            most = most.max(grey.x[pixel]);
        }
    }
    let mut block = Block::new(Mode::ALL[3]);
    for pixel in 0..16 {
        if grey.mask >> pixel & 1 != 0 {
            let value = grey.x[pixel];
            if value != least && value != most {
                return None;
            }
            block.indices[pixel] = if value == most { 3 } else { 0 };
        }
    }
    for subset in 0..2 {
        block.endpoints[subset] = [
            [least >> 1, least >> 1, least >> 1, 0],
            [most >> 1, most >> 1, most >> 1, 0],
        ];
        block.p_bits[subset] = [least & 1, most & 1];
    }
    block.order_anchors();
    Some(block)
}

/// [`code`] at the machine's best vectors, to the same bytes as at any, as
/// a fit, and whether the rule settles it ([`NEAR`]).
pub(crate) fn fitted(grey: &Grey, weights: &[u32; 4]) -> (Fitted, bool) {
    let coded = dispatch!(crate::decode::best(), simd => code(simd, grey, weights));
    let fitted = Fitted {
        block: coded.block(),
        error: coded.error,
    };
    (fitted, coded.near)
}

/// The pixels' levels at two ends, and their squared error.
struct Scored<S: Simd> {
    error: u32,
    ends: [u8; 2],
    indices: u8x16<S>,
}

/// `grey` coded in mode 6 by the search, its error weighed by the colour
/// weights of `weights`. Out of line, built for
/// `simd`'s instruction set inside [`Simd::vectorize`]: few blocks are of
/// one channel, and the search inlined would crowd the loop over every
/// block.
#[inline(never)]
pub(crate) fn code<S: Simd>(simd: S, grey: &Grey, weights: &[u32; 4]) -> Coded {
    simd.vectorize(
        #[inline(always)]
        || search(simd, grey, weights),
    )
}

/// [`code`] in its caller's instruction set: every function of vectors
/// here is inlined into it, and none is a closure, which would be built
/// without it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn search<S: Simd>(simd: S, grey: &Grey, weights: &[u32; 4]) -> Coded {
    let (values, shift) = based(grey, weights);
    let x = u8x16::from_slice(simd, &values);
    // The pixels the image has, a byte of all ones each; the values the
    // least and most are taken of, a pixel it lacks at one it has.
    let (present, filled) = if grey.mask == u16::MAX {
        (u8x16::splat(simd, 0xFF), x)
    } else {
        let mut present = [0u8; 16];
        for (pixel, present) in present.iter_mut().enumerate() {
            *present = if grey.mask >> pixel & 1 != 0 { 0xFF } else { 0 };
        }
        let present = u8x16::from_slice(simd, &present);
        let first = u8x16::splat(simd, values[grey.mask.trailing_zeros() as usize & 15]);
        (present, (x & present) | (first & !present))
    };
    let (least, most) = (filled.reduce_min(), filled.reduce_max());
    // The odd values at or under the least, or 1, and at or over the most.
    let low = (i32::from(least | 1) - 2 * i32::from(least & 1 == 0)).max(1);
    let high = i32::from(most | 1);
    // Four pairs of ends at a time, a pair to each sixteen bytes.
    let twice = simd.combine_u8x16(x, x);
    let x = simd.combine_u8x32(twice, twice);
    let twice = simd.combine_u8x16(present, present);
    let pixels = (x, simd.combine_u8x32(twice, twice));
    let mut best: Option<Scored<S>> = None;
    let pairs = [
        [low, high],
        [low, high + 2],
        [low - 2, high],
        [low - 2, high + 2],
    ];
    keep(simd, &mut best, &four(simd, pixels, pairs));
    refined(simd, (&values, grey.mask), pixels, &mut best);
    // The first pair is always scored: its ends are odd and in range.
    let Some(best) = best else {
        unreachable!("the least and most values' odd neighbours are in range");
    };
    // Each colour's ends and error: the channel's where it takes it at no
    // distance; its own odd value at both ends where it is constant, exact;
    // and where it lies some distance off, the odd ends nearest the
    // channel's moved by it, as they decode at the channel's indices.
    let mut indices = [0u8; 16];
    best.indices.store_slice(&mut indices);
    let mut ends = [[0u8; 2]; 3];
    let mut error = 0u64;
    for (channel, &weight) in weights[..3].iter().enumerate() {
        let weight = u64::from(weight);
        if grey.channels >> channel & 1 == 0 {
            let value = grey.fixed[channel] << 1 | 1;
            ends[channel] = [value, value];
        } else if shift[channel] == 0 {
            ends[channel] = best.ends;
            error += weight * u64::from(best.error);
        } else {
            let (pair, own) = moved((&values, grey.mask), &indices, best.ends, shift[channel]);
            ends[channel] = pair;
            error += weight * u64::from(own);
        }
    }
    let (bytes, stored, indices) = packed(&ends, best.indices, present);
    Coded {
        bytes,
        error,
        near: shift == [0; 3] && best.error <= NEAR && least != 0,
        ends: stored,
        indices,
    }
}

/// The channel `grey`'s search fits, and each colour's distance from it on
/// every pixel. A grey block, or one of a colour and two constants, is fit
/// as it is. A grey with a tint is fit in one of its colours: green, or
/// where the colours an odd distance from green weigh more by `weights`,
/// the first of them. The colours an even distance from that one take its
/// ends moved by whole odd values, exact as it is; the others cannot,
/// their ends being odd too.
fn based(grey: &Grey, weights: &[u32; 4]) -> ([u8; 16], [i16; 3]) {
    if grey.shift == [0; 3] {
        return (grey.x, [0; 3]);
    }
    let odd = |channel: usize| grey.shift[channel] & 1 != 0;
    let (mut even_weight, mut odd_weight) = (0u64, 0u64);
    for (channel, &weight) in weights[..3].iter().enumerate() {
        if odd(channel) {
            odd_weight += u64::from(weight);
        } else {
            even_weight += u64::from(weight);
        }
    }
    let base = if odd_weight > even_weight {
        (0..3).find(|&channel| odd(channel)).unwrap_or(1)
    } else {
        1
    };
    let by = grey.shift[base];
    // A pixel the image lacks may fall outside a byte: its value is not
    // read.
    let values = grey.x.map(|value| (i16::from(value) + by) as u8);
    (values, grey.shift.map(|shift| shift - by))
}

/// The ends of a colour `by` off the channel `values`, of whose pixels
/// those of `mask` count: of the odd values within two of each of `ends`
/// moved by `by` (or the nearest in range), the pair of least squared
/// error as they decode at the channel's `indices`, the first of two alike;
/// and that error.
fn moved(
    (values, mask): (&[u8; 16], u16),
    indices: &[u8; 16],
    ends: [u8; 2],
    by: i16,
) -> ([u8; 2], u32) {
    let near = |end: u8| {
        let at = i16::from(end) + by;
        let (mut out, mut count) = ([0u8; 3], 0);
        for value in at - 2..=at + 2 {
            if value & 1 == 1 && (1..=255).contains(&value) {
                out[count] = value as u8;
                count += 1;
            }
        }
        if count == 0 {
            out[0] = if at < 1 { 1 } else { 255 };
            count = 1;
        }
        (out, count)
    };
    let (lows, low_count) = near(ends[0]);
    let (highs, high_count) = near(ends[1]);
    let mut best = ([lows[0], highs[0]], u32::MAX);
    for &a in &lows[..low_count] {
        for &b in &highs[..high_count] {
            let mut error = 0u32;
            for pixel in 0..16 {
                if mask >> pixel & 1 != 0 {
                    let w = u32::from(WEIGHTS[usize::from(indices[pixel] & 15)]);
                    let level = interpolate(u32::from(a), u32::from(b), w);
                    let value = i32::from(values[pixel]) + i32::from(by);
                    let d = value.abs_diff(level as i32);
                    error += d * d;
                }
            }
            if error < best.1 {
                best = ([a, b], error);
            }
        }
    }
    best
}

/// `best` refined while it is not exact: four pairs from one round of
/// least squares at its indices, then a step of each end of the best to
/// the next odd value either way, the other held.
#[cfg_attr(not(debug_assertions), inline(always))]
fn refined<S: Simd>(
    simd: S,
    grey: (&[u8; 16], u16),
    pixels: (u8x64<S>, u8x64<S>),
    best: &mut Option<Scored<S>>,
) {
    let Some(found) = best.as_ref() else {
        return;
    };
    if found.error == 0 {
        return;
    }
    let Some([a, b]) = solved(simd, grey, found.indices) else {
        return;
    };
    let pairs = [[a[0], b[0]], [a[0], b[1]], [a[1], b[0]], [a[1], b[1]]];
    keep(simd, best, &four(simd, pixels, pairs));
    let Some(found) = best.as_ref() else {
        return;
    };
    if found.error == 0 {
        return;
    }
    let [a, b] = found.ends.map(i32::from);
    let pairs = [[a - 2, b], [a + 2, b], [a, b - 2], [a, b + 2]];
    keep(simd, best, &four(simd, pixels, pairs));
}

/// Four pairs of ends scored at once, each as the decoder makes its
/// levels: the ends of each, in order, its squared error, infinity where
/// they are out of range, and each pixel's index at each, a pair to each
/// sixteen bytes.
struct Four<S: Simd> {
    errors: [u32; 4],
    ends: [[u8; 2]; 4],
    indices: u8x64<S>,
}

/// The pairs of ends `pairs`, each in either order, scored at once for
/// the pixels `x`, four times over, of which those of `present` count.
#[cfg_attr(not(debug_assertions), inline(always))]
fn four<S: Simd>(simd: S, (x, present): (u8x64<S>, u8x64<S>), pairs: [[i32; 2]; 4]) -> Four<S> {
    let mut ends = [[1u8; 2]; 4];
    let mut valid = [false; 4];
    for ((ends, valid), pair) in ends.iter_mut().zip(&mut valid).zip(&pairs) {
        let [a, b] = [pair[0].min(pair[1]), pair[0].max(pair[1])];
        if a >= 1 && b <= 255 {
            *ends = [a as u8, b as u8];
            *valid = true;
        }
    }
    // The levels: each pair's first end plus each weight's share of its
    // span, rounded as the decoder rounds, `(64 - w) * a + w * b + 32 >> 6`
    // being `a + (w * (b - a) + 32 >> 6)`.
    let span = |k: usize| u16::from(ends[k][1] - ends[k][0]);
    let halves = mask16x32::from_bitmask(simd, 0xFFFF);
    let first = halves.select(u16x32::splat(simd, span(0)), u16x32::splat(simd, span(1)));
    let second = halves.select(u16x32::splat(simd, span(2)), u16x32::splat(simd, span(3)));
    let weights = u16x32::from_slice(simd, &WIDE);
    let half = u16x32::splat(simd, 32);
    let first = (weights * first + half) >> 6;
    let second = (weights * second + half) >> 6;
    let mut base = u8x64::splat(simd, ends[3][0]);
    for (k, under) in [(2, 48u32), (1, 32), (0, 16)] {
        let lanes = mask8x64::from_bitmask(simd, (1u64 << under) - 1);
        base = lanes.select(u8x64::splat(simd, ends[k][0]), base);
    }
    let levels = simd.narrow_u16x32(first, second) + base;
    // The midpoints between each level and the next, rounded up: a pixel at
    // or over one is at least as near the next level.
    let next = simd.swizzle_dyn_within_blocks_u8x64(levels, u8x64::from_slice(simd, &NEXT));
    let one = u8x64::splat(simd, 1);
    let mids = (levels >> 1) + (next >> 1) + ((levels | next) & one);
    // Each pixel's index, the count of midpoints at or under it, found by
    // halving: the midpoints rise with the index.
    let mut indices = u8x64::splat(simd, 0);
    for step in [8u8, 4, 2, 1] {
        let at = indices + u8x64::splat(simd, step - 1);
        let probe = simd.swizzle_dyn_within_blocks_u8x64(mids, at);
        let over = x.simd_ge(probe);
        indices += over.select(u8x64::splat(simd, step), u8x64::splat(simd, 0));
    }
    let decoded = simd.swizzle_dyn_within_blocks_u8x64(levels, indices);
    let distance = (x.max(decoded) - x.min(decoded)) & present;
    let (first, second) = simd.widening_mul_u8x64(distance, distance);
    let mut lanes = [[0u32; 16]; 2];
    simd.pairwise_widening_add_u16x32(first)
        .store_slice(&mut lanes[0]);
    simd.pairwise_widening_add_u16x32(second)
        .store_slice(&mut lanes[1]);
    let mut errors = [u32::MAX; 4];
    for (k, error) in errors.iter_mut().enumerate() {
        if valid[k] {
            let half = &lanes[k / 2][8 * (k % 2)..8 * (k % 2) + 8];
            *error = half.iter().sum();
        }
    }
    Four {
        errors,
        ends,
        indices,
    }
}

/// `best` made the first of the least error of itself and the pairs of
/// `four`, in that order.
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep<S: Simd>(simd: S, best: &mut Option<Scored<S>>, four: &Four<S>) {
    let mut kept = None;
    let mut least = best.as_ref().map_or(u32::MAX, |best| best.error);
    for (k, &error) in four.errors.iter().enumerate() {
        if error < least || best.is_none() && kept.is_none() && error != u32::MAX {
            (kept, least) = (Some(k), error);
        }
    }
    let Some(k) = kept else {
        return;
    };
    let (low, high) = simd.split_u8x64(four.indices);
    let (block0, block1) = simd.split_u8x32(low);
    let (block2, block3) = simd.split_u8x32(high);
    *best = Some(Scored {
        error: least,
        ends: four.ends[k],
        indices: [block0, block1, block2, block3][k],
    });
}

/// The ends that fit the channel `values`, of whose pixels those of `mask`
/// count, best by least squares at `indices`, each as the odd values under
/// and over it; none where every pixel has one index.
///
/// With `n` pixels whose values sum to `s`, weights `w` (of 64) summing to
/// `W1` with squares summing to `W2`, and `Q` the sum of `w * (n * x - s)`,
/// the ends are `(s * D - Q * W1) / (n * D)` and `(s * D + Q * (64 * n -
/// W1)) / (n * D)`, with `D = n * W2 - W1^2`: whole numbers to the last
/// division, which is floored exactly.
#[cfg_attr(not(debug_assertions), inline(always))]
fn solved<S: Simd>(
    simd: S,
    (values, mask): (&[u8; 16], u16),
    indices: u8x16<S>,
) -> Option<[[i32; 2]; 2]> {
    let weights = simd.swizzle_dyn_u8x16(u8x16::from_slice(simd, &WEIGHTS), indices);
    let mut w = [0u8; 16];
    weights.store_slice(&mut w);
    let (mut n, mut s, mut w1, mut w2) = (0i64, 0i64, 0i64, 0i64);
    for pixel in 0..16 {
        if mask >> pixel & 1 != 0 {
            let weight = i64::from(w[pixel]);
            n += 1;
            s += i64::from(values[pixel]);
            w1 += weight;
            w2 += weight * weight;
        }
    }
    let d = n * w2 - w1 * w1;
    if d == 0 {
        return None;
    }
    let mut q = 0i64;
    for pixel in 0..16 {
        if mask >> pixel & 1 != 0 {
            q += i64::from(w[pixel]) * (n * i64::from(values[pixel]) - s);
        }
    }
    let under = |numerator: i64| {
        let floor = numerator.div_euclid(n * d);
        let odd = floor - i64::from(floor & 1 == 0);
        [odd as i32, odd as i32 + 2]
    };
    Some([under(s * d - q * w1), under(s * d + q * (64 * n - w1))])
}

/// The mode 6 block of each colour's odd `ends` and the pixels' `indices`,
/// of which those of `present` count: each end's seven bits, alpha at its
/// most, both P-bits set, the ends swapped and the indices turned over
/// where the first pixel's would have its high bit set, which the format
/// leaves unstored.
#[cfg_attr(not(debug_assertions), inline(always))]
fn packed<S: Simd>(
    ends: &[[u8; 2]; 3],
    indices: u8x16<S>,
    present: u8x16<S>,
) -> ([u8; 16], [[u8; 4]; 2], [u8; 16]) {
    // A pixel the image lacks at index 0, so that what it holds changes
    // nothing.
    let simd = indices.simd;
    let mut indices = indices & present;
    let mut first = [0u8; 16];
    indices.store_slice(&mut first);
    let swap = first[0] >= 8;
    if swap {
        indices = u8x16::splat(simd, 15) - indices;
    }
    let mut stored = [[127u8; 4]; 2];
    for (channel, &[a, b]) in ends.iter().enumerate() {
        let (a, b) = if swap { (b, a) } else { (a, b) };
        stored[0][channel] = a >> 1;
        stored[1][channel] = b >> 1;
    }
    let ends = stored;
    // Mode 6's bit, then each channel's two ends of seven bits, the two
    // P-bits, and the indices: the first pixel's three bits, each other's
    // four. Each two pixels' indices are made one byte, low pixel low.
    let mut bits = 1u128 << 6;
    for channel in 0..4 {
        let pair = u128::from(ends[0][channel]) | u128::from(ends[1][channel]) << 7;
        bits |= pair << (7 + 14 * channel);
    }
    bits |= 0b11 << 63;
    let pairs: u16x8<S> = indices.bitcast();
    let nibbles = simd.narrow_u16x8(pairs | (pairs >> 4), u16x8::splat(simd, 0));
    let mut packed = [0u8; 16];
    nibbles.store_slice(&mut packed);
    let mut low = [0u8; 8];
    low.copy_from_slice(&packed[..8]);
    let nibbles = u64::from_le_bytes(low);
    bits |= u128::from(nibbles & 7 | nibbles >> 4 << 3) << 65;
    let bytes = bits.to_le_bytes();
    let mut indices_out = [0u8; 16];
    indices.store_slice(&mut indices_out);
    let indices = indices_out;
    let coded = (bytes, ends, indices);
    debug_assert_eq!(
        Ok(bytes),
        Coded {
            bytes,
            error: 0,
            near: true,
            ends,
            indices
        }
        .block()
        .pack(),
        "a block of one channel packed as the format's fields"
    );
    coded
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look random, the same on every run.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
    }

    /// A block of one channel of kind `kind`: grey, of spreads from a few
    /// values to all of them; grey of two values; one colour varying, the
    /// others odd constants; or a grey with a tint, red and blue each some
    /// distance from green on every pixel. Some lack pixels.
    fn made(kind: u32, random: &mut Random) -> Texels {
        let tint = [
            (random.next() % 61) as i32 - 30,
            (random.next() % 61) as i32 - 30,
        ];
        let spread = if kind % 4 == 3 {
            [3, 15, 40, 190][(random.next() % 4) as usize]
        } else {
            [3, 15, 40, 255][(random.next() % 4) as usize]
        };
        let low = if kind % 4 == 3 {
            30 + random.next() % (196 - spread)
        } else {
            random.next() % (256 - spread)
        };
        let two = [low as u8, (low + spread) as u8];
        let channel = (random.next() % 3) as usize;
        let fixed = [(random.next() | 1) as u8, (random.next() | 1) as u8];
        let mut rgba = [[0u8; 4]; 16];
        for texel in &mut rgba {
            let value = match kind % 4 {
                1 => two[(random.next() % 2) as usize],
                _ => (low + random.next() % (spread + 1)) as u8,
            };
            *texel = match kind % 4 {
                2 => {
                    let mut texel = [fixed[0], fixed[1], fixed[1], 255];
                    texel[channel] = value;
                    texel
                }
                3 => {
                    let at = |by: i32| (i32::from(value) + by) as u8;
                    [at(tint[0]), value, at(tint[1]), 255]
                }
                _ => [value, value, value, 255],
            };
        }
        let mask = if random.next().is_multiple_of(4) {
            (random.next() as u16) | 1
        } else {
            u16::MAX
        };
        Texels { rgba, mask }
    }

    /// A block of one channel is coded to the same bytes at every SIMD
    /// level; it decodes with its channel's colours equal where they were,
    /// its other colours as they were, and alpha 255; and its error is
    /// the decoder's, and it is not settled near with a value of 0, nor
    /// with a tint. A grey block of two values is coded exactly in mode 3.
    /// A grey with a tint whose colours lie even distances apart is coded
    /// at most at its channel's error in each.
    #[test]
    fn a_block_of_one_channel_is_coded_alike_at_every_level_as_it_decodes() {
        let best = Level::try_detect().unwrap_or(Level::baseline());
        let levels = [best, Level::baseline(), Level::fallback()];
        let mut random = Random(17);
        let weights = [3, 5, 2, 7];
        let (mut grey, mut exact) = (0, 0);
        for kind in 0..3000 {
            let texels = made(kind, &mut random);
            if texels.solid().is_some() {
                continue;
            }
            let Some(one) = Grey::of(&texels) else {
                unreachable!("a block made of one channel");
            };
            let coded = levels.map(|level| dispatch!(level, simd => code(simd, &one, &weights)));
            assert_eq!(coded[0], coded[1], "{texels:?}");
            assert_eq!(coded[0], coded[2], "{texels:?}");
            let coded = coded[0];
            let decoded = crate::bc7::reference::texels(&coded.bytes);
            assert_eq!(texels.error(&decoded, &weights), coded.error);
            assert_eq!(Ok(coded.bytes), coded.block().pack());
            let zero = texels.present().any(|texel| texel[..3].contains(&0));
            assert!(!(zero && coded.near), "{texels:?}");
            let tinted = one.shift != [0; 3];
            assert!(!(tinted && coded.near), "{texels:?}");
            let inside = texels
                .present()
                .all(|texel| texel[..3].iter().all(|value| (3..=252).contains(value)));
            if tinted && inside && one.shift.iter().all(|shift| shift & 1 == 0) {
                // Every colour an even distance from green, and far enough
                // from the ends of the range: each may take the channel's
                // ends moved, at its error.
                let alone = Grey {
                    shift: [0; 3],
                    channels: 0b010,
                    ..one
                };
                let green = dispatch!(levels[0], simd => code(simd, &alone, &weights));
                let colours = u64::from(weights[0] + weights[1] + weights[2]);
                assert!(
                    coded.error <= green.error / u64::from(weights[1]) * colours,
                    "{texels:?}"
                );
            }
            for (c, d) in [(0, 1), (0, 2), (1, 2)] {
                let tied = texels.present().all(|texel| texel[c] == texel[d]);
                for (pixel, out) in decoded.iter().enumerate() {
                    if texels.has(pixel) {
                        assert_eq!(out[3], 255);
                        assert!(!tied || out[c] == out[d], "{texels:?}");
                    }
                }
            }
            if let Some(block) = two(&one) {
                grey += 1;
                exact += u32::from(coded.error == 0);
                let bytes = block.bytes();
                assert_eq!(Ok(bytes), block.pack());
                assert_eq!(
                    texels.error(&crate::bc7::reference::texels(&bytes), &weights),
                    0
                );
            }
        }
        assert!(
            grey > 100 && exact < grey,
            "{grey} of two values, {exact} exact in mode 6"
        );
    }
}
