//! The line a block's colours are fitted to: its two [endpoints](Ends), as
//! they decode, and the places between them ([`Line`]).

use fearless_simd::prelude::*;
use fearless_simd::{u8x16, u8x64, u32x16};

use super::batch::Halves;
use super::{F, I, INSET, M, W};
use crate::s3tc::palette::BITS;

/// 1.5 times 2^23: a float of that size has a unit for its last bit. A number
/// under 2^22 added to it is rounded to a whole one, of two as near the even,
/// and the sum's low bits are that number's.
const ROUND: f32 = 12_582_912.0;

/// A colour's place is found by a product in 16 bits, this many of them after
/// the point. That leaves the places from -8 to 8, and no colour the search
/// asks about lies further out but by endpoints that fit nothing.
const PLACES: u32 = 12;

/// A block's endpoints a lane, each channel's two as the values they decode
/// to: whole numbers.
pub(super) type Ends<S> = [[F<S>; 2]; 3];

/// The greatest endpoint of each channel, as it is stored.
const TOP: [f32; 3] = [31.0, 63.0, 31.0];

/// How a line gives a colour its place.
#[derive(Clone, Copy)]
pub(super) struct Line<S: Simd> {
    /// What each channel is multiplied by, of [`PLACES`] bits after the point.
    by: [I<S>; 3],
    /// What is added, a half for rounding with it.
    bias: I<S>,
    /// The last place.
    last: I<S>,
}

/// The low sixteen bits of each of `x`, as both of a block's 16-bit numbers.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn both<S: Simd>(simd: S, x: W<S>) -> I<S> {
    const TWICE: [u8; 16] = [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13];
    let twice = u8x64::block_splat(u8x16::load_array_ref(simd, &TWICE));
    let x = x.bitcast::<u8x64<S>>().swizzle_dyn_within_blocks(twice);
    x.bitcast()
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
pub(super) fn nearest<S: Simd>(simd: S, channel: usize, x: F<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    let x = (x * F::splat(simd, TOP[channel] / 255.0))
        .max(F::splat(simd, 0.0))
        .min(F::splat(simd, TOP[channel]));
    decoded(simd, channel, (x + unit) - unit)
}

/// How many parts the way between the endpoints has.
pub(super) const fn parts<const HALF: bool>() -> f32 {
    if HALF { 2.0 } else { 3.0 }
}

impl<S: Simd> Line<S> {
    /// The line between `ends` with `parts` between them, by `weights`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn new(simd: S, ends: &Ends<S>, weights: &[F<S>; 3], parts: F<S>) -> Self {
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
    pub(super) fn places<H: Halves<S>>(&self, simd: S, halves: H, half: usize) -> I<S> {
        let red = halves.half(simd, 0, half) * self.by[0];
        let green = halves.half(simd, 1, half) * self.by[1];
        let blue = halves.half(simd, 2, half) * self.by[2];
        let sum = (red + self.bias) + (green + blue);
        (sum >> PLACES).max(I::splat(simd, 0)).min(self.last)
    }

    /// Two bits for each pixel's place, the first pixel's the lowest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn words<H: Halves<S>>(&self, simd: S, halves: H) -> u32x16<S> {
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
pub(super) fn packed_places<S: Simd>(simd: S, even: I<S>, odd: I<S>) -> u32x16<S> {
    // Two pixels of two bits in each 16, and then four in eight.
    let pairs = (even | (odd << 2)).bitcast::<u32x16<S>>();
    (pairs | (pairs >> 12)) & u32x16::splat(simd, 0xFF)
}

/// The ends of the box's diagonal that the colours lie along: each channel's
/// least first, or its greatest where it `falls`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn diagonal<S: Simd>(bounds: &[[W<S>; 2]; 3], falls: [M<S>; 3]) -> [[W<S>; 2]; 3] {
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
pub(super) fn drawn_in<S: Simd>(simd: S, line: &[[W<S>; 2]; 3]) -> Ends<S> {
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
pub(super) fn start<S: Simd>(simd: S, line: &Ends<S>, inset: [f32; 2]) -> Ends<S> {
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
pub(super) fn moved<S: Simd>(simd: S, ends: &Ends<S>, by: [f32; 2]) -> Ends<S> {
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
pub(super) fn picked<S: Simd>(which: M<S>, one: &Ends<S>, other: &Ends<S>) -> Ends<S> {
    let mut ends = *one;
    for channel in 0..3 {
        for end in 0..2 {
            ends[channel][end] = which.select(one[channel][end], other[channel][end]);
        }
    }
    ends
}

/// The first or the second `end` of each block, as the number it is stored as.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn number<S: Simd>(ends: &Ends<S>, end: usize) -> W<S> {
    // Its bits are the highest of the value's.
    let simd = ends[0][end].token();
    let red = ends[0][end].to_int::<W<S>>() & W::splat(simd, 0xF8);
    let green = ends[1][end].to_int::<W<S>>() & W::splat(simd, 0xFC);
    let blue = ends[2][end].to_int::<W<S>>() >> 3;
    (red << 8) | (green << 3) | blue
}

/// The endpoint of `channel` beside the one nearest to the middle of
/// `bounds`, or that one again: the one that puts the value a third of the
/// way to it nearest to the middle, or in the blocks of `must`, the value
/// halfway.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn beside<S: Simd>(simd: S, channel: usize, bounds: &[W<S>; 2], must: M<S>) -> F<S> {
    let unit = F::splat(simd, ROUND);
    let middle = F::float_from(bounds[0] + bounds[1]) * F::splat(simd, TOP[channel] / 510.0);
    let near = (middle + unit) - unit;
    // Half a step off at most, whichever way it goes, so that three times
    // that, or here a little less, is a step at most.
    let parts = must.select(F::splat(simd, 2.0), F::splat(simd, 2.9));
    let step = ((middle - near) * parts + unit) - unit;
    decoded(simd, channel, near + step)
}
