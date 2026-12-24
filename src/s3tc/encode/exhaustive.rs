//! The best block there is for a block's colours, of every pair of
//! endpoints in both modes: what every other way of coding colour is
//! measured against.
//!
//! There are 2^32 pairs, and each pixel then takes the nearest of the four
//! colours between them. But the error of a pixel is a sum over the
//! channels, and each channel's part depends on that channel's endpoints
//! alone. So the search takes a channel's endpoints at a time, and passes
//! over all that can't lead to a better block than the best so far:
//!
//! 1. The error of one channel, each pixel by the code that suits that
//!    channel most, is never more than its part of a block's error. This
//!    leaves some of each channel's pairs.
//! 2. For each of green's, half its error is added to each of red's pairs
//!    and half to each of blue's. The least of a red one and the least of a
//!    blue one, each by the codes that suit it most, together are never
//!    more than the error of the block of the three.
//! 3. For each red pair that is left, green's and red's error are added
//!    whole, and then each blue pair's that is left, which is the block's.
//!
//! The better the block it begins with, the more it passes over. It begins
//! with the best of [the faster efforts'](super::fit), and takes the best
//! endpoints for the codes and the nearest codes for the endpoints in turn,
//! until neither changes the error. So no faster effort's block is ever
//! better than this one's.
//!
//! That finds the best block of a texture in about a millisecond or less,
//! and in tens where its colours lie near no line. A block of noise over the
//! whole range has no block near it and a great many about as far, and would
//! take seconds. So the search ends after [`STEPS`], with the best block so
//! far.

#[cfg(test)]
mod tests;

use core::ops::{Add, Sub};

use fearless_simd::dispatch;

use super::colors::{Colors, Ends, Palette, Palettes};
use super::fit::{Batch, How, Plan};
use super::{Fitted, black, solid};
use crate::s3tc::block::Color;
use crate::s3tc::palette::{BITS, fields, widen};

/// The steps a search takes at most, each a pair of a channel's endpoints
/// tried with another's. A build for fuzzing takes a thousand times as long
/// for each, and has fewer: a search that ends early keeps every promise but
/// that no block is better.
const STEPS: u64 = if cfg!(fuzzing) { 1 << 14 } else { 1 << 22 };

const RED: usize = 0;
const GREEN: usize = 1;
const BLUE: usize = 2;

/// The block of the least error for `colors`, by code for `level`, which
/// never changes it.
///
/// Where the search ends first ([`STEPS`]) it may not be the least.
pub(crate) fn best(level: fearless_simd::Level, colors: &Colors) -> Fitted {
    search(level, colors, STEPS).0
}

/// The same of a search of at most `steps`, and whether it tried every
/// pair of endpoints that could be better.
fn search(level: fearless_simd::Level, colors: &Colors, steps: u64) -> (Fitted, bool) {
    if let Some(color) = colors.one() {
        return (solid::block(colors, color), true);
    }
    let quick = quick(level, colors);
    if Colors::light(colors.weights()) {
        dispatch!(level, _simd => every::<u32>(colors, &quick, steps))
    } else {
        // Seldom asked for, so one copy does for every level.
        every::<f64>(colors, &quick, steps)
    }
}

/// The blocks of the faster efforts, which a search begins with.
fn quick(level: fearless_simd::Level, colors: &Colors) -> [Color; Plan::EVERY.len()] {
    let mut batch = Batch::new();
    batch.put([colors]);
    let how = How {
        weights: colors.weights(),
        palettes: colors.allowed(),
        measured: false,
    };
    // With black where the block may have it, as the efforts themselves do.
    let dark = how.palettes == Palettes::Black;
    dispatch!(level, simd => Plan::EVERY.map(|plan| {
        let fits = if dark {
            black::blocks(simd, &batch, &plan, &how)
        } else {
            batch.blocks(simd, &plan, &how)
        };
        Color::parse(fits.block(0))
    }))
}

/// A number that the search counts errors in. By [light](Colors::light)
/// weights 32 bits hold them all, and by heavier ones a double does, exactly.
trait Number: Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> {
    const NONE: Self;
    /// More than the error of any block, or of a part of one.
    const MOST: Self;

    fn of(error: u64) -> Self;

    /// What an error of `square` comes to by `weight`.
    fn weighed(square: u16, weight: u32) -> Self;

    fn number(self) -> u64;

    /// The pair of a channel's endpoints whose `values` by code those are, by
    /// this as its bound.
    fn pair(self, values: [u8; 4]) -> Pair;

    /// The bound `pair` has.
    fn bound(pair: Pair) -> Self;

    /// The values of `pair`, of `palette`.
    fn values(pair: Pair, palette: Palette) -> [u8; 4];

    /// The lesser of two.
    #[inline(always)]
    fn least(self, other: Self) -> Self {
        if self < other { self } else { other }
    }
}

impl Number for u32 {
    const NONE: Self = 0;
    const MOST: Self = 1 << 28;

    #[inline(always)]
    fn of(error: u64) -> Self {
        error as Self
    }

    #[inline(always)]
    fn weighed(square: u16, weight: u32) -> Self {
        Self::from(square) * weight
    }

    #[inline(always)]
    fn number(self) -> u64 {
        u64::from(self)
    }

    #[inline(always)]
    fn pair(self, values: [u8; 4]) -> Pair {
        Pair(u64::from(self) << 32 | u64::from(Self::from_be_bytes(values)))
    }

    #[inline(always)]
    fn bound(pair: Pair) -> Self {
        (pair.0 >> 32) as Self
    }

    #[inline(always)]
    fn values(pair: Pair, _: Palette) -> [u8; 4] {
        (pair.0 as Self).to_be_bytes()
    }
}

impl Number for f64 {
    const NONE: Self = 0.0;
    const MOST: Self = (1u64 << 38) as Self;

    #[inline(always)]
    fn of(error: u64) -> Self {
        error as Self
    }

    #[inline(always)]
    fn weighed(square: u16, weight: u32) -> Self {
        Self::from(square) * Self::from(weight)
    }

    #[inline(always)]
    fn number(self) -> u64 {
        self as u64
    }

    #[inline(always)]
    fn pair(self, [a, b, ..]: [u8; 4]) -> Pair {
        // The bound has 40 bits at most, so the endpoints are all that fits.
        Pair((self as u64) << 16 | u64::from(u16::from_be_bytes([a, b])))
    }

    #[inline(always)]
    fn bound(pair: Pair) -> Self {
        (pair.0 >> 16) as Self
    }

    #[inline(always)]
    fn values(pair: Pair, palette: Palette) -> [u8; 4] {
        let [a, b] = (pair.0 as u16).to_be_bytes().map(u32::from);
        palette.values(a, b).map(|value| value as u8)
    }
}

/// The best block so far.
#[derive(Clone, Copy)]
struct Best {
    error: u64,
    palette: Palette,
    ends: Ends,
}

/// [`search`] for colours that differ, from the best of the blocks `quick`.
#[inline(always)]
fn every<N: Number>(colors: &Colors, quick: &[Color], steps: u64) -> (Fitted, bool) {
    let (best, whole) = found::<N>(colors, quick, steps);
    // The best of a search that ended first may yet have better endpoints.
    let (best, codes) = settled(colors, best.palette, best.ends);
    let fitted = Fitted {
        block: colors.block(best.palette, &best.ends, codes),
        error: best.error,
    };
    (fitted, whole)
}

/// The best that a search of at most `steps` finds, from the best of the
/// blocks `quick`, and whether it tried every pair that could be better. More
/// steps never find worse.
#[inline(always)]
fn found<N: Number>(colors: &Colors, quick: &[Color], mut steps: u64) -> (Best, bool) {
    let mut best = first(colors, quick);
    let mut tables = Tables::NONE;
    for &palette in colors.palettes() {
        between::<N>(colors, palette, &mut tables, &mut best, &mut steps);
    }
    (best, steps > 0)
}

/// What the endpoints of the best of the blocks `quick` come to.
#[inline(always)]
fn first(colors: &Colors, quick: &[Color]) -> Best {
    let every = quick.iter().flat_map(|block| {
        let [a, b] = block.ends.map(fields);
        let ends: Ends = core::array::from_fn(|channel| [a[channel] as u8, b[channel] as u8]);
        let palettes = colors.palettes().iter();
        palettes.map(move |&palette| (colors.nearest(palette, &ends).0, palette, ends))
    });
    let (_, palette, ends) = every
        .min_by_key(|&(error, ..)| error)
        .expect("a format has a palette");
    settled(colors, palette, ends).0
}

/// The block that `ends` come to, with its codes: the nearest codes and the
/// best endpoints for them, in turn, until neither lessens the error.
///
/// The endpoints are the nearest each other of those as good for the codes.
/// Hardware's rounding strays from the exact values by less there.
#[inline(always)]
fn settled(colors: &Colors, palette: Palette, ends: Ends) -> (Best, [u8; 16]) {
    let (mut error, mut codes) = colors.nearest(palette, &ends);
    loop {
        let ends = refit(colors, palette, &codes);
        let (less, nearer) = colors.nearest(palette, &ends);
        if less >= error {
            let best = Best {
                error,
                palette,
                ends,
            };
            return (best, codes);
        }
        (error, codes) = (less, nearer);
    }
}

/// The best endpoints of `palette` for `codes`, and of those as good, the
/// ones the nearest each other, each channel's apart from the others'.
#[inline(always)]
fn refit(colors: &Colors, palette: Palette, codes: &[u8; 16]) -> Ends {
    // The squared error of a value `v` at `n` pixels is `n v^2 - 2 s v`,
    // where `s` is their sum, and a term that no endpoint changes.
    let (mut count, mut sum) = ([0i32; 4], [[0i32; 4]; 3]);
    for (pixel, color) in colors.counted() {
        let code = usize::from(codes[pixel]);
        count[code] += 1;
        for (sum, value) in sum.iter_mut().zip(color) {
            sum[code] += i32::from(value);
        }
    }
    core::array::from_fn(|channel| {
        if colors.weights()[channel] == 0 {
            return [0; 2];
        }
        let (bits, sum) = (BITS[channel], &sum[channel]);
        let mut best = (i32::MAX, 0, [0; 2]);
        for a in 0..1 << bits {
            for b in 0..1 << bits {
                let values = palette.values(widen(a, bits), widen(b, bits));
                let mut error = 0;
                for code in 0..4 {
                    let value = values[code] as i32;
                    error += value * (count[code] * value - 2 * sum[code]);
                }
                let found = (error, a.abs_diff(b), [a as u8, b as u8]);
                if (found.0, found.1) < (best.0, best.1) {
                    best = found;
                }
            }
        }
        best.2
    })
}

/// The squared error of each pixel by each code, a part of it or a sum.
type Errors<N> = [[N; 16]; 4];

/// The least of a pixel's errors, and those of all the pixels together.
#[inline(always)]
fn least<N: Number>(errors: impl Fn(usize, usize) -> N) -> N {
    let mut sum = N::NONE;
    for pixel in 0..16 {
        let one = errors(0, pixel).least(errors(1, pixel));
        let other = errors(2, pixel).least(errors(3, pixel));
        sum = sum + one.least(other);
    }
    sum
}

/// The squared error of each value of a channel against each pixel, and
/// what a unit of it counts for, 0 at a pixel that doesn't count.
struct Squares {
    squares: [[u16; 16]; 256],
    weights: [u32; 16],
}

impl Squares {
    /// Those of nothing.
    const NONE: Self = Self {
        squares: [[0; 16]; 256],
        weights: [0; 16],
    };

    /// Makes these the errors of `channel` of `colors`.
    #[inline(always)]
    fn read(&mut self, colors: &Colors, channel: usize) {
        let mut values = [0; 16];
        self.weights = [0; 16];
        for (pixel, color) in colors.counted() {
            values[pixel] = color[channel];
            self.weights[pixel] = colors.weights()[channel];
        }
        for (value, squares) in (0..=u8::MAX).zip(&mut self.squares) {
            for pixel in 0..16 {
                squares[pixel] = u16::from(value.abs_diff(values[pixel])).pow(2);
            }
        }
    }

    /// The errors of a pair's `values`, by code and pixel.
    #[inline(always)]
    fn of<N: Number>(&self, values: [u8; 4]) -> Errors<N> {
        let rows = values.map(|value| &self.squares[usize::from(value)]);
        let mut errors = [[N::NONE; 16]; 4];
        for (errors, row) in errors.iter_mut().zip(rows) {
            for pixel in 0..16 {
                errors[pixel] = N::weighed(row[pixel], self.weights[pixel]);
            }
        }
        errors
    }
}

/// A pair of a channel's endpoints, as [`Number::pair`] puts them, and before
/// them in a number's order a bound on the error of a block with it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Pair(u64);

impl Pair {
    const NONE: Self = Self(0);
}

/// Pairs of a channel's endpoints, the least bound first.
struct Pairs<const N: usize> {
    pairs: [Pair; N],
    len: usize,
}

impl<const N: usize> Pairs<N> {
    /// No pairs.
    const NONE: Self = Self {
        pairs: [Pair::NONE; N],
        len: 0,
    };

    #[inline(always)]
    fn push(&mut self, pair: Pair) {
        self.pairs[self.len] = pair;
        self.len += 1;
    }

    fn as_slice(&self) -> &[Pair] {
        &self.pairs[..self.len]
    }

    /// Makes these the pairs of `channel` whose own error is under `limit`, by
    /// that error: every one, or where `once`, one of the two
    /// orders of each. Where the channel counts for nothing one pair is as
    /// good as all.
    #[inline(always)]
    fn fill<E: Number>(
        &mut self,
        (colors, palette, channel): (&Colors, Palette, usize),
        squares: &Squares,
        once: bool,
        limit: E,
    ) {
        self.len = 0;
        let bits = BITS[channel];
        let count = if colors.weights()[channel] == 0 {
            1
        } else {
            1 << bits
        };
        for a in 0..count {
            for b in if once { a } else { 0 }..count {
                let values = palette.values(widen(a, bits), widen(b, bits));
                let values = values.map(|value| value as u8);
                let errors = squares.of::<E>(values);
                let bound = least(|code, pixel| errors[code][pixel]);
                if bound < limit {
                    self.push(bound.pair(values));
                }
            }
        }
        self.sort();
    }

    /// Puts the least bound first.
    fn sort(&mut self) {
        self.pairs[..self.len].sort_unstable();
    }
}

/// Red or blue, as the search takes it.
struct Side {
    squares: Squares,
    /// The channel's pairs, by its own error.
    own: Pairs<1024>,
    /// Those left for a pair of green's, by twice their own error and
    /// green's together: twice the bound that gives green's half to each
    /// side, so that it is whole.
    shared: Pairs<1024>,
}

impl Side {
    /// The side of no colours.
    const NONE: Self = Self {
        squares: Squares::NONE,
        own: Pairs::NONE,
        shared: Pairs::NONE,
    };

    /// Makes this `channel`'s side of a search for `colors`.
    #[inline(always)]
    fn read<N: Number>(&mut self, colors: &Colors, palette: Palette, channel: usize, limit: N) {
        self.squares.read(colors, channel);
        let of = (colors, palette, channel);
        self.own.fill(of, &self.squares, false, limit);
    }

    /// The least error of the channel alone, and more than any block's where
    /// it has no pair left.
    #[inline(always)]
    fn least<N: Number>(&self) -> N {
        let first = self.own.as_slice().first();
        first.map_or(N::MOST, |&pair| N::bound(pair))
    }

    /// Shares `green`, a pair's errors, with the channel's pairs whose own
    /// error is under `limit`, and returns how many.
    #[inline(always)]
    fn share<N: Number>(&mut self, palette: Palette, green: &Errors<N>, limit: N) -> u64 {
        self.shared.len = 0;
        for &pair in self.own.as_slice() {
            if N::bound(pair) >= limit {
                break;
            }
            let values = N::values(pair, palette);
            let errors = self.squares.of::<N>(values);
            let bound = least(|code, pixel| {
                let error = errors[code][pixel];
                green[code][pixel] + (error + error)
            });
            self.shared.push(bound.pair(values));
        }
        self.shared.sort();
        self.shared.len as u64
    }
}

/// The tables of a search, some 70 KB: made once, and filled where they lie.
struct Tables {
    squares: Squares,
    greens: Pairs<{ 64 * 65 / 2 }>,
    red: Side,
    blue: Side,
}

impl Tables {
    const NONE: Self = Self {
        squares: Squares::NONE,
        greens: Pairs::NONE,
        red: Side::NONE,
        blue: Side::NONE,
    };
}

/// Tries every pair of endpoints of `palette` that may be better than
/// `best`, and puts there what is, until `steps` run out.
#[inline(always)]
fn between<N: Number>(
    colors: &Colors,
    palette: Palette,
    tables: &mut Tables,
    best: &mut Best,
    steps: &mut u64,
) {
    let Tables {
        squares,
        greens,
        red,
        blue,
    } = tables;
    // The two endpoints may change places, with their codes, so one order of
    // green's is enough.
    let mut most = N::of(best.error);
    squares.read(colors, GREEN);
    greens.fill((colors, palette, GREEN), squares, true, most);
    red.read(colors, palette, RED, most);
    blue.read(colors, palette, BLUE, most);
    let (least_red, least_blue) = (red.least::<N>(), blue.least::<N>());
    for &green in greens.as_slice() {
        let own = N::bound(green);
        if own + least_red + least_blue >= most {
            return;
        }
        let whole = squares.of::<N>(N::values(green, palette));
        let left = most - own;
        *steps = steps.saturating_sub(red.share(palette, &whole, left - least_blue));
        *steps = steps.saturating_sub(blue.share(palette, &whole, left - least_red));
        if *steps == 0 {
            return;
        }
        let bluest = N::bound(blue.shared.pairs[0]);
        for &first in red.shared.as_slice() {
            if N::bound(first) + bluest >= most + most {
                break;
            }
            let mut two = red.squares.of::<N>(N::values(first, palette));
            for (two, whole) in two.iter_mut().zip(&whole) {
                for pixel in 0..16 {
                    two[pixel] = two[pixel] + whole[pixel];
                }
            }
            if least(|code, pixel| two[code][pixel]) + least_blue >= most {
                continue;
            }
            let mut tried = 0;
            for &second in blue.shared.as_slice() {
                if N::bound(first) + N::bound(second) >= most + most {
                    break;
                }
                tried += 1;
                let errors = blue.squares.of::<N>(N::values(second, palette));
                let error = least(|code, pixel| two[code][pixel] + errors[code][pixel]);
                if error < most {
                    let mut ends = [[0; 2]; 3];
                    for (channel, pair) in [(RED, first), (GREEN, green), (BLUE, second)] {
                        let [a, b, ..] = N::values(pair, palette);
                        ends[channel] = [a, b].map(|end| end >> (8 - BITS[channel]));
                    }
                    most = error;
                    *best = Best {
                        error: error.number(),
                        palette,
                        ends,
                    };
                }
            }
            *steps = steps.saturating_sub(tried);
            if *steps == 0 {
                return;
            }
        }
    }
}
