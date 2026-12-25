//! The fit of a mode of one subset: two endpoints and an index for each
//! pixel, by exact error.
//!
//! # What makes it tractable
//!
//! - With the indices held, the channels are apart: each has two endpoints
//!   of its own, and its error is a quadratic in them but for the decoder's
//!   rounding. So the best pair a mode can store lies by the least squares'
//!   answer, and the few pairs around that are tried by exact error
//!   ([`pair`]).
//! - With the endpoints held, the pixels are apart: each takes the index
//!   that decodes nearest ([`indices`]).
//!
//! Taken in turn, the two make a block better until they don't, which is soon.
//! Where that is depends on where they began. So they begin from many places.
//!
//! # The search
//!
//! 1. [`shapes`] gives the pixels their indices in up to 977 ways, before
//!    any mode is thought of: between the ends of the line through the values,
//!    each end drawn in or pushed out by a little or a lot; between each two
//!    of the pixels; and between pairs of colours drawn by chance, the same
//!    chance for every block. All are taken in turns to where they end. The
//!    drawn ones find what lies along no line through the pixels, and one
//!    block in ten is the better for them. A block of two colours has every
//!    two indices besides.
//! 2. [`mode`] takes each of those on in turns, by the endpoints that the mode
//!    can store.
//! 3. The best few of what comes out then try every pair of endpoints a step
//!    or two away in a channel, with new indices for each, until none is
//!    better.
//!
//! # Endpoints stored as a difference
//!
//! Three of the four modes store the second endpoint as a difference from the
//! first, in fewer bits. How far apart the two may be is a limit on each
//! channel by itself, so [`pair`] keeps to it: where the least squares'
//! answer is too far apart, it takes the best answer that is just as far
//! apart as the mode allows. A difference reaches a step further down than
//! up.

#[cfg(test)]
mod tests;

use super::Fitted;
use super::texels::Texels;
use crate::bc6h::fields::{Fields, sign_extend};
use crate::bc6h::palette::{between, unquantize, value};
use crate::bc6h::tables::{MODES, ModeInfo};
use crate::bptc::WEIGHTS4;

/// The most ways to give the pixels their indices there can be: one from each
/// pair of ends of the line, from each pair of pixels, from each pair of
/// colours drawn, and one for each two indices of a block of two colours.
const SHAPES: usize = INSETS.len() * INSETS.len() + 16 * 15 / 2 + DRAWN + 8 * 15;

/// How many pairs of colours are drawn by chance.
const DRAWN: usize = 512;

/// How far outside a channel's values an end is drawn at most, as a part of
/// how far apart they are.
const OUTSIDE: f64 = 0.4;

/// How many times at most a shape goes to the endpoints that suit it and back,
/// before a mode is thought of.
const TURNS: usize = 16;

/// How many blocks of a mode go on to the last search.
const LAST: usize = 8;

/// How many steps an endpoint is moved at most in the last search.
const REACH: i32 = 2;

/// How far each end of the line through the values is drawn in, or, where it
/// is less than 0, pushed out, as parts of the line's length.
const INSETS: [f64; 15] = [
    -0.3, -0.2, -0.15, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2, 0.3,
];

/// An index for each pixel. The first pixel's is under 8: its top bit is not
/// stored.
pub(crate) type Shape = [u8; 16];

/// The ways to give the pixels their indices that a fit begins from, each
/// once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shapes {
    kept: [Shape; SHAPES],
    count: usize,
}

impl Shapes {
    fn keep(&mut self, shape: Shape) {
        if !self.kept[..self.count].contains(&shape) {
            self.kept[self.count] = shape;
            self.count += 1;
        }
    }
}

/// `shape` from the other end: every pixel decodes to the same between the
/// endpoints the other way around.
fn turned(shape: Shape) -> Shape {
    shape.map(|index| 15 - index)
}

/// How far from the first endpoint each index is, in 64ths.
fn weight(index: u8) -> i32 {
    i32::from(WEIGHTS4[usize::from(index)])
}

/// The two endpoints of a channel that come nearest to `target` where each
/// pixel has the index `shape` gives it, by least squares. Where every pixel
/// has the same index, both are the mean.
fn least_squares(weights: &[f64; 16], target: &[f64; 16], shape: &Shape) -> [f64; 2] {
    let sums = |weights: &dyn Fn(usize) -> f64| {
        let mut sums = [0.0f64; 5];
        for pixel in 0..16 {
            let far = f64::from(weight(shape[pixel])) / 64.0;
            let near = 1.0 - far;
            let (w, t) = (weights(pixel), target[pixel]);
            let parts = [near * near, near * far, far * far, near * t, far * t];
            for (sum, part) in sums.iter_mut().zip(parts) {
                *sum += w * part;
            }
        }
        sums
    };
    let mut all = sums(&|pixel| weights[pixel]);
    if all[0] + all[2] <= 0.0 {
        // No pixel counts in this channel, which is coded near all the same.
        all = sums(&|_| 1.0);
    }
    let [a, b, c, x, y] = all;
    let det = a * c - b * b;
    if det <= 1e-9 * (a + c) * (a + c) {
        let mean = (x + y) / (a + 2.0 * b + c);
        return [mean; 2];
    }
    [(c * x - b * y) / det, (a * y - b * x) / det]
}

/// What each index decodes to: red, green and blue.
type Colors = [[f64; 3]; 16];

/// The error of `pixel` by the index that is nearest for it among `colors`,
/// from 0 up, and that index: of two as near, the first.
fn index(texels: &Texels, pixel: usize, colors: &[[f64; 3]]) -> (f64, u8) {
    let mut best = (f64::INFINITY, 0);
    for (index, color) in (0..).zip(colors) {
        let mut apart = 0.0;
        for (channel, decoded) in color.iter().enumerate() {
            let d = decoded - f64::from(texels.values[channel][pixel]);
            apart += texels.weights[channel][pixel] * (d * d);
        }
        if apart < best.0 {
            best = (apart, index);
        }
    }
    best
}

/// The index of each pixel among `colors`, and the error.
fn nearest(texels: &Texels, colors: &Colors) -> (Shape, f64) {
    let mut error = 0.0;
    let shape = core::array::from_fn(|pixel| {
        let (apart, near) = index(texels, pixel, colors);
        error += apart;
        near
    });
    (shape, error)
}

/// The indices that `ends` lead to, by going from the endpoints to the
/// nearest indices and back until the error stays.
fn settled(texels: &Texels, mut ends: [[f64; 2]; 3]) -> Shape {
    let targets = texels.values.map(|values| values.map(f64::from));
    let mut best = (f64::INFINITY, [0; 16]);
    for _ in 0..TURNS {
        let colors = WEIGHTS4
            .map(|w| ends.map(|[first, second]| first + (second - first) * f64::from(w) / 64.0));
        let (shape, error) = nearest(texels, &colors);
        if error >= best.0 {
            break;
        }
        best = (error, if shape[0] < 8 { shape } else { turned(shape) });
        ends = core::array::from_fn(|c| least_squares(&texels.weights[c], &targets[c], &best.1));
    }
    best.1
}

/// The ways to give the pixels of `texels` their indices.
pub(crate) fn shapes(texels: &Texels) -> Shapes {
    let mut shapes = Shapes {
        kept: [[0; 16]; SHAPES],
        count: 0,
    };
    if let Some(line) = Line::through(texels) {
        for low in INSETS {
            for high in INSETS {
                shapes.keep(settled(texels, line.ends(low, high)));
            }
        }
    }
    let pixel = |at: usize| texels.values.map(|values| values[at]);
    for first in 0..16 {
        for second in first + 1..16 {
            let (a, b) = (pixel(first), pixel(second));
            if a != b {
                shapes.keep(settled(
                    texels,
                    core::array::from_fn(|c| [f64::from(a[c]), f64::from(b[c])]),
                ));
            }
        }
    }
    if let Some(second) = texels.second() {
        // Between ends of any fineness every two indices will do, and what
        // tells them apart is a mode's rounding.
        for first in 0..8 {
            for other in (0..16).filter(|&other| other != first) {
                let one = |second: bool| if second { other } else { first };
                shapes.keep(second.map(one));
            }
        }
    }
    let mut chance = Chance(1);
    let boxes = texels.values.map(|values| {
        let ends = values
            .iter()
            .fold([i32::MAX, i32::MIN], |[least, most], &value| {
                [least.min(value), most.max(value)]
            });
        let [least, most] = ends.map(f64::from);
        let wide = (most - least).max(1.0);
        [least - OUTSIDE * wide, (1.0 + 2.0 * OUTSIDE) * wide]
    });
    for _ in 0..DRAWN {
        let ends = boxes.map(|[from, wide]| [(); 2].map(|()| from + wide * chance.part()));
        shapes.keep(settled(texels, ends));
    }
    shapes
}

/// Numbers that look drawn by chance, the same for every block.
struct Chance(u64);

impl Chance {
    /// A number from 0 to under 1.
    fn part(&mut self) -> f64 {
        const MULTIPLIER: u64 = 6_364_136_223_846_793_005;
        self.0 = self.0.wrapping_mul(MULTIPLIER).wrapping_add(1);
        (self.0 >> 32) as f64 / 4_294_967_296.0
    }
}

/// The line that a block's values lie nearest to.
struct Line {
    middle: [f64; 3],
    axis: [f64; 3],
    /// How far along the axis the first value lies and the last.
    reach: [f64; 2],
}

impl Line {
    /// The line through the values of `texels`, or none where those that
    /// count are one colour.
    ///
    /// Where an error counts for more in one channel than in another, a line
    /// has to follow the first more closely. For weights that are a number
    /// for each channel, the direction is the first eigenvector of the
    /// values' covariance by those weights. Here each channel has the mean of
    /// its pixels' weights, and each pixel the mean of its channels'.
    fn through(texels: &Texels) -> Option<Self> {
        let by_pixel: [f64; 16] =
            core::array::from_fn(|pixel| texels.weights.iter().map(|w| w[pixel]).sum());
        let by_channel = texels.weights.map(|weights| weights.iter().sum::<f64>());
        let count: f64 = by_pixel.iter().sum();
        if count <= 0.0 {
            return None;
        }
        let mean = |values: &[i32; 16]| {
            let sums = values.iter().zip(&by_pixel).map(|(&v, w)| f64::from(v) * w);
            sums.sum::<f64>() / count
        };
        let middle = texels.values.each_ref().map(mean);
        let apart = |c: usize, pixel: usize| f64::from(texels.values[c][pixel]) - middle[c];
        let mut matrix = [[0.0; 3]; 3];
        for (a, row) in matrix.iter_mut().enumerate() {
            for (b, entry) in row.iter_mut().enumerate() {
                for (pixel, w) in by_pixel.iter().enumerate() {
                    *entry += w * apart(a, pixel) * apart(b, pixel);
                }
                *entry *= by_channel[b];
            }
        }
        // From the column of the channel that varies the most, so that the
        // way there is never straight across the way sought.
        let most = (0..3).fold(0, |most, c| {
            if matrix[c][c] > matrix[most][most] {
                c
            } else {
                most
            }
        });
        let mut axis = matrix.map(|row| row[most]);
        for _ in 0..32 {
            let size = axis.iter().fold(0.0f64, |size, a| size.max(a.abs()));
            if size <= 0.0 {
                return None;
            }
            axis = axis.map(|a| a / size);
            axis = matrix.map(|row| row[0] * axis[0] + row[1] * axis[1] + row[2] * axis[2]);
        }
        let size = axis.iter().fold(0.0f64, |size, a| size.max(a.abs()));
        if size <= 0.0 {
            return None;
        }
        let axis = axis.map(|a| a / size);
        let length: f64 = (0..3).map(|c| by_channel[c] * axis[c] * axis[c]).sum();
        let mut reach = [f64::INFINITY, f64::NEG_INFINITY];
        for (pixel, &w) in by_pixel.iter().enumerate() {
            if w > 0.0 {
                let along: f64 = (0..3)
                    .map(|c| by_channel[c] * axis[c] * apart(c, pixel))
                    .sum();
                reach = [reach[0].min(along / length), reach[1].max(along / length)];
            }
        }
        Some(Self {
            middle,
            axis,
            reach,
        })
    }

    /// The endpoints with the first end drawn in by `low` of the line's
    /// length and the last by `high`.
    fn ends(&self, low: f64, high: f64) -> [[f64; 2]; 3] {
        let [first, last] = self.reach;
        let length = last - first;
        let (first, last) = (first + low * length, last - high * length);
        core::array::from_fn(|c| [first, last].map(|along| self.middle[c] + self.axis[c] * along))
    }
}

/// A mode of one subset, and what its endpoints can be.
#[derive(Clone, Copy)]
struct Grid {
    row: usize,
    mode: &'static ModeInfo,
    signed: bool,
    /// The least endpoint and the greatest.
    ends: [i32; 2],
    /// How far a step of an endpoint takes what is interpolated.
    step: f64,
}

impl Grid {
    fn new(row: usize, signed: bool) -> Self {
        let mode = &MODES[row];
        let bits = mode.endpoint_bits;
        // Signed, the least number of so many bits is left out: of sixteen
        // it means minus infinity, and of fewer the same as the next.
        let ends = if signed {
            let top = (1 << (bits - 1)) - 1;
            [-top, top]
        } else {
            [0, (1 << bits) - 1]
        };
        Self {
            row,
            mode,
            signed,
            ends,
            step: f64::from(1 << (16 - bits)),
        }
    }

    /// What `end` is once it has sixteen bits.
    fn wide(&self, end: i32) -> i32 {
        unquantize(end, self.mode.endpoint_bits, self.signed)
    }

    /// The endpoint nearest to `wide`, a number of sixteen bits.
    fn nearest(&self, wide: f64) -> i32 {
        let [least, most] = self.ends;
        let near = ((wide / self.step) as i32).clamp(least, most);
        let mut best = (f64::INFINITY, near);
        for end in near - 1..=near + 1 {
            if (least..=most).contains(&end) {
                let apart = (f64::from(self.wide(end)) - wide).abs();
                if apart < best.0 {
                    best = (apart, end);
                }
            }
        }
        best.1
    }

    /// The least and the greatest difference of `channel` from the first
    /// endpoint to the second, where the mode stores one.
    fn differences(&self, channel: usize) -> Option<[i32; 2]> {
        self.mode.transformed.then(|| {
            let reach = 1 << (self.mode.delta_bits[channel] - 1);
            [-reach, reach - 1]
        })
    }

    /// Whether the mode can store `pair` in `channel`.
    fn holds(&self, channel: usize, [first, second]: [i32; 2]) -> bool {
        let [least, most] = self.ends;
        let inside = |end| least <= end && end <= most;
        inside(first)
            && inside(second)
            && self.differences(channel).is_none_or(|[down, up]| {
                let apart = sign_extend(second - first, self.mode.endpoint_bits);
                down <= apart && apart <= up
            })
    }

    /// The middle of what decodes to `value`, among numbers of sixteen bits.
    fn middle(&self, value: i32) -> f64 {
        let scale = if self.signed { 32.0 } else { 64.0 };
        let magnitude = (f64::from(value.abs()) + 0.5) * scale / 31.0;
        match value {
            // What is under 0 and scales to it is on its other side.
            0 if self.signed => 0.0,
            _ if value < 0 => -magnitude,
            _ => magnitude,
        }
    }
}

/// Two endpoints of each channel, as the mode has them in full.
type Ends = [[i32; 2]; 3];

/// The error of `channel` between the endpoints `pair` by the indices
/// `shape`, or more than `limit`.
fn held(
    texels: &Texels,
    grid: &Grid,
    channel: usize,
    pair: [i32; 2],
    shape: &Shape,
    limit: f64,
) -> f64 {
    let ends = pair.map(|end| grid.wide(end));
    let mut error = 0.0;
    for (pixel, &index) in shape.iter().enumerate() {
        let decoded = value(between(ends, weight(index)), grid.signed);
        error += texels.error(channel, pixel, decoded);
        if error > limit {
            break;
        }
    }
    error
}

/// The two endpoints for `channel` that are best where each pixel has the
/// index `shape` gives it: those around the least squares' answer, by exact
/// error.
fn pair(
    texels: &Texels,
    grid: &Grid,
    channel: usize,
    targets: &[f64; 16],
    shape: &Shape,
) -> [i32; 2] {
    let weights = &texels.weights[channel];
    let answer = least_squares(weights, targets, shape);
    let mut near = answer.map(|end| grid.nearest(end));
    if let Some([down, up]) = grid.differences(channel)
        && !grid.holds(channel, near)
    {
        // As far apart as they may be, and where that is best.
        let apart = if near[1] > near[0] { up } else { down };
        let wide = f64::from(apart) * grid.step;
        let (mut sum, mut count) = (0.0, 0.0);
        for pixel in 0..16 {
            let far = f64::from(weight(shape[pixel])) / 64.0;
            sum += weights[pixel] * (targets[pixel] - far * wide);
            count += weights[pixel];
        }
        let first = if count > 0.0 { sum / count } else { answer[0] };
        let [least, most] = grid.ends;
        let first = grid
            .nearest(first)
            .clamp(least.max(least - apart), most.min(most - apart));
        near = [first, first + apart];
    }
    let mut best = (f64::INFINITY, near);
    for first in near[0] - 1..=near[0] + 1 {
        for second in near[1] - 1..=near[1] + 1 {
            let pair = [first, second];
            if grid.holds(channel, pair) {
                let error = held(texels, grid, channel, pair, shape, best.0);
                if error < best.0 {
                    best = (error, pair);
                }
            }
        }
    }
    best.1
}

/// The nearest index for each pixel between the endpoints `ends`, and the
/// error.
///
/// The first pixel's is under 8. Where a greater one is nearer, the
/// endpoints change places, and every index turns with them; or, where the
/// mode can't store them so, that pixel takes the nearest of the lower half.
fn indices(texels: &Texels, grid: &Grid, ends: &Ends) -> (Ends, Shape, f64) {
    let wide = ends.map(|pair| pair.map(|end| grid.wide(end)));
    let colors = WEIGHTS4
        .map(|w| wide.map(|pair| f64::from(value(between(pair, i32::from(w)), grid.signed))));
    let (mut shape, error) = nearest(texels, &colors);
    if shape[0] < 8 {
        return (*ends, shape, error);
    }
    let other = ends.map(|[first, second]| [second, first]);
    if (0..3).all(|channel| grid.holds(channel, other[channel])) {
        return (other, turned(shape), error);
    }
    let (mut error, near) = index(texels, 0, &colors[..8]);
    shape[0] = near;
    for pixel in 1..16 {
        error += index(texels, pixel, &colors).0;
    }
    (*ends, shape, error)
}

/// A block of a mode on its way.
#[derive(Clone, Copy)]
struct State {
    error: f64,
    ends: Ends,
    shape: Shape,
}

/// The best block for `texels` in the mode of one subset that is row `row` of
/// [`MODES`], from the indices of `shapes`; or none better than `limit`, the
/// error of a block there is already.
///
/// Every shape is tried. The error a shape has between endpoints of any
/// fineness says little of what it leads to in a mode that limits how far
/// apart they are.
pub(crate) fn mode(texels: &Texels, row: usize, shapes: &Shapes, limit: f64) -> Option<Fitted> {
    let grid = Grid::new(row, texels.signed);
    debug_assert_eq!(grid.mode.subsets(), 1);
    let targets = texels
        .values
        .map(|values| values.map(|value| grid.middle(value)));
    let none = State {
        error: f64::INFINITY,
        ends: [[0; 2]; 3],
        shape: [0; 16],
    };
    let mut last = [none; LAST];
    for shape in &shapes.kept[..shapes.count] {
        let state = turns(texels, &grid, &targets, shape);
        let at = last.partition_point(|other| other.error <= state.error);
        let known = |other: &State| (other.ends, other.shape) == (state.ends, state.shape);
        if at < LAST && !last.iter().any(known) {
            last[at..].rotate_right(1);
            last[at] = state;
        }
    }
    let mut best = State {
        error: limit,
        ..none
    };
    for state in last.into_iter().filter(|state| state.error.is_finite()) {
        let state = around(texels, &grid, &targets, state);
        if state.error < best.error {
            best = state;
        }
    }
    if best.error >= limit {
        return None;
    }
    let [red, green, blue] = best.ends;
    let mut ends = [[0; 3]; 4];
    for (end, values) in ends.iter_mut().enumerate().take(2) {
        *values = [red[end], green[end], blue[end]];
    }
    let Some(endpoints) = Fields::stored(grid.row, &ends) else {
        unreachable!("every pair tried is one the mode holds");
    };
    let fitted = texels.measured(Fields {
        row: grid.row,
        partition: 0,
        endpoints,
        indices: best.shape,
    });
    debug_assert!(
        (fitted.error - best.error).abs() <= 1e-9 * best.error,
        "{} is {}",
        best.error,
        fitted.error
    );
    Some(fitted)
}

/// The best endpoints for the indices `shape` and the nearest indices for
/// those in turn, until the error stays.
fn turns(texels: &Texels, grid: &Grid, targets: &[[f64; 16]; 3], shape: &Shape) -> State {
    let mut best = State {
        error: f64::INFINITY,
        ends: [[0; 2]; 3],
        shape: *shape,
    };
    loop {
        let ends = core::array::from_fn(|c| pair(texels, grid, c, &targets[c], &best.shape));
        let (ends, shape, error) = indices(texels, grid, &ends);
        if error >= best.error {
            return best;
        }
        best = State { error, ends, shape };
    }
}

/// `state`, or the best that can be had from it a move at a time: both
/// endpoints of a channel by a few steps, with new indices.
fn around(texels: &Texels, grid: &Grid, targets: &[[f64; 16]; 3], mut state: State) -> State {
    loop {
        let mut best = state;
        for channel in 0..3 {
            for first in -REACH..=REACH {
                for second in -REACH..=REACH {
                    let [a, b] = state.ends[channel];
                    let moved = [a + first, b + second];
                    if (first, second) == (0, 0) || !grid.holds(channel, moved) {
                        continue;
                    }
                    let mut ends = state.ends;
                    ends[channel] = moved;
                    let (ends, shape, error) = indices(texels, grid, &ends);
                    if error < best.error {
                        best = State { error, ends, shape };
                    }
                }
            }
        }
        if best.error >= state.error {
            return state;
        }
        let turned = turns(texels, grid, targets, &best.shape);
        state = if turned.error < best.error {
            turned
        } else {
            best
        };
    }
}
