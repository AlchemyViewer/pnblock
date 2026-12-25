//! The fit of a line in endpoints that can be stored: two of them and an
//! index for each pixel of a [part](super::part), by exact error; and with
//! it the modes of one subset ([`mode`]).
//!
//! # What makes it tractable
//!
//! - With the indices held, the channels are apart: each has two endpoints
//!   of its own, and its error is a quadratic in them but for the decoder's
//!   rounding. So the best pair that can be stored lies by the least squares'
//!   answer, and the few pairs around that are tried by exact error
//!   ([`pair`]).
//! - With the endpoints held, the pixels are apart: each takes the index
//!   that decodes nearest ([`indices`]).
//!
//! Taken in turn, the two make a block better until they don't, which is soon.
//! Where that is depends on where they began. So they begin from
//! [many places](super::shapes), and every one of them is taken on in the
//! endpoints of the mode ([`turns`]). The best few of what comes out then try
//! every pair of endpoints a step or two away in a channel, with new indices
//! for each, until none is better ([`around`]).
//!
//! # Endpoints stored as a difference
//!
//! Three of the four modes of one subset store the second endpoint as a
//! difference from the first, in fewer bits. How far apart the two may be is
//! a limit on each channel by itself, so [`pair`] keeps to it: where the least
//! squares' answer is too far apart, it takes the best answer that is not. A
//! difference reaches a step further down than up.

#[cfg(test)]
mod tests;

use super::Fitted;
use super::grid::Grid;
use super::part::{Part, Shape, Sums};
use super::shapes::Shapes;
use super::texels::Texels;
use crate::bc6h::fields::Fields;
use crate::bc6h::palette::{between, value};
use crate::bc6h::tables::MODES;

/// How many blocks of a mode of one subset go on to the last search.
const LAST: usize = 8;

/// How many steps an endpoint is moved at most in the last search.
const REACH: i32 = 2;

/// How many steps the first of two endpoints is moved at most where every pixel
/// has the same index.
const ALIKE: i32 = 8;

/// Two endpoints of each channel, in full.
pub(crate) type Ends = [[i32; 2]; 3];

/// A part's endpoints and indices, and their error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) error: f64,
    pub(crate) ends: Ends,
    pub(crate) shape: Shape,
}

impl Line {
    pub(crate) const NONE: Self = Self {
        error: f64::INFINITY,
        ends: [[0; 2]; 3],
        shape: [0; 16],
    };

    /// The same line from its other end.
    pub(crate) fn turned(&self, part: &Part) -> Self {
        Self {
            error: self.error,
            ends: self.ends.map(|[first, second]| [second, first]),
            shape: part.turned(self.shape),
        }
    }
}

/// The best few lines so far, the best first.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Best<const COUNT: usize>(pub(crate) [Line; COUNT]);

impl<const COUNT: usize> Best<COUNT> {
    pub(crate) const NONE: Self = Self([Line::NONE; COUNT]);

    /// Keeps `line`, once, if it is among the best.
    pub(crate) fn keep(&mut self, line: Line) {
        let at = self.0.partition_point(|other| other.error <= line.error);
        let known = |other: &Line| (other.ends, other.shape) == (line.ends, line.shape);
        if at < COUNT && !self.0[..at].iter().any(known) {
            self.0[at..].rotate_right(1);
            self.0[at] = line;
        }
    }
}

/// What the values of `part` are to be decoded from: the middle of what
/// decodes to each.
pub(crate) fn targets(part: &Part, grid: &Grid) -> [[f64; 16]; 3] {
    part.values.map(|values| values.map(|v| grid.middle(v)))
}

/// The error of `channel` between the endpoints `pair` by the indices
/// `shape`, or more than `limit`.
pub(crate) fn held(
    part: &Part,
    grid: &Grid,
    channel: usize,
    pair: [i32; 2],
    shape: &Shape,
    limit: f64,
) -> f64 {
    let ends = pair.map(|end| grid.wide(end));
    let (values, weights) = (&part.values[channel], &part.weights[channel]);
    let mut error = 0.0;
    for n in 0..part.count {
        let level = i32::from(part.level(shape, n));
        let d = f64::from(value(between(ends, level), grid.signed)) - values[n];
        error += weights[n] * (d * d);
        if error > limit {
            break;
        }
    }
    error
}

/// The best pair of endpoints for `channel` where each pixel has the index
/// `shape` gives it, of those that `may` be around `near`, by exact error.
/// `sums` are the channel's.
#[inline(always)]
pub(crate) fn nearby(
    part: &Part,
    (grid, channel): (&Grid, usize),
    sums: &Sums,
    near: [i32; 2],
    shape: &Shape,
    may: impl Fn([i32; 2]) -> bool,
) -> (f64, [i32; 2]) {
    let mut best = (f64::INFINITY, near);
    let mut attempt = |pair: [i32; 2]| {
        if may(pair) {
            let error = held(part, grid, channel, pair, shape, best.0);
            if error < best.0 {
                best = (error, pair);
            }
        }
    };
    attempt(near);
    // Where every pixel has the same index a pair is as good as another whose
    // ends are moved apart so that what lies between stays, and of many such
    // one is the nearest by its rounding.
    let alike = sums.alike();
    let reach = if alike { ALIKE } else { 1 };
    for first in near[0] - reach..=near[0] + reach {
        let middle = if alike && grid.has(first) {
            let second = sums.second(f64::from(grid.wide(first)), grid.range());
            grid.nearest(second)
        } else {
            near[1]
        };
        for second in middle - 1..=middle + 1 {
            attempt([first, second]);
        }
    }
    best
}

/// The two endpoints for `channel` that are best where each pixel has the
/// index `shape` gives it.
fn pair(part: &Part, grid: &Grid, channel: usize, targets: &[f64; 16], shape: &Shape) -> [i32; 2] {
    let sums = Sums::of(part, channel, targets, shape);
    let mut near = sums.within(grid.range()).map(|end| grid.nearest(end));
    if let Some(limits) = grid.limits
        && !grid.holds(channel, near)
    {
        // As good as they can be in reach of each other.
        let first = grid.nearest(place(grid, |first| {
            let second = sums.second(first, grid.reach(first, limits[channel]));
            sums.error([first, second])
        }));
        let wide = f64::from(grid.wide(first));
        let second = grid.nearest(sums.second(wide, grid.reach(wide, limits[channel])));
        near = [first, grid.in_reach(channel, first, second)];
    }
    let may = |pair| grid.holds(channel, pair);
    nearby(part, (grid, channel), &sums, near, shape, may).1
}

/// The first endpoint for which `error` is least, among numbers of sixteen
/// bits. The error has to curve one way only, as it does where the others have
/// the best place in reach of the first.
pub(crate) fn place(grid: &Grid, error: impl Fn(f64) -> f64) -> f64 {
    // Two places in the golden section of the range. The part past the worse of
    // them is left out, and the other is a golden section of what is left.
    const GOLDEN: f64 = 0.618_033_988_749_894_9;
    let [mut least, mut most] = grid.range();
    let mut low = most - GOLDEN * (most - least);
    let mut high = least + GOLDEN * (most - least);
    let (mut at_low, mut at_high) = (error(low), error(high));
    while most - least > 0.5 * grid.step {
        if at_low <= at_high {
            (most, high, at_high) = (high, low, at_low);
            low = most - GOLDEN * (most - least);
            at_low = error(low);
        } else {
            (least, low, at_low) = (low, high, at_high);
            high = least + GOLDEN * (most - least);
            at_high = error(high);
        }
    }
    f64::midpoint(least, most)
}

/// The nearest index for each pixel between the endpoints `ends`, and the
/// error: the first pixel's may be one that can't be stored.
pub(crate) fn any_indices(part: &Part, grid: &Grid, ends: &Ends) -> ([[f64; 3]; 16], Line) {
    let wide = ends.map(|pair| pair.map(|end| grid.wide(end)));
    let mut colors = [[0.0; 3]; 16];
    for (color, &level) in colors.iter_mut().zip(part.levels) {
        *color = wide.map(|pair| f64::from(value(between(pair, i32::from(level)), grid.signed)));
    }
    let (shape, error) = part.nearest(&colors);
    let line = Line {
        error,
        ends: *ends,
        shape,
    };
    (colors, line)
}

/// `line` where its first pixel takes the nearest of the lower half of
/// `colors`, what its indices decode to.
pub(crate) fn lower(part: &Part, colors: &[[f64; 3]; 16], mut line: Line) -> Line {
    let (mut error, near) = part.index(0, &colors[..part.levels.len() / 2]);
    line.shape[0] = near;
    for n in 1..part.count {
        error += part.index(n, &colors[..part.levels.len()]).0;
    }
    Line { error, ..line }
}

/// The nearest index for each pixel between the endpoints `ends`.
///
/// The first pixel's is of the lower half. Where another is nearer, the
/// endpoints change places, and every index turns with them; or, where the
/// mode can't store them so, that pixel takes the nearest of the lower half.
fn indices(part: &Part, grid: &Grid, ends: &Ends) -> Line {
    let (colors, line) = any_indices(part, grid, ends);
    if part.storable(&line.shape) {
        return line;
    }
    let other = line.turned(part);
    if (0..3).all(|channel| grid.holds(channel, other.ends[channel])) {
        return other;
    }
    lower(part, &colors, line)
}

/// The best endpoints for the indices `shape` and the nearest indices for
/// those in turn, until the error stays, or is more than `most`.
pub(crate) fn turns(
    part: &Part,
    grid: &Grid,
    targets: &[[f64; 16]; 3],
    shape: &Shape,
    most: f64,
) -> Line {
    let mut best = Line {
        shape: *shape,
        ..Line::NONE
    };
    loop {
        let ends = core::array::from_fn(|c| pair(part, grid, c, &targets[c], &best.shape));
        let line = indices(part, grid, &ends);
        if line.error >= best.error {
            return best;
        }
        best = line;
        if best.error > most {
            return best;
        }
    }
}

/// `line`, or the best that can be had from it a move at a time: both
/// endpoints of a channel by a few steps, with new indices.
pub(crate) fn around(part: &Part, grid: &Grid, targets: &[[f64; 16]; 3], mut line: Line) -> Line {
    loop {
        let mut best = line;
        for channel in 0..3 {
            for first in -REACH..=REACH {
                for second in -REACH..=REACH {
                    let [a, b] = line.ends[channel];
                    let mut ends = line.ends;
                    ends[channel] = [a + first, b + second];
                    if (first, second) != (0, 0) && grid.holds(channel, ends[channel]) {
                        let moved = indices(part, grid, &ends);
                        if moved.error < best.error {
                            best = moved;
                        }
                    }
                }
            }
        }
        if best.error >= line.error {
            return line;
        }
        let turned = turns(part, grid, targets, &best.shape, f64::INFINITY);
        line = if turned.error < best.error {
            turned
        } else {
            best
        };
    }
}

/// The best block for `texels` in the mode of one subset that is row `row` of
/// [`MODES`], from the indices of `shapes`; or none better than `limit`, the
/// error of a block there is already. `part` is the whole of the block.
///
/// Every shape is tried. The error a shape has between endpoints of any
/// fineness says little of what it leads to in a mode that limits how far
/// apart they are.
pub(crate) fn mode(
    texels: &Texels,
    part: &Part,
    shapes: &Shapes,
    row: usize,
    limit: f64,
) -> Option<Fitted> {
    debug_assert_eq!(MODES[row].subsets(), 1);
    let grid = Grid::of(&MODES[row], texels.signed);
    let targets = targets(part, &grid);
    let mut last = Best::<LAST>::NONE;
    for (_, shape) in shapes.kept() {
        last.keep(turns(part, &grid, &targets, shape, f64::INFINITY));
    }
    let mut best = Line {
        error: limit,
        ..Line::NONE
    };
    for line in last.0.into_iter().filter(|line| line.error.is_finite()) {
        let line = around(part, &grid, &targets, line);
        if line.error < best.error {
            best = line;
        }
    }
    (best.error < limit).then(|| block(texels, row, 0, &[(part, best)]))
}

/// The block of the mode of row `row` and the partition `partition` that has
/// `lines`, one a subset.
pub(crate) fn block(texels: &Texels, row: usize, partition: u8, lines: &[(&Part, Line)]) -> Fitted {
    let mut ends = [[0; 3]; 4];
    let mut indices = [0; 16];
    let mut error = 0.0;
    for (subset, (part, line)) in lines.iter().enumerate() {
        for end in 0..2 {
            ends[2 * subset + end] = line.ends.map(|pair| pair[end]);
        }
        for (&pixel, &index) in part.pixels[..part.count].iter().zip(&line.shape) {
            indices[usize::from(pixel)] = index;
        }
        error += line.error;
    }
    let Some(endpoints) = Fields::stored(row, &ends) else {
        unreachable!("every endpoint tried is one the mode holds");
    };
    let fitted = texels.measured(Fields {
        row,
        partition,
        endpoints,
        indices,
    });
    debug_assert!(
        (fitted.error - error).abs() <= 1e-9 * error,
        "{error} is {}",
        fitted.error
    );
    fitted
}
