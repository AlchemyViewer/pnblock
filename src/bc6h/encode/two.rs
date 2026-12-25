//! The fit of the ten modes of two subsets: a [line](super::fit) for each of
//! the two parts that a partition leaves of a block ([`Halves`]).
//!
//! # What ties the two together
//!
//! In all but one of the modes every endpoint is stored as a difference from
//! the first of the first subset. So the lines are each other's business, but
//! only as far as a channel's four endpoints have to lie near each other.
//!
//! First each part is fitted by itself, in endpoints of a mode's fineness but
//! however far apart ([`Free`]). No block of any mode with endpoints so fine
//! is better than those two lines together, and modes of one fineness share
//! them. Where the mode can store the two as they are, that is its block.
//!
//! Where it can't, the lines are fitted again, together ([`turns`]). With the
//! indices held, a channel's four endpoints are the least of a quadratic with
//! the others all in reach of the first. For each place of the first that
//! splits into one problem for the second endpoint and one for the other
//! line's two, and how good the place is curves one way only. So the best is
//! found by closing in on it, and then by the exact error of what is around
//! ([`four`]).

#[cfg(test)]
mod tests;

use super::Fitted;
use super::fit::{self, Best, Ends, Line, any_indices, held, lower, nearby, place};
use super::grid::Grid;
use super::part::{Part, Shape, Sums};
use super::shapes::{Shapes, Starts, off_the_line, shapes};
use super::texels::Texels;
use crate::bc6h::tables::MODES;

/// How many of each part's lines are kept, for the modes that can't store the
/// best two together.
const KEPT: usize = 2;

/// Where the fits of a part begin.
const STARTS: Starts = Starts {
    insets: &[-0.1, 0.0, 0.1],
    drawn: 256,
};

/// How many times the best error so far a shape may have in its first
/// endpoints for it to be taken any further.
const BEHIND: f64 = 2.0;

/// How many steps an endpoint is moved at most in the last search.
const REACH: i32 = 2;

/// A block's pixels in two parts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Halves {
    partition: u8,
    parts: [Part; 2],
}

/// The best lines of each part in endpoints of one fineness, however far
/// apart, the best first.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Free([Best<KEPT>; 2]);

impl Free {
    /// The error of the best two, which no mode with such endpoints betters.
    pub(crate) fn error(&self) -> f64 {
        self.0.iter().map(|best| best.0[0].error).sum()
    }
}

/// A line for each part.
type Two = [Line; 2];

impl Halves {
    /// The parts of `texels` by partition `partition` of the first 32.
    pub(crate) fn of(texels: &Texels, partition: u8) -> Self {
        let half = |subset| Part::half(texels, usize::from(partition), subset);
        Self {
            partition,
            parts: [half(0), half(1)],
        }
    }

    /// An error that no block of this partition can better
    /// ([`off_the_line`]).
    pub(crate) fn off_the_lines(&self) -> f64 {
        self.parts.iter().map(off_the_line).sum()
    }

    /// The [`slack`] of a block.
    pub(crate) fn slack(&self, signed: bool) -> f64 {
        self.parts.iter().map(|part| slack(part, signed)).sum()
    }

    /// Where the fits of each part begin.
    pub(crate) fn shapes(&self) -> [Shapes; 2] {
        self.parts.each_ref().map(|part| shapes(part, &STARTS))
    }

    /// The best lines from `shapes` in endpoints of `bits` bits.
    pub(crate) fn free(&self, shapes: &[Shapes; 2], bits: u8, signed: bool) -> Free {
        let grid = Grid::free(bits, signed);
        Free(core::array::from_fn(|half| {
            let part = &self.parts[half];
            let targets = fit::targets(part, &grid);
            let mut found = Best::<KEPT>::NONE;
            for (_, shape) in shapes[half].kept() {
                let most = BEHIND * found.0[0].error;
                found.keep(fit::turns(part, &grid, &targets, shape, most));
            }
            let mut best = Best::NONE;
            for line in found.0.into_iter().filter(|line| line.error.is_finite()) {
                best.keep(fit::around(part, &grid, &targets, line));
                best.keep(line);
            }
            best
        }))
    }

    /// The best block of this partition in the mode that is row `row` of
    /// [`MODES`], from the lines of `free`; or none better than `limit`, the
    /// error of a block there is already.
    pub(crate) fn mode(
        &self,
        texels: &Texels,
        (shapes, free): (&[Shapes; 2], &Free),
        row: usize,
        limit: f64,
    ) -> Option<Fitted> {
        debug_assert_eq!(MODES[row].subsets(), 2);
        let grid = Grid::of(&MODES[row], texels.signed);
        let [first, second] = &free.0;
        let mut best = [Line::NONE; 2];
        let mut least = limit;
        let mut keep = |two: Two| {
            let error = two[0].error + two[1].error;
            if error < least {
                (least, best) = (error, two);
            }
        };
        if holds(&grid, &first.0[0].ends, &second.0[0].ends) {
            keep([first.0[0], second.0[0]]);
        } else {
            let targets = self.parts.each_ref().map(|part| fit::targets(part, &grid));
            let mut near = [Line::NONE; 2];
            for a in first.0.iter().filter(|line| line.error.is_finite()) {
                for b in second.0.iter().filter(|line| line.error.is_finite()) {
                    let shapes = [a.shape, b.shape];
                    let two = self.turns(&grid, &targets, shapes, f64::INFINITY);
                    if two[0].error + two[1].error < near[0].error + near[1].error {
                        near = two;
                    }
                }
            }
            near = self.others(&grid, &targets, shapes, near);
            keep(self.around(&grid, &targets, near));
        }
        (least < limit).then(|| {
            let [a, b] = best;
            let [one, other] = &self.parts;
            fit::block(texels, row, self.partition, &[(one, a), (other, b)])
        })
    }

    /// `two`, or the best that can be had from it by giving one part every
    /// shape of `shapes` in turn while the other keeps its own, and then the
    /// other, until neither helps.
    fn others(
        &self,
        grid: &Grid,
        targets: &[[[f64; 16]; 3]; 2],
        shapes: &[Shapes; 2],
        mut two: Two,
    ) -> Two {
        let error = |two: &Two| two[0].error + two[1].error;
        let (mut half, mut idle) = (0, 0);
        while idle < 2 {
            let mut best = two;
            for (_, shape) in shapes[half].kept() {
                let mut both = [two[0].shape, two[1].shape];
                both[half] = *shape;
                let other = self.turns(grid, targets, both, BEHIND * error(&best));
                if error(&other) < error(&best) {
                    best = other;
                }
            }
            idle = if error(&best) < error(&two) {
                0
            } else {
                idle + 1
            };
            two = best;
            half = 1 - half;
        }
        two
    }

    /// The nearest indices between the endpoints of `ends`, with each part's
    /// first pixel's of the lower half.
    fn indices(&self, grid: &Grid, ends: &[Ends; 2]) -> Two {
        let [one, other] = &self.parts;
        let (_, mut second) = any_indices(other, grid, &ends[1]);
        if !other.storable(&second.shape) {
            // Either end of this line may be the first.
            second = second.turned(other);
        }
        let (colors, first) = any_indices(one, grid, &ends[0]);
        if one.storable(&first.shape) {
            return [first, second];
        }
        let turned = first.turned(one);
        if holds(grid, &turned.ends, &second.ends) {
            return [turned, second];
        }
        [lower(one, &colors, first), second]
    }

    /// The best endpoints for the indices `shapes` and the nearest indices for
    /// those in turn, until the error stays, or is more than `most`.
    fn turns(
        &self,
        grid: &Grid,
        targets: &[[[f64; 16]; 3]; 2],
        shapes: [Shape; 2],
        most: f64,
    ) -> Two {
        let mut best = shapes.map(|shape| Line {
            shape,
            ..Line::NONE
        });
        loop {
            let shapes = [best[0].shape, best[1].shape];
            let four: [_; 3] =
                core::array::from_fn(|c| four(&self.parts, grid, c, targets, &shapes));
            let ends = [four.map(|[first, _]| first), four.map(|[_, second]| second)];
            let two = self.indices(grid, &ends);
            if two[0].error + two[1].error >= best[0].error + best[1].error {
                return best;
            }
            best = two;
            if best[0].error + best[1].error > most {
                return best;
            }
        }
    }

    /// `two`, or the best that can be had from it a move at a time: both
    /// endpoints of a line in a channel by a few steps, or all four by one,
    /// with new indices.
    fn around(&self, grid: &Grid, targets: &[[[f64; 16]; 3]; 2], mut two: Two) -> Two {
        let error = |two: &Two| two[0].error + two[1].error;
        loop {
            let mut best = two;
            for channel in 0..3 {
                let mut attempt = |moves: [[i32; 2]; 2]| {
                    let mut ends = [two[0].ends, two[1].ends];
                    for (ends, moves) in ends.iter_mut().zip(moves) {
                        for (end, by) in ends[channel].iter_mut().zip(moves) {
                            *end += by;
                        }
                    }
                    if holds(grid, &ends[0], &ends[1]) {
                        let moved = self.indices(grid, &ends);
                        if error(&moved) < error(&best) {
                            best = moved;
                        }
                    }
                };
                for a in -REACH..=REACH {
                    for b in -REACH..=REACH {
                        attempt([[a, b], [0; 2]]);
                        attempt([[0; 2], [a, b]]);
                    }
                }
                attempt([[1; 2]; 2]);
                attempt([[-1; 2]; 2]);
            }
            if error(&best) >= error(&two) {
                return two;
            }
            let shapes = [best[0].shape, best[1].shape];
            let turned = self.turns(grid, targets, shapes, f64::INFINITY);
            two = if error(&turned) < error(&best) {
                turned
            } else {
                best
            };
        }
    }
}

/// The square of how much the root of an error can be less than the root of
/// an ideal one's ([`beyond`]), for `part`.
///
/// What is interpolated is rounded, scaled and rounded down. In the unsigned
/// format a value is then within three quarters of a step of an ideal one that
/// lies half a step up, which the ideal ends could as well have been. In the
/// signed it is rounded toward 0, from either side, and within one and a half.
pub(crate) fn slack(part: &Part, signed: bool) -> f64 {
    let step = if signed { 1.5 } else { 0.75 };
    step * step * part.weight()
}

/// Whether a block can't be better than one of the error `best`, where its
/// ideal, between ends of any fineness, has the error `ideal`.
pub(crate) fn beyond(ideal: f64, slack: f64, best: f64) -> bool {
    // The root of the ideal is no less than the other roots together.
    let over = ideal - best - slack;
    over >= 0.0 && over * over >= 4.0 * slack * best
}

/// Whether a block of the mode of `grid` can store the endpoints `first` of
/// the first line and `second` of the second.
fn holds(grid: &Grid, first: &Ends, second: &Ends) -> bool {
    (0..3).all(|channel| {
        let [base, end] = first[channel];
        let others = [end, second[channel][0], second[channel][1]];
        others
            .iter()
            .all(|&other| grid.holds(channel, [base, other]))
    })
}

/// The four endpoints of `channel`, two for each part, that are best where
/// each pixel has the index `shapes` gives it.
fn four(
    parts: &[Part; 2],
    grid: &Grid,
    channel: usize,
    targets: &[[[f64; 16]; 3]; 2],
    shapes: &[Shape; 2],
) -> [[i32; 2]; 2] {
    let sums: [_; 2] = core::array::from_fn(|half| {
        Sums::of(
            &parts[half],
            channel,
            &targets[half][channel],
            &shapes[half],
        )
    });
    let near = sums.map(|sums| sums.within(grid.range()).map(|end| grid.nearest(end)));
    let around = |half: usize, near, may: &dyn Fn([i32; 2]) -> bool| {
        let (part, shape) = (&parts[half], &shapes[half]);
        nearby(part, (grid, channel), &sums[half], near, shape, may)
    };
    let Some(limits) = grid.limits.map(|limits| limits[channel]) else {
        let may = |[a, b]: [i32; 2]| grid.has(a) && grid.has(b);
        return [around(0, near[0], &may).1, around(1, near[1], &may).1];
    };
    let [base, end] = near[0];
    let others = [end, near[1][0], near[1][1]];
    let base = if others
        .iter()
        .all(|&other| grid.holds(channel, [base, other]))
    {
        base
    } else {
        grid.nearest(place(grid, |first| {
            let reach = grid.reach(first, limits);
            let second = sums[0].second(first, reach);
            sums[0].error([first, second]) + sums[1].error(sums[1].within(reach))
        }))
    };
    let mut best = (f64::INFINITY, near);
    for first in (base - 1..=base + 1).filter(|&first| grid.has(first)) {
        let wide = f64::from(grid.wide(first));
        let reach = grid.reach(wide, limits);
        let may = |other: i32| grid.holds(channel, [first, other]);
        let stored = |end: f64| grid.in_reach(channel, first, grid.nearest(end));
        // The second endpoint of the first line.
        let mut one = (f64::INFINITY, first);
        let free = stored(sums[0].second(wide, grid.range()));
        for end in (free - 1..=free + 1).filter(|&end| may(end)) {
            let error = held(&parts[0], grid, channel, [first, end], &shapes[0], one.0);
            if error < one.0 {
                one = (error, end);
            }
        }
        // The second line's two.
        let near = if near[1].iter().all(|&end| may(end)) {
            near[1]
        } else {
            sums[1].within(reach).map(stored)
        };
        let other = around(1, near, &|[a, b]| may(a) && may(b));
        if one.0 + other.0 < best.0 {
            best = (one.0 + other.0, [[first, one.1], other.1]);
        }
    }
    best.1
}
