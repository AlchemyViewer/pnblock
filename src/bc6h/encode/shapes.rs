//! Where the fits begin: ways to give the pixels of a part their indices,
//! before any mode is thought of ([`shapes`]).
//!
//! They come from between the ends of the line through the values, each end
//! drawn in or pushed out by a little or a lot; from between each two of the
//! pixels; and from between pairs of colours drawn by chance, the same chance
//! for every block. All are taken in turns, from endpoints of any fineness to
//! the nearest indices and back, to where they end. The drawn ones find what
//! lies along no line through the pixels, and of blocks of one subset about
//! one in ten is the better for them.
//!
//! Besides, there is one index for all the pixels, each in turn, and for a part
//! of two colours every two indices. Between ends of any fineness each of those
//! is as good as another, and what tells them apart is a mode's rounding.

#[cfg(test)]
mod tests;

use super::part::{Part, Shape, Sums};

/// The most ways there can be: one from each pair of ends of the line, from
/// each pair of pixels and from each pair of colours drawn, one for each index,
/// and one for each two indices of a part of two colours.
const MOST: usize = 15 * 15 + 16 * 15 / 2 + 512 + 8 + 8 * 15;

/// How far outside a channel's values an end is drawn at most, as a part of
/// how far apart they are.
const OUTSIDE: f64 = 0.4;

/// How many times at most a shape goes to the endpoints that suit it and back.
const TURNS: usize = 16;

/// How many times a matrix is squared for its first eigenvector, which leaves
/// its 256th power.
const SQUARED: usize = 8;

/// How many places a fit begins from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Starts {
    /// How far each end of the line through the values is drawn in, or, where
    /// it is less than 0, pushed out, as parts of the line's length.
    pub(crate) insets: &'static [f64],
    /// How many pairs of colours are drawn by chance.
    pub(crate) drawn: usize,
}

/// The ways to give a part's pixels their indices that its fits begin from,
/// each once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shapes {
    kept: [Shape; MOST],
    /// The error of each between ends of any fineness.
    errors: [f64; MOST],
    count: usize,
}

impl Shapes {
    /// The shapes, each with its error between ends of any fineness, the least
    /// first.
    pub(crate) fn kept(&self) -> impl Iterator<Item = (f64, &Shape)> {
        let errors = self.errors[..self.count].iter().copied();
        errors.zip(&self.kept)
    }

    /// The least error of any of them.
    pub(crate) fn error(&self) -> f64 {
        self.errors[0]
    }

    fn keep(&mut self, (error, shape): (f64, Shape)) {
        if self.kept[..self.count].contains(&shape) {
            return;
        }
        let at = self.errors[..self.count].partition_point(|&other| other <= error);
        self.count += 1;
        self.errors[at..self.count].rotate_right(1);
        self.kept[at..self.count].rotate_right(1);
        self.errors[at] = error;
        self.kept[at] = shape;
    }
}

/// The error and the indices that `ends` lead to, by going from the endpoints
/// to the nearest indices and back until the error stays.
fn settled(part: &Part, mut ends: [[f64; 2]; 3]) -> (f64, Shape) {
    let mut best = (f64::INFINITY, [0; 16]);
    for _ in 0..TURNS {
        let mut colors = [[0.0; 3]; 16];
        for (color, &level) in colors.iter_mut().zip(part.levels) {
            *color = ends.map(|[first, second]| first + (second - first) * f64::from(level) / 64.0);
        }
        let (shape, error) = part.nearest(&colors);
        if error >= best.0 {
            break;
        }
        let storable = part.storable(&shape);
        best = (error, if storable { shape } else { part.turned(shape) });
        ends = core::array::from_fn(|c| Sums::of(part, c, &part.values[c], &best.1).answer());
    }
    best
}

/// The ways to give the pixels of `part` their indices.
pub(crate) fn shapes(part: &Part, starts: &Starts) -> Shapes {
    let mut shapes = Shapes {
        kept: [[0; 16]; MOST],
        errors: [f64::INFINITY; MOST],
        count: 0,
    };
    if let Some(line) = Line::through(part) {
        for &low in starts.insets {
            for &high in starts.insets {
                shapes.keep(settled(part, line.ends(low, high)));
            }
        }
    }
    // Every pixel by one index. Between two endpoints lie values finer than the
    // endpoints' own, and where a part's are all but one colour that can be
    // worth more than to tell them apart.
    for index in 0..part.levels.len() as u8 / 2 {
        let mut shape = [0; 16];
        shape[..part.count].fill(index);
        shapes.keep((spread(part), shape));
    }
    for first in 0..part.count {
        for second in first + 1..part.count {
            let ends = part.values.map(|values| [values[first], values[second]]);
            if ends.iter().any(|[a, b]| (a - b).abs() > 0.5) {
                shapes.keep(settled(part, ends));
            }
        }
    }
    if let Some(second) = part.second() {
        let count = part.levels.len() as u8;
        for first in 0..count / 2 {
            for other in (0..count).filter(|&other| other != first) {
                let mut shape = [0; 16];
                for (index, second) in shape[..part.count].iter_mut().zip(second) {
                    *index = if second { other } else { first };
                }
                shapes.keep((0.0, shape));
            }
        }
    }
    let mut chance = Chance(1);
    let boxes: [_; 3] = core::array::from_fn(|channel| {
        let [least, most] = part.range(channel);
        let wide = (most - least).max(1.0);
        [least - OUTSIDE * wide, (1.0 + 2.0 * OUTSIDE) * wide]
    });
    for _ in 0..starts.drawn {
        let ends = boxes.map(|[from, wide]| [(); 2].map(|()| from + wide * chance.part()));
        shapes.keep(settled(part, ends));
    }
    shapes
}

/// The error of `part` where every pixel decodes to the mean.
fn spread(part: &Part) -> f64 {
    let channels = part.values.iter().zip(&part.weights);
    let apart = channels.map(|(values, weights)| {
        let pixels = || values[..part.count].iter().zip(weights);
        let count: f64 = pixels().map(|(_, w)| w).sum();
        if count <= 0.0 {
            return 0.0;
        }
        let mean = pixels().map(|(v, w)| v * w).sum::<f64>() / count;
        pixels().map(|(v, w)| w * ((v - mean) * (v - mean))).sum()
    });
    apart.sum()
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

/// The line that a part's values lie nearest to.
struct Line {
    middle: [f64; 3],
    axis: [f64; 3],
    /// How far along the axis the first value lies and the last.
    reach: [f64; 2],
}

impl Line {
    /// The line through the values of `part`, or none where those that count
    /// are one colour.
    ///
    /// Where an error counts for more in one channel than in another, a line
    /// has to follow the first more closely. For weights that are a number
    /// for each channel, the direction is the first eigenvector of the
    /// values' covariance by those weights. Here each channel has the mean of
    /// its pixels' weights, and each pixel the mean of its channels'.
    fn through(part: &Part) -> Option<Self> {
        let by_pixel: [f64; 16] = core::array::from_fn(|n| part.weights.iter().map(|w| w[n]).sum());
        let by_channel = part.weights.map(|weights| weights.iter().sum::<f64>());
        let (middle, matrix) = covariance(part, &by_pixel, &by_channel)?;
        let axis = first_axis(&matrix)?;
        let length: f64 = (0..3).map(|c| by_channel[c] * axis[c] * axis[c]).sum();
        let mut reach = [f64::INFINITY, f64::NEG_INFINITY];
        for (n, &w) in by_pixel[..part.count].iter().enumerate() {
            if w > 0.0 {
                let apart = |c: usize| part.values[c][n] - middle[c];
                let along: f64 = (0..3).map(|c| by_channel[c] * axis[c] * apart(c)).sum();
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

/// The mean of the values of `part` by the weights `by_pixel`, and the sums
/// of their products about it, each column by its channel's weight in
/// `by_channel`; or none where no pixel counts.
fn covariance(
    part: &Part,
    by_pixel: &[f64; 16],
    by_channel: &[f64; 3],
) -> Option<([f64; 3], [[f64; 3]; 3])> {
    let by_pixel = &by_pixel[..part.count];
    let count: f64 = by_pixel.iter().sum();
    if count <= 0.0 {
        return None;
    }
    let middle = part.values.map(|values| {
        let sums = values.iter().zip(by_pixel).map(|(v, w)| v * w);
        sums.sum::<f64>() / count
    });
    let mut matrix = [[0.0; 3]; 3];
    for (a, row) in matrix.iter_mut().enumerate() {
        for (b, entry) in row.iter_mut().enumerate() {
            for (n, w) in by_pixel.iter().enumerate() {
                let apart = |c: usize| part.values[c][n] - middle[c];
                *entry += w * apart(a) * apart(b);
            }
            *entry *= by_channel[b];
        }
    }
    Some((middle, matrix))
}

/// The first eigenvector of `matrix`, its greatest part 1 or -1, or none
/// where the matrix is of zeros.
///
/// It is the longest column of a high power of the matrix, in which the other
/// eigenvectors have all but gone. The longest can't be one that has no part of
/// it, as a column picked before could.
fn first_axis(matrix: &[[f64; 3]; 3]) -> Option<[f64; 3]> {
    let mut power = *matrix;
    for _ in 0..SQUARED {
        let size = power
            .as_flattened()
            .iter()
            .fold(0.0f64, |size, a| size.max(a.abs()));
        if size <= 0.0 {
            return None;
        }
        let unit = power.map(|row| row.map(|a| a / size));
        for (row, from) in power.iter_mut().zip(&unit) {
            *row = core::array::from_fn(|c| (0..3).map(|k| from[k] * unit[k][c]).sum());
        }
    }
    let length = |c: usize| power.iter().map(|row| row[c] * row[c]).sum::<f64>();
    let longest = (1..3).fold(0, |most, c| if length(c) > length(most) { c } else { most });
    let axis = power.map(|row| row[longest]);
    let size = axis.iter().fold(0.0f64, |size, a| size.max(a.abs()));
    (size > 0.0).then(|| axis.map(|a| a / size))
}

/// An error that no endpoints and indices for `part` can better, whatever
/// their fineness: how far its values lie from the line nearest to them.
///
/// It holds for any weights. Each is taken as no less than a number for its
/// pixel times one for its channel, and for such weights the least is known:
/// what the first eigenvalue leaves of the whole.
pub(crate) fn off_the_line(part: &Part) -> f64 {
    let by_channel = part.weights.map(|weights| weights.iter().sum::<f64>());
    let by_pixel: [f64; 16] = core::array::from_fn(|n| {
        let channels = part.weights.iter().zip(&by_channel);
        let counted = channels.filter(|&(_, &all)| all > 0.0);
        let least = counted.fold(f64::INFINITY, |least, (w, all)| least.min(w[n] / all));
        if least.is_finite() { least } else { 0.0 }
    });
    let Some((_, matrix)) = covariance(part, &by_pixel, &by_channel) else {
        return 0.0;
    };
    let Some(axis) = first_axis(&matrix) else {
        return 0.0;
    };
    // The eigenvalue, as the quotient that is right to the square of what the
    // axis is off by. The axis is off where the second eigenvalue is about as
    // great, and then what is left is as great too: by the 256th power the
    // quotient takes less than a thousandth of that too little away.
    let image = matrix.map(|row| row[0] * axis[0] + row[1] * axis[1] + row[2] * axis[2]);
    let along = |v: &[f64; 3]| (0..3).map(|c| by_channel[c] * axis[c] * v[c]).sum::<f64>();
    let whole = matrix[0][0] + matrix[1][1] + matrix[2][2];
    (0.999 * (whole - along(&image) / along(&axis))).max(0.0)
}
