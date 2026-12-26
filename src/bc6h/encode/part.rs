//! Some of a block's pixels, which share a line between two endpoints:
//! [`Part`], all sixteen or those of a subset, gathered for the fits; and
//! what the fits ask of it, the endpoints that suit its indices best
//! ([`Sums`]) and the indices that suit its endpoints ([`Part::nearest`]).

#[cfg(test)]
mod tests;

use super::texels::Texels;
use crate::bptc::{ANCHORS2, PARTITIONS2, WEIGHTS3, WEIGHTS4};

/// An index for each pixel of a part, in the part's order, and 0 past them.
/// The first pixel's is of the lower half: its top bit is not stored.
pub(crate) type Shape = [u8; 16];

/// Some of a block's pixels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    /// How many there are.
    pub(crate) count: usize,
    /// Which each is in the block. The first is the anchor, whose index is
    /// stored a bit short.
    pub(crate) pixels: [u8; 16],
    /// Their [values](super::input), a channel at a time.
    pub(crate) values: [[f64; 16]; 3],
    /// What a squared error in each counts for.
    pub(crate) weights: [[f64; 16]; 3],
    /// How far from the first endpoint each index is, in 64ths.
    pub(crate) levels: &'static [u8],
}

impl Part {
    /// Every pixel of a block of one subset.
    pub(crate) fn whole(texels: &Texels) -> Self {
        Self::of(texels, 0, &WEIGHTS4, |_| true)
    }

    /// The pixels of `subset`, 0 or 1, of the partition `partition` into two.
    pub(crate) fn half(texels: &Texels, partition: usize, subset: u8) -> Self {
        let anchor = if subset == 0 { 0 } else { ANCHORS2[partition] };
        Self::of(texels, anchor, &WEIGHTS3, |pixel| {
            PARTITIONS2[partition][pixel] == subset
        })
    }

    fn of(
        texels: &Texels,
        anchor: u8,
        levels: &'static [u8],
        inside: impl Fn(usize) -> bool,
    ) -> Self {
        let mut part = Self {
            count: 0,
            pixels: [0; 16],
            values: [[0.0; 16]; 3],
            weights: [[0.0; 16]; 3],
            levels,
        };
        let others = (0..16).filter(|&pixel| pixel != anchor && inside(usize::from(pixel)));
        for pixel in core::iter::once(anchor).chain(others) {
            part.pixels[part.count] = pixel;
            for channel in 0..3 {
                let from = usize::from(pixel);
                part.values[channel][part.count] = f64::from(texels.values[channel][from]);
                part.weights[channel][part.count] = texels.weights[channel][from];
            }
            part.count += 1;
        }
        part
    }

    /// `shape` from the other end: every pixel decodes to the same between
    /// the endpoints the other way around.
    pub(crate) fn turned(&self, mut shape: Shape) -> Shape {
        let top = self.levels.len() as u8 - 1;
        for index in &mut shape[..self.count] {
            *index = top - *index;
        }
        shape
    }

    /// Whether the first pixel's index can be stored.
    pub(crate) fn storable(&self, shape: &Shape) -> bool {
        usize::from(shape[0]) < self.levels.len() / 2
    }

    /// How far pixel `n`'s index in `shape` is from the first endpoint, in
    /// 64ths.
    #[inline(always)]
    pub(crate) fn level(&self, shape: &Shape, n: usize) -> u8 {
        self.levels[usize::from(shape[n])]
    }

    /// The error of pixel `n` by the nearest of `colors`, and which that is:
    /// of two as near, the first.
    pub(crate) fn index(&self, n: usize, colors: &[[f64; 3]]) -> (f64, u8) {
        let value = [self.values[0][n], self.values[1][n], self.values[2][n]];
        let weight = [self.weights[0][n], self.weights[1][n], self.weights[2][n]];
        let mut best = (f64::INFINITY, 0);
        for (index, color) in (0..).zip(colors) {
            let mut apart = 0.0;
            for channel in 0..3 {
                let d = color[channel] - value[channel];
                apart += weight[channel] * (d * d);
            }
            if apart < best.0 {
                best = (apart, index);
            }
        }
        best
    }

    /// The index of each pixel among what the indices decode to, and the
    /// error.
    pub(crate) fn nearest(&self, colors: &Colors) -> (Shape, f64) {
        let colors = &colors[..self.levels.len()];
        let (mut shape, mut error) = ([0; 16], 0.0);
        for (n, index) in shape[..self.count].iter_mut().enumerate() {
            let (apart, near) = self.index(n, colors);
            *index = near;
            error += apart;
        }
        (shape, error)
    }

    /// All its weights together.
    pub(crate) fn weight(&self) -> f64 {
        self.weights.iter().flatten().sum()
    }

    /// The least and the greatest value of `channel`.
    pub(crate) fn range(&self, channel: usize) -> [f64; 2] {
        let values = self.values[channel][..self.count].iter();
        values.fold([f64::INFINITY, f64::NEG_INFINITY], |[least, most], &v| {
            [least.min(v), most.max(v)]
        })
    }

    /// Which of its pixels are of another colour than the first, if those
    /// that count are of two colours. One that doesn't count is with the
    /// first.
    pub(crate) fn second(&self) -> Option<[bool; 16]> {
        let all = 0..self.count;
        let counts = |n: usize| self.weights.iter().any(|weights| weights[n] > 0.0);
        let same = |a: usize, b: usize| {
            let mut channels = self.values.iter().zip(&self.weights);
            channels.all(|(v, w)| w[a] <= 0.0 || w[b] <= 0.0 || (v[a] - v[b]).abs() < 0.5)
        };
        let first = all.clone().find(|&n| counts(n))?;
        let other = all.clone().find(|&n| counts(n) && !same(first, n))?;
        let with_first = |n: usize| !counts(n) || same(first, n);
        if !all.clone().all(|n| with_first(n) || same(other, n)) {
            return None;
        }
        // The colours are told apart from the first pixel's, whose index has
        // fewer bits.
        let turned = !with_first(0);
        let mut second = [false; 16];
        for n in all {
            second[n] = with_first(n) == turned;
        }
        Some(second)
    }
}

/// What each index decodes to: red, green and blue. A part of eight indices
/// has the first eight.
pub(crate) type Colors = [[f64; 3]; 16];

/// The sums that say how a channel's error goes with its two endpoints where
/// each pixel's index is held: but for what no endpoint changes, it is
/// `a e0^2 + 2 b e0 e1 + c e1^2 - 2 x e0 - 2 y e1`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sums {
    a: f64,
    b: f64,
    c: f64,
    x: f64,
    y: f64,
}

impl Sums {
    /// The sums of `channel` of `part` against `targets`, where its pixels
    /// have the indices `shape`. Where no pixel counts in the channel all do,
    /// so that it is coded near all the same.
    pub(crate) fn of(part: &Part, channel: usize, targets: &[f64; 16], shape: &Shape) -> Self {
        let weights = &part.weights[channel];
        let sums = Self::by(part, targets, shape, |n| weights[n]);
        if sums.a + sums.c > 0.0 {
            sums
        } else {
            Self::by(part, targets, shape, |_| 1.0)
        }
    }

    #[inline(always)]
    fn by(part: &Part, targets: &[f64; 16], shape: &Shape, weight: impl Fn(usize) -> f64) -> Self {
        let mut sums = Self::default();
        for (n, target) in targets[..part.count].iter().enumerate() {
            let far = f64::from(part.level(shape, n)) / 64.0;
            let near = 1.0 - far;
            let w = weight(n);
            sums.a += w * (near * near);
            sums.b += w * (near * far);
            sums.c += w * (far * far);
            sums.x += w * (near * target);
            sums.y += w * (far * target);
        }
        sums
    }

    /// The error of the endpoints `first` and `second`, but for what no
    /// endpoint changes.
    pub(crate) fn error(&self, [first, second]: [f64; 2]) -> f64 {
        first * (self.a * first + 2.0 * (self.b * second - self.x))
            + second * (self.c * second - 2.0 * self.y)
    }

    /// Whether every pixel that counts has the same index, so that a line of
    /// pairs of endpoints is as good as any.
    pub(crate) fn alike(&self) -> bool {
        self.a * self.c - self.b * self.b <= 1e-9 * (self.a + self.c) * (self.a + self.c)
    }

    /// The two endpoints of the least error: the least squares' answer. Where
    /// every pixel has the same index both are the mean.
    pub(crate) fn answer(&self) -> [f64; 2] {
        let Self { a, b, c, x, y } = *self;
        if self.alike() {
            return [(x + y) / (a + 2.0 * b + c); 2];
        }
        let det = a * c - b * b;
        [(c * x - b * y) / det, (a * y - b * x) / det]
    }

    /// The second endpoint of the least error, from `least` to `most`, where
    /// the first is `first`.
    pub(crate) fn second(&self, first: f64, [least, most]: [f64; 2]) -> f64 {
        let second = if self.c > 1e-12 * self.a {
            (self.y - self.b * first) / self.c
        } else {
            first
        };
        second.clamp(least, most)
    }

    /// The two endpoints of the least error, both from `least` to `most`.
    pub(crate) fn within(&self, range: [f64; 2]) -> [f64; 2] {
        let [least, most] = range;
        let answer = self.answer();
        if answer.iter().all(|end| least <= *end && *end <= most) {
            return answer;
        }
        // The error is a bowl, so its least in the square is on an edge.
        let over = Self {
            a: self.c,
            c: self.a,
            x: self.y,
            y: self.x,
            ..*self
        };
        let mut best = (f64::INFINITY, answer);
        for edge in range {
            for ends in [
                [edge, self.second(edge, range)],
                [over.second(edge, range), edge],
            ] {
                let error = self.error(ends);
                if error < best.0 {
                    best = (error, ends);
                }
            }
        }
        best.1
    }
}
