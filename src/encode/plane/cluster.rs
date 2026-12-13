//! The ordered cluster fit of a plane with two-bit indices: every
//! assignment of indices that the order of the pixels along their axis
//! allows, each scored in closed form, and the best few of them fitted.
//!
//! # The cuts
//!
//! The pixels are sorted along the principal axis of their scatter, each
//! channel's part by its weight ([`Plane::order`]). A cut divides the
//! sorted run into four groups, any of them empty, at the places
//! `c1 <= c2 <= c3`, and gives the groups the indices 0 to 3 in order. For
//! `n` pixels there are `(n + 1)(n + 2)(n + 3) / 6` cuts: 969 for sixteen,
//! 165 for eight, 56 for five.
//!
//! # A cut's error, unrounded
//!
//! Take a pixel's value less the mean of the plane's, times their count,
//! as `X = n * x - s`, a whole number, and the weights of the four indices
//! as `w = 0, 21, 43, 64`. Against their weights, the pixels' values in a
//! channel have a line of least squares, and with endpoints on that line,
//! unrounded, the squared error left is
//!
//! ```text
//! n^2 * error = sum of X^2 - n * Q^2 / D
//! ```
//!
//! with `Q` the sum of `w * X` and `D = n * W2 - W1^2`, where `W1` and `W2`
//! are the sums of `w` and of `w^2`. (`D` is 0 only where every pixel has
//! one index, and then `Q` is 0 too: nothing is explained.) The sum of
//! `X^2` is the same for every cut, so the cut whose error is least is the
//! one whose *score*, the sum over channels of `weight * Q^2 / D`, is
//! greatest.
//!
//! With `P` the running sums of the sorted pixels' `X`, which come to 0
//! over all of them, a cut's sums are
//!
//! ```text
//! Q  = -(21 * P[c1] + 22 * P[c2] + 21 * P[c3])
//! W1 = 64 * n - (21 * c1 + 22 * c2 + 21 * c3)
//! W2 = 4096 * n - (441 * c1 + 1408 * c2 + 2247 * c3)
//! ```
//!
//! so every cut costs the same few operations, and none touches a pixel
//! ([`Plane::scan`]).
//!
//! # From the best cuts to a fit
//!
//! The score is that of endpoints as any numbers between any bounds. The
//! mode stores few bits of them, from 0 to 255, and that can change which
//! cut is best. Cuts often score alike where a subset has few pixels or
//! two values: every cut that puts two clusters at two different indices
//! leaves the same error unrounded, and all but the one at the outer
//! indices need endpoints past 0 or 255. So the cuts with the best few
//! scores may be ranked again ([`How::ranked`]) as the reference fit ranks
//! a cut: by its form at the least-squares endpoints, each held within 0
//! to 255 and rounded to the nearest value the mode stores.
//!
//! The best few cuts then ([`How::kept`]) are each fitted as the reference
//! fit fits a cut: the least-squares endpoints, quantised by the form under
//! each setting of the P-bits, and each pixel then at the index that
//! decodes nearest it, the error taken exactly. The least error is kept; of
//! two alike, the cut ranked first. Where asked, the endpoints are then
//! solved again for the indices they were given, while the error falls.
//!
//! On planes of 40 textures of a viewer's cache (the predictor's best two
//! choices of each mode with such planes, 937,891 planes), the error over
//! the reference fit's, summed, was 0.07 dB keeping one cut of sixteen
//! ranked again, 0.05 dB keeping two; by score alone, 1.26 dB keeping one
//! and 0.08 dB keeping four. The quick fit's was 0.72 dB.
//!
//! A plane whose pixels are all one value has no axis, and is solved
//! outright as the reference fit solves it.
//!
//! # Time
//!
//! The cuts are scanned one at a time ([`Plane::cluster`]) or sixteen to a
//! vector ([`Plane::cluster_at`]), which fit alike. On 20,000 of those
//! planes, one core, the fit took 3.4 microseconds a plane scanning one cut
//! at a time, and 1.8 and 1.7 in AVX2's and AVX-512's lanes: about ten
//! times the quick fit's 0.17 and a thirteenth of the reference fit's 22.
//! Of the 1.7, ranking sixteen cuts again was 0.6. Setting the P-bits by
//! the form before the indices were assigned, once, in place of assigning
//! them under each setting, took 3% off and cost 0.013 dB.
//!
//! # Numbers
//!
//! `X`, the running sums, `Q`, `W1`, `W2` and `D` are whole numbers, and
//! exact. The axis, the places along it and the score are 32-bit floating
//! point, correctly rounded operations in the order written here and no
//! fused multiply-add: a score is each channel's `Q` squared, times the
//! channel's weight, added from the first channel, over `D`. So any
//! machine, and a vector of cuts in lanes, makes the same scores. Pixels at
//! one place along the axis keep the order they came in, and of two cuts
//! that score alike the first in the order of `c3`, then `c2`, then `c1`,
//! each rising, is ranked first.

mod lanes;
#[cfg(test)]
mod tests;

use super::{Fit, Plane, Sums};
use crate::tables;

/// The most cuts a fit can keep to measure.
pub(crate) const MOST_KEPT: usize = 16;

/// The cuts of sixteen pixels.
const ALL_CUTS: usize = 969;

/// Every cut of sixteen pixels as its three places, in the order they are
/// scored: the third place rising, then the second, then the first. Those
/// of `n` pixels, the cuts whose third place is `n` or under, are the first
/// `(n + 1)(n + 2)(n + 3) / 6`.
static CUTS: [[u8; 3]; ALL_CUTS] = {
    let mut cuts = [[0; 3]; ALL_CUTS];
    let mut at = 0;
    let mut c3 = 0;
    while c3 <= 16 {
        let mut c2 = 0;
        while c2 <= c3 {
            let mut c1 = 0;
            while c1 <= c2 {
                cuts[at] = [c1, c2, c3];
                at += 1;
                c1 += 1;
            }
            c2 += 1;
        }
        c3 += 1;
    }
    cuts
};

/// Room for every cut's score, a vector's store past the last, and a
/// vector's padding after that.
const ROOM: usize = ALL_CUTS + 32;

/// How a plane is fitted by its cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct How {
    /// How many cuts are kept by their score and measured: 1 to
    /// [`MOST_KEPT`].
    pub(crate) kept: usize,
    /// How many times the axis is multiplied by the scatter matrix.
    pub(crate) turns: u8,
    /// Whether the endpoints of the best fit are solved again for its
    /// indices, and again for the indices that gives, while the error
    /// falls.
    pub(crate) refine: bool,
    /// Where not 0, how many cuts are kept by their score and then ranked
    /// again by the error of their endpoints each rounded to the nearest
    /// value the mode stores, before the best [`How::kept`] of them by that
    /// are measured: 1 to [`MOST_KEPT`].
    pub(crate) ranked: usize,
}

/// A cut, as where the second, third and fourth groups begin, and its
/// score.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Scored {
    score: f32,
    cut: [u8; 3],
}

/// The cuts with the best scores offered so far, the best first.
#[derive(Debug)]
struct Best {
    kept: [Scored; MOST_KEPT],
    count: usize,
    /// How many are kept at most.
    most: usize,
}

impl Best {
    fn new(most: usize) -> Self {
        Self {
            kept: [Scored {
                score: 0.0,
                cut: [0; 3],
            }; MOST_KEPT],
            count: 0,
            most: most.clamp(1, MOST_KEPT),
        }
    }

    /// Keeps `cut` if its score is among the best so far: after those that
    /// score as well, so that the first offered of two stays first.
    fn offer(&mut self, score: f32, cut: [u8; 3]) {
        if self.count == self.most && score <= self.kept[self.most - 1].score {
            return;
        }
        let mut at = self.count.min(self.most - 1);
        while at > 0 && self.kept[at - 1].score < score {
            self.kept[at] = self.kept[at - 1];
            at -= 1;
        }
        self.kept[at] = Scored { score, cut };
        self.count = (self.count + 1).min(self.most);
    }

    /// The cuts kept, the best first.
    fn kept(&self) -> &[Scored] {
        &self.kept[..self.count]
    }
}

impl Plane {
    /// Each pixel's value less the plane's mean, times the count of
    /// pixels: `X` in the module's account, 0 in a channel the plane lacks.
    fn centred(&self) -> [[i32; 4]; 16] {
        let n = self.n as i32;
        let mut sum = [0i32; 4];
        for x in &self.x[..self.n] {
            for (sum, &value) in sum.iter_mut().zip(x).take(self.channels) {
                *sum += i32::from(value);
            }
        }
        let mut centred = [[0; 4]; 16];
        for (centred, x) in centred.iter_mut().zip(&self.x[..self.n]) {
            for channel in 0..self.channels {
                centred[channel] = n * i32::from(x[channel]) - sum[channel];
            }
        }
        centred
    }

    /// Sorts the pixels along the principal axis of their scatter, each
    /// channel's part of both by its weight, and gives where each sorted
    /// pixel was.
    ///
    /// The axis is a column of the scatter matrix, that of the channel
    /// whose weighted variance is greatest (the first of those alike),
    /// multiplied by the matrix `turns` times, each time scaled to a
    /// greatest part of 1 first. A pixel's place is the sum over channels
    /// of the weight, times the axis's part, times `X`.
    fn order(&mut self, turns: u8) -> [u8; 16] {
        let centred = self.centred();
        let channels = self.channels;
        let mut scatter = [[0f32; 4]; 4];
        for c in 0..channels {
            for d in c..channels {
                // At most 16 * 4080^2, which 32 bits hold.
                let mut entry = 0i32;
                for x in &centred[..self.n] {
                    entry += x[c] * x[d];
                }
                scatter[c][d] = entry as f32;
                scatter[d][c] = entry as f32;
            }
        }
        let weight = self.weight.map(|weight| weight as f32);
        let mut first = 0;
        for c in 1..channels {
            if weight[c] * scatter[c][c] > weight[first] * scatter[first][first] {
                first = c;
            }
        }
        let mut axis: [f32; 4] = core::array::from_fn(|c| scatter[c][first]);
        for _ in 0..turns {
            let most = axis.iter().fold(0f32, |most, part| most.max(part.abs()));
            if most == 0.0 {
                break;
            }
            let scaled: [f32; 4] = core::array::from_fn(|d| weight[d] * (axis[d] / most));
            axis = core::array::from_fn(|c| {
                let mut total = 0f32;
                for d in 0..channels {
                    total += scatter[c][d] * scaled[d];
                }
                total
            });
        }
        let scale: [f32; 4] = core::array::from_fn(|c| weight[c] * axis[c]);
        let mut along = [0f32; 16];
        for (along, x) in along.iter_mut().zip(&centred[..self.n]) {
            for c in 0..channels {
                *along += scale[c] * x[c] as f32;
            }
        }
        // By insertion, which keeps the order of pixels at one place.
        let mut order: [u8; 16] = core::array::from_fn(|pixel| pixel as u8);
        for pixel in 1..self.n {
            let mut at = pixel;
            while at > 0 && along[usize::from(order[at - 1])] > along[usize::from(order[at])] {
                order.swap(at - 1, at);
                at -= 1;
            }
        }
        let x = self.x;
        for (at, &pixel) in order[..self.n].iter().enumerate() {
            self.x[at] = x[usize::from(pixel)];
        }
        order
    }

    /// The running sums of `X`: entry `k` is the sum over the first `k`
    /// pixels as they stand, in each channel.
    fn running(&self) -> [[i32; 4]; 17] {
        let centred = self.centred();
        let mut prefix = [[0i32; 4]; 17];
        for (pixel, x) in centred[..self.n].iter().enumerate() {
            for channel in 0..4 {
                prefix[pixel + 1][channel] = prefix[pixel][channel] + x[channel];
            }
        }
        prefix
    }

    /// Scores every cut of the pixels as they stand, which are sorted, and
    /// offers each to `best`: see the module's account.
    fn scan(&self, best: &mut Best) {
        let n = self.n;
        let count = n as i32;
        let prefix = self.running();
        let weight = self.weight.map(|weight| weight as f32);
        for c3 in 0..=n {
            for c2 in 0..=c3 {
                // What the second and third places add to `Q`, `W1` and
                // `W2`.
                let mut part = [0i32; 4];
                for (part, (at_c2, at_c3)) in
                    part.iter_mut().zip(prefix[c2].iter().zip(&prefix[c3]))
                {
                    *part = 22 * at_c2 + 21 * at_c3;
                }
                let (c2, c3) = (c2 as i32, c3 as i32);
                let (w1_part, w2_part) = (22 * c2 + 21 * c3, 1408 * c2 + 2247 * c3);
                for c1 in 0..=c2 {
                    let at_c1 = &prefix[c1 as usize];
                    let w1 = 64 * count - (21 * c1 + w1_part);
                    let w2 = 4096 * count - (441 * c1 + w2_part);
                    let d = count * w2 - w1 * w1;
                    let score = if d == 0 {
                        0.0
                    } else {
                        let mut numerator = 0f32;
                        for channel in 0..self.channels {
                            // `-Q`, which squares the same.
                            let q = (21 * at_c1[channel] + part[channel]) as f32;
                            numerator += weight[channel] * (q * q);
                        }
                        numerator / d as f32
                    };
                    best.offer(score, [c1 as u8, c2 as u8, c3 as u8]);
                }
            }
        }
    }

    /// Ranks `scored` again by the error of each cut's endpoints rounded
    /// to the nearest values the mode stores, and fills `cuts` with the
    /// best `kept` of them by that, the best first; of two alike, the one
    /// scored higher. Gives how many.
    fn rerank(&self, scored: &[Scored], kept: usize, cuts: &mut [[u8; 3]; MOST_KEPT]) -> usize {
        let weights = tables::weights(2);
        let prefix = self.prefix();
        let mut ranks = [(i64::MAX, [0u8; 3]); MOST_KEPT];
        for (rank, scored) in ranks.iter_mut().zip(scored) {
            let mut sums = Sums::default();
            let mut from = 0;
            for (level, &w) in weights.iter().enumerate() {
                let to = if level == 3 {
                    self.n
                } else {
                    usize::from(scored.cut[level])
                };
                sums.add_run(i64::from(w), from, to, &prefix);
                from = to;
            }
            *rank = (self.rank(&sums), scored.cut);
        }
        let ranks = &mut ranks[..scored.len()];
        // By insertion, so the cut scored higher stays first of two alike.
        for at in 1..ranks.len() {
            let mut to = at;
            while to > 0 && ranks[to - 1].0 > ranks[to].0 {
                ranks.swap(to - 1, to);
                to -= 1;
            }
        }
        let count = kept.min(ranks.len());
        for (cut, &(_, ranked)) in cuts.iter_mut().zip(&ranks[..count]) {
            *cut = ranked;
        }
        count
    }

    /// Fits a plane with two-bit indices by its cuts, as `how` says: see
    /// the module's account. The cuts are scanned one at a time.
    pub(crate) fn cluster(&self, how: &How) -> Fit {
        self.cluster_with(how, Self::scan)
    }

    /// [`Plane::cluster`] with the cuts scanned in the lanes of `level`'s
    /// instruction set: the same fit at every level.
    pub(crate) fn cluster_at(&self, level: fearless_simd::Level, how: &How) -> Fit {
        fearless_simd::dispatch!(level, simd => lanes::cluster(simd, self, how))
    }

    /// [`Plane::cluster`], with the cuts of the sorted pixels scored and
    /// offered to the best kept by `scan`.
    #[inline(always)]
    fn cluster_with(&self, how: &How, scan: impl FnOnce(&Self, &mut Best)) -> Fit {
        debug_assert_eq!(self.index_bits, 2, "a plane with two-bit indices");
        if let Some(flat) = self.flat() {
            return flat;
        }
        let mut sorted = *self;
        let order = sorted.order(how.turns);
        let mut best = Best::new(how.kept.max(how.ranked));
        scan(&sorted, &mut best);
        let mut cuts = [[0u8; 3]; MOST_KEPT];
        let count = if how.ranked == 0 {
            for (cut, scored) in cuts.iter_mut().zip(best.kept()) {
                *cut = scored.cut;
            }
            best.count
        } else {
            sorted.rerank(best.kept(), how.kept, &mut cuts)
        };
        let mut fit: Option<Fit> = None;
        for kept in &cuts[..count] {
            let mut cut = [0; 15];
            cut[..3].copy_from_slice(kept);
            let first = sorted.first(&cut);
            if fit.is_none_or(|fit| first.error < fit.error) {
                fit = Some(first);
            }
        }
        let mut fit = fit.unwrap_or_default();
        if how.refine {
            fit = sorted.refine(fit);
        }
        // Back to the order the pixels came in.
        let mut indices = [0; 16];
        for (at, &pixel) in order[..self.n].iter().enumerate() {
            indices[usize::from(pixel)] = fit.indices[at];
        }
        Fit { indices, ..fit }
    }
}
