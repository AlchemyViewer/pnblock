//! The fit of one plane where the error is not a weight a channel.
//!
//! [`Plane::fit`] counts each channel's squared error by the channel's
//! weight. [`Weighed`] fits the same plane, laid out the same way, where a
//! pixel's error is
//!
//! ```text
//! s * (d^T F d) + 2 * (o . d) + k
//! ```
//!
//! for `d` the pixel's decode less its value in each of the plane's
//! channels. `F` is a symmetric form that is never negative, the same for
//! every pixel, with nothing between a channel the scales multiply and one
//! they do not. `s` is the pixel's scale on the channels it multiplies (the
//! colours: alpha is never scaled), and `o` and `k` are its linear and
//! constant terms. The scale is how much of the pixel shows. The linear and
//! constant terms are what another plane over the same pixels lends this
//! one where the form couples a channel of each: `k` is that plane's error
//! at the pixel and `o` the coupling, so that the error here is the block's.
//! A diagonal form, every scale 1 and no linear term is [`Plane`]'s error,
//! and then this fit is [`Plane::fit`] step for step: the tests hold the two
//! to the same fits.
//!
//! # Least squares under a form
//!
//! With the indices held, 4096 times the error, less what does not depend
//! on the endpoints, is
//!
//! ```text
//! sum over c, d of F[c][d] * (g e0c e0d + b (e0c e1d + e1c e0d) + a e1c e1d
//!                             - 64 (e0c p_d + e0d p_c + e1c q_d + e1d q_c))
//!   + 128 * sum over c of (e0c la_c + e1c lb_c)
//! ```
//!
//! with the uniform fit's five sums each taken with the pixels' scales (the
//! channels the scales multiply share `a`, `b` and `g`, and so do the
//! others), and `la` and `lb` the sums of `(64 - w) * o` and `w * o`. Where
//! the form is invertible on the channels it couples, which a positive
//! definite form is, the least is where
//!
//! ```text
//! g E0 + b E1 = 64 (p - F^-1 la)        b E0 + a E1 = 64 (q - F^-1 lb)
//! ```
//!
//! a channel at a time: the uniform fit's least-squares endpoints, each
//! channel's from its own sums, with the targets moved by the linear
//! terms. So without linear terms the form moves no least-squares
//! endpoint; only the rounding, the indices and the error see it.
//!
//! The same form at the least-squares endpoints of each channel gives the
//! bound a cut's rank cannot be under: for the channels `C` of a coupled
//! group, `-4096 / (a g - b^2)` times the sum over `C` of
//! `F[c][d] * (p_c (a p_d - b q_d) + q_c (g q_d - b p_d))`.
//!
//! # Rounding
//!
//! Channels the form couples are rounded together: each has the four pairs
//! of stored values around its real endpoints, and every combination of
//! them is scored by the form (64 for three channels). A channel it couples
//! to nothing is rounded alone, as in the uniform fit. A plane of one value
//! tries, for each index and setting of the P-bits, the two values each
//! coupled channel decodes to nearest under and over where the form's least
//! lies, in every combination.
//!
//! # Pixels that never show
//!
//! A pixel of scale 0 counts nothing in the scaled channels. Of the indices
//! as good for it in the rest, it takes the one whose scaled channels
//! decode nearest `toward`, so that it is never far off. Where every pixel
//! has scale 0 the scaled channels count nothing at all, and their
//! endpoints are fitted as though every scale were 1, which costs nothing.
//!
//! # Numbers
//!
//! As in the uniform fit, everything that decides between two fits is in
//! whole numbers, forms in 128 bits. Floating point orders the pixels,
//! gathers them into runs and ranks cuts, and finds the targets where
//! linear terms move them, with correctly rounded operations in a fixed
//! order, so the bytes are the same on every platform.

#[cfg(test)]
mod tests;

use super::{
    Ends, Fit, INSETS, NEAR, Plane, Pool, REFINED, ROUNDS, STARTS, STEPS, TURNS, Top, round,
};
use crate::bc7::encode::scalar::interpolate;
use crate::bptc;

/// The maths of 64-bit floats that `core` lacks: the processor's where the
/// crate has `std`, and `libm`'s without it, which gives the same results
/// (halves rounded away from zero, the floor, the square root correctly
/// rounded), so that both builds make the same bytes.
pub(crate) mod float {
    /// `x` rounded to the nearest whole number, halves away from zero.
    #[inline(always)]
    pub(crate) fn round(x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.round()
        }
        #[cfg(not(feature = "std"))]
        {
            libm::round(x)
        }
    }

    /// The greatest whole number at most `x`.
    #[inline(always)]
    pub(crate) fn floor(x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.floor()
        }
        #[cfg(not(feature = "std"))]
        {
            libm::floor(x)
        }
    }

    /// The square root of `x`, correctly rounded.
    #[inline(always)]
    pub(crate) fn sqrt(x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.sqrt()
        }
        #[cfg(not(feature = "std"))]
        {
            libm::sqrt(x)
        }
    }
}

/// A plane whose error is a form across its channels, a scale a pixel and
/// terms another plane lends it: see the module's account.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weighed {
    /// The pixels, and how the mode stores the plane. Its weights are not
    /// read.
    pub(crate) plane: Plane,
    /// The form `F` over the plane's channels.
    pub(crate) form: [[i64; 4]; 4],
    /// The channels the pixels' scales multiply.
    pub(crate) scaled: [bool; 4],
    /// Each pixel's scale.
    pub(crate) scale: [u32; 16],
    /// Each pixel's linear term in each channel.
    pub(crate) linear: [[i64; 4]; 16],
    /// Each pixel's constant term.
    pub(crate) constant: [u64; 16],
    /// What the scaled channels of a pixel of scale 0 decode nearest, of
    /// the indices as good for it.
    pub(crate) toward: [u8; 4],
    /// What [`Weighed::prepare`] works out once: the channels that count
    /// nothing, whether any linear term is set, which channels the form
    /// couples, and 4096 times what the error is besides the form's terms.
    free: [bool; 4],
    moved: bool,
    group: [usize; 4],
    whole: i128,
}

/// The sums the error is a form in, for some indices: see the module's
/// account of them.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    /// Of `s * w^2`, a channel each.
    a: [i64; 4],
    /// Of `s * w * (64 - w)`.
    b: [i64; 4],
    /// Of `s * (64 - w)^2`.
    g: [i64; 4],
    /// Of `s * (64 - w) * x`.
    p: [i64; 4],
    /// Of `s * w * x`.
    q: [i64; 4],
    /// Of `(64 - w) * o`.
    la: [i64; 4],
    /// Of `w * o`.
    lb: [i64; 4],
}

/// A plane of one value as its fit reads it: the value, of the pixels that
/// count in each channel, and the sums of the pixels' scales and of their
/// linear terms, a channel each.
#[derive(Clone, Copy, Debug)]
struct One {
    value: [u8; 4],
    scales: [i64; 4],
    linear: [i64; 4],
}

/// The running totals of the sorted pixels: entry `i` is of the first `i`.
#[derive(Clone, Copy, Debug)]
struct Prefix {
    /// Of the scales the sums take, a channel each.
    counts: [[i64; 4]; 17],
    /// Of the values times those scales.
    values: [[i64; 4]; 17],
    /// Of the linear terms.
    linear: [[i64; 4]; 17],
}

impl Sums {
    /// Counts more pixels at the weight `w`: `counts` the sum of their
    /// scales, `values` of their values times those, and `linear` of their
    /// linear terms, a channel each.
    fn add(&mut self, w: i64, counts: &[i64; 4], values: &[i64; 4], linear: &[i64; 4]) {
        for c in 0..4 {
            self.a[c] += counts[c] * w * w;
            self.b[c] += counts[c] * w * (64 - w);
            self.g[c] += counts[c] * (64 - w) * (64 - w);
            self.p[c] += (64 - w) * values[c];
            self.q[c] += w * values[c];
            self.la[c] += (64 - w) * linear[c];
            self.lb[c] += w * linear[c];
        }
    }

    /// Counts the sorted pixels `from` to `to` at the weight `w`.
    fn add_run(&mut self, w: i64, from: usize, to: usize, prefix: &Prefix) {
        if from == to {
            return;
        }
        let between = |totals: &[[i64; 4]; 17]| -> [i64; 4] {
            core::array::from_fn(|c| totals[to][c] - totals[from][c])
        };
        self.add(
            w,
            &between(&prefix.counts),
            &between(&prefix.values),
            &between(&prefix.linear),
        );
    }

    /// The term of channels `c` and `d` in 4096 times the error, less
    /// what does not depend on the endpoints `e`, before the form weighs it.
    /// With `c` and `d` the same it is the uniform fit's form.
    fn term(&self, c: usize, d: usize, e: &[[i64; 4]; 2]) -> i128 {
        let (e0c, e1c, e0d, e1d) = (e[0][c], e[1][c], e[0][d], e[1][d]);
        i128::from(
            self.g[c] * e0c * e0d + self.b[c] * (e0c * e1d + e1c * e0d) + self.a[c] * e1c * e1d
                - 64 * (e0c * self.p[d] + e0d * self.p[c] + e1c * self.q[d] + e1d * self.q[c]),
        )
    }

    /// The linear terms' part of 4096 times the error, for channel `c`.
    fn lift(&self, c: usize, e: &[[i64; 4]; 2]) -> i128 {
        128 * (i128::from(e[0][c]) * i128::from(self.la[c])
            + i128::from(e[1][c]) * i128::from(self.lb[c]))
    }
}

/// `value` held within what an `i64` holds.
fn narrow(value: i128) -> i64 {
    value.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// The solution of `form * y = right` over the channels `members`, by
/// elimination with the largest pivot, in a fixed order; nothing where the
/// form is singular there.
fn solve(form: &[[i64; 4]; 4], members: &[usize], right: &[f64; 4]) -> Option<[f64; 4]> {
    let k = members.len();
    let mut m = [[0f64; 5]; 4];
    for (row, &c) in members.iter().enumerate() {
        for (column, &d) in members.iter().enumerate() {
            m[row][column] = form[c][d] as f64;
        }
        m[row][4] = right[c];
    }
    for column in 0..k {
        let mut pivot = column;
        for row in column + 1..k {
            if m[row][column].abs() > m[pivot][column].abs() {
                pivot = row;
            }
        }
        if m[pivot][column] == 0.0 {
            return None;
        }
        m.swap(column, pivot);
        for row in 0..k {
            if row != column {
                let factor = m[row][column] / m[column][column];
                for entry in column..5 {
                    m[row][entry] -= factor * m[column][entry];
                }
            }
        }
    }
    let mut y = [0f64; 4];
    for (row, &c) in members.iter().enumerate() {
        y[c] = m[row][4] / m[row][row];
    }
    Some(y)
}

impl Weighed {
    /// `plane` under the form `form`, the channels marked in `scaled`
    /// scaled by each pixel's scale, every scale 1, and no linear or
    /// constant term.
    pub(crate) fn new(plane: Plane, form: [[i64; 4]; 4], scaled: [bool; 4]) -> Self {
        Self {
            plane,
            form,
            scaled,
            scale: [1; 16],
            linear: [[0; 4]; 16],
            constant: [0; 16],
            toward: [0; 4],
            free: [false; 4],
            moved: false,
            group: [0, 1, 2, 3],
            whole: 0,
        }
    }

    /// Works out what the fit reads of the form and the pixels' terms more
    /// than once: see the fields.
    fn prepare(&mut self) {
        let (n, channels) = (self.plane.n, self.plane.channels);
        for c in 0..channels {
            self.free[c] = self.scaled[c] && self.scale[..n].iter().all(|&s| s == 0);
        }
        self.moved = self.linear[..n]
            .iter()
            .any(|linear| linear[..channels].iter().any(|&o| o != 0));
        self.group = [0, 1, 2, 3];
        for c in 0..channels {
            for d in 0..c {
                debug_assert_eq!(self.form[c][d], self.form[d][c], "a symmetric form");
                if self.form[c][d] == 0 || self.free[c] || self.free[d] {
                    continue;
                }
                debug_assert_eq!(self.scaled[c], self.scaled[d], "no form across scales");
                let (keep, lose) = (
                    self.group[d].min(self.group[c]),
                    self.group[d].max(self.group[c]),
                );
                for group in &mut self.group {
                    if *group == lose {
                        *group = keep;
                    }
                }
            }
        }
        let mut whole = 0i128;
        for pixel in 0..n {
            let x = self.plane.x[pixel].map(i64::from);
            let mut part = 0i128;
            for c in (0..channels).filter(|&c| !self.free[c]) {
                for d in (0..channels).filter(|&d| self.form[c][d] != 0) {
                    part += i128::from(self.error_scale(pixel, c) * self.form[c][d] * x[c] * x[d]);
                }
                part -= 2 * i128::from(self.linear[pixel][c] * x[c]);
            }
            whole += 4096 * (part + i128::from(self.constant[pixel]));
        }
        self.whole = whole;
    }

    /// The scale `pixel`'s error in `channel` takes.
    fn error_scale(&self, pixel: usize, channel: usize) -> i64 {
        if self.scaled[channel] {
            i64::from(self.scale[pixel])
        } else {
            1
        }
    }

    /// The scale `pixel` takes in `channel`'s sums: as its error's, but 1
    /// in a channel that counts nothing.
    fn sum_scale(&self, pixel: usize, channel: usize) -> i64 {
        if self.free[channel] {
            1
        } else {
            self.error_scale(pixel, channel)
        }
    }

    /// The channels coupled with `channel` (itself among them) where it
    /// is the first of them; nothing where it is not.
    fn members(&self, channel: usize) -> Option<([usize; 4], usize)> {
        if self.group[channel] != channel {
            return None;
        }
        let mut members = [0; 4];
        let mut count = 0;
        let groups = self.group.iter().enumerate().take(self.plane.channels);
        for (c, _) in groups.skip(channel).filter(|&(_, &group)| group == channel) {
            members[count] = c;
            count += 1;
        }
        Some((members, count))
    }

    /// `pixel`'s error where its decode less its value is `d` in each
    /// channel.
    pub(crate) fn pixel_error(&self, pixel: usize, d: &[i64; 4]) -> i64 {
        let mut error = self.constant[pixel] as i64;
        for c in 0..self.plane.channels {
            let mut row = 0;
            for (e, &form) in self.form[c][..self.plane.channels].iter().enumerate() {
                if form != 0 {
                    row += form * d[e];
                }
            }
            error += self.error_scale(pixel, c) * d[c] * row + 2 * self.linear[pixel][c] * d[c];
        }
        error
    }

    /// What each index decodes to with the endpoints `ends`, a row an
    /// index and a column a channel.
    fn palette(&self, ends: &Ends) -> [[u8; 4]; 16] {
        let mut palette = [[0; 4]; 16];
        for channel in 0..self.plane.channels {
            let column = self.plane.column_of(ends, channel);
            for (entry, value) in palette.iter_mut().zip(column) {
                entry[channel] = value;
            }
        }
        palette
    }

    /// The fit with the endpoints `ends`: each pixel at the index whose
    /// decode has least error, the lowest of those as good, or for a pixel
    /// of scale 0 the one of those nearest [`Weighed::toward`].
    fn assign(&self, ends: &Ends) -> Fit {
        let palette = self.palette(ends);
        let channels = self.plane.channels;
        let drawn = self.scaled[..channels].iter().any(|&scaled| scaled);
        let mut fit = Fit {
            ends: *ends,
            indices: [0; 16],
            error: 0,
        };
        for pixel in 0..self.plane.n {
            let x = self.plane.x[pixel];
            let drawn = drawn && self.scale[pixel] == 0;
            let mut least = i64::MAX;
            let mut nearest = u64::MAX;
            for (level, entry) in palette[..self.plane.levels()].iter().enumerate() {
                let d = core::array::from_fn(|c| i64::from(entry[c]) - i64::from(x[c]));
                let error = self.pixel_error(pixel, &d);
                if drawn {
                    let mut distance = 0;
                    for c in (0..channels).filter(|&c| self.scaled[c]) {
                        distance += u64::from(entry[c].abs_diff(self.toward[c])).pow(2);
                    }
                    if error < least || (error == least && distance < nearest) {
                        (least, nearest) = (error, distance);
                        fit.indices[pixel] = level as u8;
                    }
                } else if error < least {
                    least = error;
                    fit.indices[pixel] = level as u8;
                }
            }
            debug_assert!(least >= 0, "an error is never negative");
            fit.error += least as u64;
        }
        fit
    }

    /// The sums for the indices `indices`.
    fn sums(&self, indices: &[u8; 16]) -> Sums {
        let weights = bptc::weights(self.plane.index_bits);
        let mut sums = Sums::default();
        for (pixel, (x, &index)) in self.plane.x[..self.plane.n].iter().zip(indices).enumerate() {
            let w = i64::from(weights[usize::from(index)]);
            let counts = core::array::from_fn(|c| self.sum_scale(pixel, c));
            let values = core::array::from_fn(|c| counts[c] * i64::from(x[c]));
            sums.add(w, &counts, &values, &self.linear[pixel]);
        }
        sums
    }

    /// The least-squares targets of `channel`'s two endpoints as real
    /// numbers, `64 * (a p - b q) / D` and `64 * (g q - b p) / D` with `p`
    /// and `q` moved by `shift`, or the mean where `D` is 0.
    fn real_targets(sums: &Sums, channel: usize, shift: &[[f64; 4]; 2]) -> [f64; 2] {
        let c = channel;
        let (a, b, g) = (sums.a[c], sums.b[c], sums.g[c]);
        let p = sums.p[c] as f64 - shift[0][c];
        let q = sums.q[c] as f64 - shift[1][c];
        let divisor = a * g - b * b;
        if divisor == 0 {
            let whole = ((a + 2 * b + g) / 64) as f64;
            let mean = if whole == 0.0 { 0.0 } else { (p + q) / whole };
            [mean, mean]
        } else {
            let scale = 64.0 / divisor as f64;
            [
                (a as f64 * p - b as f64 * q) * scale,
                (g as f64 * q - b as f64 * p) * scale,
            ]
        }
    }

    /// How far the linear terms move each channel's `p` and `q`: `F^-1 la`
    /// and `F^-1 lb` over each coupled group.
    fn shift(&self, sums: &Sums) -> [[f64; 4]; 2] {
        let mut shift = [[0f64; 4]; 2];
        if !self.moved {
            return shift;
        }
        for channel in 0..self.plane.channels {
            let Some((members, count)) = self.members(channel) else {
                continue;
            };
            for (lean, side) in [&sums.la, &sums.lb].into_iter().zip(&mut shift) {
                let right = lean.map(|v| v as f64);
                if let Some(y) = solve(&self.form, &members[..count], &right) {
                    for &c in &members[..count] {
                        side[c] = y[c];
                    }
                }
            }
        }
        shift
    }

    /// The least-squares endpoints for `sums`, each end's in each channel,
    /// rounded down and held within 0 to 255.
    fn targets(&self, sums: &Sums) -> [[i64; 4]; 2] {
        let mut targets = [[0; 4]; 2];
        let shift = self.shift(sums);
        for channel in 0..self.plane.channels {
            let c = channel;
            let [low, high] = if self.moved {
                Self::real_targets(sums, c, &shift).map(|v| float::floor(v) as i64)
            } else {
                let (a, b, g, p, q) = (sums.a[c], sums.b[c], sums.g[c], sums.p[c], sums.q[c]);
                let divisor = a * g - b * b;
                if divisor == 0 {
                    let whole = (a + 2 * b + g) / 64;
                    let mean = if whole == 0 {
                        0
                    } else {
                        (p + q).div_euclid(whole)
                    };
                    [mean, mean]
                } else {
                    [
                        (64 * (a * p - b * q)).div_euclid(divisor),
                        (64 * (g * q - b * p)).div_euclid(divisor),
                    ]
                }
            };
            targets[0][c] = low.clamp(0, 255);
            targets[1][c] = high.clamp(0, 255);
        }
        targets
    }

    /// 4096 times the error at the widened endpoints `e` as the sums see
    /// it: every pixel at its interpolation, unrounded.
    fn whole_form(&self, sums: &Sums, e: &[[i64; 4]; 2]) -> i128 {
        let mut total = self.whole;
        for c in (0..self.plane.channels).filter(|&c| !self.free[c]) {
            for d in (0..self.plane.channels).filter(|&d| self.form[c][d] != 0) {
                total += i128::from(self.form[c][d]) * sums.term(c, d, e);
            }
            total += sums.lift(c, e);
        }
        total
    }

    /// The rank of the indices `sums` are of: 4096 times the error at their
    /// least-squares endpoints, each rounded to the nearest value the mode
    /// can store with any P-bit, as the sums see it.
    fn rank(&self, sums: &Sums) -> i64 {
        let plane = &self.plane;
        let precision = plane.bits + u8::from(plane.p != crate::bc7::block::PBits::None);
        let near = &NEAR[usize::from(precision) - 5];
        let shift = self.shift(sums);
        let mut e = [[0i64; 4]; 2];
        for c in 0..plane.channels {
            let [low, high] = if self.moved {
                Self::real_targets(sums, c, &shift).map(round)
            } else {
                // As the uniform fit rounds, a channel's sums its own.
                let (a, b, g, p, q) = (sums.a[c], sums.b[c], sums.g[c], sums.p[c], sums.q[c]);
                let divisor = a * g - b * b;
                if divisor == 0 {
                    let whole = (a + 2 * b + g) / 64;
                    let mean = if whole == 0 {
                        0
                    } else {
                        ((2 * (p + q) + whole) / (2 * whole)) as usize
                    };
                    [mean.min(255); 2]
                } else {
                    let scale = 64.0 / divisor as f64;
                    [
                        round((a * p - b * q) as f64 * scale),
                        round((g * q - b * p) as f64 * scale),
                    ]
                }
            };
            e[0][c] = i64::from(near[low]);
            e[1][c] = i64::from(near[high]);
        }
        narrow(self.whole_form(sums, &e))
    }

    /// Whether the indices `sums` are of could rank under `bar`: whether
    /// the form is under it at its least-squares endpoints as they are,
    /// where no rounded pair can be lower. Each coupled group's least is
    /// rounded down, so the answer is never no where it should be yes.
    fn could_rank_under(&self, sums: &Sums, bar: i64) -> bool {
        if bar == i64::MAX || self.moved {
            return true;
        }
        let mut least = self.whole;
        for channel in 0..self.plane.channels {
            let Some((members, count)) = self.members(channel) else {
                continue;
            };
            if self.free[channel] {
                continue;
            }
            let (a, b, g) = (
                i128::from(sums.a[channel]),
                i128::from(sums.b[channel]),
                i128::from(sums.g[channel]),
            );
            let divisor = a * g - b * b;
            if divisor == 0 {
                return true;
            }
            let mut part = 0i128;
            for &c in &members[..count] {
                for &d in &members[..count] {
                    if self.form[c][d] == 0 {
                        continue;
                    }
                    let (pc, qc) = (i128::from(sums.p[c]), i128::from(sums.q[c]));
                    let (pd, qd) = (i128::from(sums.p[d]), i128::from(sums.q[d]));
                    let cross = pc * (a * pd - b * qd) + qc * (g * qd - b * pd);
                    part += i128::from(self.form[c][d]) * cross;
                }
            }
            least += (-4096 * part).div_euclid(divisor);
        }
        least < i128::from(bar)
    }

    /// Of the stored values `low` and `high` each channel offers its two
    /// ends, the pair a channel at which the form of `sums` is least under
    /// the P-bits `p`: coupled channels together, the first of those as
    /// good in the order the pairs are offered.
    fn choose(&self, sums: &Sums, low: &[[u8; 2]; 4], high: &[[u8; 2]; 4], p: [u8; 2]) -> Ends {
        let plane = &self.plane;
        let mut ends = Ends {
            stored: [[0; 4]; 2],
            p,
        };
        // Each channel's four pairs, widened: low then high, as offered.
        let mut e = [[[0i64; 4]; 2]; 4];
        for k in 0..4 {
            for c in 0..plane.channels {
                e[k][0][c] = i64::from(plane.widen(low[c][k >> 1], p[0]));
                e[k][1][c] = i64::from(plane.widen(high[c][k & 1], p[1]));
            }
        }
        for channel in 0..plane.channels {
            let Some((members, count)) = self.members(channel) else {
                continue;
            };
            let mut best = [0usize; 4];
            if count == 1 {
                let c = channel;
                let weighed = self.moved && !self.free[c] && self.form[c][c] != 0;
                let mut least = i128::MAX;
                for (k, e) in e.iter().enumerate() {
                    let score = if weighed {
                        i128::from(self.form[c][c]) * sums.term(c, c, e) + sums.lift(c, e)
                    } else {
                        sums.term(c, c, e)
                    };
                    if score < least {
                        least = score;
                        best[0] = k;
                    }
                }
            } else {
                let members = &members[..count];
                // Each channel's part and each pair's, a pair of pairs at a
                // time.
                let mut own = [[0i128; 4]; 4];
                let mut both = [[[[0i128; 4]; 4]; 4]; 4];
                for (i, &c) in members.iter().enumerate() {
                    for k in 0..4 {
                        own[i][k] = i128::from(self.form[c][c]) * sums.term(c, c, &e[k])
                            + sums.lift(c, &e[k]);
                    }
                    for (j, &d) in members.iter().enumerate().skip(i + 1) {
                        if self.form[c][d] == 0 {
                            continue;
                        }
                        for k in 0..4 {
                            for l in 0..4 {
                                let mixed = [
                                    core::array::from_fn(|ch| {
                                        if ch == d { e[l][0][d] } else { e[k][0][ch] }
                                    }),
                                    core::array::from_fn(|ch| {
                                        if ch == d { e[l][1][d] } else { e[k][1][ch] }
                                    }),
                                ];
                                both[i][j][k][l] =
                                    2 * i128::from(self.form[c][d]) * sums.term(c, d, &mixed);
                            }
                        }
                    }
                }
                let mut least = i128::MAX;
                // Every combination, the first channel's pair changing
                // slowest.
                for combination in 0..1usize << (2 * count) {
                    let pick: [usize; 4] = core::array::from_fn(|i| {
                        if i < count {
                            combination >> (2 * (count - 1 - i)) & 3
                        } else {
                            0
                        }
                    });
                    let mut score = 0;
                    for i in 0..count {
                        score += own[i][pick[i]];
                        for j in i + 1..count {
                            score += both[i][j][pick[i]][pick[j]];
                        }
                    }
                    if score < least {
                        least = score;
                        best = pick;
                    }
                }
            }
            for (i, &c) in members[..count].iter().enumerate() {
                ends.stored[0][c] = low[c][best[i] >> 1];
                ends.stored[1][c] = high[c][best[i] & 1];
            }
        }
        ends
    }

    /// The endpoints nearest `targets` under the P-bits `p`: of the stored
    /// values under and over each target, those at which the form of
    /// `sums` is least.
    fn quantise(&self, sums: &Sums, targets: &[[i64; 4]; 2], p: [u8; 2]) -> Ends {
        let plane = &self.plane;
        let mut low = [[0; 2]; 4];
        let mut high = [[0; 2]; 4];
        let over = |stored: u8| stored + u8::from(stored < plane.most());
        for c in 0..plane.channels {
            let under = plane.under(targets[0][c], p[0]);
            low[c] = [under, over(under)];
            let under = plane.under(targets[1][c], p[1]);
            high[c] = [under, over(under)];
        }
        self.choose(sums, &low, &high, p)
    }

    /// `ends` with its P-bits changed to `p`: each stored value over a
    /// changed bit stays or moves one, whichever keeps the widened value
    /// within one step of where it was, by the form of `sums`.
    fn turn(&self, ends: &Ends, p: [u8; 2], sums: &Sums) -> Ends {
        let plane = &self.plane;
        let mut low = [[0; 2]; 4];
        let mut high = [[0; 2]; 4];
        for c in 0..plane.channels {
            let beside = |end: usize| {
                let stored = ends.stored[end][c];
                if p[end] == ends.p[end] {
                    stored
                } else if p[end] == 1 {
                    stored.saturating_sub(1)
                } else {
                    stored + u8::from(stored < plane.most())
                }
            };
            low[c] = [ends.stored[0][c], beside(0)];
            high[c] = [ends.stored[1][c], beside(1)];
        }
        self.choose(sums, &low, &high, p)
    }

    /// The plainest endpoints there are, under the P-bits `p`: each
    /// channel's least value and its greatest, of the pixels it counts at,
    /// cut to the bits stored. Where linear terms are set, the values are
    /// the pixels' places ([`Weighed::places`]).
    fn bounds(&self, p: [u8; 2]) -> Ends {
        let plane = &self.plane;
        let mut ends = Ends {
            stored: [[0; 4]; 2],
            p,
        };
        let places = self.moved.then(|| self.places());
        for channel in 0..plane.channels {
            let shows =
                |pixel: &usize| self.free[channel] || self.error_scale(*pixel, channel) != 0;
            let value = |pixel: usize| {
                places.as_ref().map_or(plane.x[pixel][channel], |places| {
                    float::round(places[pixel][channel]).clamp(0.0, 255.0) as u8
                })
            };
            let values = (0..plane.n).filter(shows).map(value);
            let least = values.clone().min().unwrap_or(0);
            let most = values.max().unwrap_or(0);
            ends.stored[0][channel] = least >> (8 - plane.bits);
            ends.stored[1][channel] = most >> (8 - plane.bits);
        }
        ends
    }

    /// The best endpoints there are for a plane whose pixels are all one
    /// value in every channel, of those that count there; nothing where
    /// they are not.
    ///
    /// As [`Plane::flat`], a channel the form couples to nothing at a time;
    /// coupled channels together, from the two values each decodes to
    /// nearest under and over where the form's least lies.
    fn flat(&self) -> Option<Fit> {
        let plane = &self.plane;
        let (n, channels) = (plane.n, plane.channels);
        let mut value = [0u8; 4];
        for (c, value) in value.iter_mut().enumerate().take(channels) {
            let counts = |pixel: &usize| self.free[c] || self.error_scale(*pixel, c) != 0;
            let mut values = (0..n).filter(counts).map(|pixel| plane.x[pixel][c]);
            *value = values.next().unwrap_or(plane.x[0][c]);
            if values.any(|other| other != *value) {
                return None;
            }
        }
        // Every pixel has one decode, so the error is the sum of the
        // pixels' scales times the form, and the linear terms' sum.
        let mut one = One {
            value,
            scales: [0; 4],
            linear: [0; 4],
        };
        for pixel in 0..n {
            for c in 0..channels {
                one.scales[c] += self.error_scale(pixel, c);
                one.linear[c] += self.linear[pixel][c];
            }
        }
        let weights = bptc::weights(plane.index_bits);
        let mut best: Option<(i128, Ends)> = None;
        for &p in plane.settings() {
            for &w in &weights[..weights.len() / 2] {
                let w = i64::from(w);
                let mut ends = Ends {
                    stored: [[0; 4]; 2],
                    p,
                };
                let mut total = 0i128;
                for channel in 0..channels {
                    let Some((members, count)) = self.members(channel) else {
                        continue;
                    };
                    total += if count == 1 {
                        self.flat_one(channel, w, p, &one, &mut ends)
                    } else {
                        self.flat_coupled(&members[..count], w, p, &one, &mut ends)
                    };
                }
                if best.is_none_or(|(least, _)| total < least) {
                    best = Some((total, ends));
                }
                if total == 0 && !self.moved {
                    return best.map(|(_, ends)| self.assign(&ends));
                }
            }
        }
        best.map(|(_, ends)| self.assign(&ends))
    }

    /// The stored values at the end other than `low`'s, over the P-bit
    /// `p`, that interpolate at the weight `w` nearest `aim` from under and
    /// from over.
    fn other_ends(&self, low: u8, w: i64, p: [u8; 2], aim: i64) -> [u8; 2] {
        let plane = &self.plane;
        let e0 = i64::from(plane.widen(low, p[0]));
        let high = if w == 0 {
            low
        } else {
            let ideal = (64 * aim - (64 - w) * e0).div_euclid(w);
            plane.under(ideal.clamp(0, 255), p[1])
        };
        [high, high + u8::from(high < plane.most())]
    }

    /// The one channel `c` of a plane of one value `one`, the form coupling
    /// it to nothing, at the weight `w` and the P-bits `p`: sets its
    /// endpoints in `ends` and gives its error.
    fn flat_one(&self, c: usize, w: i64, p: [u8; 2], one: &One, ends: &mut Ends) -> i128 {
        let plane = &self.plane;
        let x = i64::from(one.value[c]);
        let (scale, lift) = (one.scales[c], one.linear[c]);
        let weight = if self.free[c] {
            0
        } else {
            self.form[c][c] * scale
        };
        // Where the linear term moves the least: as near as the decode can
        // be to it.
        let aim = if lift != 0 && weight != 0 {
            float::round(x as f64 - lift as f64 / weight as f64).clamp(0.0, 255.0) as i64
        } else {
            x
        };
        let mut least = i128::MAX;
        for low in 0..=plane.most() {
            let e0 = i64::from(plane.widen(low, p[0]));
            for high in self.other_ends(low, w, p, aim) {
                let e1 = i64::from(plane.widen(high, p[1]));
                let d = interpolate(e0, e1, w) - x;
                let error = if weight == 0 {
                    i128::from(d * d)
                } else {
                    i128::from(weight) * i128::from(d * d) + 2 * i128::from(lift) * i128::from(d)
                };
                if error < least {
                    least = error;
                    ends.stored[0][c] = low;
                    ends.stored[1][c] = high;
                }
            }
            if least == 0 && lift == 0 {
                break;
            }
        }
        if weight == 0 { 0 } else { least }
    }

    /// The coupled channels `members` of a plane of one value `one`, at the
    /// weight `w` and the P-bits `p`: sets their endpoints in `ends` and
    /// gives their error.
    fn flat_coupled(
        &self,
        members: &[usize],
        w: i64,
        p: [u8; 2],
        one: &One,
        ends: &mut Ends,
    ) -> i128 {
        let plane = &self.plane;
        let x = one.value.map(i64::from);
        let (scale, linear) = (one.scales[members[0]], &one.linear);
        // Where the form's least lies: the value less F^-1 o / s.
        let mut aim = x;
        if scale != 0 && members.iter().any(|&c| linear[c] != 0) {
            let right = linear.map(|o| o as f64 / scale as f64);
            if let Some(y) = solve(&self.form, members, &right) {
                for &c in members {
                    aim[c] = float::round(x[c] as f64 - y[c]).clamp(0.0, 255.0) as i64;
                }
            }
        }
        // For each coupled channel, the two values it decodes to nearest
        // under the aim and the two nearest over, and the stored values that
        // make each.
        let mut options = [[(0u8, 0u8, 0i64); 4]; 4];
        let mut offered = [0usize; 4];
        for (i, &c) in members.iter().enumerate() {
            let mut made: [Option<(u8, u8)>; 256] = [None; 256];
            for low in 0..=plane.most() {
                let e0 = i64::from(plane.widen(low, p[0]));
                for high in self.other_ends(low, w, p, aim[c]) {
                    let e1 = i64::from(plane.widen(high, p[1]));
                    let decoded = interpolate(e0, e1, w);
                    let slot = &mut made[decoded as usize];
                    if slot.is_none() {
                        *slot = Some((low, high));
                    }
                }
            }
            let mut push = |value: usize| {
                if let Some((low, high)) = made[value] {
                    options[i][offered[i]] = (low, high, value as i64);
                    offered[i] += 1;
                }
            };
            let under = (0..=aim[c] as usize)
                .rev()
                .filter(|&v| made[v].is_some())
                .take(2);
            let over = (aim[c] as usize + 1..256)
                .filter(|&v| made[v].is_some())
                .take(2);
            for value in under.chain(over) {
                push(value);
            }
        }
        let count = members.len();
        let mut least = i128::MAX;
        let mut chosen = [0usize; 4];
        // Every combination, the first channel's value changing slowest.
        let combinations: usize = offered[..count].iter().product();
        for combination in 0..combinations {
            let mut pick = [0usize; 4];
            let mut rest = combination;
            for i in (0..count).rev() {
                pick[i] = rest % offered[i];
                rest /= offered[i];
            }
            let d: [i64; 4] = core::array::from_fn(|i| {
                if i < count {
                    options[i][pick[i]].2 - x[members[i]]
                } else {
                    0
                }
            });
            let mut error = 0i128;
            for (i, &c) in members.iter().enumerate() {
                for (j, &e) in members.iter().enumerate() {
                    error +=
                        i128::from(scale) * i128::from(self.form[c][e]) * i128::from(d[i] * d[j]);
                }
                error += 2 * i128::from(linear[c]) * i128::from(d[i]);
            }
            if error < least {
                least = error;
                chosen = pick;
            }
        }
        for (i, &c) in members.iter().enumerate() {
            let (low, high, _) = options[i][chosen[i]];
            ends.stored[0][c] = low;
            ends.stored[1][c] = high;
        }
        least
    }

    /// Sorts the pixels along the principal axis of their scatter under the
    /// form, and their scales and terms with them.
    ///
    /// As [`Plane::sort`], with the form in place of the weights and each
    /// pixel's part of the scatter and its place along the axis weighed by
    /// its scale in the channels that take it: a pixel of scale 0 has no
    /// place in them, and sorts by the rest. Where linear terms are set, a
    /// pixel's place is where its own error is least, its value less
    /// `F^-1 o / s`, and not its value.
    fn sort(&mut self) -> ([u8; 16], [f64; 16]) {
        let (n, channels) = (self.plane.n, self.plane.channels);
        let count = n as f64;
        // A pair of channels' weight on a pixel: its scale where either
        // channel takes one.
        let pair_scale = |this: &Self, pixel: usize, c: usize, d: usize| -> i64 {
            if this.scaled[c] || this.scaled[d] {
                i64::from(this.scale[pixel])
            } else {
                1
            }
        };
        let places = self.moved.then(|| self.places());
        // The sums of products about the mean, times the count, as though
        // the pixels' weights were whole pixels: in whole numbers where
        // the places are the values.
        let mut scatter = [[0f64; 4]; 4];
        let mut totals = [0f64; 4];
        let mut sums = [0f64; 4];
        for c in 0..channels {
            for d in 0..channels {
                let (weight, first, about) = if let Some(places) = &places {
                    let (mut weight, mut first, mut second, mut products) =
                        (0f64, 0f64, 0f64, 0f64);
                    for (pixel, place) in places.iter().enumerate().take(n) {
                        let s = pair_scale(self, pixel, c, d) as f64;
                        weight += s;
                        first += s * place[c];
                        second += s * place[d];
                        products += s * place[c] * place[d];
                    }
                    (weight, first, weight * products - first * second)
                } else {
                    let (mut weight, mut first, mut second, mut products) =
                        (0i64, 0i64, 0i64, 0i64);
                    for pixel in 0..n {
                        let s = pair_scale(self, pixel, c, d);
                        let x = self.plane.x[pixel];
                        weight += s;
                        first += s * i64::from(x[c]);
                        second += s * i64::from(x[d]);
                        products += s * i64::from(x[c]) * i64::from(x[d]);
                    }
                    let about = (weight * products - first * second) as f64;
                    (weight as f64, first as f64, about)
                };
                if c == d {
                    (totals[c], sums[c]) = (weight, first);
                }
                if weight != 0.0 {
                    scatter[c][d] = about * (count / weight);
                }
            }
        }
        let form = self.form.map(|row| row.map(|f| f as f64));
        // The form times a vector, its diagonal's part first.
        let apply = |v: &[f64; 4]| -> [f64; 4] {
            core::array::from_fn(|d| {
                let mut value = form[d][d] * v[d];
                for e in (0..channels).filter(|&e| e != d && form[d][e] != 0.0) {
                    value += form[d][e] * v[e];
                }
                value
            })
        };
        let mut first = 0;
        let diagonal = |c: usize| -> f64 {
            let mut value = form[c][c] * scatter[c][c];
            for e in (0..channels).filter(|&e| e != c && form[e][c] != 0.0) {
                value += scatter[c][e] * form[e][c];
            }
            value
        };
        for c in 1..channels {
            if diagonal(c) > diagonal(first) {
                first = c;
            }
        }
        let greatest = |axis: &[f64; 4]| axis.iter().fold(0f64, |most, v| most.max(v.abs()));
        let mut axis: [f64; 4] = core::array::from_fn(|c| scatter[c][first]);
        for _ in 0..TURNS {
            let scale = greatest(&axis);
            if scale == 0.0 {
                break;
            }
            let scaled = apply(&axis.map(|v| v / scale));
            for (c, value) in axis.iter_mut().enumerate() {
                *value = 0.0;
                for d in 0..channels {
                    *value += scatter[c][d] * scaled[d];
                }
            }
        }
        let scale = greatest(&axis);
        if scale != 0.0 {
            axis = axis.map(|v| v / scale);
        }
        let toward_axis = apply(&axis);

        let mut along = [0f64; 16];
        for (pixel, along) in along.iter_mut().enumerate().take(n) {
            let x = self.plane.x[pixel];
            for c in 0..channels {
                if totals[c] == 0.0 || pair_scale(self, pixel, c, c) == 0 {
                    continue;
                }
                let place = places
                    .as_ref()
                    .map_or(f64::from(x[c]), |places| places[pixel][c]);
                let off = (totals[c] * place - sums[c]) * (count / totals[c]);
                *along += toward_axis[c] * off;
            }
        }
        // By insertion, which keeps the order of pixels at one place.
        let mut order: [u8; 16] = core::array::from_fn(|pixel| pixel as u8);
        for pixel in 1..n {
            let mut at = pixel;
            while at > 0 && along[usize::from(order[at - 1])] > along[usize::from(order[at])] {
                order.swap(at - 1, at);
                at -= 1;
            }
        }
        let (x, scales, linear, constant, unsorted) =
            (self.plane.x, self.scale, self.linear, self.constant, along);
        for (at, &pixel) in order[..n].iter().enumerate() {
            let pixel = usize::from(pixel);
            self.plane.x[at] = x[pixel];
            self.scale[at] = scales[pixel];
            self.linear[at] = linear[pixel];
            self.constant[at] = constant[pixel];
            along[at] = unsorted[pixel];
        }
        (order, along)
    }

    /// Where each pixel's own error is least in each channel: its value,
    /// less `F^-1 o / s` over each coupled group where it has a scale there.
    fn places(&self) -> [[f64; 4]; 16] {
        let (n, channels) = (self.plane.n, self.plane.channels);
        let mut places = [[0f64; 4]; 16];
        for (pixel, place) in places.iter_mut().enumerate().take(n) {
            let x = self.plane.x[pixel];
            *place = x.map(f64::from);
            for channel in 0..channels {
                let Some((members, count)) = self.members(channel) else {
                    continue;
                };
                let s = self.error_scale(pixel, channel);
                if s == 0 || self.free[channel] {
                    continue;
                }
                let right = self.linear[pixel].map(|o| o as f64 / s as f64);
                if let Some(y) = solve(&self.form, &members[..count], &right) {
                    for &c in &members[..count] {
                        place[c] -= y[c];
                    }
                }
            }
        }
        places
    }

    /// The running totals of the pixels, each taken as the sums take it.
    fn prefix(&self) -> Prefix {
        let mut prefix = Prefix {
            counts: [[0; 4]; 17],
            values: [[0; 4]; 17],
            linear: [[0; 4]; 17],
        };
        for pixel in 0..self.plane.n {
            for c in 0..4 {
                let s = self.sum_scale(pixel, c);
                prefix.counts[pixel + 1][c] = prefix.counts[pixel][c] + s;
                prefix.values[pixel + 1][c] =
                    prefix.values[pixel][c] + s * i64::from(self.plane.x[pixel][c]);
                prefix.linear[pixel + 1][c] = prefix.linear[pixel][c] + self.linear[pixel][c];
            }
        }
        prefix
    }

    /// Ranks every cut between runs of the sorted pixels and offers each to
    /// `top`, as [`Plane`] does.
    #[expect(clippy::too_many_arguments, reason = "where a recursion stands")]
    fn every_cut(
        &self,
        prefix: &Prefix,
        stops: &[u8],
        level: usize,
        from: usize,
        sums: &Sums,
        cut: &mut [u8; 15],
        top: &mut Top,
    ) {
        let weights = bptc::weights(self.plane.index_bits);
        let w = i64::from(weights[level]);
        let first = usize::from(stops[from]);
        if level + 1 == weights.len() {
            let mut sums = *sums;
            sums.add_run(w, first, self.plane.n, prefix);
            if self.could_rank_under(&sums, top.bar()) {
                top.offer(self.rank(&sums), cut);
            }
            return;
        }
        for to in from..stops.len() {
            let mut sums = *sums;
            sums.add_run(w, first, usize::from(stops[to]), prefix);
            cut[level] = stops[to];
            self.every_cut(prefix, stops, level + 1, to, &sums, cut, top);
        }
    }

    /// Ranks the cuts that spread the indices evenly along the axis, as
    /// [`Plane`] does, and offers each to `top`.
    fn spans(&self, along: &[f64; 16], prefix: &Prefix, top: &mut Top) {
        let n = self.plane.n;
        let weights = bptc::weights(self.plane.index_bits);
        let last = weights.len() - 1;
        let (least, most) = (along[0], along[n - 1]);
        let span = most - least;
        let offer = |cut: &[u8; 15], top: &mut Top| {
            let mut sums = Sums::default();
            let mut from = 0;
            for (level, &w) in weights.iter().enumerate() {
                let to = if level == last {
                    n
                } else {
                    usize::from(cut[level])
                };
                sums.add_run(i64::from(w), from, to, prefix);
                from = to;
            }
            top.offer(self.rank(&sums), cut);
        };
        let mut cut = [0; 15];
        if span <= 0.0 {
            cut[..last].fill(n as u8);
            offer(&cut, top);
            return;
        }
        for low in INSETS {
            for high in INSETS {
                let (low, high) = (least + low * span, most - high * span);
                let mut pixel = 0;
                for level in 0..last {
                    let between = f64::from(weights[level]) + f64::from(weights[level + 1]);
                    let middle = low + (high - low) * between / 128.0;
                    while pixel < n && along[pixel] < middle {
                        pixel += 1;
                    }
                    cut[level] = pixel as u8;
                }
                offer(&cut, top);
            }
        }
    }

    /// The best fit whose endpoints are the least-squares ones of
    /// `indices`, quantised under each setting of the P-bits.
    fn solve(&self, indices: &[u8; 16]) -> Fit {
        let sums = self.sums(indices);
        let targets = self.targets(&sums);
        let mut best: Option<Fit> = None;
        for &p in self.plane.settings() {
            let fit = self.assign(&self.quantise(&sums, &targets, p));
            if best.is_none_or(|best| fit.error < best.error) {
                best = Some(fit);
            }
        }
        best.unwrap_or_default()
    }

    /// The first fit of the cut `cut` of the sorted pixels.
    fn first(&self, cut: &[u8; 15]) -> Fit {
        let last = self.plane.levels() - 1;
        let mut indices = [0; 16];
        for (pixel, index) in indices[..self.plane.n].iter_mut().enumerate() {
            *index = cut[..last]
                .iter()
                .filter(|&&end| usize::from(end) <= pixel)
                .count() as u8;
        }
        self.solve(&indices)
    }

    /// Solves the endpoints again for `fit`'s indices while the error
    /// falls.
    fn refine(&self, fit: Fit) -> Fit {
        let mut best = fit;
        for _ in 1..ROUNDS {
            let next = self.solve(&best.indices);
            if next.error >= best.error {
                break;
            }
            best = next;
        }
        best
    }

    /// Offers `pool` the best of the cuts `top` kept, fitted in full.
    fn fits_of(&self, top: &Top, pool: &mut Pool<STARTS>) {
        let mut firsts = Pool::<REFINED>::new();
        for cut in &top.kept[..top.count] {
            firsts.offer(self.first(&cut.ends));
        }
        for &fit in firsts.kept() {
            pool.offer(self.refine(fit));
        }
    }

    /// Walks the stored values from `start` to a fit no single step
    /// betters, as [`Plane`] does, under the form.
    fn search(&self, start: Fit) -> Fit {
        if start.error == 0 {
            return start;
        }
        let plane = &self.plane;
        let (n, channels, levels) = (plane.n, plane.channels, plane.levels());
        let most = i16::from(plane.most());
        let mut ends = start.ends;
        let mut error = start.error as i64;
        loop {
            let mut improved = false;
            for channel in 0..channels {
                let c = channel;
                if self.form[c][c] == 0 || self.free[c] {
                    continue;
                }
                // Each pixel's error at each index with this channel's
                // difference taken as 0, and what the channel's difference
                // is multiplied by besides its own square.
                let palette = self.palette(&ends);
                let mut rest = [[0i64; 16]; 16];
                let mut lean = [[0i64; 16]; 16];
                for pixel in 0..n {
                    let x = plane.x[pixel];
                    for (level, entry) in palette[..levels].iter().enumerate() {
                        let mut d: [i64; 4] =
                            core::array::from_fn(|ch| i64::from(entry[ch]) - i64::from(x[ch]));
                        d[c] = 0;
                        rest[pixel][level] = self.pixel_error(pixel, &d);
                        let mut row = 0;
                        for e in (0..channels).filter(|&e| e != c && self.form[c][e] != 0) {
                            row += self.form[c][e] * d[e];
                        }
                        lean[pixel][level] =
                            self.error_scale(pixel, c) * row + self.linear[pixel][c];
                    }
                }
                'steps: loop {
                    for (down, up) in STEPS {
                        let low = i16::from(ends.stored[0][c]) + down;
                        let high = i16::from(ends.stored[1][c]) + up;
                        if low < 0 || low > most || high < 0 || high > most {
                            continue;
                        }
                        let column = plane.column(
                            plane.widen(low as u8, ends.p[0]),
                            plane.widen(high as u8, ends.p[1]),
                        );
                        let mut total = 0i64;
                        for pixel in 0..n {
                            let x = i64::from(plane.x[pixel][c]);
                            let own = self.error_scale(pixel, c) * self.form[c][c];
                            let mut least = i64::MAX;
                            for level in 0..levels {
                                let d = i64::from(column[level]) - x;
                                let value =
                                    rest[pixel][level] + 2 * d * lean[pixel][level] + own * d * d;
                                least = least.min(value);
                            }
                            total += least;
                            if total >= error {
                                break;
                            }
                        }
                        if total < error {
                            ends.stored[0][c] = low as u8;
                            ends.stored[1][c] = high as u8;
                            error = total;
                            improved = true;
                            continue 'steps;
                        }
                    }
                    break;
                }
            }
            if error == 0 {
                break;
            }
            let sums = self.sums(&self.assign(&ends).indices);
            let targets = self.targets(&sums);
            'settings: for &p in plane.settings() {
                let moves = [
                    self.quantise(&sums, &targets, p),
                    self.turn(&ends, p, &sums),
                ];
                for moved in moves {
                    if moved == ends {
                        continue;
                    }
                    let fit = self.assign(&moved);
                    if (fit.error as i64) < error {
                        ends = moved;
                        error = fit.error as i64;
                        improved = true;
                        break 'settings;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        let fit = self.assign(&ends);
        debug_assert_eq!(
            fit.error as i64, error,
            "the search's sums against the fit's"
        );
        fit
    }

    /// The index whose decode has least error, under the form alone, for a
    /// pixel of `values`.
    pub(crate) fn nearest(&self, ends: &Ends, values: [u8; 4]) -> u8 {
        let mut one = *self;
        one.plane.n = 1;
        one.plane.x[0] = values;
        one.scale[0] = 1;
        one.linear[0] = [0; 4];
        one.constant[0] = 0;
        one.assign(ends).indices[0]
    }

    /// What `pixel` decodes to in each channel as `fit` codes it.
    pub(crate) fn decode(&self, fit: &Fit, pixel: usize) -> [u8; 4] {
        let index = usize::from(fit.indices[pixel]);
        core::array::from_fn(|c| {
            if c < self.plane.channels {
                self.plane.column_of(&fit.ends, c)[index]
            } else {
                0
            }
        })
    }

    /// Fits the plane: see [`Plane::fit`], which this follows.
    pub(crate) fn fit(&self) -> Fit {
        let mut sorted = *self;
        sorted.prepare();
        let (order, along) = sorted.sort();
        let mut pool = Pool::<STARTS>::new();
        for &p in sorted.plane.settings() {
            pool.offer(sorted.assign(&sorted.bounds(p)));
        }
        if let Some(flat) = sorted.flat() {
            pool.offer(flat);
        } else if pool.fits[0].error != 0 {
            let prefix = sorted.prefix();
            let mut top = Top::new();
            let (stops, runs) = sorted.plane.runs(&along);
            let mut cut = [0; 15];
            let none = Sums::default();
            sorted.every_cut(&prefix, &stops[..=runs], 0, 0, &none, &mut cut, &mut top);
            sorted.fits_of(&top, &mut pool);
            if runs < sorted.plane.n {
                let mut top = Top::new();
                sorted.spans(&along, &prefix, &mut top);
                sorted.fits_of(&top, &mut pool);
            }
        }
        let mut best = sorted.search(pool.fits[0]);
        for &start in &pool.kept()[1..] {
            if best.error == 0 {
                break;
            }
            let fit = sorted.search(start);
            if fit.error < best.error {
                best = fit;
            }
        }
        let mut indices = [0; 16];
        for (at, &pixel) in order[..self.plane.n].iter().enumerate() {
            indices[usize::from(pixel)] = best.indices[at];
        }
        Fit { indices, ..best }
    }
}
