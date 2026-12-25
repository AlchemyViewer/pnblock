//! The quick fit's other ways, which the repository's tools can ask for
//! ([`Trial`]) and no encode takes: more first assignments, over the span
//! drawn in or pushed out at its ends; the endpoints solved again for the
//! last indices, and kept where they are better; every last index the one
//! that decodes nearest of all the levels ([`Plane::nearest`]); and every
//! pick made by the error in place of the form. The form misjudges most
//! where the pixels' values are few code values apart: it holds the first
//! assignment's indices, and there the last assignment moves nearly every
//! one.
//!
//! On forty textures the error of a quick fit over the reference fit's,
//! for the choice predicted best, was 0.29 dB by the form, each last index
//! the nearest along the line alone, 0.21 dB with every pick made by the
//! error, and 0.15 dB with three first assignments in place of one.

use crate::bc7::block::PBits;
use crate::bptc;

use super::super::model::principal;
use super::super::{Trial, Tuning, price_in};
use super::ends::{Ends, Sums, widen};
use super::index::{extent, folded, palette, reach};
use super::{Fitted, Keep, Plane, mean};

impl Keep {
    /// Whether `ends` decode alpha as the subset needs.
    pub(super) fn kept(&self, ends: &Ends) -> bool {
        if !self.active() {
            return true;
        }
        let (a, b) = (ends.wide[0][self.at], ends.wide[1][self.at]);
        if let Some(value) = self.every {
            return a == value && b == value;
        }
        (!self.high || a.max(b) == 255) && (!self.low || a.min(b) == 0)
    }
}

impl Plane<'_> {
    /// The form of `ends` under `sums`, each channel's by its weight.
    fn form(&self, sums: &Sums, sum: &[i64; 4], ends: &Ends) -> f32 {
        let mut total = 0.0;
        for (channel, &source) in self.channels().iter().enumerate() {
            let e0 = (sums.n * i64::from(ends.wide[0][channel]) - sum[channel]) as f32;
            let e1 = (sums.n * i64::from(ends.wide[1][channel]) - sum[channel]) as f32;
            total += self.weight[source] as f32 * sums.form(channel, e0, e1);
        }
        total
    }

    /// The sums of the assignment `indices` over the pixels of `mask`
    /// ([`Plane::sums_of`]).
    pub(super) fn sums(&self, indices: &[u8; 16], mask: u16, sum: &[i64; 4]) -> Sums {
        match self.count {
            1 => self.sums_of::<1>(indices, mask, mask.count_ones(), sum),
            2 => self.sums_of::<2>(indices, mask, mask.count_ones(), sum),
            3 => self.sums_of::<3>(indices, mask, mask.count_ones(), sum),
            _ => self.sums_of::<4>(indices, mask, mask.count_ones(), sum),
        }
    }

    /// The endpoints for the assignment `sums` are of, under each setting
    /// of the P-bits, each with its form: those nearest the real ones
    /// ([`Sums::targets_of`]) as `Plane::quantise` finds them for one
    /// setting, with the same forms in the same 32-bit floats.
    ///
    /// An end's two values beside its real one, and its term of the form,
    /// follow from that end's own P-bit alone, so they are made once for
    /// each P-bit it can have and shared by every setting that has it. A
    /// setting that cannot reach the alpha exact extremes pin is no fit at
    /// all: its form is the greatest number, and its endpoints whatever
    /// they were when that was found.
    pub(super) fn solve(&self, sums: &Sums, sum: &[i64; 4]) -> ([(Ends, f32); 4], usize) {
        match self.count {
            1 => self.solve_of::<1>(sums, sum),
            2 => self.solve_of::<2>(sums, sum),
            3 => self.solve_of::<3>(sums, sum),
            _ => self.solve_of::<4>(sums, sum),
        }
    }

    /// [`Plane::solve`] for a plane of `N` channels.
    #[inline(always)]
    fn solve_of<const N: usize>(&self, sums: &Sums, sum: &[i64; 4]) -> ([(Ends, f32); 4], usize) {
        let targets = sums.targets_of::<N>(sum);
        let settings = self.settings();
        let mut all = [(Ends::default(), 0.0f32); 4];
        if let [p] = settings
            && !self.keep.active()
        {
            // One setting and nothing pinned, as most planes are: each
            // channel straight through.
            all[0] = self.solve_one::<N>(sums, sum, &targets, *p);
        } else {
            all = self.solve_each::<N>(sums, sum, &targets);
        }
        (all, settings.len())
    }

    /// Each pixel's index against the endpoints `ends`: the level that
    /// decodes nearest the pixel, the lowest of those as near. `values` are
    /// the pixels'. With them, the squared error of the subset's pixels
    /// that the image has as they then decode, each channel's by its
    /// weight; or nothing, as soon as that error reaches `bound`.
    ///
    /// Only the subset's pixels are given indices; the others' are 0. A
    /// pixel at a time, so that a fit that cannot be picked, its error
    /// already at the least so far, stops early: which it is, and so what
    /// the fit picks, is the same as with the whole error.
    ///
    /// # Fewer levels, the same answer
    ///
    /// Not every level need be tried. With `u` the step from one endpoint
    /// to the other as they decode, `L` its squared length and `t` the
    /// pixel's projection on it from the first endpoint (each sum over the
    /// channels by their weights, so all whole numbers), a level of weight
    /// `W` lies `W * L / 64` along the line before rounding, and the
    /// decoder's rounding moves each channel of it by half a code value
    /// at most. So 64 times the pixel's offset from the level, projected on
    /// `u`, is at least `G = |64 * t - W * L| - R`, with `R` 32 times the
    /// sum of the weighted `|u|`, and the level's error is at least
    /// `G^2 / (4096 * L)`, by Cauchy and Schwarz. The search starts at the
    /// level nearest the projection and goes out on each side until that
    /// bound passes the least error found: past it every level is farther
    /// still, `W` being in order, and so worse. A level is passed over only
    /// where its error must be over the least, never as good, so the lowest
    /// of the levels as near is still the one found. The test against
    /// every level is `nearest_every`.
    pub(super) fn nearest(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        bound: u64,
    ) -> Option<([u8; 16], u64)> {
        match self.count {
            1 => self.nearest_of::<1>(ends, values, bound),
            2 => self.nearest_of::<2>(ends, values, bound),
            3 => self.nearest_of::<3>(ends, values, bound),
            _ => self.nearest_of::<4>(ends, values, bound),
        }
    }

    /// [`Plane::nearest`] for a plane of `N` channels.
    fn nearest_of<const N: usize>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        bound: u64,
    ) -> Option<([u8; 16], u64)> {
        let weights = bptc::weights(self.index_bits);
        let levels = weights.len();
        // What each level decodes to in each channel, and each channel's
        // weight.
        let palette = palette::<N>(ends, self.index_bits);
        let mut weight = [0u64; N];
        let mut step = [0i64; N];
        let mut low = [0i64; N];
        let mut length = 0i64;
        let mut reach = 0i64;
        for channel in 0..N {
            let source = self.channels[channel];
            let (first, last) = (
                u32::from(ends.wide[0][channel]),
                u32::from(ends.wide[1][channel]),
            );
            weight[channel] = u64::from(self.weight[source]);
            let w = i64::from(self.weight[source]);
            let u = i64::from(last) - i64::from(first);
            step[channel] = w * u;
            low[channel] = i64::from(first);
            length += w * u * u;
            reach += 32 * w * u.abs();
        }
        // Where each level lies along the line, and each midpoint between
        // two of the lower half ([`folded`]), times 64 and the squared
        // length: the same for every pixel.
        let mut place = [0i64; 16];
        for level in 0..levels {
            place[level] = i64::from(weights[level]) * length;
        }
        let top = levels - 1;
        let half = top / 2;
        let mut middle = [0i64; 8];
        for (level, middle) in middle.iter_mut().enumerate().take(half) {
            *middle = i64::from(weights[level] + weights[level + 1]) * length;
        }
        let scale = 4096 * (length as u128);
        let error_of = |level: usize, x: &[u8; N]| -> u64 {
            let mut error = 0;
            for channel in 0..N {
                let difference = u64::from(palette[channel][level].abs_diff(x[channel]));
                error += weight[channel] * difference * difference;
            }
            error
        };
        let present = self.mask & self.stats.mask;
        let mut indices = [0; 16];
        let mut total = 0;
        for pixel in 0..16 {
            if self.mask >> pixel & 1 == 0 {
                continue;
            }
            let x: [u8; N] = core::array::from_fn(|channel| values[self.channels[channel]][pixel]);
            let (index, least) = if length == 0 {
                // Every level decodes alike where anything counts.
                (0, error_of(0, &x))
            } else {
                let mut along = 0i64;
                for channel in 0..N {
                    along += step[channel] * (i64::from(x[channel]) - low[channel]);
                }
                // The level nearest the projection, the lower of two as
                // near: the count of midpoints between levels under it.
                let start = folded(128 * along, length, &middle[..half], top);
                // The start and the level either side of it are tried
                // outright, held within the levels: one of them is most
                // often the nearest, and trying a level the bound would
                // pass over changes nothing, its error being over the
                // least. Of those as near, the lowest.
                let (below, above) = (start.saturating_sub(1), (start + 1).min(top));
                let mut index = below;
                let mut least = error_of(below, &x);
                for level in [start, above] {
                    let error = error_of(level, &x);
                    if error < least {
                        least = error;
                        index = level;
                    }
                }
                // Whether the bound passes `least` at `level`:
                // `G^2 > 4096 * L * least`.
                let beyond = |level: usize, least: u64| -> bool {
                    let gap = (64 * along - place[level]).abs() - reach;
                    gap > 0 && (gap as u128) * (gap as u128) > scale * u128::from(least)
                };
                for level in (0..below).rev() {
                    if beyond(level, least) {
                        break;
                    }
                    let error = error_of(level, &x);
                    // Below the rest, a level as near is the lower.
                    if error <= least {
                        least = error;
                        index = level;
                    }
                }
                for level in above + 1..levels {
                    if beyond(level, least) {
                        break;
                    }
                    let error = error_of(level, &x);
                    if error < least {
                        least = error;
                        index = level;
                    }
                }
                (index, least)
            };
            indices[pixel] = index as u8;
            if present >> pixel & 1 != 0 {
                total += least;
                if total >= bound {
                    return None;
                }
            }
        }
        Some((indices, total))
    }

    /// Each pixel's index against the endpoints `ends`, as both efforts find
    /// it ([`Plane::corrected_shaped`]).
    pub(super) fn corrected(&self, ends: &Ends, values: &[[u8; 16]; 4]) -> ([u8; 16], u64) {
        match self.count {
            1 => self.corrected_shaped::<1>(ends, values),
            2 => self.corrected_shaped::<2>(ends, values),
            3 => self.corrected_shaped::<3>(ends, values),
            _ => self.corrected_shaped::<4>(ends, values),
        }
    }

    /// The last indices against `ends` by the rule `trial` asks for, and
    /// their error; nothing as soon as the error reaches `bound`, where it
    /// is known as it goes.
    fn last(
        &self,
        trial: &Trial,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        bound: u64,
    ) -> Option<([u8; 16], u64)> {
        if trial.exact_indices {
            self.nearest(ends, values, bound)
        } else {
            Some(self.corrected(ends, values))
        }
    }

    /// The stored value `stored` over the P-bit `p`, as the decoder
    /// widens it.
    fn wide(&self, stored: u8, p: u8) -> u8 {
        if self.p == PBits::None {
            widen(i32::from(stored), self.bits) as u8
        } else {
            widen(i32::from(stored) << 1 | i32::from(p), self.bits + 1) as u8
        }
    }

    /// Each channel's least and greatest value over the pixels of `mask`,
    /// cut to the bits stored: an end a row.
    ///
    /// Taking every pixel, those outside the mask as 255 for the least and
    /// 0 for the greatest, was slower: the compiler made sixteen spilled
    /// scalar masks of it, and most planes are of every pixel anyway.
    fn range(&self, mask: u16) -> [[u8; 4]; 2] {
        let mut range = [[0u8; 4]; 2];
        for (channel, &source) in self.channels().iter().enumerate() {
            let plane = &self.stats.x[source];
            let (mut least, mut most) = (255u8, 0u8);
            if mask == u16::MAX {
                // Most planes are of every pixel: no mask to apply.
                (least, most) = extent(plane);
            } else {
                let mut bits = mask;
                while bits != 0 {
                    // Under 16, which the bounds of the plane need not check.
                    let pixel = (bits.trailing_zeros() & 15) as usize;
                    bits &= bits - 1;
                    least = least.min(plane[pixel]);
                    most = most.max(plane[pixel]);
                }
            }
            range[0][channel] = least >> (8 - self.bits);
            range[1][channel] = most >> (8 - self.bits);
        }
        range
    }

    /// The plainest endpoints there are under the P-bits `p`, each channel's
    /// least and greatest value cut to the bits stored, from the values
    /// [`Plane::range`] gives.
    fn bounds_of(&self, range: &[[u8; 4]; 2], p: [u8; 2]) -> Ends {
        let mut ends = Ends {
            p,
            stored: *range,
            ..Ends::default()
        };
        for channel in 0..self.count {
            for end in 0..2 {
                ends.wide[end][channel] = self.wide(range[end][channel], p[end]);
            }
        }
        ends
    }

    /// [`Plane::fit_along`] under any tuning, a plane of any shape: see the
    /// module's account of how. Only the tools' tunings fit by it.
    pub(super) fn general(&self, tuning: &Tuning) -> Fitted {
        let trial = &tuning.trial;
        let mask = self.mask & self.stats.mask;
        let moments = self.stats.moments(mask);
        if moments.n == 0 {
            let otherwise = mean(&self.stats.whole);
            let value = core::array::from_fn(|channel| otherwise[self.channels[channel]]);
            return self.flat(&value, mask);
        }
        let weight = self.floats();
        let outline = principal(&moments, self.channels(), &weight, tuning.fit_turns);
        if outline.trace <= 0.0 {
            let mean = mean(&moments);
            let value = core::array::from_fn(|channel| mean[self.channels[channel]]);
            return self.flat(&value, mask);
        }

        // Each pixel's place along the axis, and the span of the subset's.
        let mut at = [0f32; 16];
        for (channel, &source) in self.channels().iter().enumerate() {
            let scale = weight[source] * outline.axis[channel];
            for (at, &value) in at.iter_mut().zip(&self.stats.x[source]) {
                *at += scale * f32::from(value);
            }
        }
        let (low, high) = reach(&at, mask);

        let sum: [i64; 4] = core::array::from_fn(|channel| {
            if channel < self.count {
                i64::from(moments.sum[self.channels[channel]])
            } else {
                0
            }
        });
        // The pixels as the last assignment sees them: the image's own,
        // and the mean where it has none.
        let values = &self.values(&moments);
        let assign = |ends: &Ends, bound: u64| self.last(trial, ends, values, bound);
        let measured = trial.exact_indices && trial.check_p;
        // The endpoints measured so far. Different starts often round to
        // the same endpoints, and one measured again cannot win: a pick
        // takes only an error under the least so far.
        // A pair is known by its stored values and its P-bits, which the
        // widened values follow from: one number to compare.
        let mut seen = [0u128; 32];
        let mut seen_count = 0;
        let mut fresh = |ends: &Ends| {
            let key = u128::from(u32::from_le_bytes(ends.stored[0]))
                | u128::from(u32::from_le_bytes(ends.stored[1])) << 32
                | u128::from(ends.p[0]) << 64
                | u128::from(ends.p[1]) << 72;
            if seen[..seen_count].contains(&key) {
                return false;
            }
            if seen_count < seen.len() {
                seen[seen_count] = key;
                seen_count += 1;
            }
            true
        };

        // The first endpoints: where every pick is by the error as it
        // decodes, the plainest there are, each channel's least and
        // greatest value, so that no fit is worse than they are; then the
        // first assignments, each under each setting of the P-bits.
        let span = high - low;
        let mut ends = Ends::default();
        let mut found = ([0; 16], u64::MAX);
        let mut least = f32::INFINITY;
        if measured {
            let range = self.range(mask);
            for &p in self.settings() {
                let plain = self.bounds_of(&range, p);
                if !self.keep.kept(&plain) || !fresh(&plain) {
                    continue;
                }
                if let Some(assigned) = assign(&plain, found.1) {
                    ends = plain;
                    found = assigned;
                }
            }
        }
        for inset in &trial.insets[..usize::from(trial.inset_count)] {
            let first = self.spread(&at, low + inset[0] * span, high - inset[1] * span);
            let (fits, count) = self.solve(&self.sums(&first, mask, &sum), &sum);
            for fit in &fits[..count] {
                if measured {
                    if fit.1.is_infinite() || !fresh(&fit.0) {
                        continue;
                    }
                    if let Some(assigned) = assign(&fit.0, found.1) {
                        ends = fit.0;
                        found = assigned;
                    }
                } else if fit.1 < least {
                    ends = fit.0;
                    least = fit.1;
                }
            }
        }
        if !measured {
            let Some(assigned) = assign(&ends, u64::MAX) else {
                unreachable!("no error reaches the greatest number");
            };
            found = assigned;
        }
        let (mut indices, mut error) = found;

        // The endpoints solved again for the indices as they stand, and
        // kept where they are better: by the error as it decodes, or by the
        // form of the new indices.
        for _ in 0..trial.refits {
            let sums = self.sums(&indices, mask, &sum);
            let (fits, count) = self.solve(&sums, &sum);
            let mut least = if trial.exact_indices {
                0.0
            } else {
                self.form(&sums, &sum, &ends)
            };
            let mut better = false;
            for fit in &fits[..count] {
                if fit.0 == ends {
                    continue;
                }
                if trial.exact_indices {
                    if fit.1.is_infinite() || !fresh(&fit.0) {
                        continue;
                    }
                    if let Some(assigned) = assign(&fit.0, error) {
                        ends = fit.0;
                        (indices, error) = assigned;
                        better = true;
                    }
                } else if fit.1 < least {
                    ends = fit.0;
                    least = fit.1;
                    better = true;
                }
            }
            if !better {
                break;
            }
            if !trial.exact_indices {
                let Some(assigned) = assign(&ends, u64::MAX) else {
                    unreachable!("no error reaches the greatest number");
                };
                (indices, error) = assigned;
            }
        }
        let price = tuning.price_of();
        if price != 0 && self.priced(&ends, values, &mut indices, price_in(price, self.shift)) {
            error = self.measure(&ends, &indices, mask);
        }
        debug_assert_eq!(error, self.measure(&ends, &indices, mask));
        Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        }
    }
}
