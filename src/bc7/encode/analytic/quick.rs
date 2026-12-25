//! The quick fit of one plane: two endpoints and an index a pixel for a
//! subset's pixels in the channels one set of indices interpolates, in
//! closed form.
//!
//! Where [the reference fit](crate::bc7::encode::plane) searches, this one
//! solves: an axis, an assignment of indices along it, the least-squares
//! endpoints of that assignment, their rounding to stored values, and the
//! indices once more against the endpoints as stored. All of it is the
//! crate's plan's own derivation from the format's decoder and from least
//! squares.
//!
//! # The pixels about their mean
//!
//! A subset has `n` pixels whose values in a channel sum to `s`. The fit
//! works with `X = n * x - s`, a pixel's value less the mean, times `n` so
//! that it stays a whole number, and with endpoints in the same measure,
//! `E = n * e - s`. A pixel at an index of weight `w` (of 64) decodes,
//! short of the decoder's last rounding, to `((64 - w) * e0 + w * e1) / 64`,
//! so `4096 * n^2` times a channel's squared error is
//!
//! ```text
//! sum of ((64 - w) * E0 + w * E1 - 64 * X)^2
//!   = g * E0^2 + 2 * b * E0 * E1 + a * E1^2 - 128 * Q * (E1 - E0) + 4096 * sum of X^2
//! ```
//!
//! with `a` the sum of `w^2`, `b` of `w * (64 - w)`, `g` of `(64 - w)^2`
//! and `Q` of `w * X`; the sum of `(64 - w) * X` is `-Q`, because the `X`
//! sum to nothing. With `W1` the sum of `w` and `W2` of `w^2`, `a` is
//! `W2`, `b` is `64 * W1 - W2` and `g` is `4096 * n - 128 * W1 + W2`. So an
//! assignment of indices is three kinds of sum, `W1`, `W2` and a `Q` a
//! channel ([`Sums`]), and [`Sums::form`] is the error of any pair of
//! endpoints under it, less what does not depend on them, in whole
//! numbers. The fit takes it in 32-bit floats, a few steps in a fixed
//! order, each rounded as a float rounds it: forms nearer than a float
//! tells apart are as good, and the first of those is kept.
//!
//! # The endpoints of an assignment
//!
//! The form is least where `E0 = -Q * W1 / D` and `E1 = Q * (64 * n - W1) /
//! D`, with `D = n * W2 - W1^2`: the line of least squares through the
//! pixels' values against their weights. `D` is a whole number of at most
//! `2^20`, and it is 0 only where every pixel has one index. Nothing in
//! these two quotients is a difference of large numbers, so 32-bit
//! floating point finds them to a small part of a code value
//! ([`Sums::targets_of`]).
//!
//! # Rounding the endpoints
//!
//! Endpoints are stored in few bits, and a P-bit is one low bit shared by
//! every channel of an endpoint, or of a subset's pair. For each setting
//! of the P-bits, and each channel, each real endpoint has a stored value
//! under it and one over it. The four pairs are scored by the form, which
//! keeps the term that couples the two ends, and the least is kept; of two
//! as good, the pair farther apart, since the indices are chosen again
//! afterwards and a longer span gives them finer steps. Channels are
//! independent once the indices and the P-bits are held, so the least a
//! channel is the least for the setting ([`Plane::solve_each`]). No pixel
//! is touched: the comparison is of numbers made from the sums.
//!
//! # Which indices
//!
//! The first assignment spreads the index levels over the span of the
//! pixels along the principal axis of their scatter
//! ([`axis`](index::axis)). It is solved and rounded as above under each setting of the
//! P-bits, and the setting of the least form is kept.
//!
//! The last assignment is against the endpoints as stored: a pixel takes the
//! index whose point on the line between the two endpoints is nearest its
//! own projection on that line, a comparison of whole numbers against the
//! midpoints of the format's weights, and then whichever of that level and
//! the next on the side of the projection decodes nearer
//! ([`Plane::corrected_shaped`]). That is the decoder's own arithmetic, and gives
//! the error of the fit as a sum on the way.
//!
//! # Other ways
//!
//! The repository's tools can ask for more, in ways no encode takes: the
//! `trial` module has them.
//!
//! # One value
//!
//! A subset whose pixels are all one value has no axis. Each channel's
//! value lies between two stored values, or on one, and one index for
//! every pixel interpolates between a pair of them: each setting of the
//! P-bits and each index of the lower half is tried, each channel taking
//! the pair of its two neighbours that lands nearest ([`Plane::flat`]).
//!
//! # Numbers
//!
//! Floating point finds the axis, places the first assignment along it,
//! solves for the real endpoints and takes the form: 32-bit, each
//! operation correctly rounded, in the order written here. So the form, a
//! float, picks each channel's pair of stored values and the setting of the
//! P-bits. The last indices and their error are whole numbers.
//!
//! The pixels stay in their four planes of sixteen and a subset is a mask
//! over them, so that each step over pixels is one a vector of sixteen
//! lanes can take: nothing is gathered or sorted.
//!
//! [`Sums`]: ends::Sums
//! [`Sums::form`]: ends::Sums::form
//! [`Sums::targets_of`]: ends::Sums::targets_of

pub(super) mod ends;
mod index;
pub(in crate::bc7::encode::analytic) mod lanes;
#[cfg(test)]
mod tests;
#[cfg(any(feature = "unstable-measure", test))]
mod trial;

use crate::bc7::block::PBits;
use crate::bc7::encode::scalar::interpolate;
use crate::bptc;

use super::stats::{Moments, Stats};
use super::{Extremes, Tuning, UNLIMITED, price_in};
use ends::{Ends, widen};
use index::{axis, extent, lanes, reach};

/// The mean of the pixels `moments` are of, each channel rounded to the
/// nearest whole number; 0 where they are none.
fn mean(moments: &Moments) -> [u8; 4] {
    let n = moments.n.max(1);
    moments.sum.map(|sum| ((2 * sum + n) / (2 * n)) as u8)
}

/// One plane to fit: some of a block's pixels, the channels one set of
/// indices interpolates, and how the mode stores their endpoints and
/// indices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane<'a> {
    /// The block.
    pub(crate) stats: &'a Stats,
    /// The subset's pixels, a bit each. Those the image lacks are fitted
    /// to nothing.
    pub(crate) mask: u16,
    /// The channels the plane interpolates, in the order the block stores
    /// them; only the first [`Plane::count`] are meant.
    pub(crate) channels: [usize; 4],
    /// How many channels the plane has, 1 to 4.
    pub(crate) count: usize,
    /// What a unit of squared error counts for in each channel of the
    /// block, by the channel's own number.
    pub(crate) weight: [u32; 4],
    /// How many times a squared error in `weight`'s units is halved to be
    /// in the uniform metric's, which the tuning's prices and the
    /// predictor's axes are in.
    pub(crate) shift: u8,
    /// The bits stored of each channel of an endpoint.
    pub(crate) bits: u8,
    /// The P-bits under the plane's endpoints.
    pub(crate) p: PBits,
    /// Whether the P-bits are held at 1, as under an opaque block's alpha.
    pub(crate) p_one: bool,
    /// The bits of an index.
    pub(crate) index_bits: u8,
    /// The extreme alpha the plane must keep ([`Tuning::extremes`]):
    /// nothing, unless the plane fits alpha and its subset holds 0 or 255.
    pub(crate) keep: Keep,
}

/// What a plane keeps of extreme alpha ([`Tuning::extremes`]): an end of
/// alpha is pinned to each of 0 and 255 the subset holds, so that its
/// pixels of that alpha can decode to exactly that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Keep {
    /// Alpha's place among the plane's channels; 4 where nothing is kept.
    at: usize,
    /// Whether some pixel of the subset is at 255.
    high: bool,
    /// Whether some pixel of the subset is at 0.
    low: bool,
    /// The one alpha every pixel of the subset has, where it is 0 or 255:
    /// then both ends are pinned to it.
    every: Option<u8>,
}

impl Keep {
    /// Nothing to keep.
    pub(crate) const NONE: Self = Self {
        at: 4,
        high: false,
        low: false,
        every: None,
    };

    /// Whether anything is kept.
    const fn active(&self) -> bool {
        self.at < 4
    }

    /// The alpha each end must decode to, where `high` is the end whose
    /// alpha is the higher.
    fn wanted(&self, high: usize) -> [Option<u8>; 2] {
        if let Some(value) = self.every {
            return [Some(value); 2];
        }
        let mut wanted = [None; 2];
        if self.high {
            wanted[high] = Some(255);
        }
        if self.low {
            wanted[1 - high] = Some(0);
        }
        wanted
    }
}

/// A plane as fitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fitted {
    /// Each end's stored value in each of the plane's channels.
    pub(crate) stored: [[u8; 4]; 2],
    /// Each end's P-bit; 0 in a mode without them.
    pub(crate) p: [u8; 2],
    /// An index for every pixel of the block, as though each were the
    /// subset's: the caller keeps those of the subset's pixels.
    pub(crate) indices: [u8; 16],
    /// The squared error of the subset's pixels that the image has, as
    /// they decode, each channel's by its weight.
    pub(crate) error: u64,
}

impl Plane<'_> {
    /// Each channel's weight in the uniform metric's units, as the
    /// predictor reads it: exact.
    fn floats(&self) -> [f32; 4] {
        crate::encode::color::weigh::floats(&self.weight, self.shift)
    }

    /// The channels the plane interpolates.
    fn channels(&self) -> &[usize] {
        &self.channels[..self.count]
    }

    /// What the plane keeps of extreme alpha over the pixels of `mask`.
    fn keep_of(&self, mask: u16) -> Keep {
        // Alpha of no weight is free.
        if self.weight[3] == 0 {
            return Keep::NONE;
        }
        let Some(at) = self.channels().iter().position(|&channel| channel == 3) else {
            return Keep::NONE;
        };
        // The pixels at 255 and at 0, a bit each, without a branch a pixel.
        let (mut at_high, mut at_low) = (0u16, 0u16);
        for (pixel, &alpha) in self.stats.x[3].iter().enumerate() {
            at_high |= u16::from(alpha == 255) << pixel;
            at_low |= u16::from(alpha == 0) << pixel;
        }
        let (at_high, at_low) = (at_high & mask, at_low & mask);
        let (high, low) = (at_high != 0, at_low != 0);
        let other = mask & !(at_high | at_low) != 0;
        if !high && !low {
            return Keep::NONE;
        }
        let every = match (high, low, other) {
            (true, false, false) => Some(255),
            (false, true, false) => Some(0),
            _ => None,
        };
        Keep {
            at,
            high,
            low,
            every,
        }
    }

    /// The pixels of the block as a fit of the subset of `moments` sees
    /// them: the image's own, and the subset's mean, rounded, where it
    /// has none.
    fn values(&self, moments: &Moments) -> [[u8; 16]; 4] {
        let mean = mean(moments);
        let mut values = self.stats.x;
        for (values, mean) in values.iter_mut().zip(mean) {
            for (pixel, value) in values.iter_mut().enumerate() {
                if self.stats.mask >> pixel & 1 == 0 {
                    *value = mean;
                }
            }
        }
        values
    }

    /// The squared error of the pixels of `mask` with the endpoints `ends`
    /// and the indices `indices`, each channel's by its weight.
    fn measure(&self, ends: &Ends, indices: &[u8; 16], mask: u16) -> u64 {
        let weights = bptc::weights(self.index_bits);
        let mut total = 0;
        for (channel, &source) in self.channels().iter().enumerate() {
            let (low, high) = (
                u32::from(ends.wide[0][channel]),
                u32::from(ends.wide[1][channel]),
            );
            let weight = u64::from(self.weight[source]);
            for (pixel, &value) in self.stats.x[source].iter().enumerate() {
                if mask >> pixel & 1 == 0 {
                    continue;
                }
                let w = u32::from(weights[usize::from(indices[pixel])]);
                let decoded = interpolate(low, high, w) as u8;
                let difference = u64::from(decoded.abs_diff(value));
                total += weight * difference * difference;
            }
        }
        total
    }

    /// The fit of a subset whose pixels of `mask` are all `value` in the
    /// plane's channels, or that has none: see the module's account.
    fn flat(&self, value: &[u8; 4], mask: u16) -> Fitted {
        let weights = bptc::weights(self.index_bits);
        let mut best = (Ends::default(), 0u8);
        let mut least = u64::MAX;
        'settings: for &p in self.settings() {
            for (level, &w) in weights[..weights.len() / 2].iter().enumerate() {
                let w = u32::from(w);
                let mut ends = Ends {
                    p,
                    ..Ends::default()
                };
                let mut total = 0;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let low = self.beside(value[channel], p[0]);
                    let high = self.beside(value[channel], p[1]);
                    let mut nearest = u64::MAX;
                    for (l, h) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let (e0, e1) = (u32::from(low[l].1), u32::from(high[h].1));
                        let decoded = interpolate(e0, e1, w) as u8;
                        let difference = u64::from(decoded.abs_diff(value[channel]));
                        // Exact extremes take only an alpha that decodes
                        // to the subset's own.
                        if channel == self.keep.at && difference != 0 {
                            continue;
                        }
                        if difference < nearest {
                            nearest = difference;
                            ends.stored[0][channel] = low[l].0;
                            ends.stored[1][channel] = high[h].0;
                            ends.wide[0][channel] = low[l].1;
                            ends.wide[1][channel] = high[h].1;
                        }
                    }
                    if nearest == u64::MAX {
                        total = u64::MAX;
                        break;
                    }
                    total += u64::from(self.weight[source]) * nearest * nearest;
                }
                if total < least {
                    least = total;
                    best = (ends, level as u8);
                }
                if least == 0 {
                    break 'settings;
                }
            }
        }
        let (ends, level) = best;
        let indices = [level; 16];
        // Every pixel of the mask is the value where anything counts, so
        // each decodes as far from it as the one tried; where no setting
        // could keep the alpha asked for, the endpoints found are measured.
        let error = if least == u64::MAX {
            self.measure(&ends, &indices, mask)
        } else {
            u64::from(mask.count_ones()) * least
        };
        debug_assert_eq!(error, self.measure(&ends, &indices, mask));
        Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        }
    }

    /// Fits the plane: see the module's account of how. `axis` is the axis
    /// the fit would find, where it is known already: what [`axis`] gives for
    /// the plane's channels of its pixels by [`Tuning::fit_turns`], to the
    /// bit, the plane's trace being above nothing.
    ///
    /// A subset with no pixel of the image is fitted to the block's mean
    /// in each of the plane's channels.
    pub(crate) fn fit_along(&self, tuning: &Tuning, axis: Option<[f32; 4]>) -> Fitted {
        if tuning.extremes != Extremes::Free && !self.keep.active() {
            let keep = self.keep_of(self.mask & self.stats.mask);
            if keep.active() {
                let pinned = Plane { keep, ..*self }.fit_along(tuning, axis);
                if !tuning.tries_free() {
                    return pinned;
                }
                // Where pinning costs more than the free fit and the price
                // of the extremes it loses, the plane is not pinned.
                let free = Tuning {
                    extremes: Extremes::Free,
                    ..*tuning
                };
                let unpinned = self.fit_along(&free, axis);
                let price = u64::from(tuning.extreme_price) << self.shift;
                let pinned_cost = pinned.error + price * self.lost(&pinned, keep.at);
                let free_cost = unpinned.error + price * self.lost(&unpinned, keep.at);
                return if pinned_cost > free_cost {
                    unpinned
                } else {
                    pinned
                };
            }
        }
        // Any other way is the tools' alone.
        #[cfg(any(feature = "unstable-measure", test))]
        if !tuning.trial.none() {
            return self.general(tuning);
        }
        // Both efforts' way: one first assignment, solved once, and the
        // last indices corrected, in fixed counts of channels and levels.
        match self.count {
            1 => self.small::<1>(tuning, None),
            2 => self.small::<2>(tuning, None),
            3 => self.small::<3>(tuning, axis),
            _ => self.small::<4>(tuning, axis),
        }
    }

    /// [`Plane::fit_along`] for a plane of `N` channels, both efforts' way. `given`
    /// is the axis where it is known already ([`Plane::fit_along`]).
    #[inline(never)]
    fn small<const N: usize>(&self, tuning: &Tuning, given: Option<[f32; 4]>) -> Fitted {
        let mask = self.mask & self.stats.mask;
        let moments = self.stats.moments(mask);
        if moments.n == 0 {
            let otherwise = mean(&self.stats.whole);
            let value = core::array::from_fn(|channel| otherwise[self.channels[channel]]);
            return self.flat(&value, mask);
        }
        // A channel's number is under 4, which the bounds need not check.
        let channels: [usize; N] = core::array::from_fn(|channel| self.channels[channel] & 3);
        let floats = self.floats();
        let weight: [f32; N] = core::array::from_fn(|channel| floats[channels[channel]]);
        let found = match given {
            Some(given) => Some(core::array::from_fn(|channel| given[channel])),
            None => axis::<N>(&moments, &channels, &weight, tuning.fit_turns),
        };
        debug_assert!(
            given.is_none()
                || found.map(|found| found.map(f32::to_bits))
                    == axis::<N>(&moments, &channels, &weight, tuning.fit_turns)
                        .map(|found| found.map(f32::to_bits)),
            "the axis given is the fit's own"
        );
        let Some(axis) = found else {
            let mean = mean(&moments);
            let value = core::array::from_fn(|channel| mean[self.channels[channel]]);
            return self.flat(&value, mask);
        };
        let mut at = [0f32; 16];
        for (channel, &source) in channels.iter().enumerate() {
            let scale = weight[channel] * axis[channel];
            for (at, &value) in at.iter_mut().zip(&self.stats.x[source]) {
                *at += scale * f32::from(value);
            }
        }
        let (low, high) = if N == 1 {
            // One channel's places are its values by one scale above
            // nothing, which rounding keeps in order: the least and
            // greatest places are those of the least and greatest values,
            // found in bytes.
            let x = &self.stats.x[channels[0]];
            let (least, most) = if mask == u16::MAX {
                extent(x)
            } else {
                let inside = lanes(mask);
                let mut low = [0u8; 16];
                let mut high = [0u8; 16];
                for pixel in 0..16 {
                    let inside = inside[pixel] as u8;
                    low[pixel] = x[pixel] | !inside;
                    high[pixel] = x[pixel] & inside;
                }
                (extent(&low).0, extent(&high).1)
            };
            let scale = weight[0] * axis[0];
            (
                0.0 + scale * f32::from(least),
                0.0 + scale * f32::from(most),
            )
        } else {
            reach(&at, mask)
        };
        let mut sum = [0i64; 4];
        for (sum, &source) in sum.iter_mut().zip(&channels) {
            *sum = i64::from(moments.sum[source]);
        }
        let filled;
        let values = if self.stats.mask == u16::MAX {
            &self.stats.x
        } else {
            filled = self.values(&moments);
            &filled
        };
        let first = self.spread(&at, low, high);
        let sums = self.sums_of::<N>(&first, mask, moments.n, &sum);
        let targets = sums.targets_of::<N>(&sum);
        let ends = match self.settings() {
            // One setting and nothing pinned, as most planes are.
            [p] if !self.keep.active() => self.solve_one::<N>(&sums, &sum, &targets, *p).0,
            settings => {
                let fits = self.solve_each::<N>(&sums, &sum, &targets);
                let mut ends = Ends::default();
                let mut least = f32::INFINITY;
                for fit in &fits[..settings.len()] {
                    if fit.1 < least {
                        ends = fit.0;
                        least = fit.1;
                    }
                }
                ends
            }
        };
        let (mut indices, mut error) = self.corrected_shaped::<N>(&ends, values);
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

    /// Each pixel of the plane's subset that the image has, whose alpha is
    /// 0 or 255 and decodes to something else under `ends` with `indices`,
    /// moved to the level nearest it of those that keep its alpha, where
    /// that costs no more than `price` in squared error, each channel's by
    /// its weight, or at any cost where it is [`UNLIMITED`]. Gives whether
    /// any was moved. A plane without alpha, or whose alpha counts nothing,
    /// has nothing to keep.
    fn priced(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        indices: &mut [u8; 16],
        price: u32,
    ) -> bool {
        let Some(at) = self.channels().iter().position(|&channel| channel == 3) else {
            return false;
        };
        if self.weight[3] == 0 {
            return false;
        }
        let weights = bptc::weights(self.index_bits);
        let mask = self.mask & self.stats.mask;
        let mut moved = false;
        for (pixel, index) in indices.iter_mut().enumerate() {
            let alpha = values[3][pixel];
            if mask >> pixel & 1 == 0 || (alpha != 0 && alpha != 255) {
                continue;
            }
            let (mut current, mut kept) = (0u64, false);
            let mut best: Option<(u8, u64)> = None;
            for (level, &w) in weights.iter().enumerate() {
                let w = u32::from(w);
                let mut error = 0;
                let mut exact = true;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let (low, high) = (
                        u32::from(ends.wide[0][channel]),
                        u32::from(ends.wide[1][channel]),
                    );
                    let decoded = interpolate(low, high, w) as u8;
                    exact &= channel != at || decoded == alpha;
                    let difference = u64::from(decoded.abs_diff(values[source][pixel]));
                    error += u64::from(self.weight[source]) * difference * difference;
                }
                if level == usize::from(*index) {
                    (current, kept) = (error, exact);
                }
                if exact && best.is_none_or(|(_, least)| error < least) {
                    best = Some((level as u8, error));
                }
            }
            if let Some((level, error)) = best
                && !kept
                && (price == UNLIMITED || error <= current + u64::from(price))
            {
                *index = level;
                moved = true;
            }
        }
        moved
    }

    /// How many pixels of the plane's subset that the image has, whose alpha
    /// is 0 or 255, decode to something else under `fitted`, alpha being
    /// the plane's channel `at`.
    fn lost(&self, fitted: &Fitted, at: usize) -> u64 {
        let weights = bptc::weights(self.index_bits);
        let at = at & 3;
        let wide = |end: usize| -> u32 {
            let stored = i32::from(fitted.stored[end][at]);
            let value = if self.p == PBits::None {
                widen(stored, self.bits)
            } else {
                widen(stored << 1 | i32::from(fitted.p[end]), self.bits + 1)
            };
            value as u32
        };
        let (low, high) = (wide(0), wide(1));
        let mask = self.mask & self.stats.mask;
        let mut lost = 0;
        for (pixel, &alpha) in self.stats.x[3].iter().enumerate() {
            if mask >> pixel & 1 == 0 || (alpha != 0 && alpha != 255) {
                continue;
            }
            let w = u32::from(weights[usize::from(fitted.indices[pixel])]);
            let decoded = interpolate(low, high, w) as u8;
            lost += u64::from(decoded != alpha);
        }
        lost
    }
}
