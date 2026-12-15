//! Searches of a fitted plane's stored values, each a part of what the
//! reference fit's walk of the lattice does ([`Plane::search`]), for less:
//! see [`Polish`].
//!
//! Every one changes the stored values of one channel at a time, with the
//! P-bits and the other channels held, and judges a change by the exact
//! error with each pixel at its nearest index: the other channels' parts
//! of each pixel's error at each index are summed once a channel, so a
//! trial costs a pass over the pixels. A change is taken only where it
//! lowers that error, so no search makes a fit worse.

use super::super::{Fit, Keep, Plane, STEPS};

/// The most levels an index has here: three bits.
const LEVELS: usize = 8;

/// Each channel's part of each pixel's error at each level, by its weight.
type Parts = [[[u64; LEVELS]; 16]; 4];

/// How a fit's stored values are searched once it is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Polish {
    /// Not at all.
    None,
    /// In each channel in turn, of the stored values under and over each
    /// least-squares endpoint of the fit's indices, the pair with the
    /// least error; again for the indices that gives, while the error
    /// falls, as many rounds as given at most.
    Rounding(u8),
    /// In each channel in turn, a step of one stored value at either end or
    /// at both, while the error falls; again while any channel's does.
    Walk,
    /// [`Polish::Rounding`], and in each round, under each other setting of
    /// the P-bits, the least-squares endpoints quantised again and the
    /// stored values as they stand moved to it, each kept where its error
    /// is less.
    RoundingAndBits(u8),
    /// [`Polish::Walk`] in the given count of channels only: those whose
    /// endpoints the rounding moved the furthest from their least-squares
    /// ones, by the form.
    Channels(u8),
    /// The reference fit's walk, which also solves every channel at once
    /// and changes the P-bits.
    Reference,
}

impl Plane {
    /// Searches `fit`'s stored values as `polish` says, the plane keeping
    /// no extremes.
    pub(crate) fn polish(&self, fit: Fit, polish: Polish) -> Fit {
        debug_assert!(self.levels() <= LEVELS, "two or three bits an index");
        debug_assert_eq!(self.keep, Keep::NONE, "a plane that keeps no extremes");
        match polish {
            Polish::None => fit,
            Polish::Rounding(rounds) => self.rounding(fit, rounds, false),
            Polish::RoundingAndBits(rounds) => self.rounding(fit, rounds, true),
            Polish::Walk => self.walk(fit, u8::MAX),
            Polish::Channels(count) => {
                let worst = self.worst_rounded(&fit, count);
                self.walk(fit, worst)
            }
            Polish::Reference => self.search(fit),
        }
    }

    /// The fit with the endpoints `ends`, each pixel at its nearest index,
    /// searched as `polish` says.
    #[cfg(feature = "unstable-measure")]
    pub(crate) fn polish_ends(&self, ends: &super::super::Ends, polish: Polish) -> Fit {
        self.polish(self.assigned(ends), polish)
    }

    /// Sets `part` to `channel`'s part of each pixel's error at each level
    /// with the stored values `low` and `high` over the P-bits `p`.
    fn part_of(
        &self,
        channel: usize,
        low: u8,
        high: u8,
        p: [u8; 2],
        part: &mut [[u64; LEVELS]; 16],
    ) {
        let column = self.column(self.widen(low, p[0]), self.widen(high, p[1]));
        let weight = u64::from(self.weight[channel]);
        for (errors, x) in part.iter_mut().zip(&self.x[..self.n]) {
            for (error, value) in errors.iter_mut().zip(&column[..self.levels()]) {
                let difference = u64::from(value.abs_diff(x[channel]));
                *error = weight * difference * difference;
            }
        }
    }

    /// Every channel's part with the stored values of `fit`.
    fn parts_of(&self, fit: &Fit) -> Parts {
        let mut parts = [[[0; LEVELS]; 16]; 4];
        for (channel, part) in parts.iter_mut().enumerate().take(self.channels) {
            let ends = &fit.ends;
            self.part_of(
                channel,
                ends.stored[0][channel],
                ends.stored[1][channel],
                ends.p,
                part,
            );
        }
        parts
    }

    /// The parts of every channel but `channel`, summed.
    fn others(&self, parts: &Parts, channel: usize) -> [[u64; LEVELS]; 16] {
        let mut others = [[0; LEVELS]; 16];
        for (_, part) in parts
            .iter()
            .enumerate()
            .take(self.channels)
            .filter(|&(other, _)| other != channel)
        {
            for (others, part) in others.iter_mut().zip(part) {
                for (other, part) in others.iter_mut().zip(part) {
                    *other += part;
                }
            }
        }
        others
    }

    /// The error with `channel`'s stored values at `low` and `high` over
    /// the P-bits `p`, the other channels' parts `others`, each pixel at
    /// its nearest level; or some error at `bound` or over it, where the
    /// error is.
    fn error_with(
        &self,
        others: &[[u64; LEVELS]; 16],
        channel: usize,
        low: u8,
        high: u8,
        p: [u8; 2],
        bound: u64,
    ) -> u64 {
        let column = self.column(self.widen(low, p[0]), self.widen(high, p[1]));
        let weight = u64::from(self.weight[channel]);
        let levels = self.levels();
        let mut total = 0;
        for (others, x) in others.iter().zip(&self.x[..self.n]) {
            let mut least = u64::MAX;
            for (other, value) in others[..levels].iter().zip(&column[..levels]) {
                let difference = u64::from(value.abs_diff(x[channel]));
                least = least.min(other + weight * difference * difference);
            }
            total += least;
            if total >= bound {
                break;
            }
        }
        total
    }

    /// [`Polish::Rounding`] of `rounds` rounds at most, or with `bits`
    /// [`Polish::RoundingAndBits`].
    fn rounding(&self, fit: Fit, rounds: u8, bits: bool) -> Fit {
        let most = self.most();
        let mut best = fit;
        // Kept as the stored values change, so each round starts with them.
        let mut parts = self.parts_of(&best);
        for _ in 0..rounds {
            if best.error == 0 {
                break;
            }
            let sums = self.sums(&best.indices);
            let targets = self.targets(&sums);
            let mut ends = best.ends;
            let mut error = best.error;
            for channel in 0..self.channels {
                if self.weight[channel] == 0 {
                    continue;
                }
                let others = self.others(&parts, channel);
                let low = self.under(targets[0][channel], ends.p[0]);
                let high = self.under(targets[1][channel], ends.p[1]);
                let now = [ends.stored[0][channel], ends.stored[1][channel]];
                let mut chosen = now;
                for low in [low, low + u8::from(low < most)] {
                    for high in [high, high + u8::from(high < most)] {
                        if [low, high] == now {
                            continue;
                        }
                        let total = self.error_with(&others, channel, low, high, ends.p, error);
                        if total < error {
                            error = total;
                            chosen = [low, high];
                        }
                    }
                }
                if chosen != now {
                    [ends.stored[0][channel], ends.stored[1][channel]] = chosen;
                    self.part_of(channel, chosen[0], chosen[1], ends.p, &mut parts[channel]);
                }
            }
            let mut fit = if error < best.error {
                self.assigned(&ends)
            } else {
                best
            };
            debug_assert_eq!(fit.error, error, "the parts against the fit");
            if bits {
                for &p in self.settings() {
                    if p == ends.p {
                        continue;
                    }
                    for moved in [
                        self.quantise(&sums, &targets, p),
                        self.turn(&ends, p, &sums),
                    ] {
                        let other = self.assigned(&moved);
                        if other.error < fit.error {
                            fit = other;
                        }
                    }
                }
            }
            if fit.error >= best.error {
                break;
            }
            if fit.ends != ends {
                parts = self.parts_of(&fit);
            }
            best = fit;
        }
        best
    }

    /// [`Plane::assign`], by the shorter way for two-bit indices.
    fn assigned(&self, ends: &super::super::Ends) -> Fit {
        if self.levels() == 4 {
            self.assign_two(ends)
        } else {
            self.assign(ends)
        }
    }

    /// [`Polish::Walk`] in the channels whose bits are set in `channels`.
    fn walk(&self, fit: Fit, channels: u8) -> Fit {
        if fit.error == 0 {
            return fit;
        }
        let most = i16::from(self.most());
        let mut ends = fit.ends;
        let mut error = fit.error;
        let mut parts = self.parts_of(&fit);
        loop {
            let mut improved = false;
            for channel in 0..self.channels {
                if channels >> channel & 1 == 0 || self.weight[channel] == 0 {
                    continue;
                }
                let others = self.others(&parts, channel);
                'steps: loop {
                    for (down, up) in STEPS {
                        let low = i16::from(ends.stored[0][channel]) + down;
                        let high = i16::from(ends.stored[1][channel]) + up;
                        if low < 0 || low > most || high < 0 || high > most {
                            continue;
                        }
                        let (low, high) = (low as u8, high as u8);
                        let total = self.error_with(&others, channel, low, high, ends.p, error);
                        if total < error {
                            ends.stored[0][channel] = low;
                            ends.stored[1][channel] = high;
                            self.part_of(channel, low, high, ends.p, &mut parts[channel]);
                            error = total;
                            improved = true;
                            continue 'steps;
                        }
                    }
                    break;
                }
            }
            if !improved || error == 0 {
                break;
            }
        }
        let fit = self.assigned(&ends);
        debug_assert_eq!(fit.error, error, "the parts against the fit");
        fit
    }

    /// The `count` channels whose stored values, against the least-squares
    /// endpoints of `fit`'s indices, raise the form the most, each by its
    /// weight: a bit each.
    fn worst_rounded(&self, fit: &Fit, count: u8) -> u8 {
        let sums = self.sums(&fit.indices);
        let divisor = sums.a * sums.g - sums.b * sums.b;
        let mut raised = [0f64; 4];
        for (channel, raised) in raised.iter_mut().enumerate().take(self.channels) {
            if divisor == 0 {
                continue;
            }
            let (p, q) = (sums.p[channel], sums.q[channel]);
            let ends = &fit.ends;
            let form = sums.form(
                channel,
                i64::from(self.widen(ends.stored[0][channel], ends.p[0])),
                i64::from(self.widen(ends.stored[1][channel], ends.p[1])),
            );
            // The least of the form, over any endpoints at all.
            let part = p * (sums.a * p - sums.b * q) + q * (sums.g * q - sums.b * p);
            let least = -4096.0 * part as f64 / divisor as f64;
            *raised = f64::from(self.weight[channel]) * (form as f64 - least);
        }
        let mut chosen = 0u8;
        for _ in 0..count.min(self.channels as u8) {
            let mut worst: Option<usize> = None;
            for channel in 0..self.channels {
                if chosen >> channel & 1 == 0
                    && worst.is_none_or(|worst| raised[channel] > raised[worst])
                {
                    worst = Some(channel);
                }
            }
            if let Some(channel) = worst {
                chosen |= 1 << channel;
            }
        }
        chosen
    }
}
