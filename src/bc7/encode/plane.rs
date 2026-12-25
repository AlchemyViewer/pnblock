//! The fit of one plane: the two endpoints, and an index a pixel, that
//! decode nearest a subset's pixels in the channels one set of indices
//! interpolates.
//!
//! A plane is what a fit can take apart from the rest of the block. A mode
//! of one set of indices has a plane a subset, of the colours or of the
//! colours and alpha. Modes 4 and 5 have two, the colours and the lone
//! channel, each with indices of its own. Planes share nothing, so a
//! block's error is the sum of its planes'.
//!
//! This is the scalar fit the reference encoder uses: as good as it can be
//! made without regard to time. All of it is this crate's own derivation
//! from the format's decoder (the BPTC chapter of the Khronos Data Format
//! Specification, its equation 2 and its weights) and from least squares;
//! the ordered cluster fit is known from BC1 encoders by description.
//!
//! # The error, exactly
//!
//! A pixel at index `i` decodes in each channel to
//! `((64 - w) * e0 + w * e1 + 32) >> 6`, where `w` is the index's weight
//! of 64 and `e0`, `e1` the two endpoints widened to eight bits. Given the
//! endpoints, each pixel takes the index whose sixteen, eight or four
//! values lie nearest it, alone: [`Plane::assign`] tries every one. So the
//! error is a function of the endpoints and nothing else, and every
//! comparison of two fits in this module is of that exact number.
//!
//! # The error as a quadratic
//!
//! With the indices held, and the last rounding left out, 4096 times a
//! channel's squared error is
//!
//! ```text
//! sum of ((64 - w) * e0 + w * e1 - 64 * x)^2
//!   = g * e0^2 + 2 * b * e0 * e1 + a * e1^2 - 128 * (p * e0 + q * e1) + 4096 * sum of x^2
//! ```
//!
//! with five sums over the pixels: `a` of `w^2`, `b` of `w * (64 - w)`,
//! `g` of `(64 - w)^2`, `p` of `(64 - w) * x` and `q` of `w * x`. All are
//! whole numbers, so the form is exact in integers ([`Sums::form`]). Its
//! least is where `g * e0 + b * e1 = 64 * p` and `b * e0 + a * e1 = 64 * q`:
//! the least-squares endpoints, `e0 = 64 * (a * p - b * q) / (a * g - b^2)`
//! and `e1 = 64 * (g * q - b * p) / (a * g - b^2)`. The divisor is 0 only
//! where every pixel has one index, and then any pair of endpoints that
//! meets the pixels' mean at that index will do.
//!
//! Endpoints are stored in few bits, and a P-bit is one low bit shared by
//! every channel of an endpoint. [`Plane::quantise`] takes each setting of
//! the P-bits in turn and, for each channel, the stored values under and
//! over each real endpoint: four pairs, scored by the form, which keeps
//! the term that couples the two ends. The channels are independent once
//! the indices and the P-bits are held, so the least a channel is the
//! least for all.
//!
//! # Which indices
//!
//! The pixels are sorted along the principal axis of their scatter
//! ([`Plane::sort`]). A *cut* divides the sorted run into as many groups
//! as there are indices, some of them empty, and gives each group its
//! index in order. That is every assignment of indices the order along
//! the axis allows, and it reaches what no spreading of the indices over
//! the pixels' span does: two tight clusters far apart, say, are coded
//! best by endpoints far outside both, so that each cluster has
//! neighbouring indices to itself.
//!
//! With two-bit indices a plane has few cuts (969 for sixteen pixels) and
//! every one is ranked ([`Plane::every_cut`]). With more bits there are
//! too many (245,157 for sixteen pixels and three bits), so the pixels
//! are first gathered into runs of neighbours along the axis, as few as
//! make the cuts between runs few enough, and those the runs with the
//! least spread within them ([`Plane::runs`]). Since runs are a coarse
//! account of many pixels, such a plane also ranks the cuts that spread
//! the indices evenly over the span of the pixels, drawn in or pushed out
//! at each end ([`Plane::spans`]).
//!
//! A cut's rank is the form at its least-squares endpoints, each rounded
//! to the nearest value the mode can store. The five sums come from
//! running totals of the sorted pixels, so a cut costs a few dozen
//! operations. Most cuts are nowhere near the best, and are passed over
//! on a bound that costs less still: the form's least over any endpoints
//! at all, which no rounded pair can be under
//! ([`Plane::could_rank_under`]).
//!
//! The best cuts by rank are then measured ([`Plane::fits_of`]): endpoints
//! by [`Plane::quantise`] under every setting of the P-bits, each
//! assigned its nearest indices and its error taken exactly. The best of
//! those by error go on ([`refined`]): the endpoints are solved
//! again for the indices they were given, for as long as the exact error
//! falls.
//!
//! # One value
//!
//! A plane whose pixels are all one value is solved outright
//! ([`Plane::flat`]): every pixel has one index, the channels are apart,
//! and each channel tries every stored value at one end against the two
//! at the other that interpolate nearest. A subset of one pixel is such a
//! plane, and so is each half of a two-colour block.
//!
//! # The search of the lattice
//!
//! Last, [`Plane::search`] walks the stored values themselves. From the
//! best fits so far it tries, a channel at a time, a step of one stored
//! value at either end or at both, and, every channel at once, each other
//! setting of the P-bits and the least-squares endpoints of the indices
//! as they then stand. Whatever lowers the exact error is taken, until
//! nothing does.
//!
//! # No worse than the bounding box
//!
//! One of the fits the search starts from is the plainest there is: each
//! channel's least and greatest values, cut to the bits stored, under each
//! setting of the P-bits. The result is never worse than the best start,
//! so no plane is fitted worse than that, which is what the encoder's
//! floor on quality rests on.
//!
//! # How near the best
//!
//! Where every pair of endpoints can be tried, which is a plane of one
//! channel, the tests hold the fit to it: of 400 made-up planes of each
//! of the three shapes modes 4 and 5 have, the fit is the best there is
//! in all but one or two, and within a tenth of a percent of it in sum.
//!
//! The constants below were set on eleven textures, by PSNR against
//! time: sixteen cuts measured, four refined, two starts for the search.
//! Twice as many cuts measured gained 0.03 dB for 40% more time, and one
//! start in place of two lost 0.01 dB for 10% less.
//!
//! # Exact extremes
//!
//! Where alpha's 0s and 255s are to decode exactly ([`Keep`]), a level
//! whose alpha misses a pixel's 0 or 255 costs that pixel [`BARRED`],
//! more than any error, in every exact count the fit makes: the nearest
//! indices, the search's steps and the plane of one value. So every
//! comparison of two fits keeps such pixels where either can, and the
//! fit kept keeps them all: the plainest endpoints, the least and
//! greatest values, keep them under some setting of the P-bits, and the
//! fit is never worse than those. The least-squares endpoints have
//! alpha's ends pinned to the 0 and 255 the pixels hold, so that the cuts
//! measured can keep them too.
//!
//! # Numbers
//!
//! Everything that decides between two fits is in integers. Floating point
//! orders the pixels along the axis, gathers them into runs and ranks
//! cuts, with correctly rounded operations in a fixed order (sums,
//! products, quotients; no fused multiply-add), so the bytes are the same
//! on every platform.

// No effort fits by it yet: it is reached from the measuring hooks.
#[cfg(any(feature = "unstable-measure", test))]
pub(crate) mod cluster;
#[cfg(test)]
mod tests;

use crate::bc7::block::PBits;
use crate::bc7::encode::scalar::{self, interpolate};
use crate::bptc;

// The fit under a form across the channels. No effort fits by it yet: it
// is reached from the measuring hooks.
#[cfg(any(feature = "unstable-measure", test))]
pub(crate) mod weighed;

/// The cuts kept, of those ranked, to be measured: the best by rank.
const KEPT: usize = 16;

/// What a pixel at 0 or 255 costs at a level whose alpha decodes to
/// anything else, under exact extremes: more than sixteen pixels' error in
/// every channel at any weight, and far from overflowing a sum of sixteen.
const BARRED: u64 = 1 << 44;

/// The cuts, of those measured, whose endpoints are solved again while
/// the error falls: the best by the error of their first fit.
const REFINED: usize = 4;

/// The fits the search of the lattice starts from.
const STARTS: usize = 2;

/// The most cuts ranked in full for a plane. Two-bit indices have fewer
/// for any count of pixels; three-bit indices have fewer up to five
/// pixels or runs of them, and four-bit indices up to three.
const EVERY_CUT: u64 = 1000;

/// How many times the axis is multiplied by the scatter matrix.
const TURNS: usize = 8;

/// How many times a cut's indices are assigned again and its endpoints
/// solved again, at most.
const ROUNDS: usize = 8;

/// How far the span is drawn in at an end, or pushed out where negative,
/// as a part of its length.
const INSETS: [f64; 8] = [-0.125, -0.0625, 0.0, 0.0625, 0.125, 0.1875, 0.25, 0.3125];

/// The steps the search tries on a channel's two stored values: either
/// end alone, then both.
const STEPS: [(i16, i16); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, 1),
    (-1, 1),
    (1, -1),
];

/// A value of `precision` bits as the decoder widens it to eight
/// ([`scalar::widen`]).
const fn spread(code: u16, precision: u8) -> u8 {
    scalar::widen(code as u32, precision) as u8
}

/// For a precision of 5 to 8 bits and each value of eight, the nearest
/// value a field of that precision widens to; the lower of two as near.
static NEAR: [[u8; 256]; 4] = {
    let mut all = [[0; 256]; 4];
    let mut precision = 5;
    while precision <= 8 {
        let most = (1 << precision) - 1;
        let mut value = 0;
        while value < 256 {
            // The code whose widened value is under `value` or at it is
            // the value's top bits or the code before.
            let code = value >> (8 - precision);
            let mut nearest = spread(if code == 0 { 0 } else { code - 1 }, precision);
            let mut next = code;
            while next <= code + 1 && next <= most {
                let widened = spread(next, precision);
                if widened.abs_diff(value as u8) < nearest.abs_diff(value as u8) {
                    nearest = widened;
                }
                next += 1;
            }
            all[precision as usize - 5][value as usize] = nearest;
            value += 1;
        }
        precision += 1;
    }
    all
};

/// The cuts of `pixels` sorted pixels into `levels` groups: the ways to
/// choose `levels - 1` places to cut from `pixels + 1`, with repeats.
fn cuts(pixels: usize, levels: usize) -> u64 {
    let (pixels, levels) = (pixels as u64, levels as u64);
    // The product of the first `i` terms is itself a count of ways, so
    // each division is exact.
    (1..=pixels).fold(1, |ways, i| ways * (levels - 1 + i) / i)
}

/// The nearest of 0 to 255 to `value`.
fn round(value: f64) -> usize {
    if value >= 255.0 {
        255
    } else if value > 0.0 {
        (value + 0.5) as usize
    } else {
        0
    }
}

/// A subset's pixels in the channels one set of indices interpolates, and
/// how the mode stores that plane's endpoints and indices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane {
    /// The pixels to fit, 1 to 16.
    pub(crate) n: usize,
    /// Their values, a row a pixel and a column a channel.
    pub(crate) x: [[u8; 4]; 16],
    /// The channels, 1 to 4.
    pub(crate) channels: usize,
    /// What a unit of squared error counts for in each channel.
    pub(crate) weight: [u32; 4],
    /// The bits stored of each channel of an endpoint.
    pub(crate) bits: u8,
    /// The P-bits under the plane's endpoints.
    pub(crate) p: PBits,
    /// Whether the P-bits are held at 1: they lie under a channel that is
    /// not this plane's to fit, an opaque block's alpha, which is 255 only
    /// with them set.
    pub(crate) p_one: bool,
    /// The bits of an index.
    pub(crate) index_bits: u8,
    /// What exact extremes ask of the plane: nothing, or that its pixels
    /// at an alpha of 0 or 255 decode to exactly that.
    pub(crate) keep: Keep,
}

/// What exact extremes ask of a plane: that each pixel whose alpha is 0 or
/// 255 decode to exactly that, alpha being the plane's channel `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Keep {
    /// Alpha's place among the plane's channels; 4 where nothing is kept.
    at: usize,
    /// Whether some pixel is at 0.
    low: bool,
    /// Whether some pixel is at 255.
    high: bool,
    /// Whether some pixel is at neither.
    other: bool,
}

impl Keep {
    /// Nothing kept.
    pub(crate) const NONE: Self = Self {
        at: 4,
        low: false,
        high: false,
        other: false,
    };

    /// What exact extremes ask of the first `n` pixels `x`, alpha their
    /// channel `at`: nothing where none is at 0 or 255.
    pub(crate) fn of(x: &[[u8; 4]], at: usize) -> Self {
        let (mut low, mut high, mut other) = (false, false, false);
        for x in x {
            match x[at] {
                0 => low = true,
                255 => high = true,
                _ => other = true,
            }
        }
        if low || high {
            Self {
                at,
                low,
                high,
                other,
            }
        } else {
            Self::NONE
        }
    }
}

/// A plane's two endpoints as the block stores them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ends {
    /// Each end's stored value in each channel.
    pub(crate) stored: [[u8; 4]; 2],
    /// Each end's P-bit; 0 in a mode without them.
    pub(crate) p: [u8; 2],
}

/// A plane as fitted.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Fit {
    /// The endpoints.
    pub(crate) ends: Ends,
    /// Each pixel's index, in the order of [`Plane::x`].
    pub(crate) indices: [u8; 16],
    /// The squared error of the pixels as the endpoints and the indices
    /// decode, each channel's by its weight.
    pub(crate) error: u64,
}

/// The five sums a channel's error is a quadratic in, for some indices:
/// see the module's account of them.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    /// Of `w^2`.
    a: i64,
    /// Of `w * (64 - w)`.
    b: i64,
    /// Of `(64 - w)^2`.
    g: i64,
    /// Of `(64 - w) * x`, a channel each.
    p: [i64; 4],
    /// Of `w * x`, a channel each.
    q: [i64; 4],
}

impl Sums {
    /// Counts `count` more pixels at the weight `w` whose values sum to
    /// `sum` in each channel.
    fn add(&mut self, w: i64, count: i64, sum: &[i64; 4]) {
        self.a += count * w * w;
        self.b += count * w * (64 - w);
        self.g += count * (64 - w) * (64 - w);
        for ((p, q), sum) in self.p.iter_mut().zip(&mut self.q).zip(sum) {
            *p += (64 - w) * sum;
            *q += w * sum;
        }
    }

    /// Counts the sorted pixels `from` to `to` at the weight `w`, with
    /// `prefix` the running totals of the pixels' values.
    fn add_run(&mut self, w: i64, from: usize, to: usize, prefix: &[[i64; 4]; 17]) {
        if from == to {
            return;
        }
        let sum = core::array::from_fn(|channel| prefix[to][channel] - prefix[from][channel]);
        self.add(w, (to - from) as i64, &sum);
    }

    /// 4096 times the squared error of `channel` with the endpoints `e0`
    /// and `e1`, less what does not depend on them.
    fn form(&self, channel: usize, e0: i64, e1: i64) -> i64 {
        self.g * e0 * e0 + 2 * self.b * e0 * e1 + self.a * e1 * e1
            - 128 * (self.p[channel] * e0 + self.q[channel] * e1)
    }
}

/// A way of cutting the sorted pixels into a group an index, and its rank:
/// the less the better.
#[derive(Clone, Copy, Debug)]
struct Cut {
    rank: i64,
    /// For each index but the last, how many pixels have that index or a
    /// lower one.
    ends: [u8; 15],
}

/// The best cuts offered so far, the best first.
#[derive(Debug)]
struct Top {
    kept: [Cut; KEPT],
    count: usize,
}

impl Top {
    fn new() -> Self {
        let none = Cut {
            rank: i64::MAX,
            ends: [0; 15],
        };
        Self {
            kept: [none; KEPT],
            count: 0,
        }
    }

    /// The rank a cut has to be under to be kept: the worst kept, once as
    /// many are kept as can be.
    fn bar(&self) -> i64 {
        if self.count == KEPT {
            self.kept[KEPT - 1].rank
        } else {
            i64::MAX
        }
    }

    /// Keeps the cut `ends` if it is among the best so far and not already
    /// kept.
    fn offer(&mut self, rank: i64, ends: &[u8; 15]) {
        if self.count == KEPT && rank >= self.kept[KEPT - 1].rank {
            return;
        }
        if self.kept[..self.count].iter().any(|cut| cut.ends == *ends) {
            return;
        }
        // After those as good, so the first offered of two stays first.
        let mut at = self.count.min(KEPT - 1);
        while at > 0 && self.kept[at - 1].rank > rank {
            self.kept[at] = self.kept[at - 1];
            at -= 1;
        }
        self.kept[at] = Cut { rank, ends: *ends };
        self.count = (self.count + 1).min(KEPT);
    }
}

/// For each end, the two stored values each channel is offered.
type Pairs = [[[u8; 2]; 4]; 2];

/// The best `N` fits offered so far, the best first.
#[derive(Debug)]
struct Pool<const N: usize> {
    fits: [Fit; N],
    count: usize,
}

impl<const N: usize> Pool<N> {
    fn new() -> Self {
        Self {
            fits: [Fit::default(); N],
            count: 0,
        }
    }

    /// Keeps `fit` if it is among the best so far and its endpoints are
    /// not already kept.
    fn offer(&mut self, fit: Fit) {
        if self.count == N && fit.error >= self.fits[N - 1].error {
            return;
        }
        if self.fits[..self.count]
            .iter()
            .any(|kept| kept.ends == fit.ends)
        {
            return;
        }
        let mut at = self.count.min(N - 1);
        while at > 0 && self.fits[at - 1].error > fit.error {
            self.fits[at] = self.fits[at - 1];
            at -= 1;
        }
        self.fits[at] = fit;
        self.count = (self.count + 1).min(N);
    }

    /// The fits kept, the best first.
    fn kept(&self) -> &[Fit] {
        &self.fits[..self.count]
    }
}

impl Plane {
    /// The values an index can take.
    fn levels(&self) -> usize {
        1 << self.index_bits
    }

    /// The greatest value an endpoint's channel stores.
    fn most(&self) -> u8 {
        ((1u16 << self.bits) - 1) as u8
    }

    /// The stored value `stored`, over the P-bit `p` where the mode has
    /// P-bits, as the decoder widens it to eight bits.
    fn widen(&self, stored: u8, p: u8) -> u8 {
        if self.p == PBits::None {
            spread(u16::from(stored), self.bits)
        } else {
            spread(u16::from(stored) << 1 | u16::from(p), self.bits + 1)
        }
    }

    /// The settings the two ends' P-bits can take.
    pub(crate) fn settings(&self) -> &'static [[u8; 2]] {
        match self.p {
            PBits::None => &[[0, 0]],
            _ if self.p_one => &[[1, 1]],
            PBits::Endpoint => &[[0, 0], [0, 1], [1, 0], [1, 1]],
            PBits::Subset => &[[0, 0], [1, 1]],
        }
    }

    /// What each index decodes to in a channel whose endpoints widen to
    /// `low` and `high`.
    fn column(&self, low: u8, high: u8) -> [u8; 16] {
        let mut column = [0; 16];
        for (value, &w) in column.iter_mut().zip(bptc::weights(self.index_bits)) {
            let w = u32::from(w);
            *value = interpolate(u32::from(low), u32::from(high), w) as u8;
        }
        column
    }

    /// What each index decodes to in `channel` with the endpoints `ends`.
    fn column_of(&self, ends: &Ends, channel: usize) -> [u8; 16] {
        self.column(
            self.widen(ends.stored[0][channel], ends.p[0]),
            self.widen(ends.stored[1][channel], ends.p[1]),
        )
    }

    /// What a pixel whose `channel` is `x` costs where it decodes to
    /// `value`, its squared error by `weight`: [`BARRED`] where the channel
    /// is alpha kept and `x` an extreme it misses.
    fn cost(&self, channel: usize, x: u8, value: u8, weight: u64) -> u64 {
        if channel == self.keep.at && (x == 0 || x == 255) && value != x {
            return BARRED;
        }
        let difference = u64::from(value.abs_diff(x));
        weight * difference * difference
    }

    /// Sets `part`, for each pixel and each index, to the weighted squared
    /// error of `channel` where the indices decode to `column`.
    fn part(&self, channel: usize, column: &[u8; 16], part: &mut [[u64; 16]; 16]) {
        let weight = u64::from(self.weight[channel]);
        for (errors, x) in part.iter_mut().zip(&self.x[..self.n]) {
            for (error, &value) in errors.iter_mut().zip(&column[..self.levels()]) {
                *error = self.cost(channel, x[channel], value, weight);
            }
        }
    }

    /// The fit with the endpoints `ends`: each pixel at the index that
    /// decodes nearest it, the lowest of those as near.
    pub(crate) fn assign(&self, ends: &Ends) -> Fit {
        // What each index decodes to, a row an index and a column a
        // channel.
        let mut palette = [[0; 4]; 16];
        for channel in 0..self.channels {
            let column = self.column_of(ends, channel);
            for (entry, value) in palette.iter_mut().zip(column) {
                entry[channel] = value;
            }
        }
        let mut fit = Fit {
            ends: *ends,
            indices: [0; 16],
            error: 0,
        };
        for (index, x) in fit.indices.iter_mut().zip(&self.x[..self.n]) {
            let mut least = u64::MAX;
            for (level, entry) in palette[..self.levels()].iter().enumerate() {
                let mut error = 0;
                let channels = entry.iter().zip(x).zip(self.weight);
                for (channel, ((&value, &x), weight)) in channels.take(self.channels).enumerate() {
                    error += self.cost(channel, x, value, u64::from(weight));
                }
                if error < least {
                    least = error;
                    *index = level as u8;
                }
            }
            fit.error += least;
        }
        fit
    }

    /// The five sums for the indices `indices`.
    fn sums(&self, indices: &[u8; 16]) -> Sums {
        let weights = bptc::weights(self.index_bits);
        let mut sums = Sums::default();
        for (x, &index) in self.x[..self.n].iter().zip(indices) {
            let w = i64::from(weights[usize::from(index)]);
            sums.add(w, 1, &x.map(i64::from));
        }
        sums
    }

    /// The least-squares endpoints for `sums`, each end's in each channel,
    /// rounded down and held within 0 to 255.
    fn targets(&self, sums: &Sums) -> [[i64; 4]; 2] {
        let divisor = sums.a * sums.g - sums.b * sums.b;
        let mut targets = [[0; 4]; 2];
        for channel in 0..self.channels {
            let (p, q) = (sums.p[channel], sums.q[channel]);
            let [low, high] = if divisor == 0 {
                // One index for every pixel: their mean, which is the sum
                // of the pixels over their count, each times 64.
                let mean = (p + q).div_euclid((sums.a + 2 * sums.b + sums.g) / 64);
                [mean, mean]
            } else {
                [
                    (64 * (sums.a * p - sums.b * q)).div_euclid(divisor),
                    (64 * (sums.g * q - sums.b * p)).div_euclid(divisor),
                ]
            };
            targets[0][channel] = low.clamp(0, 255);
            targets[1][channel] = high.clamp(0, 255);
        }
        targets
    }

    /// The greatest stored value that widens, over the P-bit `p`, to
    /// `target` or less; 0 where none does.
    fn under(&self, target: i64, p: u8) -> u8 {
        let mut stored = (target >> (8 - self.bits)) as u8;
        while stored > 0 && i64::from(self.widen(stored, p)) > target {
            stored -= 1;
        }
        while stored < self.most() && i64::from(self.widen(stored + 1, p)) <= target {
            stored += 1;
        }
        stored
    }

    /// The stored values under and over each of `targets`, under the P-bits
    /// `p`.
    fn around(&self, targets: &[[i64; 4]; 2], p: [u8; 2]) -> Pairs {
        let mut pairs = [[[0; 2]; 4]; 2];
        for (end, pairs) in pairs.iter_mut().enumerate() {
            for (pair, &target) in pairs.iter_mut().zip(&targets[end][..self.channels]) {
                let under = self.under(target, p[end]);
                *pair = [under, under + u8::from(under < self.most())];
            }
        }
        pairs
    }

    /// The stored values of `ends` once its P-bits are changed to `p`: over a
    /// changed bit each stays or moves one, whichever keeps the widened value
    /// within one step of where it was.
    fn beside(&self, ends: &Ends, p: [u8; 2]) -> Pairs {
        let mut pairs = [[[0; 2]; 4]; 2];
        for (end, pairs) in pairs.iter_mut().enumerate() {
            for (pair, &stored) in pairs.iter_mut().zip(&ends.stored[end][..self.channels]) {
                // A bit set lifts the value, so the other neighbour is the
                // stored value below; a bit cleared lowers it.
                let other = if p[end] == ends.p[end] {
                    stored
                } else if p[end] == 1 {
                    stored.saturating_sub(1)
                } else {
                    stored + u8::from(stored < self.most())
                };
                *pair = [stored, other];
            }
        }
        pairs
    }

    /// Of the stored values `pairs` offers, the pair at which each channel's
    /// form of `sums` is least under the P-bits `p`.
    fn choose(&self, sums: &Sums, pairs: &Pairs, p: [u8; 2]) -> Ends {
        let mut ends = Ends {
            stored: [[0; 4]; 2],
            p,
        };
        for channel in 0..self.channels {
            let mut least = i64::MAX;
            for low in pairs[0][channel] {
                for high in pairs[1][channel] {
                    let e0 = i64::from(self.widen(low, p[0]));
                    let e1 = i64::from(self.widen(high, p[1]));
                    let form = sums.form(channel, e0, e1);
                    if form < least {
                        least = form;
                        ends.stored[0][channel] = low;
                        ends.stored[1][channel] = high;
                    }
                }
            }
        }
        ends
    }

    /// The endpoints nearest `targets` under the P-bits `p`: in each
    /// channel, of the stored values under and over each target, the pair
    /// at which the form of `sums` is least.
    fn quantise(&self, sums: &Sums, targets: &[[i64; 4]; 2], p: [u8; 2]) -> Ends {
        let mut ends = self.choose(sums, &self.around(targets, p), p);
        self.pin(&mut ends, targets);
        ends
    }

    /// Alpha's ends in `ends` pinned to the extremes the pixels keep: the
    /// end whose target in `targets` is the higher to 255 where some pixel
    /// is at 255, the other to 0 where some is at 0, and both to the one
    /// value where every pixel is at it. An end whose P-bit cannot reach
    /// its value is pinned all the same, and keeps nothing.
    fn pin(&self, ends: &mut Ends, targets: &[[i64; 4]; 2]) {
        let keep = &self.keep;
        let at = keep.at;
        if at >= self.channels {
            return;
        }
        let up = usize::from(targets[1][at] >= targets[0][at]);
        let mut wanted = [None; 2];
        match (keep.low, keep.high, keep.other) {
            (true, false, false) => wanted = [Some(0); 2],
            (false, true, false) => wanted = [Some(255); 2],
            _ => {
                if keep.high {
                    wanted[up] = Some(255);
                }
                if keep.low {
                    wanted[1 - up] = Some(0);
                }
            }
        }
        for (end, wanted) in wanted.into_iter().enumerate() {
            if let Some(value) = wanted {
                ends.stored[end][at] = if value == 255 { self.most() } else { 0 };
            }
        }
    }

    /// `ends` with its P-bits changed to `p`, each stored value staying or
    /// moving one ([`Plane::beside`]) by the form of `sums`.
    fn turn(&self, ends: &Ends, p: [u8; 2], sums: &Sums) -> Ends {
        self.choose(sums, &self.beside(ends, p), p)
    }

    /// The plainest endpoints there are, under the P-bits `p`: each
    /// channel's least value and its greatest, cut to the bits stored.
    fn bounds(&self, p: [u8; 2]) -> Ends {
        let mut ends = Ends {
            stored: [[0; 4]; 2],
            p,
        };
        for channel in 0..self.channels {
            let values = self.x[..self.n].iter().map(|x| x[channel]);
            let least = values.clone().min().unwrap_or(0);
            let most = values.max().unwrap_or(0);
            ends.stored[0][channel] = least >> (8 - self.bits);
            ends.stored[1][channel] = most >> (8 - self.bits);
        }
        ends
    }

    /// The best endpoints there are for a plane whose pixels are all one
    /// value in every channel; nothing where they are not.
    ///
    /// With one value to reach, every pixel has the same index, and the
    /// channels are apart once that index and the P-bits are held. So for
    /// each setting of the P-bits and each index of the lower half (the
    /// upper half is the lower with the ends changed over), each channel
    /// tries every stored value at one end with, at the other, the two
    /// that interpolate nearest the pixel's from under and from over.
    fn flat(&self) -> Option<Fit> {
        let first = self.x[0];
        if self.x[1..self.n]
            .iter()
            .any(|x| x[..self.channels] != first[..self.channels])
        {
            return None;
        }
        let weights = bptc::weights(self.index_bits);
        let mut best: Option<(u64, Ends)> = None;
        for &p in self.settings() {
            for &w in &weights[..weights.len() / 2] {
                let w = i64::from(w);
                let mut ends = Ends {
                    stored: [[0; 4]; 2],
                    p,
                };
                let mut total = 0;
                for channel in 0..self.channels {
                    let x = i64::from(first[channel]);
                    // A channel that counts for nothing still takes the
                    // endpoints nearest its value: that costs the others
                    // nothing.
                    let weight = u64::from(self.weight[channel]);
                    let mut least = u64::MAX;
                    for low in 0..=self.most() {
                        let e0 = i64::from(self.widen(low, p[0]));
                        // The other end that would land on the value, were
                        // it any number.
                        let high = if w == 0 {
                            low
                        } else {
                            let ideal = (64 * x - (64 - w) * e0).div_euclid(w);
                            self.under(ideal.clamp(0, 255), p[1])
                        };
                        for high in [high, high + u8::from(high < self.most())] {
                            let e1 = i64::from(self.widen(high, p[1]));
                            let decoded = interpolate(e0, e1, w);
                            let error = if channel == self.keep.at
                                && (x == 0 || x == 255)
                                && decoded != x
                            {
                                BARRED
                            } else {
                                weight.max(1) * (decoded - x).pow(2) as u64
                            };
                            if error < least {
                                least = error;
                                ends.stored[0][channel] = low;
                                ends.stored[1][channel] = high;
                            }
                        }
                        if least == 0 {
                            break;
                        }
                    }
                    total += if weight == 0 { 0 } else { least };
                }
                if best.is_none_or(|(least, _)| total < least) {
                    best = Some((total, ends));
                }
                if total == 0 {
                    return best.map(|(_, ends)| self.assign(&ends));
                }
            }
        }
        best.map(|(_, ends)| self.assign(&ends))
    }

    /// Sorts the pixels along the principal axis of their scatter.
    ///
    /// Gives where each sorted pixel was, and each one's place along the
    /// axis. The axis is found by multiplying a vector by the scatter
    /// matrix a fixed number of times, from the column of the channel that
    /// varies most. A channel's weight scales its part of both.
    fn sort(&mut self) -> ([u8; 16], [f64; 16]) {
        let n = self.n as i64;
        let mut sum = [0i64; 4];
        let mut products = [[0i64; 4]; 4];
        for x in &self.x[..self.n] {
            for c in 0..self.channels {
                sum[c] += i64::from(x[c]);
                for d in 0..self.channels {
                    products[c][d] += i64::from(x[c]) * i64::from(x[d]);
                }
            }
        }
        // The sums of products about the mean, times the count.
        let mut scatter = [[0f64; 4]; 4];
        for c in 0..self.channels {
            for d in 0..self.channels {
                scatter[c][d] = (n * products[c][d] - sum[c] * sum[d]) as f64;
            }
        }
        let weight = self.weight.map(f64::from);
        let mut first = 0;
        for c in 1..self.channels {
            if weight[c] * scatter[c][c] > weight[first] * scatter[first][first] {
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
            let scaled = axis.map(|v| v / scale);
            for (c, value) in axis.iter_mut().enumerate() {
                *value = 0.0;
                for d in 0..self.channels {
                    *value += scatter[c][d] * (weight[d] * scaled[d]);
                }
            }
        }
        let scale = greatest(&axis);
        if scale != 0.0 {
            axis = axis.map(|v| v / scale);
        }

        let mut along = [0f64; 16];
        for (along, x) in along.iter_mut().zip(&self.x[..self.n]) {
            for c in 0..self.channels {
                *along += weight[c] * axis[c] * (n * i64::from(x[c]) - sum[c]) as f64;
            }
        }
        let order = self.order_of(&along);
        let (x, unsorted) = (self.x, along);
        for (at, &pixel) in order[..self.n].iter().enumerate() {
            self.x[at] = x[usize::from(pixel)];
            along[at] = unsorted[usize::from(pixel)];
        }
        (order, along)
    }

    /// The pixels in the order of their places `along`, those at one place in
    /// the order they are in.
    fn order_of(&self, along: &[f64; 16]) -> [u8; 16] {
        // By insertion, which keeps the order of pixels at one place.
        let mut order: [u8; 16] = core::array::from_fn(|pixel| pixel as u8);
        for pixel in 1..self.n {
            let mut at = pixel;
            while at > 0 && along[usize::from(order[at - 1])] > along[usize::from(order[at])] {
                order.swap(at - 1, at);
                at -= 1;
            }
        }
        order
    }

    /// The running totals of the pixels' values: entry `i` is the sum of
    /// the first `i` pixels in each channel.
    fn prefix(&self) -> [[i64; 4]; 17] {
        let mut prefix = [[0; 4]; 17];
        for pixel in 0..self.n {
            for channel in 0..4 {
                prefix[pixel + 1][channel] =
                    prefix[pixel][channel] + i64::from(self.x[pixel][channel]);
            }
        }
        prefix
    }

    /// The rank of the indices `sums` are of: the form at their
    /// least-squares endpoints, each rounded to the nearest value the mode
    /// can store with any P-bit.
    fn rank(&self, sums: &Sums) -> i64 {
        let precision = self.bits + u8::from(self.p != PBits::None);
        let near = &NEAR[usize::from(precision) - 5];
        let divisor = sums.a * sums.g - sums.b * sums.b;
        let whole = (sums.a + 2 * sums.b + sums.g) / 64;
        let scale = 64.0 / divisor as f64;
        let mut rank = 0;
        for channel in 0..self.channels {
            let (p, q) = (sums.p[channel], sums.q[channel]);
            let [low, high] = if divisor == 0 {
                let mean = ((2 * (p + q) + whole) / (2 * whole)) as usize;
                [mean.min(255); 2]
            } else {
                [
                    round((sums.a * p - sums.b * q) as f64 * scale),
                    round((sums.g * q - sums.b * p) as f64 * scale),
                ]
            };
            let form = sums.form(channel, i64::from(near[low]), i64::from(near[high]));
            rank += i64::from(self.weight[channel]) * form;
        }
        rank
    }

    /// Whether the indices `sums` are of could rank under `bar`: whether
    /// the form is under it at its least-squares endpoints as they are,
    /// any numbers at all, where no rounded pair can be lower.
    ///
    /// The least of a channel's form is `-4096 * (p * (a * p - b * q) + q *
    /// (g * q - b * p))` over the divisor, so the comparison is of whole
    /// numbers and exact.
    fn could_rank_under(&self, sums: &Sums, bar: i64) -> bool {
        let divisor = sums.a * sums.g - sums.b * sums.b;
        if bar == i64::MAX || divisor == 0 {
            return true;
        }
        let mut least = 0i128;
        for channel in 0..self.channels {
            let (p, q) = (sums.p[channel], sums.q[channel]);
            let part = p * (sums.a * p - sums.b * q) + q * (sums.g * q - sums.b * p);
            least += i128::from(self.weight[channel]) * i128::from(part);
        }
        -4096 * least < i128::from(bar) * i128::from(divisor)
    }

    /// Divides the sorted pixels into runs, few enough that every cut
    /// between runs can be ranked: gives where each run ends, the first
    /// entry 0, and how many runs there are.
    ///
    /// Where the pixels are few enough each is a run of its own. Where
    /// they are not, the runs are those whose pixels lie nearest together
    /// along the axis: of every way to divide the pixels' places `along`
    /// into that many runs, the one with the least sum of squares about
    /// the runs' means, found by trying each place the last run can begin
    /// for each count of runs and each end.
    fn runs(&self, along: &[f64; 16]) -> ([u8; 17], usize) {
        let n = self.n;
        let mut count = n;
        while cuts(count, self.levels()) > EVERY_CUT {
            count -= 1;
        }
        let mut stops = [0; 17];
        if count == n {
            for (at, stop) in stops.iter_mut().enumerate().take(n + 1) {
                *stop = at as u8;
            }
            return (stops, n);
        }
        // The running sums of the places and of their squares, from the
        // least place, which keeps the squares small.
        let mut sum = [0f64; 17];
        let mut squares = [0f64; 17];
        for pixel in 0..n {
            let place = along[pixel] - along[0];
            sum[pixel + 1] = sum[pixel] + place;
            squares[pixel + 1] = squares[pixel] + place * place;
        }
        let spread = |from: usize, to: usize| {
            let within = sum[to] - sum[from];
            (squares[to] - squares[from]) - within * within / (to - from) as f64
        };
        // `least[runs][to]` is the least spread of the first `to` pixels in
        // `runs` runs, and `began[runs][to]` where the last of them begins.
        let mut least = [[f64::INFINITY; 17]; 17];
        let mut began = [[0u8; 17]; 17];
        least[0][0] = 0.0;
        for runs in 1..=count {
            for to in runs..=n {
                for from in runs - 1..to {
                    let total = least[runs - 1][from] + spread(from, to);
                    if total < least[runs][to] {
                        least[runs][to] = total;
                        began[runs][to] = from as u8;
                    }
                }
            }
        }
        let mut to = n;
        for runs in (1..=count).rev() {
            stops[runs] = to as u8;
            to = usize::from(began[runs][to]);
        }
        (stops, count)
    }

    /// Gives `offer` every cut between runs of the sorted pixels, which end at
    /// `stops`, and its sums: the runs from `from` on take the indices from
    /// `level` up, the runs before being at lower indices with the sums
    /// `sums`. `add` counts more sorted pixels, from one to another, at a
    /// weight.
    fn every_cut<T: Copy>(
        &self,
        stops: &[u8],
        (level, from): (usize, usize),
        sums: &T,
        cut: &mut [u8; 15],
        add: &impl Fn(&mut T, i64, usize, usize),
        offer: &mut impl FnMut(&T, &[u8; 15]),
    ) {
        let weights = bptc::weights(self.index_bits);
        let w = i64::from(weights[level]);
        let first = usize::from(stops[from]);
        if level + 1 == weights.len() {
            let mut sums = *sums;
            add(&mut sums, w, first, self.n);
            offer(&sums, cut);
            return;
        }
        for to in from..stops.len() {
            let mut sums = *sums;
            add(&mut sums, w, first, usize::from(stops[to]));
            cut[level] = stops[to];
            self.every_cut(stops, (level + 1, to), &sums, cut, add, offer);
        }
    }

    /// Ranks every cut between runs of the sorted pixels, which end at
    /// `stops`, and offers each to `top`.
    fn rank_cuts(&self, prefix: &[[i64; 4]; 17], stops: &[u8], top: &mut Top) {
        self.every_cut(
            stops,
            (0, 0),
            &Sums::default(),
            &mut [0; 15],
            &|sums, w, from, to| sums.add_run(w, from, to, prefix),
            // Most cuts are nowhere near the best, which a few products
            // show without the rounding a rank takes.
            &mut |sums, cut| {
                if self.could_rank_under(sums, top.bar()) {
                    top.offer(self.rank(sums), cut);
                }
            },
        );
    }

    /// Gives `offer` the cuts that spread the indices evenly along the axis,
    /// over the span of the pixels' places `along` and over spans drawn in or
    /// pushed out at each end, and their sums, which `add` counts from
    /// nothing.
    fn spans<T: Copy + Default>(
        &self,
        along: &[f64; 16],
        add: &impl Fn(&mut T, i64, usize, usize),
        offer: &mut impl FnMut(&T, &[u8; 15]),
    ) {
        let weights = bptc::weights(self.index_bits);
        let last = weights.len() - 1;
        let (least, most) = (along[0], along[self.n - 1]);
        let span = most - least;
        let mut whole = |cut: &[u8; 15]| {
            let mut sums = T::default();
            let mut from = 0;
            for (level, &w) in weights.iter().enumerate() {
                let to = if level == last {
                    self.n
                } else {
                    usize::from(cut[level])
                };
                add(&mut sums, i64::from(w), from, to);
                from = to;
            }
            offer(&sums, cut);
        };
        let mut cut = [0; 15];
        if span <= 0.0 {
            // One place for every pixel: one index for all.
            cut[..last].fill(self.n as u8);
            whole(&cut);
            return;
        }
        for low in INSETS {
            for high in INSETS {
                let (low, high) = (least + low * span, most - high * span);
                let mut pixel = 0;
                for level in 0..last {
                    // A pixel takes the nearer of two neighbouring
                    // indices: those under the middle of the two, the
                    // lower.
                    let between = f64::from(weights[level]) + f64::from(weights[level + 1]);
                    let middle = low + (high - low) * between / 128.0;
                    while pixel < self.n && along[pixel] < middle {
                        pixel += 1;
                    }
                    cut[level] = pixel as u8;
                }
                whole(&cut);
            }
        }
    }

    /// The best of the fits `fit` gives, one for each setting of the P-bits.
    fn best_setting(&self, fit: impl Fn([u8; 2]) -> Fit) -> Fit {
        let mut best: Option<Fit> = None;
        for &p in self.settings() {
            let fit = fit(p);
            if best.is_none_or(|best| fit.error < best.error) {
                best = Some(fit);
            }
        }
        best.unwrap_or_default()
    }

    /// The best fit whose endpoints are the least-squares ones of
    /// `indices`, quantised under each setting of the P-bits.
    pub(crate) fn solve(&self, indices: &[u8; 16]) -> Fit {
        let sums = self.sums(indices);
        let targets = self.targets(&sums);
        self.best_setting(|p| self.assign(&self.quantise(&sums, &targets, p)))
    }

    /// The sorted pixels' indices by the cut `cut`.
    fn indices_of(&self, cut: &[u8; 15]) -> [u8; 16] {
        let last = self.levels() - 1;
        let mut indices = [0; 16];
        for (pixel, index) in indices[..self.n].iter_mut().enumerate() {
            *index = cut[..last]
                .iter()
                .filter(|&&end| usize::from(end) <= pixel)
                .count() as u8;
        }
        indices
    }

    /// Offers `pool` the best of the cuts `top` kept, fitted in full: the
    /// endpoints of each solved by `solve` for its indices, and the best of
    /// those [refined](refined).
    fn fits_of(&self, top: &Top, pool: &mut Pool<STARTS>, solve: impl Fn(&[u8; 16]) -> Fit) {
        let mut firsts = Pool::<REFINED>::new();
        for cut in &top.kept[..top.count] {
            firsts.offer(solve(&self.indices_of(&cut.ends)));
        }
        for &fit in firsts.kept() {
            pool.offer(refined(fit, &solve));
        }
    }

    /// The best fit `search` finds from those `pool` keeps, with its indices
    /// in the order the pixels were in before they were sorted to `order`.
    fn searched(&self, pool: &Pool<STARTS>, order: &[u8; 16], search: impl Fn(Fit) -> Fit) -> Fit {
        let mut best = search(pool.fits[0]);
        for &start in &pool.kept()[1..] {
            if best.error == 0 {
                break;
            }
            let fit = search(start);
            if fit.error < best.error {
                best = fit;
            }
        }
        let mut indices = [0; 16];
        for (at, &pixel) in order[..self.n].iter().enumerate() {
            indices[usize::from(pixel)] = best.indices[at];
        }
        Fit { indices, ..best }
    }

    /// Walks the stored values from `start` to a fit no single step
    /// betters: see the module's account of the steps.
    fn search(&self, start: Fit) -> Fit {
        if start.error == 0 {
            return start;
        }
        let levels = self.levels();
        let most = i16::from(self.most());
        let mut ends = start.ends;
        let mut error = start.error;
        // Each channel's part of each pixel's error at each index.
        let mut parts = [[[0u64; 16]; 16]; 4];
        for (channel, part) in parts.iter_mut().enumerate().take(self.channels) {
            self.part(channel, &self.column_of(&ends, channel), part);
        }
        loop {
            let mut improved = false;
            for channel in 0..self.channels {
                if self.weight[channel] == 0 {
                    continue;
                }
                let mut others = [[0u64; 16]; 16];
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
                'steps: loop {
                    for (down, up) in STEPS {
                        let low = i16::from(ends.stored[0][channel]) + down;
                        let high = i16::from(ends.stored[1][channel]) + up;
                        if low < 0 || low > most || high < 0 || high > most {
                            continue;
                        }
                        let column = self.column(
                            self.widen(low as u8, ends.p[0]),
                            self.widen(high as u8, ends.p[1]),
                        );
                        let weight = u64::from(self.weight[channel]);
                        let mut total = 0u64;
                        for (others, x) in others.iter().zip(&self.x[..self.n]) {
                            let mut least = u64::MAX;
                            for (other, &value) in others.iter().zip(&column[..levels]) {
                                least = least
                                    .min(other + self.cost(channel, x[channel], value, weight));
                            }
                            total += least;
                            if total >= error {
                                break;
                            }
                        }
                        if total < error {
                            ends.stored[0][channel] = low as u8;
                            ends.stored[1][channel] = high as u8;
                            self.part(channel, &column, &mut parts[channel]);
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
            // Every channel at once: the endpoints solved again for the
            // indices as they stand, and the endpoints as they stand
            // under other P-bits.
            let sums = self.sums(&self.assign(&ends).indices);
            let targets = self.targets(&sums);
            'settings: for &p in self.settings() {
                let moves = [
                    self.quantise(&sums, &targets, p),
                    self.turn(&ends, p, &sums),
                ];
                for moved in moves {
                    if moved == ends {
                        continue;
                    }
                    let fit = self.assign(&moved);
                    if fit.error < error {
                        ends = moved;
                        error = fit.error;
                        for (channel, part) in parts.iter_mut().enumerate().take(self.channels) {
                            self.part(channel, &self.column_of(&ends, channel), part);
                        }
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
        debug_assert_eq!(fit.error, error, "the search's sums against the fit's");
        fit
    }

    /// The index that decodes nearest `values` with the endpoints `ends`.
    pub(crate) fn nearest(&self, ends: &Ends, values: [u8; 4]) -> u8 {
        let mut one = *self;
        one.n = 1;
        one.x[0] = values;
        one.keep = Keep::NONE;
        one.assign(ends).indices[0]
    }

    /// Fits the plane: see the module's account of how.
    pub(crate) fn fit(&self) -> Fit {
        let mut sorted = *self;
        let (order, along) = sorted.sort();
        let mut pool = Pool::<STARTS>::new();
        for &p in sorted.settings() {
            pool.offer(sorted.assign(&sorted.bounds(p)));
        }
        if let Some(flat) = sorted.flat() {
            pool.offer(flat);
        } else if pool.fits[0].error != 0 {
            let prefix = sorted.prefix();
            let solve = |indices: &[u8; 16]| sorted.solve(indices);
            let (stops, runs) = sorted.runs(&along);
            let mut top = Top::new();
            sorted.rank_cuts(&prefix, &stops[..=runs], &mut top);
            sorted.fits_of(&top, &mut pool, solve);
            if runs < sorted.n {
                // Runs are a coarse account of many pixels: the cuts that
                // spread the indices over them are ranked apart, so that
                // neither kind crowds the other out.
                let mut top = Top::new();
                let add = |sums: &mut Sums, w: i64, from: usize, to: usize| {
                    sums.add_run(w, from, to, &prefix);
                };
                sorted.spans(&along, &add, &mut |sums, cut| {
                    top.offer(sorted.rank(sums), cut);
                });
                sorted.fits_of(&top, &mut pool, solve);
            }
        }
        sorted.searched(&pool, &order, |start| sorted.search(start))
    }
}

/// Solves the endpoints again by `solve` for `fit`'s indices, and again for
/// the indices that gives, while the error falls.
fn refined(fit: Fit, solve: impl Fn(&[u8; 16]) -> Fit) -> Fit {
    let mut best = fit;
    for _ in 1..ROUNDS {
        let next = solve(&best.indices);
        if next.error >= best.error {
            break;
        }
        best = next;
    }
    best
}
