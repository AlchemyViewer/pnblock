//! The error model: what a subset will cost in a mode, from its
//! [`Moments`] and the mode's constants, without going back to a pixel.
//!
//! This is the crate's plan's own derivation from three textbook facts,
//! and then a correction of it by measurement. For a subset of `n` pixels
//! with scatter matrix `S` (the sums of products about the mean, each
//! channel scaled by the root of its weight) and largest eigenvalue `l1`,
//! coded with `K` index levels and endpoints a step of `q` code values
//! apart, the plan has
//!
//! ```text
//! line   = trace(S) - l1          what no line through the mean reaches
//! index  = l1 / (K - 1)^2         pixels spread evenly over a span L have
//!                                 l1 = n * L^2 / 12, and rounding them to
//!                                 K levels costs n * L^2 / (12 * (K - 1)^2)
//! ends   = n * q^2 / 18           each endpoint off by a uniform error of
//!          a channel              variance q^2 / 12; a pixel at weight w
//!                                 sees (1 - w)^2 + w^2 of it, 2/3 on average
//! ```
//!
//! # What measurement kept, and what it changed
//!
//! `line` holds as it stands. Fitted to the error [the fit](super::quick)
//! leaves on forty textures of a viewer's cache, its factor came out
//! between 0.99 and 1.03 in both modes built so far.
//!
//! `index` and `ends` do not hold as two terms with a constant each. Both
//! are costs a pixel that depend on the subset's *spread*, `l1 / n`, the
//! variance of its pixels along their axis, and on nothing else of the
//! subset. So they are one function of the spread, and the measured one
//! is not the plan's straight line:
//!
//! - Where the spread is small the index levels lie closer together than
//!   code values, and a pixel can reach its own value whatever the
//!   endpoints' step. The cost is a fraction of `ends`.
//! - Where it is large, a subset's pixels are seldom spread evenly: they
//!   gather at two ends, which few levels serve well. The cost grows more
//!   slowly than `index`, in mode 1 at about a third of it.
//!
//! So each kind of plane has a [`Curve`]: the factor of its `line`, and
//! its cost a pixel at each of a row of spreads, found by least squares
//! against the fit's measured error ([`Tuning::model`]). The plan's own
//! two terms are the curve to begin from ([`Curve::planned`]).
//!
//! # The largest eigenvalue
//!
//! [`principal`] finds it, and the axis that goes with it, by multiplying
//! a vector by the matrix a fixed number of times, from the column of the
//! channel whose row is greatest in sum. The matrix is first divided by
//! its trace, so that nothing grows. The eigenvalue is the vector's Rayleigh quotient.
//! A fixed count keeps the cost bounded and the bytes the same everywhere.
//!
//! # Numbers
//!
//! The scatter matrix times the pixels' count is whole numbers under
//! `2^24`, exact in a 32-bit float. From there on the arithmetic is 32-bit
//! floating point: sums, products and quotients, each correctly rounded,
//! in the one order written here, with no fused multiply-add. A curve is
//! read by the bits of the spread: its exponent says between which two
//! entries it lies, and its fraction how far along. Vector code that
//! follows the same order makes the same numbers.
//!
//! [`Tuning::model`]: super::Tuning::model

use super::stats::Moments;

/// A subset's scatter matrix in outline: its trace, its largest
/// eigenvalue and the axis of that eigenvalue.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Principal {
    /// The trace of the scatter matrix, each channel's part by its weight,
    /// times the pixels' count.
    pub(crate) trace: f32,
    /// The largest eigenvalue, times the pixels' count.
    pub(crate) l1: f32,
    /// The axis, an entry for each of the channels asked for, in their
    /// order: the direction, in the channels' own units, along which the
    /// pixels spread most. Of no particular length; zeros where the pixels
    /// are all one value.
    pub(crate) axis: [f32; 4],
}

/// The outline of the scatter matrix of `moments` in `channels`, a unit of
/// each channel's squared error counted as its `weight`, by `turns`
/// multiplications: a few. The vector is not scaled between them, so its
/// squares leave a float's range after a few dozen.
pub(crate) fn principal(
    moments: &Moments,
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> Principal {
    match channels.len() {
        // No channel: nothing spreads, as a trace of nothing says.
        0 => Principal::default(),
        1 => principal_of::<1>(moments, channels, weight, turns),
        2 => principal_of::<2>(moments, channels, weight, turns),
        3 => principal_of::<3>(moments, channels, weight, turns),
        _ => principal_of::<4>(moments, channels, weight, turns),
    }
}

/// The sum of `term` over `N` channels, added from the first.
fn sum<const N: usize>(term: impl Fn(usize) -> f32) -> f32 {
    let mut total = term(0);
    for k in 1..N {
        total += term(k);
    }
    total
}

/// [`principal`] for `N` channels, the first `N` of `channels`.
///
/// Every sum is over the `N` channels in their order, added from the
/// first: what a sum over four with the channels past `N` at nothing gives,
/// short of the sign of a zero, which nothing that reads an outline tells
/// apart.
fn principal_of<const N: usize>(
    moments: &Moments,
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> Principal {
    let mut scatter = [[0f32; N]; N];
    let mut w = [0f32; N];
    for i in 0..N {
        let c = channels[i];
        w[i] = weight[c];
        for j in 0..N {
            scatter[i][j] = moments.scatter(c, channels[j]) as f32;
        }
    }
    // The channel to begin from is the one whose row of the matrix is
    // greatest in sum, each entry by its two channels' weights. A row's
    // own entry would do where the channels move together, and fails
    // where the one that varies most does so alone while two lesser ones
    // move as one: its column has no part of their axis, which is the
    // longer.
    let mut trace = 0.0;
    let mut first = 0;
    let mut most = 0.0;
    for i in 0..N {
        trace += w[i] * scatter[i][i];
        let row = &scatter[i];
        let total = sum::<N>(|k| w[k] * row[k].abs());
        if w[i] * total > most {
            most = w[i] * total;
            first = i;
        }
    }
    if trace <= 0.0 {
        return Principal::default();
    }
    let scale = 1.0 / trace;
    for row in &mut scatter {
        for entry in row {
            *entry *= scale;
        }
    }
    // The vector lives in the channels' own units, where the matrix to
    // multiply by is the scatter times the weights.
    let times = |v: &[f32; N]| -> [f32; N] {
        let scaled: [f32; N] = core::array::from_fn(|j| w[j] * v[j]);
        core::array::from_fn(|i| {
            let row = &scatter[i];
            sum::<N>(|k| row[k] * scaled[k])
        })
    };
    let mut axis: [f32; N] = core::array::from_fn(|i| scatter[i][first]);
    for _ in 0..turns {
        axis = times(&axis);
    }
    let next = times(&axis);
    let dot = |a: &[f32; N], b: &[f32; N]| -> f32 { sum::<N>(|k| w[k] * a[k] * b[k]) };
    let (over, under) = (dot(&axis, &next), dot(&axis, &axis));
    // The column the vector began as has a part in the channel it is the
    // column of, so it is never nothing; a quotient of the smallest floats
    // could be, and then the line is taken to reach nothing.
    let l1 = if under > 0.0 {
        (trace * (over / under)).min(trace)
    } else {
        0.0
    };
    let mut wide = [0f32; 4];
    wide[..N].copy_from_slice(&axis);
    Principal {
        trace,
        l1,
        axis: wide,
    }
}

/// How many entries a [`Curve`] has: the cost at a spread of nothing, and
/// at each power of two from an eighth to 16,384.
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub const KNOTS: usize = 19;

/// What one kind of plane costs: a mode's colours, say, or its colours
/// and alpha.
///
/// The error predicted for a subset of `n` pixels is [`Curve::line`] times
/// what no line reaches of it, and `n` times the cost at its spread
/// ([`Curve::at`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub struct Curve {
    /// What the squared error no line reaches counts for.
    pub line: f32,
    /// The squared error a pixel that the rounding of indices and of
    /// endpoints leaves, at a spread of 0, of 1/8, and of each power of
    /// two from there to 16,384: the spread being the variance of the
    /// subset's pixels along their axis, in squared code values.
    pub cost: [f32; KNOTS],
}

#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
impl Curve {
    /// The plan's curve for `levels` index levels and endpoints whose
    /// squared steps, each by its channel's weight, sum to `steps`: the
    /// line as it is, and a pixel's cost the spread over the squared
    /// count of gaps between levels, and an eighteenth of the steps.
    #[must_use]
    pub const fn planned(levels: u32, steps: f32) -> Self {
        let gaps = (levels - 1) as f32;
        let mut cost = [steps / 18.0; KNOTS];
        let mut knot = 1;
        let mut spread = 0.125;
        while knot < KNOTS {
            cost[knot] += spread / (gaps * gaps);
            spread *= 2.0;
            knot += 1;
        }
        Self { line: 1.0, cost }
    }

    /// The cost a pixel at `spread`, which is not negative: between the
    /// entries either side of it, in proportion, and the last entry past
    /// the last.
    #[must_use]
    pub fn at(&self, spread: f32) -> f32 {
        if spread < 0.125 {
            return self.cost[0] + (spread * 8.0) * (self.cost[1] - self.cost[0]);
        }
        // The exponent is which power of two the spread is at or over,
        // and the fraction how far it is toward the next.
        let bits = spread.to_bits();
        let knot = (bits >> 23) as usize - (127 - 3) + 1;
        if knot >= KNOTS - 1 {
            return self.cost[KNOTS - 1];
        }
        let part = f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000) - 1.0;
        self.cost[knot] + part * (self.cost[knot + 1] - self.cost[knot])
    }
}

/// The step between the values an endpoint's channel can take, in code
/// values, where `bits` of it are free to choose: the stored bits, and a
/// P-bit that is not held.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) const fn step(bits: u8) -> f32 {
    255.0 / ((1u32 << bits) - 1) as f32
}
