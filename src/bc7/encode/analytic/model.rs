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

use core::hint::select_unpredictable;

use super::stats::{Moments, PAIR};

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
    outline_of(|c, d| moments.scatter(c, d) as f32, channels, weight, turns)
}

/// A scatter matrix as floats, times its pixels' count: its upper
/// triangle, each entry at its place in [`PAIR`]. The matrix is
/// symmetric, so this is all of it.
pub(crate) type Scatter = [f32; 10];

/// The scatter matrix of `moments`, each entry made once for every plane
/// of the same pixels to read.
pub(crate) fn scatter(moments: &Moments) -> Scatter {
    let mut entries = [0.0; 10];
    for c in 0..4 {
        for d in c..4 {
            entries[PAIR[c][d]] = moments.scatter(c, d) as f32;
        }
    }
    entries
}

/// [`principal`] of the scatter matrix `scatter`: the same outline, from
/// the same entries.
pub(crate) fn principal_in(
    scatter: &Scatter,
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> Principal {
    outline_of(|c, d| scatter[PAIR[c][d]], channels, weight, turns)
}

/// [`principal`] of the matrix whose entries `entry` gives.
#[inline(always)]
fn outline_of(
    entry: impl Fn(usize, usize) -> f32,
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> Principal {
    // As in `principals`, a plane whose weights are all 1 leaves out the
    // multiplications by them.
    let unit = channels
        .iter()
        .all(|&channel| weight[channel].to_bits() == 1f32.to_bits());
    match (channels.len(), unit) {
        // No channel: nothing spreads, as a trace of nothing says.
        (0, _) => Principal::default(),
        (1, false) => principal_of::<1, false>(entry, channels, weight, turns),
        (2, false) => principal_of::<2, false>(entry, channels, weight, turns),
        (3, false) => principal_of::<3, false>(entry, channels, weight, turns),
        (_, false) => principal_of::<4, false>(entry, channels, weight, turns),
        (1, true) => principal_of::<1, true>(entry, channels, weight, turns),
        (2, true) => principal_of::<2, true>(entry, channels, weight, turns),
        (3, true) => principal_of::<3, true>(entry, channels, weight, turns),
        (_, true) => principal_of::<4, true>(entry, channels, weight, turns),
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

/// [`principal`] for `N` channels, the first `N` of `channels`, of the
/// matrix whose entries `entry` gives. `UNIT` says every weight of the
/// channels is 1.
///
/// Every sum is over the `N` channels in their order, added from the
/// first: what a sum over four with the channels past `N` at nothing gives,
/// short of the sign of a zero, which nothing that reads an outline tells
/// apart.
#[inline(always)]
pub(crate) fn principal_of<const N: usize, const UNIT: bool>(
    entry: impl Fn(usize, usize) -> f32,
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> Principal {
    principal_turned::<N, UNIT>(entry, channels, weight, turns).0
}

/// [`principal_of`], and the vector it multiplied `turns` times taken one
/// turn more, which the eigenvalue is read from: the axis the quick fit
/// finds by `turns + 1` turns of its own from the same matrix, the same
/// floats by the same operations in the same order, wherever the trace is
/// above nothing (`quick::axis`).
#[inline(always)]
pub(crate) fn principal_turned<const N: usize, const UNIT: bool>(
    entry: impl Fn(usize, usize) -> f32,
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> (Principal, [f32; N]) {
    let mut scatter = [[0f32; N]; N];
    let mut w = [0f32; N];
    for i in 0..N {
        let c = channels[i];
        w[i] = weight[c];
        for j in 0..N {
            scatter[i][j] = entry(c, channels[j]);
        }
    }
    // The channel to begin from is the one whose row of the matrix is
    // greatest in sum, each entry by its two channels' weights. A row's
    // own entry would do where the channels move together, and fails
    // where the one that varies most does so alone while two lesser ones
    // move as one: its column has no part of their axis, which is the
    // longer.
    //
    // Every choice here is a select, not a branch: which way it goes is
    // the block's own.
    let mut trace = 0.0;
    let mut first = 0;
    let mut most = 0.0;
    for i in 0..N {
        trace += by::<UNIT>(w[i], scatter[i][i]);
        let row = &scatter[i];
        let total = by::<UNIT>(w[i], sum::<N>(|k| by::<UNIT>(w[k], row[k].abs())));
        let more = total > most;
        most = pick(more, total, most);
        first = select_unpredictable(more, i, first);
    }
    // A matrix of no trace has the outline of nothing; the rest is made
    // all the same, of numbers that are then not read.
    let some = something(trace);
    let scale = 1.0 / trace;
    for row in &mut scatter {
        for entry in row {
            *entry *= scale;
        }
    }
    // The vector lives in the channels' own units, where the matrix to
    // multiply by is the scatter times the weights.
    let times = |v: &[f32; N]| -> [f32; N] {
        let scaled: [f32; N] = core::array::from_fn(|j| by::<UNIT>(w[j], v[j]));
        core::array::from_fn(|i| {
            let row = &scatter[i];
            sum::<N>(|k| row[k] * scaled[k])
        })
    };
    let mut axis: [f32; N] = core::array::from_fn(|i| scatter[i][0]);
    for k in 1..N {
        let take = first == k;
        for (axis, row) in axis.iter_mut().zip(&scatter) {
            *axis = pick(take, row[k], *axis);
        }
    }
    for _ in 0..turns {
        axis = times(&axis);
    }
    let next = times(&axis);
    let dot = |a: &[f32; N], b: &[f32; N]| -> f32 { sum::<N>(|k| by::<UNIT>(w[k], a[k]) * b[k]) };
    let (over, under) = (dot(&axis, &next), dot(&axis, &axis));
    // The column the vector began as has a part in the channel it is the
    // column of, so it is never nothing; a quotient of the smallest floats
    // could be, and then the line is taken to reach nothing.
    let l1 = pick(under > 0.0, at_most(trace * (over / under), trace), 0.0);
    let mut wide = [0f32; 4];
    for (wide, &axis) in wide.iter_mut().zip(&axis) {
        *wide = pick(some, axis, 0.0);
    }
    let outline = Principal {
        trace: pick(some, trace, 0.0),
        l1: pick(some, l1, 0.0),
        axis: wide,
    };
    (outline, next)
}

/// Whether `trace` is not at or under nothing: the test a plane is told
/// to have some outline by, which takes no number as some.
#[inline(always)]
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "the test the outline of nothing was taken by, no number passing it"
)]
pub(crate) fn something(trace: f32) -> bool {
    !(trace <= 0.0)
}

/// `a` where `take`, and `b` otherwise: a select the compiler is told is
/// unpredictable, as which way a block goes is, rather than a branch.
#[inline(always)]
pub(crate) fn pick(take: bool, a: f32, b: f32) -> f32 {
    select_unpredictable(take, a, b)
}

/// The lesser of `l1` and `trace`, where `trace` is above nothing: what
/// `l1.min(trace)` gives, `trace` where `l1` is no number, without the
/// tests for `trace` being none, which it never is.
#[inline(always)]
pub(crate) fn at_most(l1: f32, trace: f32) -> f32 {
    if l1 < trace { l1 } else { trace }
}

/// How many subsets [`principals`] outlines at once.
pub(crate) const LANES: usize = 8;

/// [`principal`] of each of `moments`, a lane each: the same operations
/// on each lane's numbers, so the same outlines, with the lanes' long
/// chains of products side by side rather than one after another.
pub(crate) fn principals(
    moments: &[Moments; LANES],
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> [Principal; LANES] {
    // A weight of 1 multiplies nothing: a product by it is its other
    // factor, to the bit, so a plane of such weights is outlined with
    // those multiplications left out.
    let unit = channels
        .iter()
        .all(|&channel| weight[channel].to_bits() == 1f32.to_bits());
    match (channels.len(), unit) {
        (0, _) => [Principal::default(); LANES],
        (1, false) => lanes_of::<1, false>(moments, channels, weight, turns),
        (2, false) => lanes_of::<2, false>(moments, channels, weight, turns),
        (3, false) => lanes_of::<3, false>(moments, channels, weight, turns),
        (_, false) => lanes_of::<4, false>(moments, channels, weight, turns),
        (1, true) => lanes_of::<1, true>(moments, channels, weight, turns),
        (2, true) => lanes_of::<2, true>(moments, channels, weight, turns),
        (3, true) => lanes_of::<3, true>(moments, channels, weight, turns),
        (_, true) => lanes_of::<4, true>(moments, channels, weight, turns),
    }
}

/// `w` times `x`, or `x` where every weight is 1 (`UNIT`): the same number.
#[inline(always)]
fn by<const UNIT: bool>(w: f32, x: f32) -> f32 {
    if UNIT { x } else { w * x }
}

/// [`principals`] for `N` channels, the first `N` of `channels`: each
/// step of [`principal_of`] taken for every lane before the next. `UNIT`
/// says every weight of the channels is 1.
///
/// The matrix is held as its upper triangle, each entry at its place in
/// [`PAIR`]: it is symmetric, and its two halves are the same numbers
/// before and after they are scaled.
fn lanes_of<const N: usize, const UNIT: bool>(
    moments: &[Moments; LANES],
    channels: &[usize],
    weight: &[f32; 4],
    turns: u8,
) -> [Principal; LANES] {
    let w: [f32; N] = core::array::from_fn(|i| weight[channels[i]]);
    let mut s = [[0f32; LANES]; 10];
    for i in 0..N {
        for j in i..N {
            let (c, d) = (channels[i], channels[j]);
            for (entry, moments) in s[PAIR[i][j]].iter_mut().zip(moments) {
                *entry = moments.scatter(c, d) as f32;
            }
        }
    }
    // The trace, and the channel to begin from: see `principal_of`.
    let mut trace = [0f32; LANES];
    let mut first = [0usize; LANES];
    let mut most = [0f32; LANES];
    for i in 0..N {
        for lane in 0..LANES {
            trace[lane] += by::<UNIT>(w[i], s[PAIR[i][i]][lane]);
            let total = sum::<N>(|k| by::<UNIT>(w[k], s[PAIR[i][k]][lane].abs()));
            if by::<UNIT>(w[i], total) > most[lane] {
                most[lane] = by::<UNIT>(w[i], total);
                first[lane] = i;
            }
        }
    }
    let scale: [f32; LANES] = core::array::from_fn(|lane| 1.0 / trace[lane]);
    for i in 0..N {
        for j in i..N {
            for (entry, &scale) in s[PAIR[i][j]].iter_mut().zip(&scale) {
                *entry *= scale;
            }
        }
    }
    let times = |v: &[[f32; LANES]; N]| -> [[f32; LANES]; N] {
        let scaled: [[f32; LANES]; N] =
            core::array::from_fn(|j| core::array::from_fn(|lane| by::<UNIT>(w[j], v[j][lane])));
        core::array::from_fn(|i| {
            core::array::from_fn(|lane| sum::<N>(|k| s[PAIR[i][k]][lane] * scaled[k][lane]))
        })
    };
    let mut axis: [[f32; LANES]; N] = core::array::from_fn(|i| {
        core::array::from_fn(|lane| {
            let mut entry = s[PAIR[i][0]][lane];
            for k in 1..N {
                if first[lane] == k {
                    entry = s[PAIR[i][k]][lane];
                }
            }
            entry
        })
    });
    for _ in 0..turns {
        axis = times(&axis);
    }
    let next = times(&axis);
    let dot = |a: &[[f32; LANES]; N], b: &[[f32; LANES]; N], lane: usize| -> f32 {
        sum::<N>(|k| by::<UNIT>(w[k], a[k][lane]) * b[k][lane])
    };
    core::array::from_fn(|lane| {
        let trace = trace[lane];
        if trace <= 0.0 {
            return Principal::default();
        }
        let (over, under) = (dot(&axis, &next, lane), dot(&axis, &axis, lane));
        let l1 = if under > 0.0 {
            at_most(trace * (over / under), trace)
        } else {
            0.0
        };
        let mut wide = [0f32; 4];
        for (wide, axis) in wide.iter_mut().zip(&axis) {
            *wide = axis[lane];
        }
        Principal {
            trace,
            l1,
            axis: wide,
        }
    })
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
    #[cfg_attr(
        not(any(feature = "unstable-measure", test)),
        expect(
            dead_code,
            reason = "for the repository's tools and tests: the predictor reads a curve by `read`"
        )
    )]
    pub fn at(&self, spread: f32) -> f32 {
        self.read(Place::of(spread))
    }

    /// The cost a pixel at the spread `place` was found for: what
    /// [`Curve::at`] gives for it. Past the last entry, both ends of the
    /// gap read are the last entry, which is then what is read, to the bit.
    pub(crate) fn read(&self, place: Place) -> f32 {
        let next = (place.knot + 1).min(KNOTS - 1);
        let (low, high) = (self.cost[place.knot], self.cost[next]);
        low + place.along * (high - low)
    }

    /// For each entry, the least over it and the entries before it of
    /// the entry's cost less the line's factor times its spread: what
    /// [`Curve::least`] reads.
    pub(crate) fn floors(&self) -> [f32; KNOTS] {
        let mut floors = [0.0; KNOTS];
        let mut least = f32::INFINITY;
        let mut spread = 0.0;
        for (knot, floor) in floors.iter_mut().enumerate() {
            let term = self.cost[knot] - self.line * spread;
            least = if term < least { term } else { least };
            *floor = least;
            spread = if knot == 0 { 0.125 } else { 2.0 * spread };
        }
        floors
    }

    /// The least a pixel of a plane can cost under this curve, the line's
    /// part with it, where the plane's trace over its pixels' squared count
    /// and its mean weight is `whole` and its spread, whatever its largest
    /// eigenvalue, is at most `top`, read at `place`: no more than what
    /// the model predicts for the plane over its pixels' count and its mean
    /// weight, short of the rounding of a few operations. `floors` are
    /// [`Curve::floors`].
    ///
    /// A plane whose spread is `s` costs `line * (whole - s) + cost(s)` a
    /// pixel, and the cost is straight between entries, so the least over
    /// every spread up to `top` is at `top` or at an entry below it: of
    /// those, `floors` holds the least.
    #[inline(always)]
    pub(crate) fn least(&self, floors: &[f32; KNOTS], whole: f32, top: f32, place: Place) -> f32 {
        let at_top = self.line * (whole - top) + self.read(place);
        let below = self.line * whole + floors[place.knot.min(KNOTS - 2)];
        if below < at_top { below } else { at_top }
    }
}

/// One entry of several kinds' curves, as [`Laid`] holds them: each kind's
/// cost at the entry, and the step from it to the next entry's, nothing at
/// the last.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub(crate) struct Row {
    at: [f32; 4],
    step: [f32; 4],
}

/// Four kinds' curves laid out entry by entry, for a plane costed as all
/// of them to read each kind's cost at once: a row an entry, padded to 32
/// so that a place's entry needs no check, and each kind's line's factor.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub(crate) struct Laid {
    rows: [Row; 32],
    line: [f32; 4],
}

impl Laid {
    /// The curves of `kinds` of `model` laid out.
    pub(crate) const fn of(model: &[Curve], kinds: [usize; 4]) -> Self {
        let mut laid = Self {
            rows: [Row {
                at: [0.0; 4],
                step: [0.0; 4],
            }; 32],
            line: [0.0; 4],
        };
        let mut lane = 0;
        while lane < 4 {
            let curve = &model[kinds[lane]];
            laid.line[lane] = curve.line;
            let mut knot = 0;
            while knot < KNOTS {
                let next = if knot + 1 < KNOTS { knot + 1 } else { knot };
                laid.rows[knot].at[lane] = curve.cost[knot];
                laid.rows[knot].step[lane] = curve.cost[next] - curve.cost[knot];
                knot += 1;
            }
            lane += 1;
        }
        laid
    }

    /// The error each kind predicts for a plane of `nf` pixels, what no
    /// line reaches of it `line` over that count, its channels' mean weight
    /// `mean`, read at `place`: what each kind's [`Curve::read`] and the
    /// sum of the line's part and the cost a pixel give, to the bit, the
    /// same operations in the same order. `UNIT` says the mean weight is 1.
    #[inline(always)]
    pub(crate) fn costs<const UNIT: bool>(
        &self,
        nf: f32,
        (line, mean, place): (f32, f32, Place),
    ) -> [f32; 4] {
        let row = &self.rows[place.knot & 31];
        let mut costs = [0f32; 4];
        for (lane, cost) in costs.iter_mut().enumerate() {
            let read = row.at[lane] + place.along * row.step[lane];
            let per = if UNIT { read } else { mean * read };
            *cost = self.line[lane] * line + nf * per;
        }
        costs
    }

    /// Each kind's factor of what no line reaches.
    pub(crate) const fn lines(&self) -> &[f32; 4] {
        &self.line
    }

    /// The kind `kind`'s cost at the entry `knot`, and the step from it to
    /// the next.
    pub(crate) const fn entry(&self, knot: usize, kind: usize) -> [f32; 2] {
        let row = &self.rows[knot & 31];
        [row.at[kind & 3], row.step[kind & 3]]
    }
}

/// A number no less than the square root of `x`, which is 0 or a normal
/// number, and within a part in two hundred of it, by multiplications alone: the
/// reciprocal root guessed from the bits of `x` and taken one step of
/// Newton's method, which leaves it under the reciprocal root by at most
/// 0.18%; `x` times that, and 0.25% more.
#[inline(always)]
pub(crate) fn root_above(x: f32) -> f32 {
    let guess = f32::from_bits(0x5F37_5A86 - (x.to_bits() >> 1));
    let reciprocal = guess * (1.5 - 0.5 * x * guess * guess);
    // A root of nothing is nothing, and the guess at nothing is finite.
    x * reciprocal * 1.0025
}

/// Where a curve is read at one spread, which is where every curve is
/// read at it: found once for a plane, and read in each kind of plane it
/// is costed as.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Place {
    /// The entry at or below the spread: the last where the spread is at
    /// or past its own.
    knot: usize,
    /// How far the spread is from that entry toward the next, as a part
    /// of the way.
    along: f32,
}

impl Place {
    /// Where a spread of nothing is read.
    pub(crate) const NOWHERE: Self = Self {
        knot: 0,
        along: 0.0,
    };

    /// Where `spread`, which is not negative, is read: under an eighth,
    /// along the first gap; otherwise its exponent says which power of two
    /// it is at or over, and its fraction how far it is toward the next.
    ///
    /// By selects, not branches, which way a plane goes being its own.
    #[inline(always)]
    pub(crate) fn of(spread: f32) -> Self {
        let small = spread < 0.125;
        let bits = spread.to_bits();
        // Not under 0 where the spread is not small; what it is where the
        // spread is small is not used.
        let knot = ((bits >> 23) as usize).wrapping_sub(127 - 3 - 1);
        let fraction = f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000) - 1.0;
        Self {
            knot: select_unpredictable(small, 0, knot.min(KNOTS - 1)),
            along: pick(small, spread * 8.0, fraction),
        }
    }
}

/// The step between the values an endpoint's channel can take, in code
/// values, where `bits` of it are free to choose: the stored bits, and a
/// P-bit that is not held.
pub(crate) const fn step(bits: u8) -> f32 {
    255.0 / ((1u32 << bits) - 1) as f32
}

/// Mode 6 for an opaque block: three colours, seven bits, alpha held.
pub(crate) const M6_HELD: usize = 0;
/// Mode 6 with its alpha fitted: four channels, eight bits.
pub(crate) const M6: usize = 1;
/// A subset of mode 1: three colours, seven bits with the pair's P-bit,
/// three-bit indices.
pub(crate) const M1: usize = 2;
/// A subset of mode 3: three colours, eight bits, two-bit indices.
pub(crate) const M3: usize = 3;
/// A subset of mode 7: four channels, six bits, two-bit indices.
pub(crate) const M7: usize = 4;
/// Mode 5's colours: three channels of seven bits, two-bit indices.
pub(crate) const M5_COLOR: usize = 5;
/// Mode 5's colours with alpha held among them: two channels.
pub(crate) const M5_PAIR: usize = 6;
/// Mode 5's lone channel: eight bits, two-bit indices.
pub(crate) const M5_LONE: usize = 7;
/// Mode 4's colours, two-bit indices: three channels of five bits.
pub(crate) const M4_COLOR_2: usize = 8;
/// Mode 4's colours, three-bit indices.
pub(crate) const M4_COLOR_3: usize = 9;
/// Mode 4's colours with alpha held among them, two-bit indices: two
/// channels.
pub(crate) const M4_PAIR_2: usize = 10;
/// The same with three-bit indices.
pub(crate) const M4_PAIR_3: usize = 11;
/// Mode 4's lone channel, three-bit indices: six bits.
pub(crate) const M4_LONE_3: usize = 12;
/// Mode 4's lone channel, two-bit indices.
pub(crate) const M4_LONE_2: usize = 13;
/// A subset of mode 0: three colours, four bits and a P-bit an end,
/// three-bit indices.
pub(crate) const M0: usize = 14;
/// A subset of mode 2: three colours, five bits, two-bit indices.
pub(crate) const M2: usize = 15;
/// How many kinds of plane the model has a curve for.
pub(crate) const KINDS: usize = 16;

/// The curves the encoder uses, found by `examples/regret.rs` (its
/// `calibrate`): from the plan's, a search for the least prediction
/// regret, each curve as a whole, its line's factor and each of its costs
/// multiplied or divided by a factor that narrowed from 1.5 to 1.03, over
/// the 65,589 blocks not of one colour of 2,048 drawn from each of forty
/// textures of a viewer's cache. Searched on half the textures, it cut
/// the regret on the other half by a quarter and by two fifths; these are
/// searched on all of them, and halve it there. A cost no block read
/// moved only with its curve, and means nothing.
#[expect(
    clippy::unreadable_literal,
    reason = "the shortest digits that make each float, as the search wrote them"
)]
pub(in crate::bc7::encode::analytic) const FITTED: [Curve; KINDS] = [
    // Mode 6, alpha held.
    Curve {
        line: 1.2874999,
        cost: [
            0.6719264, 0.6724819, 0.6730374, 0.67414856, 0.6763708, 0.6808152, 1.7069263,
            0.4716546, 0.6604778, 0.8132053, 0.88241386, 1.6544204, 2.7602265, 4.4212236, 7.914118,
            13.0322, 28.314558, 40.047287, 73.48971,
        ],
    },
    // Mode 6.
    Curve {
        line: 2.25,
        cost: [
            0.48000005, 0.7087145, 1.6280999, 1.3482288, 0.3565049, 0.17832647, 0.17280002,
            0.14917696, 0.13037038, 0.7961165, 0.3377778, 1.2816001, 2.6265004, 2.0814815,
            3.818667, 9.324446, 27.640001, 59.342403, 109.56,
        ],
    },
    // Mode 1.
    Curve {
        line: 1.08,
        cost: [
            0.51846164, 3.4145415, 2.4677684, 3.5568836, 2.1635454, 3.712201, 1.0780079, 1.6129637,
            1.8699378, 2.7603908, 4.120935, 5.279339, 7.58284, 11.570854, 19.972116, 35.389866,
            46.8132, 167.85559, 160.81888,
        ],
    },
    // Mode 3.
    Curve {
        line: 1.08,
        cost: [
            0.11907483, 0.17529668, 0.25200003, 0.308642, 0.37500003, 0.4806667, 0.8487654,
            1.1728396, 1.545353, 2.7572017, 4.6796403, 16.653807, 28.61111, 57.055557, 113.94444,
            227.72223, 455.27777, 910.3889, 1820.6111,
        ],
    },
    // Mode 7.
    Curve {
        line: 1.5,
        cost: [
            26.54082, 14.801148, 12.381165, 6.4171376, 18.233881, 2.5752919, 5.8826313, 16.51041,
            14.203819, 16.19161, 26.879566, 32.15329, 57.75329, 130.74397, 176.12775, 231.19627,
            305.83456, 609.242, 1125.9786,
        ],
    },
    // Mode 5, colours.
    Curve {
        line: 1.5,
        cost: [
            0.43490383, 0.9247778, 1.0189866, 1.0103916, 0.96783423, 1.1176856, 1.5970305,
            2.8094673, 4.281037, 6.5314593, 10.02066, 43.43134, 43.674557, 86.34122, 171.67456,
            342.34122, 683.67456, 1366.3413, 2731.6746,
        ],
    },
    // Mode 5, two colours.
    Curve {
        line: 1.08,
        cost: [
            0.27964494, 0.1835243, 0.21143499, 0.31080648, 0.521672, 0.51131725, 0.71391636,
            1.0694718, 1.7689046, 3.1817992, 6.299218, 47.53136, 28.892395, 57.33684, 114.22573,
            228.00351, 455.55905, 910.67017, 1820.8925,
        ],
    },
    // Mode 5, lone channel.
    Curve {
        line: 1.0,
        cost: [
            0.03703704,
            0.07281554,
            0.032000005,
            0.0190299,
            0.06622942,
            0.35722452,
            0.625725,
            0.9444445,
            1.4239484,
            2.921611,
            7.1666665,
            14.277778,
            28.5,
            56.944447,
            113.833336,
            227.61111,
            455.16666,
            910.2778,
            1820.5,
        ],
    },
    // Mode 4, colours, two-bit indices.
    Curve {
        line: 1.08,
        cost: [
            16.915972, 16.936806, 16.957638, 16.999304, 17.082638, 17.249306, 11.721759, 8.110804,
            13.055092, 22.249306, 17.53711, 27.539501, 47.66612, 75.74024, 187.58264, 191.06631,
            466.38843, 2073.374, 2747.5828,
        ],
    },
    // Mode 4, colours, three-bit indices.
    Curve {
        line: 1.5,
        cost: [
            11.277314, 11.279865, 11.282416, 11.2875185, 11.297723, 11.3181305, 11.358947,
            11.440579, 11.603845, 6.818916, 6.472961, 9.5374975, 14.257561, 26.071554, 32.175274,
            66.34154, 266.8195, 267.69147, 213.3609,
        ],
    },
    // Mode 4, two colours, two-bit indices.
    Curve {
        line: 1.0,
        cost: [
            7.5182095, 7.5320983, 7.545987, 7.573765, 7.6293206, 7.740432, 14.332778, 4.8368783,
            9.295987, 10.253486, 14.62932, 19.566391, 35.962654, 42.938065, 77.12029, 201.53786,
            285.57367, 1734.133, 1827.9626,
        ],
    },
    // Mode 4, two colours, three-bit indices.
    Curve {
        line: 1.0,
        cost: [
            7.5182095, 7.5207605, 7.5233116, 7.528414, 7.5386176, 7.559026, 7.599842, 7.6814747,
            7.84474, 19.833183, 3.2682712, 5.6280303, 7.079277, 11.62925, 17.561192, 45.661224,
            65.599236, 116.46792, 341.88556,
        ],
    },
    // Mode 4, lone channel, three-bit indices.
    Curve {
        line: 1.0,
        cost: [
            0.6067859, 0.6084866, 0.6101873, 0.61358863, 0.62039137, 0.6339968, 0.6612077,
            0.71562946, 0.824473, 0.6947734, 1.0957394, 1.8786261, 3.1556935, 6.0582185, 12.4791,
            25.59397, 52.16174, 112.06256, 260.71185,
        ],
    },
    // Mode 4, lone channel, two-bit indices.
    Curve {
        line: 1.0,
        cost: [
            0.91017884, 0.92406774, 0.93795663, 0.9657344, 1.02129, 2.0383222, 0.63128084,
            3.7480578, 5.2253876, 6.6986017, 9.625548, 15.132401, 29.354624, 38.532715, 50.972427,
            211.54234, 456.0213, 607.42163, 809.49097,
        ],
    },
    // Mode 0: searched alone, every other kind held.
    Curve {
        line: 1.0,
        cost: [
            11.602177, 61.601204, 18.277517, 16.76107, 7.531816, 9.431775, 12.704378, 13.17955,
            11.951961, 14.316452, 15.711072, 21.45937, 24.752707, 35.196594, 35.791775, 53.073235,
            79.057625, 142.7688, 155.3599,
        ],
    },
    // Mode 2, the same.
    Curve {
        line: 1.0,
        cost: [
            25.373959, 9.409336, 16.957638, 24.479, 30.748749, 11.4995365, 21.099167, 18.249306,
            14.41052, 16.480968, 15.323689, 25.499537, 26.481174, 33.701374, 55.580044, 82.54066,
            207.28375, 176.72295, 1831.7219,
        ],
    },
];

/// The model's curves for the planes the lean ways cost as several kinds
/// at once, each group laid out entry by entry ([`Laid`]): made once an
/// encode from the tuning's, for each block to read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Families {
    /// The colours of three channels in modes 5, 4 with two-bit indices and
    /// 4 with three.
    pub(super) colour: Laid,
    /// The same with alpha held among them: two channels.
    pub(super) paired: Laid,
    /// Their lone channels, in the same order: mode 5's, and mode 4's with
    /// three-bit and two-bit indices.
    pub(super) lone: Laid,
    /// A subset of modes 1, 3 and 7.
    pub(super) two: Laid,
    /// Mode 6 with alpha held, and fitted.
    pub(super) six: Laid,
}

impl Families {
    /// The curves of `model`, one for each kind, laid out.
    pub(crate) const fn of(model: &[Curve; KINDS]) -> Self {
        Self {
            colour: Laid::of(model, [M5_COLOR, M4_COLOR_2, M4_COLOR_3, M5_COLOR]),
            paired: Laid::of(model, [M5_PAIR, M4_PAIR_2, M4_PAIR_3, M5_PAIR]),
            lone: Laid::of(model, [M5_LONE, M4_LONE_3, M4_LONE_2, M5_LONE]),
            two: Laid::of(model, [M1, M3, M7, M7]),
            six: Laid::of(model, [M6_HELD, M6, M6_HELD, M6]),
        }
    }
}
