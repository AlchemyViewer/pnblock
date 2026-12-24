//! The model read for a plane: the plan's curves, what a plane's outline
//! reads of a curve, the outlines of the small planes in closed form and by
//! turns of the power method, and what the model costs a block's planes
//! with.

use super::super::Tuning;
use super::super::model::{
    Curve, KINDS, KNOTS, LANES, M4_COLOR_2, M4_PAIR_2, M4_PAIR_3, M5_COLOR, M5_PAIR, Place,
    Principal, at_most, pick, principal, principals, root_above, something, step,
};
use super::super::stats::{Moments, PAIR};
use super::bounds::{RECIPROCALS, Reach, SQUARED_RECIPROCALS};
use super::{NO_PART, Part};

/// The plan's curve for each kind of plane, before any measurement: see
/// [`Curve::planned`].
pub(crate) const PLANNED: [Curve; KINDS] = {
    /// `channels` channels whose endpoints have `bits` to choose.
    const fn steps(channels: f32, bits: u8) -> f32 {
        channels * step(bits) * step(bits)
    }
    [
        Curve::planned(16, steps(3.0, 7)),
        Curve::planned(16, steps(4.0, 8)),
        Curve::planned(8, steps(3.0, 7)),
        Curve::planned(4, steps(3.0, 8)),
        Curve::planned(4, steps(4.0, 6)),
        Curve::planned(4, steps(3.0, 7)),
        Curve::planned(4, steps(2.0, 7)),
        Curve::planned(4, steps(1.0, 8)),
        Curve::planned(4, steps(3.0, 5)),
        Curve::planned(8, steps(3.0, 5)),
        Curve::planned(4, steps(2.0, 5)),
        Curve::planned(8, steps(2.0, 5)),
        Curve::planned(8, steps(1.0, 6)),
        Curve::planned(4, steps(1.0, 6)),
        Curve::planned(8, steps(3.0, 5)),
        Curve::planned(4, steps(3.0, 5)),
    ]
};

/// What the model reads of a plane before it knows the plane's kind, made
/// once for a plane that several kinds cost: modes 1 and 3 read a subset
/// alike, and modes 5 and 4 a rotation's planes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Reading {
    /// The part, its kind still to be set.
    pub(super) part: Part,
    /// Whether the plane has no pixel or no channel, and costs nothing.
    pub(super) empty: bool,
    /// The mean weight of the plane's channels.
    pub(super) mean: f32,
    /// The pixels.
    pub(super) n: f32,
    /// What no line reaches of the plane: its outline's trace less its
    /// largest eigenvalue, over the pixels' count.
    pub(super) line: f32,
    /// Where the curves are read: at the spread over the mean weight.
    pub(super) place: Place,
}

impl Reading {
    /// A plane that is not there: no pixel and no channel, and so no cost.
    pub(super) const NONE: Self = Self {
        part: NO_PART,
        empty: true,
        mean: 0.0,
        n: 0.0,
        line: 0.0,
        place: Place::NOWHERE,
    };
}

/// What reads the model's curves for the planes of a block.
pub(super) struct Model<'a> {
    pub(super) tuning: &'a Tuning,
    pub(super) weight: [f32; 4],
    /// Whether every weight is 1, as under the uniform metric: then every
    /// plane's mean weight is 1, and dividing or multiplying by it gives
    /// the other number to the bit, so it is left out.
    pub(super) unit: bool,
}

impl Model<'_> {
    /// The outline of the scatter matrix of `moments` in `channels`.
    pub(super) fn outline(&self, moments: &Moments, channels: &[usize]) -> Principal {
        if channels.len() <= 2 {
            return closed(moments, channels, &self.weight);
        }
        principal(moments, channels, &self.weight, self.tuning.model_turns)
    }

    /// [`Model::outline`] of each of `moments`.
    pub(super) fn outlines(
        &self,
        moments: &[Moments; LANES],
        channels: &[usize],
    ) -> [Principal; LANES] {
        if channels.len() <= 2 {
            return moments
                .each_ref()
                .map(|moments| closed(moments, channels, &self.weight));
        }
        principals(moments, channels, &self.weight, self.tuning.model_turns)
    }

    /// What the model reads of a plane of `n` pixels in `channels` with the
    /// outline `outline` whatever its kind, for a plane costed as several
    /// kinds.
    pub(super) fn read(&self, n: u32, channels: &[usize], outline: &Principal) -> Reading {
        let mut sum = 0.0;
        for &channel in channels {
            sum += self.weight[channel];
        }
        let part = Part {
            kind: 0,
            n: n as u8,
            trace: outline.trace,
            l1: outline.l1,
            weight: sum,
        };
        let empty = n == 0 || channels.is_empty();
        if empty {
            return Reading {
                part,
                empty,
                ..Reading::default()
            };
        }
        let n = n as f32;
        let line = (outline.trace - outline.l1) / n;
        let spread = outline.l1 / (n * n);
        let (mean, at) = if self.unit {
            (1.0, spread)
        } else {
            let mean = sum / channels.len() as f32;
            (mean, spread / mean)
        };
        Reading {
            part,
            empty,
            mean,
            n,
            line,
            place: Place::of(at),
        }
    }

    /// The error the model predicts for the plane `reading` was read of,
    /// as the kind `kind`, and the part it was read for.
    pub(super) fn cost_of(&self, kind: usize, reading: &Reading) -> (f32, Part) {
        let part = Part {
            kind: kind as u8,
            ..reading.part
        };
        if reading.empty {
            return (0.0, part);
        }
        let curve = &self.tuning.model[kind];
        let read = curve.read(reading.place);
        let cost = if self.unit { read } else { reading.mean * read };
        (curve.line * reading.line + reading.n * cost, part)
    }

    /// How far the spread of the plane of `moments` in `channels` can
    /// reach, whatever its outline: what [`Model::least`] reads.
    ///
    /// The largest eigenvalue of a matrix of `k` rows whose trace is `t`
    /// and the sum of whose squared entries is `f` is at most
    /// `(t + sqrt((k - 1) (k f - t^2))) / k`, which it is where the other
    /// eigenvalues are all alike. The matrix is the scatter matrix with each
    /// entry by the roots of its two channels' weights, as the outline's
    /// is. The numbers are taken a little wide for their rounding.
    #[inline(always)]
    pub(super) fn reach(&self, moments: &Moments, channels: &[usize]) -> Reach {
        let k = channels.len();
        if moments.n == 0 || k == 0 {
            return Reach::NONE;
        }
        let (mut trace, mut squares, mut sum) = (0.0f32, 0.0f32, 0.0f32);
        for (at, &c) in channels.iter().enumerate() {
            let w = self.weight[c];
            sum += w;
            let entry = w * moments.scatter(c, c) as f32;
            trace += entry;
            squares += entry * entry;
            for &d in &channels[at + 1..] {
                let entry = moments.scatter(c, d) as f32;
                squares += 2.0 * w * self.weight[d] * entry * entry;
            }
        }
        // Products by reciprocals in place of quotients: a bound is taken
        // wide enough for their rounding.
        let (k, over_k) = (k as f32, RECIPROCALS[k]);
        let wide = k * squares;
        let inner = (k - 1.0) * ((wide - trace * trace) + wide * (1.0 / 65_536.0));
        let top = (trace + root_above(inner)) * (over_k * (1.0 + 1.0 / 65_536.0));
        let top = if top < trace { top } else { trace };
        let n = moments.n as f32;
        let (mean, over) = if self.unit {
            (1.0, SQUARED_RECIPROCALS[moments.n as usize & 15])
        } else {
            let mean = sum * over_k;
            (mean, SQUARED_RECIPROCALS[moments.n as usize & 15] / mean)
        };
        let top = top * over;
        Reach {
            scale: n * mean,
            whole: trace * over,
            top,
            place: Place::of(top),
        }
    }

    /// The least error the model can predict as the kind `kind` for a
    /// plane that reaches `reach`, whatever its outline, short of the
    /// rounding of a few operations: see [`Curve::least`]. `floors` are
    /// the kind's curve's.
    #[inline(always)]
    pub(super) fn least(&self, kind: usize, floors: &[f32; KNOTS], reach: &Reach) -> f32 {
        let curve = &self.tuning.model[kind];
        reach.scale * curve.least(floors, reach.whole, reach.top, reach.place)
    }
}

/// The outline of the scatter matrix of `moments` in one or two
/// `channels`, each by its `weight`, in closed form: for one channel its own
/// term, and for two the larger root of the matrix's characteristic
/// equation, with the axis that goes with it.
fn closed(moments: &Moments, channels: &[usize], weight: &[f32; 4]) -> Principal {
    let entry = |c: usize, d: usize| moments.scatter(c, d) as f32;
    // Selects, not branches, which way a plane goes being its own: what a
    // plane of no trace would have, the outline of nothing, is taken at the
    // end.
    match *channels {
        [c] => {
            let trace = weight[c] * entry(c, c);
            let some = something(trace);
            Principal {
                trace: pick(some, trace, 0.0),
                l1: pick(some, trace, 0.0),
                axis: [pick(some, 1.0, 0.0), 0.0, 0.0, 0.0],
            }
        }
        [c, d] => {
            let (w0, w1) = (weight[c], weight[d]);
            let (s00, s01, s11) = (entry(c, c), entry(c, d), entry(d, d));
            let (a, e) = (w0 * s00, w1 * s11);
            let trace = a + e;
            let some = something(trace);
            // The matrix the axis is of is the scatter times the weights:
            // its eigenvalues are those of the weighted scatter.
            let half = 0.5 * (a - e);
            let l1 = at_most(
                0.5 * trace + super::super::sqrt(half * half + w0 * w1 * s01 * s01),
                trace,
            );
            // From the first row, or the first channel alone where the
            // row says nothing.
            let (x, y) = (s01 * w1, l1 - a);
            #[expect(
                clippy::needless_bitwise_bool,
                reason = "both tests are made, so that neither is a branch"
            )]
            let alone = (x == 0.0) & (y <= 0.0);
            let axis = [pick(alone, 1.0, x), pick(alone, 0.0, y)];
            Principal {
                trace: pick(some, trace, 0.0),
                l1: pick(some, l1, 0.0),
                axis: [pick(some, axis[0], 0.0), pick(some, axis[1], 0.0), 0.0, 0.0],
            }
        }
        _ => Principal::default(),
    }
}

/// Of `channels`, those whose error counts: a channel of weight 0 is free,
/// and no plane the predictor reads has it.
pub(super) fn counted(channels: &[usize], weights: &[u32; 4]) -> ([usize; 4], usize) {
    let mut kept = [0; 4];
    let mut count = 0;
    for &channel in channels {
        if weights[channel] != 0 {
            kept[count] = channel;
            count += 1;
        }
    }
    (kept, count)
}

/// `w` times `x`, or `x` where every weight is 1 (`UNIT`): the same number.
#[inline(always)]
pub(super) fn by<const UNIT: bool>(w: f32, x: f32) -> f32 {
    if UNIT { x } else { w * x }
}

/// The vector of each of eight lanes `v` multiplied by its lane's scaled
/// matrix in `e` (at the places of `PAIR`), the channels by their weights
/// `w`, `UNIT` saying each is 1: a step of the power method of
/// [`outlined`], sums from the first channel.
#[inline(always)]
pub(super) fn times<const N: usize, const UNIT: bool>(
    e: &[[f32; 8]; 10],
    w: &[f32; N],
    v: &[[f32; 8]; N],
) -> [[f32; 8]; N] {
    let mut out = [[0f32; 8]; N];
    for (i, out) in out.iter_mut().enumerate() {
        for (lane, out) in out.iter_mut().enumerate() {
            let mut total = e[PAIR[i][0]][lane] * by::<UNIT>(w[0], v[0][lane]);
            for k in 1..N {
                total += e[PAIR[i][k]][lane] * by::<UNIT>(w[k], v[k][lane]);
            }
            *out = total;
        }
    }
    out
}

/// The outlines of eight subsets in the block's first `N` channels whose
/// scatter matrices times their counts are `e`, a lane each, at their
/// places in `PAIR`, each channel of weight `w` (`UNIT` saying each is 1),
/// by `turns` multiplications: the trace and the largest eigenvalue of
/// each, as [`principals`] finds them, by the same steps in the same
/// order, every choice between lanes made by selecting. `e` is scaled on
/// the way.
#[inline(always)]
pub(super) fn outlined<const N: usize, const UNIT: bool>(
    e: &mut [[f32; 8]; 10],
    w: &[f32; N],
    turns: u8,
) -> [[f32; 8]; 2] {
    const L: usize = 8;
    // The trace, and the channel to begin from: the last whose row is
    // greater in sum than every one before, each entry by its two
    // channels' weights, or the first.
    let mut trace = [0f32; L];
    let mut most = [0f32; L];
    let mut more = [[false; L]; N];
    for (i, more) in more.iter_mut().enumerate() {
        for lane in 0..L {
            trace[lane] += by::<UNIT>(w[i], e[PAIR[i][i]][lane]);
            let mut total = by::<UNIT>(w[0], e[PAIR[i][0]][lane].abs());
            for k in 1..N {
                total += by::<UNIT>(w[k], e[PAIR[i][k]][lane].abs());
            }
            let total = by::<UNIT>(w[i], total);
            more[lane] = total > most[lane];
            most[lane] = if more[lane] { total } else { most[lane] };
        }
    }
    let mut scale = [0f32; L];
    for (scale, &trace) in scale.iter_mut().zip(&trace) {
        *scale = 1.0 / trace;
    }
    for i in 0..N {
        for j in i..N {
            for (entry, &scale) in e[PAIR[i][j]].iter_mut().zip(&scale) {
                *entry *= scale;
            }
        }
    }
    let e = &*e;
    // The column of that channel.
    let mut axis = [[0f32; L]; N];
    for (r, axis) in axis.iter_mut().enumerate() {
        *axis = e[PAIR[r][0]];
        for (i, more) in more.iter().enumerate().skip(1) {
            for lane in 0..L {
                axis[lane] = if more[lane] {
                    e[PAIR[r][i]][lane]
                } else {
                    axis[lane]
                };
            }
        }
    }
    for _ in 0..turns {
        axis = times::<N, UNIT>(e, w, &axis);
    }
    let next = times::<N, UNIT>(e, w, &axis);
    let (mut over, mut under) = ([0f32; L], [0f32; L]);
    for k in 0..N {
        for lane in 0..L {
            let scaled = by::<UNIT>(w[k], axis[k][lane]);
            let (a, b) = (scaled * next[k][lane], scaled * axis[k][lane]);
            over[lane] = if k == 0 { a } else { over[lane] + a };
            under[lane] = if k == 0 { b } else { under[lane] + b };
        }
    }
    let mut l1 = [0f32; L];
    for lane in 0..L {
        l1[lane] = over[lane] / under[lane];
    }
    for lane in 0..L {
        let t = trace[lane];
        let root = at_most(t * l1[lane], t);
        let root = if under[lane] > 0.0 { root } else { 0.0 };
        // A plane of one value has no outline.
        let flat = t <= 0.0;
        l1[lane] = if flat { 0.0 } else { root };
        trace[lane] = if flat { 0.0 } else { t };
    }
    [trace, l1]
}

/// Whether two lists of channels are the same.
#[inline(always)]
pub(super) fn same(a: &[usize], b: &[usize]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a == b)
}

/// The kind of a colour plane of two channels, alpha held among them, for
/// the kind of the same plane of three.
pub(super) const fn pair_of(color: usize) -> usize {
    match color {
        M5_COLOR => M5_PAIR,
        M4_COLOR_2 => M4_PAIR_2,
        _ => M4_PAIR_3,
    }
}
