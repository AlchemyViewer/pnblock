//! The model's curves read in vector lanes, a lane a plane: the fitted
//! curves laid out a kind at a time ([`Columns`], [`CURVES`]), what a plane's
//! reading of them is ([`Reading`]), and the costs it reads ([`costs`]).
//! The lean path's estimates and the predictor's lanes both read these;
//! each makes its own readings, the lean path's by products with the
//! reciprocal of the count and the predictor's by quotients, which round
//! apart.

use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u8x64;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::kernel::load::entries;
use super::super::kernel::{F, LANES, U, pick};
use super::{
    FITTED, KNOTS, M0, M1, M2, M3, M4_COLOR_2, M4_COLOR_3, M4_LONE_2, M4_LONE_3, M4_PAIR_2,
    M4_PAIR_3, M5_COLOR, M5_LONE, M5_PAIR, M6, M6_HELD, M7,
};

/// The fitted curves laid out a kind at a time, each family's four kinds
/// together, for a vector of planes to read: what both lanes' estimates
/// read.
pub(in crate::bc7::encode::analytic) static CURVES: Curves = Curves {
    six: columns([M6_HELD, M6, M6_HELD, M6]),
    color: columns([M5_COLOR, M4_COLOR_2, M4_COLOR_3, M5_COLOR]),
    paired: columns([M5_PAIR, M4_PAIR_2, M4_PAIR_3, M5_PAIR]),
    lone: columns([M5_LONE, M4_LONE_3, M4_LONE_2, M5_LONE]),
    two: columns([M1, M3, M7, M7]),
    three: columns([M0, M2, M0, M2]),
};

/// The families of curves the estimates read planes by, the kinds a plane is
/// costed as together: mode 6 with alpha held, and fitted; the colours of
/// modes 5 and 4, of three channels and of two; their lone channels; a
/// subset of modes 1, 3 and 7; and one of modes 0 and 2.
pub(in crate::bc7::encode::analytic) struct Curves {
    pub(in crate::bc7::encode::analytic) six: Columns,
    pub(in crate::bc7::encode::analytic) color: Columns,
    pub(in crate::bc7::encode::analytic) paired: Columns,
    pub(in crate::bc7::encode::analytic) lone: Columns,
    pub(in crate::bc7::encode::analytic) two: Columns,
    /// Modes 0 and 2's subsets, twice.
    pub(in crate::bc7::encode::analytic) three: Columns,
}

/// Four kinds' curves laid out a kind at a time: each kind's cost at every
/// entry and the step from it to the next, nothing at the last, padded to
/// 32 entries, and its line's factor. The numbers are those
/// [`Laid`](super::Laid) holds, made by the same operations.
pub(in crate::bc7::encode::analytic) struct Columns {
    pub(in crate::bc7::encode::analytic) at: [[f32; 32]; 4],
    pub(in crate::bc7::encode::analytic) step: [[f32; 32]; 4],
    pub(in crate::bc7::encode::analytic) line: [f32; 4],
}

/// The fitted curves of `kinds` laid out a kind at a time.
const fn columns(kinds: [usize; 4]) -> Columns {
    let model = &FITTED;
    let mut columns = Columns {
        at: [[0.0; 32]; 4],
        step: [[0.0; 32]; 4],
        line: [0.0; 4],
    };
    let mut lane = 0;
    while lane < 4 {
        let curve = &model[kinds[lane]];
        columns.line[lane] = curve.line;
        let mut knot = 0;
        while knot < KNOTS {
            let next = if knot + 1 < KNOTS { knot + 1 } else { knot };
            columns.at[lane][knot] = curve.cost[knot];
            columns.step[lane][knot] = curve.cost[next] - curve.cost[knot];
            knot += 1;
        }
        lane += 1;
    }
    columns
}

/// What the model reads of a plane, a lane a plane: what no line reaches
/// over the count, and the entry of the curves its spread is at and how
/// far along.
#[derive(Clone, Copy)]
pub(in crate::bc7::encode::analytic) struct Reading<S: Simd> {
    pub(in crate::bc7::encode::analytic) line: F<S>,
    pub(in crate::bc7::encode::analytic) knot: U<S>,
    pub(in crate::bc7::encode::analytic) along: F<S>,
}

impl<S: Simd> Reading<S> {
    /// What the model reads of a plane of which no line reaches `line` over
    /// its count, and whose spread is `spread`, its channels' mean weight
    /// `mean`: the curves read at the spread over the mean, at the place
    /// [`Place::of`](super::Place::of) finds.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn of(line: F<S>, spread: F<S>, mean: f32) -> Self {
        let simd = spread.simd;
        // A quotient by 1 is the number itself, to the bit.
        let spread = if mean.to_bits() == 1f32.to_bits() {
            spread
        } else {
            spread / F::splat(simd, mean)
        };
        let small = spread.simd_lt(F::splat(simd, 0.125));
        let bits: U<S> = spread.bitcast();
        let last = U::splat(simd, KNOTS as u32 - 1);
        let knot = ((bits >> 23) - U::splat(simd, 127 - 3 - 1)).min(last);
        let fraction: F<S> =
            ((bits & U::splat(simd, 0x007F_FFFF)) | U::splat(simd, 0x3F80_0000)).bitcast();
        Self {
            line,
            knot: small.select(U::splat(simd, 0), knot),
            along: pick(
                small,
                spread * F::splat(simd, 8.0),
                fraction - F::splat(simd, 1.0),
            ),
        }
    }
}

/// The error each of the kinds `kinds` of `curves` predicts for a plane of
/// `n` pixels read at `reading`, its channels' mean weight `mean`:
/// [`Laid::costs`](super::Laid::costs) a lane a plane,
/// nothing for the kinds not asked for. Each lane's entry of a kind's
/// curve is picked out of the kind's 32 by its place among them: by a
/// shuffle where AVX-512 has it, a lane at a time elsewhere
/// (`predict::lanes::entries_at` does the same for three columns).
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn costs<S: Simd>(
    curves: &Columns,
    n: F<S>,
    reading: &Reading<S>,
    mean: f32,
    kinds: [bool; 4],
) -> [F<S>; 4] {
    let simd = n.simd;
    let mut costs = [F::splat(simd, 0.0); 4];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        // The bytes of each lane's entry: four from four times its place.
        let first = reading.knot << 2;
        let bytes = first | (first << 8) | (first << 16) | (first << 24);
        let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
        for kind in 0..4 {
            if kinds[kind] {
                let at = entries(simd, &curves.at[kind], indices);
                let step = entries(simd, &curves.step[kind], indices);
                let read = at + reading.along * step;
                // A product by 1 is the number itself, to the bit.
                let per = F::splat(simd, mean) * read;
                costs[kind] = F::splat(simd, curves.line[kind]) * reading.line + n * per;
            }
        }
        return costs;
    }
    // Elsewhere each lane's entries read a lane at a time: the same numbers.
    let knots: [u32; LANES] = reading.knot.into();
    for kind in 0..4 {
        if kinds[kind] {
            let (mut at, mut step) = ([0f32; LANES], [0f32; LANES]);
            for (lane, &knot) in knots.iter().enumerate() {
                let knot = (knot & 31) as usize;
                at[lane] = curves.at[kind][knot];
                step[lane] = curves.step[kind][knot];
            }
            let read = F::from_slice(simd, &at) + reading.along * F::from_slice(simd, &step);
            let per = F::splat(simd, mean) * read;
            costs[kind] = F::splat(simd, curves.line[kind]) * reading.line + n * per;
        }
    }
    costs
}
