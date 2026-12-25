//! Outline: a plane's scatter matrix by its trace, its largest eigenvalue and
//! its axis, a lane a plane: by the power method for three and four channels,
//! and in closed form for one and two. The predictors read their model by the
//! first two, and the fits place their pixels along the third.

use fearless_simd::prelude::*;

use super::assign::part;
use super::{F, M, pick};

/// A plane's scatter matrix in outline, a lane a plane: the lean fit's
/// `Outline`, and the predictor's
/// [`Principal`](super::super::model::Principal).
#[derive(Clone, Copy)]
pub(in crate::bc7::encode::analytic) struct Outline<S: Simd> {
    pub(in crate::bc7::encode::analytic) trace: F<S>,
    pub(in crate::bc7::encode::analytic) l1: F<S>,
    pub(in crate::bc7::encode::analytic) axis: [F<S>; 4],
}

/// The quick fit's axis of the scatter matrices `s` of `N` channels weighed
/// by `w`, a lane a plane, by `turns` multiplications: the same floats by the
/// same operations in the same order. With it the lanes whose trace is
/// not above nothing, a bit each, whose axis is none.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn axis<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> ([F<S>; N], u16) {
    let (trace, first) = greatest_row(s, w);
    let flat = !trace.simd_gt(F::splat(trace.simd, 0.0)).to_bitmask() as u16;
    let (m, mut axis) = column_of(s, trace, &first);
    for _ in 0..turns {
        axis = times(&m, w, &axis);
    }
    (axis, flat)
}

/// The outline [`principal`](super::super::model::principal) finds of the
/// matrix `s` of `N` channels, three or four, weighed by `w`, by `turns`
/// multiplications before the one the eigenvalue is read from, a lane a
/// plane. Its axis is the vector after those turns.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn outline<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> Outline<S> {
    let (trace, column, next) = turned(s, w, turns);
    outline_of(w, trace, (&column, &next), &column)
}

/// The lean fit's `outline_in` of the matrix `s` of `N` channels, weighed by
/// `w`, a lane a plane: of three or four [`outline`], but with the
/// eigenvalue read from the last of the `turns`, and the axis the vector
/// after it; of one or two in closed form.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn outline_ahead<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> Outline<S> {
    if N == 1 {
        return alone(s[0][0], w[0]);
    }
    if N == 2 {
        return paired(&part(s, [0, 1]), &[w[0], w[1]]);
    }
    let (trace, column, next) = turned(s, w, turns.saturating_sub(1));
    outline_of(w, trace, (&column, &next), &next)
}

/// The outline of a plane of one channel whose entry of the scatter
/// matrix is `s`, of weight `w`, in closed form, a lane a plane.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn alone<S: Simd>(s: F<S>, w: F<S>) -> Outline<S> {
    let zero = F::splat(s.simd, 0.0);
    let trace = w * s;
    let trace = pick(something(trace), trace, zero);
    Outline {
        trace,
        l1: trace,
        axis: [F::splat(s.simd, 1.0), zero, zero, zero],
    }
}

/// The outline of a plane of two channels whose part of the scatter
/// matrix is `s`, weighed by `w`, in closed form, a lane a plane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn paired<S: Simd>(
    s: &[[F<S>; 2]; 2],
    w: &[F<S>; 2],
) -> Outline<S> {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    let (a, e) = (w[0] * s[0][0], w[1] * s[1][1]);
    let trace = a + e;
    let some = something(trace);
    let half = F::splat(simd, 0.5) * (a - e);
    let root = (half * half + w[0] * w[1] * s[0][1] * s[0][1]).sqrt();
    let sum = F::splat(simd, 0.5) * trace + root;
    let l1 = pick(sum.simd_lt(trace), sum, trace);
    let (x, y) = (s[0][1] * w[1], l1 - a);
    let first = x.simd_eq(zero) & y.simd_le(zero);
    Outline {
        trace: pick(some, trace, zero),
        l1: pick(some, l1, zero),
        axis: [
            pick(first, F::splat(simd, 1.0), x),
            pick(first, zero, y),
            zero,
            zero,
        ],
    }
}

/// Whether each lane is not at or under nothing, which takes no number as
/// some.
#[cfg_attr(not(debug_assertions), inline(always))]
fn something<S: Simd>(x: F<S>) -> M<S> {
    !x.simd_le(F::splat(x.simd, 0.0))
}

/// The trace of the matrix `s` weighed by `w`, the vector `turns`
/// multiplications make of its greatest row, and that vector one
/// multiplication on.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn turned<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> (F<S>, [F<S>; N], [F<S>; N]) {
    let (trace, first) = greatest_row(s, w);
    let (m, mut column) = column_of(s, trace, &first);
    for _ in 0..turns {
        column = times(&m, w, &column);
    }
    let next = times(&m, w, &column);
    (trace, column, next)
}

/// The outline of planes whose matrices' trace is `trace`, of the axis
/// `along`: the eigenvalue read from the vector `column` and `next`, one
/// multiplication on, by the channels' weights `w`, within the trace;
/// nothing in the lanes whose trace is.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn outline_of<S: Simd, const N: usize>(
    w: &[F<S>; N],
    trace: F<S>,
    (column, next): (&[F<S>; N], &[F<S>; N]),
    along: &[F<S>; N],
) -> Outline<S> {
    let zero = F::splat(trace.simd, 0.0);
    let some = something(trace);
    let mut over = w[0] * column[0] * next[0];
    let mut under = w[0] * column[0] * column[0];
    for k in 1..N {
        over += w[k] * column[k] * next[k];
        under += w[k] * column[k] * column[k];
    }
    let estimate = trace * (over / under);
    let l1 = pick(
        under.simd_gt(zero),
        pick(estimate.simd_lt(trace), estimate, trace),
        zero,
    );
    let mut axis = [zero; 4];
    for k in 0..N {
        axis[k] = pick(some, along[k], zero);
    }
    Outline {
        trace: pick(some, trace, zero),
        l1: pick(some, l1, zero),
        axis,
    }
}

/// The trace of the scatter matrices `s` of `N` channels weighed by `w`, a
/// lane a plane, and the channel whose row, each entry by its channel's
/// weight, is greatest in sum by its own: a mask a channel, the first
/// where none is above nothing. Where the power
/// method begins.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn greatest_row<S: Simd, const N: usize>(s: &[[F<S>; N]; N], w: &[F<S>; N]) -> (F<S>, [M<S>; N]) {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    let mut trace = zero;
    let mut first = [M::from_bitmask(simd, 0); N];
    first[0] = M::from_bitmask(simd, 0xFFFF);
    let mut most = zero;
    for i in 0..N {
        trace += w[i] * s[i][i];
        let mut total = w[0] * s[i][0].abs();
        for k in 1..N {
            total += w[k] * s[i][k].abs();
        }
        let total = w[i] * total;
        let more = total.simd_gt(most);
        most = pick(more, total, most);
        for (k, first) in first.iter_mut().enumerate() {
            *first = if k == i {
                *first | more
            } else {
                *first & !more
            };
        }
    }
    (trace, first)
}

/// The scatter matrices `s` over their trace `trace`, and the column of
/// them the mask `first` picks: what the power method turns.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn column_of<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    trace: F<S>,
    first: &[M<S>; N],
) -> ([[F<S>; N]; N], [F<S>; N]) {
    let simd = trace.simd;
    let scale = F::splat(simd, 1.0) / trace;
    let mut m = *s;
    for row in &mut m {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut column = [F::splat(simd, 0.0); N];
    for (i, column) in column.iter_mut().enumerate() {
        let mut entry = m[i][0];
        for k in 1..N {
            entry = pick(first[k], m[i][k], entry);
        }
        *column = entry;
    }
    (m, column)
}

/// The matrix `m` times the vector `v`, each of its entries first by its
/// weight `w`, in the channels' order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn times<S: Simd, const N: usize>(m: &[[F<S>; N]; N], w: &[F<S>; N], v: &[F<S>; N]) -> [F<S>; N] {
    let mut scaled = *v;
    for k in 0..N {
        scaled[k] = w[k] * v[k];
    }
    let mut out = *v;
    for i in 0..N {
        let mut total = m[i][0] * scaled[0];
        for k in 1..N {
            total += m[i][k] * scaled[k];
        }
        out[i] = total;
    }
    out
}
