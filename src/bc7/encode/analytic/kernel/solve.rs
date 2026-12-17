//! Solve: the endpoints of least squares for a plane's first levels.

use fearless_simd::prelude::*;

use super::F;
use super::assign::Assigned;
use super::{First, Planes, pick};

/// `x` held within 0 and 255, as `f32::clamp` holds it.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn clamp<S: Simd>(x: F<S>) -> F<S> {
    let simd = x.simd;
    let low = x.simd_lt(F::splat(simd, 0.0));
    let high = x.simd_gt(F::splat(simd, 255.0));
    pick(
        low,
        F::splat(simd, 0.0),
        pick(high, F::splat(simd, 255.0), x),
    )
}

/// The real endpoints of least squares that the first assignment
/// `assigned` of the planes `planes` gives: the quick fit's sums of the
/// assignment and its targets, the mean and a step from it along the line
/// where the assignment has more than one level, each held within 0 and
/// 255.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::bc7::encode::analytic) fn quick<S: Simd, const N: usize>(
    simd: S,
    planes: &Planes<'_, S, N>,
    assigned: &Assigned<'_, S, N>,
) -> First<S, N> {
    let zero = F::splat(simd, 0.0);
    let (x, keep) = (planes.x, planes.keep);
    let (n, sum, flat) = (assigned.n, assigned.sum, assigned.flat);
    let weight = assigned.weight;
    // The assignment's sums, `W1`, `W2` and each channel's `w * x`, over
    // the subset: whole numbers under 2^24.
    let (mut w1, mut w2) = (zero, zero);
    let mut wx = [zero; N];
    for (pixel, &weight) in weight.iter().enumerate() {
        let weight = pick(keep[pixel], weight, zero);
        w1 += weight;
        w2 = weight.mul_add(weight, w2);
        for k in 0..N {
            wx[k] = weight.mul_add(x[k][pixel], wx[k]);
        }
    }
    // Each channel's `Q`, `n * wx - s * W1`, and the real endpoints: the
    // mean, and a step from it along the line where the assignment has
    // more than one level.
    let mut q = [zero; N];
    let divisor = n.mul_sub(w2, w1 * w1);
    let one_level = divisor.simd_eq(zero);
    let over = F::splat(simd, 1.0) / (n * divisor);
    let rest = F::splat(simd, 64.0).mul_sub(n, w1);
    let mut targets = [[zero; N]; 2];
    for k in 0..N {
        q[k] = n.mul_sub(wx[k], sum[k] * w1);
        let mean = sum[k] / n;
        let low = mean - (q[k] * w1) * over;
        let high = mean + (q[k] * rest) * over;
        targets[0][k] = clamp(pick(one_level, mean, low));
        targets[1][k] = clamp(pick(one_level, mean, high));
    }
    First {
        n,
        sum,
        w1,
        w2,
        q,
        targets,
        flat,
    }
}
