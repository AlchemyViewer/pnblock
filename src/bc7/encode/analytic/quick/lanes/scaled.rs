//! Default's fit of the planes of blocks whose pixels count each by scales
//! of their own ([`Visible`](crate::bc7::encode::visible::Visible)): a bin's
//! planes loaded into the lanes with each pixel's colour scale and alpha
//! scale, fitted by the quick recipe's stages with the scales
//! ([`kernel::scaled`](super::super::super::kernel::scaled)), and packed as
//! the other bins' are.
//!
//! A block is Scaled where some pixel shows less than in full, a block
//! whose colour never shows included: its colour is fitted as though every
//! scale were 1 and counts nothing, and its alpha is all its error. The
//! rest are fitted as under the base metric. A plane the kernel hands back,
//! one value that no setting keeps pinned, is fitted alone as under the
//! base metric and its error counted by the scales.

use fearless_simd::prelude::*;

use crate::bc7::block::PBits;
use crate::bc7::encode::fit::planes::Shape;
use crate::bc7::encode::scalar::{interpolate, widen};
use crate::bc7::encode::visible::Scales as Block;
use crate::bptc;
use crate::encode::color::weigh::Weigh;

use super::super::super::Tuning;
use super::super::super::kernel::LANES;
use super::super::super::kernel::load::lanes_in;
use super::super::super::kernel::scaled::{self, Scales};
use super::super::super::quick::Fitted;
use super::super::super::stats::Stats;
use super::fit::{Job, Packer, load, plane_of, share_of};
use super::{F, M, Shown, Work};

/// [`fit`] as a function of its own, made for `simd`'s instruction set, as
/// [`super::fit::group`] is.
#[inline(never)]
pub(super) fn group<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (work, stats, shown): (&mut Work, &mut Stats, &Shown),
    (at, count): (usize, usize),
    shape: Shape,
    tuning: &Tuning,
) {
    simd.vectorize(
        #[inline(always)]
        || fit::<S, N, KIND>(simd, (work, stats, shown), (at, count), shape, tuning),
    );
}

/// Fits the `count` Scaled planes of `work` at `at` in the planes' order,
/// all of `N` channels stored as `shape` and of the settings of the P-bits
/// of row `KIND`, under `tuning`, each block's scales in `shown`, each
/// plane's share of its block and its error by the scales kept in `work`
/// in the same order.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fit<S: Simd, const N: usize, const KIND: usize>(
    simd: S,
    (work, stats, shown): (&mut Work, &mut Stats, &Shown),
    (at, count): (usize, usize),
    shape: Shape,
    tuning: &Tuning,
) {
    let mut jobs = [work.jobs[usize::from(work.order[at])]; LANES];
    for (job, &plane) in jobs.iter_mut().zip(&work.order[at..at + count]) {
        *job = work.jobs[usize::from(plane)];
    }
    // A Scaled plane's weights are its scales alone. Its pixels in arrays
    // of this group's own: Scaled planes are only ever measured.
    let uniform = Weigh::weights([1; 4]);
    let mut x = [[F::splat(simd, 0.0); 16]; N];
    let mut keep = [M::from_bitmask(simd, 0); 16];
    let planes = load::<S, N, false>(simd, work, &jobs, &uniform, (&mut x, &mut keep));
    let scales = scales_of::<S, N>(simd, shown, &jobs);
    let mut codes = [0u8; LANES];
    for (code, job) in codes.iter_mut().zip(&jobs) {
        *code = job.pins;
    }
    let mut packer = Packer {
        work,
        at,
        jobs: &jobs,
        shape,
    };
    let mut alone = scaled::fit::<S, N, KIND>(
        simd,
        (&planes, &scales),
        (&codes, count),
        shape,
        tuning,
        &mut packer,
    );
    // A plane of one value where no setting and index keeps alpha as
    // pinned: fitted alone as under the base metric, its error counted by
    // the scales.
    while alone != 0 {
        let lane = (alone.trailing_zeros() & 15) as usize;
        alone &= alone - 1;
        let job = &jobs[lane];
        let block = usize::from(job.block);
        stats.set(&work.x[block], work.mask[block], &work.moments[block]);
        let fitted = plane_of::<N>(stats, job, shape, &uniform).fit(tuning);
        let bits = share_of::<N>(job, &fitted, shape);
        work.low[at + lane] = bits as u64;
        work.high[at + lane] = (bits >> 64) as u64;
        work.errors[at + lane] = measured::<N>(work, shown, job, &fitted, shape) as u32;
    }
    #[cfg(debug_assertions)]
    for (lane, job) in jobs.iter().enumerate().take(count) {
        check::<N>(work, shown, job, at + lane, shape);
    }
}

/// The error of the block `bytes` as it decodes against the pixels `x`,
/// each pixel's channels counted by its scales `scales`.
pub(in crate::bc7::encode::analytic) fn error_of(
    bytes: &[u8; 16],
    x: &[[u8; 16]; 4],
    scales: &Block,
) -> u64 {
    let decoded = crate::bc7::reference::texels(bytes);
    let mut error = 0u64;
    for (pixel, decoded) in decoded.iter().enumerate() {
        for (channel, &value) in decoded.iter().enumerate() {
            let difference = u64::from(value.abs_diff(x[channel][pixel]));
            let scale = if channel == 3 {
                scales.alpha[pixel]
            } else {
                scales.color[pixel]
            };
            error += u64::from(scale) * difference * difference;
        }
    }
    error
}

/// Each pixel's scales of the blocks of `jobs`, a lane a plane, and which
/// of each plane's channels is alpha.
#[cfg_attr(not(debug_assertions), inline(always))]
fn scales_of<S: Simd, const N: usize>(simd: S, shown: &Shown, jobs: &[Job; LANES]) -> Scales<S, N> {
    let mut color = [&shown[0].color; LANES];
    let mut alpha = [&shown[0].alpha; LANES];
    let mut is_alpha = [0u16; N];
    for (lane, job) in jobs.iter().enumerate() {
        let scales = &shown[usize::from(job.block)];
        color[lane] = &scales.color;
        alpha[lane] = &scales.alpha;
        for (k, is_alpha) in is_alpha.iter_mut().enumerate() {
            if job.channel(k) == 3 {
                *is_alpha |= 1 << lane;
            }
        }
    }
    let mut masks = [M::from_bitmask(simd, 0); N];
    for (mask, &bits) in masks.iter_mut().zip(&is_alpha) {
        *mask = M::from_bitmask(simd, u64::from(bits));
    }
    let mut scales = Scales {
        color: [F::splat(simd, 0.0); 16],
        alpha: [F::splat(simd, 0.0); 16],
        is_alpha: masks,
    };
    lanes_in(simd, color, &mut scales.color);
    lanes_in(simd, alpha, &mut scales.alpha);
    scales
}

/// The error of the plane `job` as `fitted`, stored as `shape`, its
/// pixels counted by their block's scales: decoded as the decoder decodes
/// it.
fn measured<const N: usize>(
    work: &Work,
    shown: &Shown,
    job: &Job,
    fitted: &Fitted,
    shape: Shape,
) -> u64 {
    plane_error::<N>(
        &work.x[usize::from(job.block)],
        &shown[usize::from(job.block)],
        job,
        (&fitted.stored, &fitted.p, &fitted.indices),
        shape,
    )
}

/// The error of a plane of `N` channels of the block of pixels `x`, whose
/// scales are `scales`, as `job` takes it, its ends `stored` over the P-bits
/// `p` and its indices `indices`, stored as `shape`.
fn plane_error<const N: usize>(
    x: &[[u8; 16]; 4],
    scales: &Block,
    job: &Job,
    (stored, p, indices): (&[[u8; 4]; 2], &[u8; 2], &[u8; 16]),
    shape: Shape,
) -> u64 {
    let paired = shape.p != PBits::None;
    let precision = shape.bits + u8::from(paired);
    let wide = |end: usize, k: usize| -> u32 {
        let code = u32::from(stored[end][k]);
        let code = if paired {
            code << 1 | u32::from(p[end])
        } else {
            code
        };
        widen(code, precision)
    };
    let weights = bptc::weights(shape.index_bits);
    let mut error = 0u64;
    for pixel in 0..16 {
        if job.mask >> pixel & 1 == 0 {
            continue;
        }
        let w = u32::from(weights[usize::from(indices[pixel])]);
        for k in 0..N {
            let channel = job.channel(k);
            let decoded = interpolate(wide(0, k), wide(1, k), w);
            let difference = u64::from(decoded.abs_diff(u32::from(x[channel][pixel])));
            let scale = if channel == 3 {
                scales.alpha[pixel]
            } else {
                scales.color[pixel]
            };
            error += u64::from(scale) * difference * difference;
        }
    }
    error
}

/// Holds the error kept for the Scaled plane `job` at `at` to its share's
/// decode, counted by the scales.
#[cfg(debug_assertions)]
fn check<const N: usize>(work: &Work, shown: &Shown, job: &Job, at: usize, shape: Shape) {
    let share = u128::from(work.low[at]) | u128::from(work.high[at]) << 64;
    let (stored, p, indices) = unshare::<N>(job, share, shape);
    let block = usize::from(job.block);
    let error = plane_error::<N>(
        &work.x[block],
        &shown[block],
        job,
        (&stored, &p, &indices),
        shape,
    );
    assert_eq!(
        u64::from(work.errors[at]),
        error,
        "the Scaled plane's error against its decode: {job:?}, {shape:?}"
    );
}

/// The ends, P-bits and indices of the share of its block's bits of the
/// plane `job`, of `N` channels, as [`share_of`] puts them, the anchor's
/// top bit clear.
#[cfg(debug_assertions)]
fn unshare<const N: usize>(
    job: &Job,
    bits: u128,
    shape: Shape,
) -> ([[u8; 4]; 2], [u8; 2], [u8; 16]) {
    let places = job.places();
    let field = |at: u8, width: u8| ((bits >> at) & ((1u128 << width) - 1)) as u8;
    let mut stored = [[0u8; 4]; 2];
    for (k, &at) in places[..N].iter().enumerate() {
        stored[0][k] = field(at, shape.bits);
        stored[1][k] = field(at + shape.bits, shape.bits);
    }
    let mut p = [0u8; 2];
    if shape.p != PBits::None {
        let next = u8::from(shape.p == PBits::Endpoint);
        p = [field(places[4], 1), field(places[4] + next, 1)];
    }
    let anchors = u16::from_le_bytes([places[10], places[11]]);
    let mut indices = [0u8; 16];
    let mut offset = places[5];
    for (pixel, index) in indices.iter_mut().enumerate() {
        let width = shape.index_bits - (anchors >> pixel & 1) as u8;
        if job.mask >> pixel & 1 != 0 {
            *index = field(offset, width);
        }
        offset += width;
    }
    (stored, p, indices)
}
