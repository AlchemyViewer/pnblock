//! What an encode reports beside its error where its settings ask: the
//! blocks that decode further than a threshold from the pixels in some
//! channel, and the pixels' alpha by class.
//!
//! Both are taken after the blocks are written, from the blocks and the
//! pixels alone, so they say the same of every effort and touch none of
//! its code. The blocks are decoded a run of a block row at a time, by
//! their format's decoder ([`Decode`]), into a buffer on the stack, and a
//! whole block of RGBA, BGRA or RGB is held to its decode four rows of
//! sixteen bytes at a time, its pixels in RGBA's order; a block at the
//! image's edge a pixel at a time. [`over`] gives a run's blocks over the
//! threshold, which the count adds up. Where the settings say so, the
//! colour of a pixel whose alpha is 0 puts no block over; the error is of
//! every channel all the same.

use fearless_simd::prelude::*;
use fearless_simd::{Level, u8x16, u8x64, u32x4, u32x16};

use super::source::Order;
use super::texels::{Texels, bgra_rows, rgb_rows};
use super::weigh::Weigh;
use crate::pixels::Pixels;

/// The blocks decoded at a time: a run of a block row, as an image four
/// pixels high.
pub(crate) const RUN: usize = 32;

/// A format's blocks of `BLOCK` bytes, by how they decode.
///
/// A type of each format's own, and not a function: the check's vector code
/// is compiled for each, with its decoder's calls in it.
pub(crate) trait Decode<const BLOCK: usize>: Copy {
    /// Decodes `run`, up to [`RUN`] blocks side by side, into the first
    /// bytes of `decoded` as an image of RGBA8 four pixels high, with
    /// nothing between its rows, on `level`'s instruction set.
    fn decode(self, level: Level, run: &[[u8; BLOCK]], decoded: &mut [u8; RUN * 64]);
}

/// The alpha bytes of a row of four RGBA pixels, a bit a byte.
const ALPHA_LANES: u64 = 0x8888;

/// The largest weight whose squared errors a block sums in 32-bit lanes:
/// sixteen pixels' 255 squared, weighed by it, stay under 2^32.
const LANE_CHANNEL_WEIGHT: u32 = 4096;

/// What puts a block over: a pixel the image has that decodes further than
/// `threshold` from it in a channel of non-zero weight, a channel of
/// colour only where the pixel's alpha is not 0 or `clear_color_ignored`
/// is not set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limit {
    pub(crate) threshold: u8,
    pub(crate) clear_color_ignored: bool,
    /// Whether the error leaves out the colours that `clear_color_ignored`
    /// does, where it is set, or is of every channel all the same.
    pub(crate) error_of_shown: bool,
    /// The alpha under which the format makes a pixel transparent, whatever
    /// it holds: such a pixel puts no block over, and no error is counted of
    /// it. 0 where the format has no such rule.
    pub(crate) cutoff: u8,
}

impl Limit {
    /// What of the block `texels` can put it over, all ones in each channel
    /// of a pixel that is looked at and nothing in the rest: those of non-zero
    /// weight in `weights`.
    pub(crate) fn looked_at(&self, texels: &Texels, weights: &[u32; 4]) -> [[u8; 4]; 16] {
        let mut looked_at = [[0; 4]; 16];
        for (p, (pixel, looked_at)) in texels.rgba.iter().zip(&mut looked_at).enumerate() {
            let shown = texels.has(p) && pixel[3] >= self.cutoff;
            let clear = self.clear_color_ignored && pixel[3] == 0;
            for (c, looked_at) in looked_at.iter_mut().enumerate() {
                if shown && weights[c] != 0 && !(clear && c < 3) {
                    *looked_at = u8::MAX;
                }
            }
        }
        looked_at
    }

    /// Whether the block `texels` is over, its pixels as it decodes
    /// `decoded`, and each channel of non-zero weight in `weights` looked at.
    pub(crate) fn over(
        &self,
        texels: &Texels,
        decoded: &[[u8; 4]; 16],
        weights: &[u32; 4],
    ) -> bool {
        let looked_at = self.looked_at(texels, weights);
        let bytes = texels
            .rgba
            .as_flattened()
            .iter()
            .zip(decoded.as_flattened());
        bytes
            .zip(looked_at.as_flattened())
            .any(|((&pixel, &got), &looked_at)| pixel.abs_diff(got) & looked_at > self.threshold)
    }
}

/// What a check counts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Checks {
    /// Count the blocks over this.
    pub(crate) limit: Option<Limit>,
    /// Count the pixels' alpha by class.
    pub(crate) alpha: bool,
}

/// What a check counted: nothing of what it wasn't asked.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Counted {
    /// The blocks over the limit.
    pub(crate) over: u64,
    /// The pixels whose alpha is 0, is 255, and is in between.
    pub(crate) alpha: [u64; 3],
}

/// Counts what `checks` asks of `blocks`, the image `pixels` encoded
/// `across` a row in the format of `format`, its error counted by `weigh`,
/// decoding and comparing with `level`'s instruction set.
pub(crate) fn check<const BLOCK: usize>(
    level: Level,
    format: impl Decode<BLOCK>,
    pixels: &Pixels<'_>,
    blocks: &[[u8; BLOCK]],
    across: usize,
    weigh: &Weigh,
    checks: Checks,
) -> Counted {
    fearless_simd::dispatch!(level, simd => {
        let mut counted = Counted::default();
        let mut decoded = [0u8; RUN * 64];
        for (row, line) in blocks.chunks(across).enumerate() {
            for (r, run) in line.chunks(RUN).enumerate() {
                let over = run_in(
                    simd,
                    level,
                    format,
                    pixels,
                    run,
                    (r * RUN, row),
                    weigh,
                    checks.limit,
                    checks.alpha.then_some(&mut counted.alpha),
                    None,
                    &mut decoded,
                );
                counted.over += u64::from(over.count_ones());
            }
        }
        counted
    })
}

/// The squared error of `blocks`, the image `pixels` encoded `across` a row in
/// the format of `format`, as they decode, counted by `weigh`; and that of the
/// block with the most. Of the pixels whose alpha is 0, the colours count only
/// where not `shown`.
pub(crate) fn measure<const BLOCK: usize>(
    level: Level,
    format: impl Decode<BLOCK>,
    pixels: &Pixels<'_>,
    blocks: &[[u8; BLOCK]],
    across: usize,
    weigh: &Weigh,
    shown: bool,
) -> (u64, u64) {
    // None is over this.
    let limit = Limit {
        threshold: u8::MAX,
        clear_color_ignored: shown,
        error_of_shown: shown,
        cutoff: 0,
    };
    let swapped = match Order::of(pixels) {
        Order::Rgba => Some(false),
        Order::Bgra => Some(true),
        Order::Rgb => None,
    };
    // An opaque block may have weights of its own.
    let alike = weigh.weights == weigh.opaque;
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let mut decoded = [0u8; RUN * 64];
    let mut errors = [0; RUN];
    let (mut error, mut worst) = (0, 0);
    for (row, line) in blocks.chunks(across).enumerate() {
        let mut column = 0;
        while column < line.len() {
            let run = &line[column..line.len().min(column + RUN)];
            let inside = (width - 4 * column) / 4;
            let whole = if alike && 4 * row + 4 <= height {
                run.len().min(inside) / QUAD * QUAD
            } else {
                0
            };
            let taken = if let (Some(swapped), 1..) = (swapped, whole) {
                let run = &run[..whole];
                format.decode(level, run, &mut decoded);
                let at = 4 * row * pixels.stride + 16 * column;
                let own = (&pixels.data[at..], pixels.stride);
                fearless_simd::dispatch!(level, simd => {
                    apart(simd, own, (swapped, shown), &decoded, whole, &weigh.weights, &mut errors);
                });
                whole
            } else {
                let (at, own) = ((column, row), Some(&mut errors));
                over(
                    level,
                    format,
                    pixels,
                    run,
                    at,
                    weigh,
                    limit,
                    own,
                    &mut decoded,
                );
                run.len()
            };
            for &one in &errors[..taken] {
                error += one;
                worst = worst.max(one);
            }
            column += taken;
        }
    }
    (error, worst)
}

/// The blocks whose rows a vector holds.
const QUAD: usize = 4;

/// Puts in `errors` the squared error of each of the first `count` blocks, a
/// multiple of [`QUAD`], by `weights`: between the pixels of `own`, the first
/// block's first at its start and its rows that many bytes apart, their red
/// and blue `swapped` or not, and `decoded`, as [`Decode`] leaves it. With
/// `shown`, a pixel whose alpha is 0 counts by its alpha alone.
#[inline(always)]
fn apart<S: Simd>(
    simd: S,
    (own, stride): (&[u8], usize),
    (swapped, shown): (bool, bool),
    decoded: &[u8; RUN * 64],
    count: usize,
    weights: &[u32; 4],
    errors: &mut [u64; RUN],
) {
    const SWAP: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    let swap = u8x64::block_splat(u8x16::load_array_ref(simd, &SWAP));
    for (quad, errors) in errors[..count]
        .as_chunks_mut::<QUAD>()
        .0
        .iter_mut()
        .enumerate()
    {
        // A block's four pixels of a row to a vector, their squares summed
        // over its rows: under 2^18.
        let mut sums = [u32x16::splat(simd, 0); QUAD];
        for y in 0..4 {
            let at = 16 * QUAD * quad;
            let own = &own[y * stride + at..][..64];
            let mut own = u8x64::from_slice(simd, own);
            if swapped {
                own = own.swizzle_dyn_within_blocks(swap);
            }
            let got = u8x64::from_slice(simd, &decoded[y * 16 * count + at..][..64]);
            let mut off = own.saturating_sub(got) | got.saturating_sub(own);
            if shown {
                let alpha = u32x16::splat(simd, 0xFF00_0000);
                let clear = (own.bitcast::<u32x16<S>>() & alpha).simd_eq(u32x16::splat(simd, 0));
                let of_alpha = off.bitcast::<u32x16<S>>() & alpha;
                off = clear.select(of_alpha, off.bitcast()).bitcast();
            }
            let (first, last) = off.widen();
            let (a, b) = (first * first).widen();
            let (c, d) = (last * last).widen();
            for (sum, squares) in sums.iter_mut().zip([a, b, c, d]) {
                *sum += squares;
            }
        }
        for (error, sum) in errors.iter_mut().zip(&sums) {
            let mut lanes = [0; 16];
            sum.store_array(&mut lanes);
            *error = 0;
            for (channel, &weight) in weights.iter().enumerate() {
                let sum: u32 = (0..4).map(|pixel| lanes[4 * pixel + channel]).sum();
                *error += u64::from(weight) * u64::from(sum);
            }
        }
    }
}

/// The blocks of `run` over `limit`, a bit each from the lowest: those
/// with a pixel the image `pixels` has that decodes further than its
/// threshold from it in a channel `weigh` counts, its colour left out
/// where its alpha is 0 and `limit` says so.
///
/// `run` is up to [`RUN`] blocks of block row `row`, the first block
/// `column` blocks from the row's start, as an encode wrote them. The run
/// is decoded and held to the pixels with `level`'s instruction set.
/// Where `errors` is given, each of the run's blocks has its squared error
/// as it decodes written there, each channel's counted by the block's
/// weights in `weigh`, over the pixels the image has, every channel of
/// every pixel counted: what an encode's report counts of the block. The
/// run is decoded into `decoded`, which the caller keeps from run to run.
#[expect(
    clippy::too_many_arguments,
    reason = "a run's pixels and blocks, how its error counts, and where it decodes"
)]
pub(crate) fn over<const BLOCK: usize>(
    level: Level,
    format: impl Decode<BLOCK>,
    pixels: &Pixels<'_>,
    run: &[[u8; BLOCK]],
    (column, row): (usize, usize),
    weigh: &Weigh,
    limit: Limit,
    errors: Option<&mut [u64; RUN]>,
    decoded: &mut [u8; RUN * 64],
) -> u32 {
    fearless_simd::dispatch!(level, simd => run_in(simd, level, format, pixels, run, (column, row), weigh, Some(limit), None, errors, decoded))
}

/// Counts into `alpha`, where given, the pixels of `run` by alpha, and
/// gives the blocks of `run` over `limit`, where given, with their
/// errors where `errors` is given, as [`over`] does, decoding them into
/// `decoded`.
#[expect(
    clippy::too_many_arguments,
    reason = "a run's pixels and blocks, how its error counts, and what to count"
)]
#[inline(always)]
fn run_in<S: Simd, const BLOCK: usize>(
    simd: S,
    level: Level,
    format: impl Decode<BLOCK>,
    pixels: &Pixels<'_>,
    run: &[[u8; BLOCK]],
    (column, row): (usize, usize),
    weigh: &Weigh,
    limit: Option<Limit>,
    mut alpha: Option<&mut [u64; 3]>,
    mut errors: Option<&mut [u64; RUN]>,
    decoded: &mut [u8; RUN * 64],
) -> u32 {
    debug_assert!(run.len() <= RUN);
    debug_assert!(errors.is_none() || limit.is_some());
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    // The bytes of the channels the metric weighs, a bit a byte: the
    // same in an opaque block.
    let weighed = (0..16)
        .filter(|&b| weigh.weights[b % 4] != 0)
        .fold(0u64, |m, b| m | 1 << b);
    let wide = 4 * run.len();
    if limit.is_some() {
        format.decode(level, run, decoded);
    }
    let clear_color_ignored = limit.is_some_and(|l| l.clear_color_ignored);
    let error_of_shown = clear_color_ignored && limit.is_some_and(|l| l.error_of_shown);
    let cutoff = limit.map_or(0, |l| l.cutoff);
    let zero = u8x16::splat(simd, 0);
    // The weights a pixel's four channels take, of a block with alpha and
    // of an opaque one, where a block's sums fit 32-bit lanes.
    let fits = |weights: &[u32; 4]| weights.iter().all(|&w| w <= LANE_CHANNEL_WEIGHT);
    let lanes = (fits(&weigh.weights) && fits(&weigh.opaque)).then(|| {
        [
            u32x4::from_slice(simd, &weigh.weights),
            u32x4::from_slice(simd, &weigh.opaque),
        ]
    });
    let full = u8x16::splat(simd, 255);
    let top = 4 * row;
    let mut over = 0u32;
    for k in 0..run.len() {
        let left = 4 * (column + k);
        let whole = left + 4 <= width && top + 4 <= height;
        let rows = match Order::of(pixels) {
            Order::Rgba if whole => {
                let mut rows = [u8x16::splat(simd, 0); 4];
                for (y, row) in rows.iter_mut().enumerate() {
                    let from = (top + y) * pixels.stride + 4 * left;
                    *row = u8x16::from_slice(simd, &pixels.data[from..from + 16]);
                }
                Some(rows)
            }
            Order::Bgra if whole => Some(bgra_rows(simd, pixels, left, top)),
            Order::Rgb if whole => Some(rgb_rows(simd, pixels, left, top)),
            _ => None,
        };
        let Some(rows) = rows else {
            let (off, error) = alone(
                pixels,
                (left, top),
                decoded,
                (4 * wide, 16 * k),
                weigh,
                limit,
                alpha.as_deref_mut(),
            );
            over |= u32::from(off) << k;
            if let Some(errors) = errors.as_deref_mut() {
                errors[k] = error;
            }
            continue;
        };
        if let Some(alpha) = alpha.as_deref_mut() {
            for row in rows {
                let clear = (row.simd_eq(zero).to_bitmask() & ALPHA_LANES).count_ones();
                let opaque = (row.simd_eq(full).to_bitmask() & ALPHA_LANES).count_ones();
                alpha[0] += u64::from(clear);
                alpha[1] += u64::from(opaque);
                alpha[2] += u64::from(4 - clear - opaque);
            }
        }
        if let Some(limit) = limit.map(|l| u8x16::splat(simd, l.threshold)) {
            // The block's weights: an opaque block's where every pixel's
            // alpha is 255.
            let mut opaque = true;
            for row in &rows {
                opaque &= row.simd_eq(full).to_bitmask() & ALPHA_LANES == ALPHA_LANES;
            }
            let weights = if opaque {
                &weigh.opaque
            } else {
                &weigh.weights
            };
            let lanes = lanes.map(|lanes| lanes[usize::from(opaque)]);
            let mut off = 0;
            let mut sum = u32x4::splat(simd, 0);
            let mut error = 0u64;
            for (y, row) in rows.iter().enumerate() {
                let at = y * 4 * wide + 16 * k;
                let got = u8x16::from_slice(simd, &decoded[at..at + 16]);
                let mut diff =
                    simd.saturating_sub_u8x16(*row, got) | simd.saturating_sub_u8x16(got, *row);
                if cutoff != 0 {
                    let alpha = row.bitcast::<u32x4<S>>() >> 24;
                    let shown = alpha.simd_ge(u32x4::splat(simd, u32::from(cutoff)));
                    let none = u32x4::splat(simd, 0);
                    diff = shown.select(diff.bitcast::<u32x4<S>>(), none).bitcast();
                }
                if error_of_shown {
                    let alpha = row.bitcast::<u32x4<S>>() >> 24;
                    let shown = alpha.simd_gt(u32x4::splat(simd, 0));
                    let diffs = diff.bitcast::<u32x4<S>>();
                    let of_alpha = diffs & u32x4::splat(simd, 0xFF00_0000);
                    diff = shown.select(diffs, of_alpha).bitcast();
                }
                let mut beyond = diff.simd_gt(limit).to_bitmask();
                if clear_color_ignored {
                    // Each clear pixel's alpha bit, moved down to its
                    // red's and spread over its red, green and blue.
                    let clear = row.simd_eq(zero).to_bitmask() & ALPHA_LANES;
                    beyond &= !((clear >> 3) * 7);
                }
                off |= beyond;
                if errors.is_none() {
                    continue;
                }
                match lanes {
                    // Squared in 16 bits, weighed in 32, a pixel a vector.
                    Some(w) => {
                        let (a, b) = simd.widen_u8x16(diff);
                        for half in [a, b] {
                            let (p, q) = simd.widen_u16x8(simd.mul_u16x8(half, half));
                            sum = sum + simd.mul_u32x4(p, w) + simd.mul_u32x4(q, w);
                        }
                    }
                    None => {
                        for (c, &d) in diff.as_slice().iter().enumerate() {
                            error += u64::from(weights[c % 4]) * u64::from(d) * u64::from(d);
                        }
                    }
                }
            }
            over |= u32::from(off & weighed != 0) << k;
            if let Some(errors) = errors.as_deref_mut() {
                errors[k] = error + sum.as_slice().iter().map(|&s| u64::from(s)).sum::<u64>();
            }
        }
    }
    over
}

/// Counts into `alpha`, where given, the pixels the image has of the
/// block whose top left pixel is at `(left, top)` in `pixels`, a pixel at
/// a time, and gives whether the block is over `limit`, where given, and
/// its squared error under its weights in `weigh` where `limit` is given:
/// its decode at byte `at` of `decoded`'s rows, `stride` bytes apart.
fn alone(
    pixels: &Pixels<'_>,
    (left, top): (usize, usize),
    decoded: &[u8],
    (stride, at): (usize, usize),
    weigh: &Weigh,
    limit: Option<Limit>,
    alpha: Option<&mut [u64; 3]>,
) -> (bool, u64) {
    let texels = Texels::cut(pixels, left, top);
    let weights = &weigh.at(texels.opaque()).weights;
    if let Some(alpha) = alpha {
        for &[.., a] in texels.present() {
            match a {
                0 => alpha[0] += 1,
                255 => alpha[1] += 1,
                _ => alpha[2] += 1,
            }
        }
    }
    let Some(limit) = limit else {
        return (false, 0);
    };
    let mut got = [[0u8; 4]; 16];
    for (p, got) in got.iter_mut().enumerate() {
        let from = (p / 4) * stride + at + 4 * (p % 4);
        got.copy_from_slice(&decoded[from..from + 4]);
    }
    let mut error = 0u64;
    let shown = |p: &usize| texels.has(*p) && texels.rgba[*p][3] >= limit.cutoff;
    for p in (0..16).filter(shown) {
        let clear = limit.clear_color_ignored && texels.rgba[p][3] == 0;
        for c in 0..4 {
            if limit.error_of_shown && clear && c < 3 {
                continue;
            }
            let d = u64::from(texels.rgba[p][c].abs_diff(got[p][c]));
            error += u64::from(weights[c]) * d * d;
        }
    }
    (limit.over(&texels, &got, weights), error)
}
