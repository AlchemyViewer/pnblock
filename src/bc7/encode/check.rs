//! What an encode reports beside its error where its [`Settings`] ask:
//! the blocks that decode further than a threshold from the pixels in
//! some channel, and the pixels' alpha by class.
//!
//! Both are taken after the blocks are written, from the blocks and the
//! pixels alone, so they say the same of every effort and touch none of
//! its code. The blocks are decoded a run of a block row at a time, into
//! a buffer on the stack, and a whole block of RGBA or RGB is held to its
//! decode four rows of sixteen bytes at a time; a block at the image's
//! edge, or of BGRA, a pixel at a time. [`over`] gives a run's blocks over
//! the threshold, which the count adds up. Where the settings say so, the
//! colour of a pixel whose alpha is 0 puts no block over; the error is of
//! every channel all the same.
//!
//! [`Settings`]: super::Settings

use fearless_simd::prelude::*;
use fearless_simd::{Level, u8x16, u32x4};

use super::Report;
use super::texels::{Texels, rgb_rows};
use super::weigh::Weigh;
use crate::pixels::{Order, PixelFormat, Pixels};

/// The blocks decoded at a time: a run of a block row, as an image four
/// pixels high.
pub(crate) const RUN: usize = 32;

/// The alpha bytes of a row of four RGBA pixels, a bit a byte.
const ALPHA_LANES: u64 = 0x8888;

/// The largest weight whose squared errors a block sums in 32-bit lanes:
/// sixteen pixels' 255 squared, weighed by it, stay under 2^32.
const LANE_CHANNEL_WEIGHT: u32 = 4096;

/// What puts a block over: a pixel the image has that decodes further than
/// `threshold` from it in a channel of non-zero weight, a channel of
/// colour only where the pixel's alpha is not 0 or `clear_colour_ignored`
/// is not set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limit {
    pub(crate) threshold: u8,
    pub(crate) clear_colour_ignored: bool,
}

/// What a check counts.
#[derive(Clone, Copy, Debug)]
pub(super) struct Checks {
    /// Count the blocks over this.
    pub(super) limit: Option<Limit>,
    /// Count the pixels' alpha by class.
    pub(super) alpha: bool,
}

/// Counts into `report` what `checks` asks of `blocks`, the image
/// `pixels` encoded `across` a row, its error counted by `weigh`,
/// decoding and comparing with `level`'s instruction set.
pub(super) fn check(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &[[u8; 16]],
    across: usize,
    weigh: &Weigh,
    checks: Checks,
    report: &mut Report,
) {
    fearless_simd::dispatch!(level, simd => {
        let mut alpha = checks.alpha.then_some([0u64; 3]);
        let mut decoded = [0u8; RUN * 64];
        for (row, line) in blocks.chunks(across).enumerate() {
            for (r, run) in line.chunks(RUN).enumerate() {
                let over = run_in(
                    simd,
                    level,
                    pixels,
                    run,
                    (r * RUN, row),
                    weigh,
                    checks.limit,
                    alpha.as_mut(),
                    None,
                    &mut decoded,
                );
                if let Some(count) = &mut report.over {
                    *count += u64::from(over.count_ones());
                }
            }
        }
        if let (Some(alpha), Some(counts)) = (alpha, &mut report.alpha) {
            for (to, from) in counts.iter_mut().zip(alpha) {
                *to += from;
            }
        }
    });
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
/// every pixel counted: what a [`Report`] counts of the block. The run is decoded into `decoded`, which
/// the caller keeps from run to run.
#[expect(
    clippy::too_many_arguments,
    reason = "a run's pixels and blocks, how its error counts, and where it decodes"
)]
pub(crate) fn over(
    level: Level,
    pixels: &Pixels<'_>,
    run: &[[u8; 16]],
    (column, row): (usize, usize),
    weigh: &Weigh,
    limit: Limit,
    errors: Option<&mut [u64; RUN]>,
    decoded: &mut [u8; RUN * 64],
) -> u32 {
    fearless_simd::dispatch!(level, simd => run_in(simd, level, pixels, run, (column, row), weigh, Some(limit), None, errors, decoded))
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
fn run_in<S: Simd>(
    simd: S,
    level: Level,
    pixels: &Pixels<'_>,
    run: &[[u8; 16]],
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
        crate::bc7::fast::image(level, run, wide, 4, decoded, 4 * wide, PixelFormat::Rgba8);
    }
    let clear_colour_ignored = limit.is_some_and(|l| l.clear_colour_ignored);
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
        let rows = match pixels.order {
            Order::Rgba if whole => {
                let mut rows = [u8x16::splat(simd, 0); 4];
                for (y, row) in rows.iter_mut().enumerate() {
                    let from = (top + y) * pixels.stride + 4 * left;
                    *row = u8x16::from_slice(simd, &pixels.data[from..from + 16]);
                }
                Some(rows)
            }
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
                let diff =
                    simd.saturating_sub_u8x16(*row, got) | simd.saturating_sub_u8x16(got, *row);
                let mut beyond = diff.simd_gt(limit).to_bitmask();
                if clear_colour_ignored {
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
    let (mut off, mut error) = (false, 0u64);
    for p in (0..16).filter(|&p| texels.has(p)) {
        let from = (p / 4) * stride + at + 4 * (p % 4);
        let got = &decoded[from..from + 4];
        let seen = if limit.clear_colour_ignored && texels.rgba[p][3] == 0 {
            3..4
        } else {
            0..4
        };
        for c in 0..4 {
            let d = texels.rgba[p][c].abs_diff(got[c]);
            off |= weights[c] != 0 && d > limit.threshold && seen.contains(&c);
            error += u64::from(weights[c]) * u64::from(d) * u64::from(d);
        }
    }
    (off, error)
}

#[cfg(test)]
mod tests {
    use std::vec;
    use std::vec::Vec;

    use fearless_simd::Level;

    use super::{Limit, RUN, over};
    use crate::bc7::encode::weigh::Weigh;
    use crate::bc7::encode::{Effort, Encoder, Metric, Settings};
    use crate::pixels::{PixelFormat, Pixels, PixelsMut};

    /// Each run's mask marks the blocks with a pixel off by more than the
    /// threshold in a weighed channel, the colour of clear pixels left out
    /// where asked, and no other, and its errors are those the encode's
    /// report sums, of every channel either way, at every level the machine
    /// has: on an image of RGBA with some pixels clear and a band opaque,
    /// and its RGB, wider than a run and cut at both edges, with weights the
    /// lanes sum, weights too large for them, and weights of opaque blocks
    /// apart.
    #[test]
    fn a_runs_mask_marks_the_blocks_over_and_no_other() {
        let (width, height) = (150u32, 9u32);
        let mut seed = 0x2545_f491u32;
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let ramp = (i / 4 % width * 3 + i / 4 / width * 11) as u8;
                if i % 4 == 3 && i / 4 % width < 32 {
                    255
                } else if i % 4 == 3 && (i / 4).is_multiple_of(5) {
                    0
                } else if seed >> 29 == 0 {
                    (seed >> 21) as u8
                } else {
                    ramp
                }
            })
            .collect();
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let across = width.div_ceil(4) as usize;
        let count = across * height.div_ceil(4) as usize;
        let best = Level::try_detect().unwrap_or(Level::baseline());
        let levels = [best, Level::baseline(), Level::fallback()];
        let mut clear_left_out = false;
        let rgba8 = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
        let rgb8 = Pixels::rgb8(&rgb, width, height, 3 * width as usize);
        for (pixels, metric) in [
            (rgba8, Metric::Uniform),
            (rgba8, Metric::Weights([3, 5, 1, 0])),
            (rgb8, Metric::Uniform),
            (rgba8, Metric::Weights([65535, 7, 4097, 300])),
            (rgba8, Metric::Perceptual),
            (rgb8, Metric::Perceptual),
        ] {
            let weigh = Weigh::of(metric, Effort::Fastest).counted();
            // The channels weighed, the same in a block of either kind.
            let weights = weigh.weights;
            let mut blocks = vec![0u8; 16 * count];
            let report = Encoder::new(Settings::new(Effort::Fastest).with_metric(metric))
                .encode(pixels, &mut blocks)
                .expect("sizes that agree");
            let mut decoded = vec![0u8; 4 * (width * height) as usize];
            crate::decode(
                crate::Format::Bc7,
                &blocks,
                PixelsMut::new(
                    &mut decoded,
                    width,
                    height,
                    4 * width as usize,
                    PixelFormat::Rgba8,
                ),
            )
            .expect("sizes that agree");
            let (blocks, _) = blocks.as_chunks::<16>();
            for (threshold, clear) in [(0u8, false), (6, false), (20, false), (0, true), (6, true)]
            {
                let limit = Limit {
                    threshold,
                    clear_colour_ignored: clear,
                };
                let mut want = vec![false; count];
                let mut colour_alone = vec![false; count];
                for (n, off) in want.iter_mut().enumerate() {
                    let (bx, by) = (4 * (n % across), 4 * (n / across));
                    for y in by..(by + 4).min(height as usize) {
                        for x in bx..(bx + 4).min(width as usize) {
                            let at = y * width as usize + x;
                            let src: [u8; 4] = if pixels.stride == 3 * width as usize {
                                [rgb[3 * at], rgb[3 * at + 1], rgb[3 * at + 2], 255]
                            } else {
                                rgba[4 * at..4 * at + 4].try_into().unwrap()
                            };
                            let got = &decoded[4 * at..4 * at + 4];
                            let beyond =
                                |c: usize| weights[c] != 0 && src[c].abs_diff(got[c]) > threshold;
                            let hidden = clear && src[3] == 0;
                            *off |= (0..4).any(|c| beyond(c) && !(hidden && c < 3));
                            colour_alone[n] |= hidden && (0..3).any(beyond);
                        }
                    }
                }
                for level in levels {
                    let (mut sum, mut worst) = (0u64, 0u64);
                    let mut decoded = [0u8; RUN * 64];
                    for (row, line) in blocks.chunks(across).enumerate() {
                        for (r, run) in line.chunks(RUN).enumerate() {
                            let mut errors = [u64::MAX; RUN];
                            let mask = over(
                                level,
                                &pixels,
                                run,
                                (r * RUN, row),
                                &weigh,
                                limit,
                                Some(&mut errors),
                                &mut decoded,
                            );
                            assert_eq!(
                                mask,
                                over(
                                    level,
                                    &pixels,
                                    run,
                                    (r * RUN, row),
                                    &weigh,
                                    limit,
                                    None,
                                    &mut decoded,
                                )
                            );
                            for &e in &errors[..run.len()] {
                                sum += e;
                                worst = worst.max(e);
                            }
                            for k in 0..run.len() {
                                let n = row * across + r * RUN + k;
                                assert_eq!(
                                    mask >> k & 1 == 1,
                                    want[n],
                                    "block {n}, over {threshold}, clear {clear}, {level:?}"
                                );
                            }
                            assert_eq!(
                                mask.checked_shr(run.len() as u32).unwrap_or(0),
                                0,
                                "no bit past the run"
                            );
                        }
                    }
                    assert_eq!(
                        (sum, worst),
                        (report.error(), report.worst()),
                        "{metric:?} at {level:?}"
                    );
                }
                assert!(want.iter().any(|&o| o) || threshold == 20);
                clear_left_out |= want.iter().zip(&colour_alone).any(|(&o, &c)| c && !o);
            }
        }
        assert!(
            clear_left_out,
            "some block over only in a clear pixel's colour"
        );
    }
}
