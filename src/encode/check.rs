//! What an encode reports beside its error where its [`Settings`] ask:
//! the blocks that decode further than a threshold from the pixels in
//! some channel, and the pixels' alpha by class.
//!
//! Both are taken after the blocks are written, from the blocks and the
//! pixels alone, so they say the same of every effort and touch none of
//! its code. The blocks are decoded a run of a block row at a time, into
//! a buffer on the stack, and a whole block of RGBA or RGB is held to its
//! decode four rows of sixteen bytes at a time; a block at the image's
//! edge, or of BGRA, a pixel at a time.
//!
//! [`Settings`]: super::Settings

use fearless_simd::prelude::*;
use fearless_simd::{Level, u8x16};

use super::Report;
use super::texels::{Texels, rgb_rows};
use crate::pixels::{Order, PixelFormat, Pixels};

/// The blocks decoded at a time: a run of a block row, as an image four
/// pixels high.
const RUN: usize = 32;

/// The alpha bytes of a row of four RGBA pixels, a bit a byte.
const ALPHA_LANES: u64 = 0x8888;

/// What a check counts.
#[derive(Clone, Copy, Debug)]
pub(super) struct Checks {
    /// Count the blocks with a pixel off by more than this in a channel
    /// of non-zero weight.
    pub(super) threshold: Option<u8>,
    /// Count the pixels' alpha by class.
    pub(super) alpha: bool,
}

/// Counts into `report` what `checks` asks of `blocks`, the image
/// `pixels` encoded `across` a row, its error counted by `weights`,
/// decoding and comparing with `level`'s instruction set.
pub(super) fn check(
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &[[u8; 16]],
    across: usize,
    weights: &[u32; 4],
    checks: Checks,
    report: &mut Report,
) {
    fearless_simd::dispatch!(level, simd => check_in(simd, level, pixels, blocks, across, weights, checks, report));
}

#[expect(
    clippy::too_many_arguments,
    reason = "an encode's pixels and blocks, how its error counts, and what to count"
)]
#[inline(always)]
fn check_in<S: Simd>(
    simd: S,
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &[[u8; 16]],
    across: usize,
    weights: &[u32; 4],
    checks: Checks,
    report: &mut Report,
) {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    // The bytes of the channels the metric weighs, a bit a byte.
    let weighed = (0..16)
        .filter(|&b| weights[b % 4] != 0)
        .fold(0u64, |m, b| m | 1 << b);
    let threshold = checks.threshold.map(|t| u8x16::splat(simd, t));
    let mut decoded = [0u8; RUN * 64];
    for (row, line) in blocks.chunks(across).enumerate() {
        let top = 4 * row;
        for (r, run) in line.chunks(RUN).enumerate() {
            let wide = 4 * run.len();
            if threshold.is_some() {
                crate::fast::image(
                    level,
                    run,
                    wide,
                    4,
                    &mut decoded,
                    4 * wide,
                    PixelFormat::Rgba8,
                );
            }
            for k in 0..run.len() {
                let left = 4 * (r * RUN + k);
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
                    alone(
                        pixels,
                        (left, top),
                        &decoded,
                        (4 * wide, 16 * k),
                        weights,
                        checks,
                        report,
                    );
                    continue;
                };
                if checks.alpha {
                    let (zero, full) = (u8x16::splat(simd, 0), u8x16::splat(simd, 255));
                    for row in rows {
                        let clear = (row.simd_eq(zero).to_bitmask() & ALPHA_LANES).count_ones();
                        let opaque = (row.simd_eq(full).to_bitmask() & ALPHA_LANES).count_ones();
                        report.alpha[0] += u64::from(clear);
                        report.alpha[1] += u64::from(opaque);
                        report.alpha[2] += u64::from(4 - clear - opaque);
                    }
                }
                if let Some(threshold) = threshold {
                    let mut off = 0;
                    for (y, row) in rows.iter().enumerate() {
                        let at = y * 4 * wide + 16 * k;
                        let got = u8x16::from_slice(simd, &decoded[at..at + 16]);
                        let diff = simd.saturating_sub_u8x16(*row, got)
                            | simd.saturating_sub_u8x16(got, *row);
                        off |= diff.simd_gt(threshold).to_bitmask();
                    }
                    report.over += u64::from(off & weighed != 0);
                }
            }
        }
    }
}

/// Counts what `checks` asks of the block whose top left pixel is at
/// `(left, top)` in `pixels`, a pixel at a time: its decode at byte `at`
/// of `decoded`'s rows, `stride` bytes apart.
fn alone(
    pixels: &Pixels<'_>,
    (left, top): (usize, usize),
    decoded: &[u8],
    (stride, at): (usize, usize),
    weights: &[u32; 4],
    checks: Checks,
    report: &mut Report,
) {
    let texels = Texels::cut(pixels, left, top);
    if checks.alpha {
        for &[.., alpha] in texels.present() {
            match alpha {
                0 => report.alpha[0] += 1,
                255 => report.alpha[1] += 1,
                _ => report.alpha[2] += 1,
            }
        }
    }
    if let Some(threshold) = checks.threshold {
        let off = (0..16).filter(|&p| texels.has(p)).any(|p| {
            let from = (p / 4) * stride + at + 4 * (p % 4);
            let got = &decoded[from..from + 4];
            (0..4).any(|c| weights[c] != 0 && texels.rgba[p][c].abs_diff(got[c]) > threshold)
        });
        report.over += u64::from(off);
    }
}
