//! Reading an image's blocks for the fits, up to sixteen of a row at a time
//! ([`batch`]).
//!
//! The pixels of a block's row lie side by side in the image. Each sixteen
//! bytes, a row of one block, are put in the order of their channels, four
//! values of each together, so that a channel's four are one word; and then a
//! word of each block makes a vector. Where the image has fewer than sixteen
//! whole blocks left, what it has is copied out first, and the pixels it lacks
//! don't count.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{u8x16, u8x64, u32x16};

use super::alpha::Alphas;
use super::fit::{Batch, LANES, codes};
use super::settings::LeftOut;
use crate::encode::color::source::Order;
use crate::pixels::Pixels;

/// The pixels of a row of a batch.
const ACROSS: usize = 4 * LANES;

/// Reads the `count` blocks of a row whose first has its top left pixel at
/// `at`, across and down, in `pixels` into `batch`. The colour of the pixels
/// `left_out` doesn't count. Where `alphas` are given, reads the pixels' into
/// them too; those of pixels of three bytes are left as they are.
///
/// The image has some pixel of each of them.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn batch<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    at: [usize; 2],
    count: usize,
    left_out: Option<LeftOut>,
    alphas: Option<&mut Alphas>,
    batch: &mut Batch,
) {
    // What tells the ways apart is settled here, once a batch.
    let none = LeftOut::Clear;
    match (Order::of(pixels), left_out) {
        (Order::Rgba, None) => of::<S, 4, 0, false>(simd, pixels, at, count, none, alphas, batch),
        (Order::Rgba, Some(those)) => {
            of::<S, 4, 0, true>(simd, pixels, at, count, those, alphas, batch);
        }
        (Order::Bgra, None) => of::<S, 4, 2, false>(simd, pixels, at, count, none, alphas, batch),
        (Order::Bgra, Some(those)) => {
            of::<S, 4, 2, true>(simd, pixels, at, count, those, alphas, batch);
        }
        // Every pixel of three bytes is opaque.
        (Order::Rgb, _) => of::<S, 3, 0, false>(simd, pixels, at, count, none, None, batch),
    }
}

/// The pixels the image `pixels` has of the `count` blocks from `at` on, across
/// and down.
#[inline(always)]
pub(crate) fn there(pixels: &Pixels<'_>, [left, top]: [usize; 2], count: usize) -> [usize; 2] {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    [(width - left).min(4 * count), (height - top).min(4)]
}

/// [`batch`] of pixels of `SIZE` bytes, whose channels are red, green and
/// blue, or with `RED` of 2, blue, green and red; and with `ALPHA`, alpha
/// after them, by which those `left_out` are told.
#[cfg_attr(not(debug_assertions), inline(always))]
fn of<S: Simd, const SIZE: usize, const RED: usize, const ALPHA: bool>(
    simd: S,
    pixels: &Pixels<'_>,
    [left, top]: [usize; 2],
    count: usize,
    left_out: LeftOut,
    mut alphas: Option<&mut Alphas>,
    batch: &mut Batch,
) {
    batch.all_count();
    if let Some(alphas) = alphas.as_deref_mut() {
        alphas.clear = 0;
    }
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let mut clear = u32x16::splat(simd, 0);
    if left + ACROSS <= width && top + 4 <= height {
        for y in 0..4 {
            let from = &pixels.data[(top + y) * pixels.stride + left * SIZE..];
            let (at, alphas) = ((y, 4 * count), alphas.as_deref_mut());
            clear |= row::<S, SIZE, RED, ALPHA>(simd, from, at, left_out, alphas, batch);
        }
        if ALPHA && batch.weighted {
            clear.store_array(&mut batch.clear);
        }
        return;
    }
    let [across, down] = there(pixels, [left, top], count);
    for y in 0..4 {
        let mut copied = [0; 4 * ACROSS];
        let there = if y < down { across } else { 0 };
        if there != 0 {
            let from = (top + y) * pixels.stride + left * SIZE;
            copied[..there * SIZE].copy_from_slice(&pixels.data[from..][..there * SIZE]);
        }
        let (at, alphas) = ((y, there), alphas.as_deref_mut());
        clear |= row::<S, SIZE, RED, ALPHA>(simd, &copied, at, left_out, alphas, batch);
    }
    clear.store_array(&mut batch.clear);
    for y in 0..4 {
        batch.absent(y, if y < down { across } else { 0 }, count);
    }
    batch.fill(count);
}

/// Reads the row `y` of a batch, whose first `there` pixels are the image's,
/// from the first bytes of `from`, and gives its transparent pixels, both bits
/// of each one's code.
#[cfg_attr(not(debug_assertions), inline(always))]
fn row<S: Simd, const SIZE: usize, const RED: usize, const ALPHA: bool>(
    simd: S,
    from: &[u8],
    (y, there): (usize, usize),
    left_out: LeftOut,
    alphas: Option<&mut Alphas>,
    batch: &mut Batch,
) -> u32x16<S> {
    let [a, b, c, d] = if SIZE == 3 {
        threes(simd, &from[..3 * ACROSS])
    } else {
        fours(simd, &from[..4 * ACROSS])
    };
    // The first and third channels of each block, and the second and fourth.
    let (even, later_even) = (a.unzip_low(b), c.unzip_low(d));
    let (odd, later_odd) = (a.unzip_high(b), c.unzip_high(d));
    let first = even.unzip_low(later_even).bitcast::<u8x64<S>>();
    let green = odd.unzip_low(later_odd).bitcast::<u8x64<S>>();
    let third = even.unzip_high(later_even).bitcast::<u8x64<S>>();
    first.store_array(&mut batch.rows[RED][y]);
    green.store_array(&mut batch.rows[1][y]);
    third.store_array(&mut batch.rows[2 - RED][y]);
    let alpha = odd.unzip_high(later_odd).bitcast::<u8x64<S>>();
    if let Some(alphas) = alphas {
        alpha.store_array(&mut alphas.rows[y]);
        if ALPHA {
            let clear = alpha.simd_eq(u8x64::splat(simd, 0)).to_bitmask();
            let own = u64::MAX.checked_shr(64 - there as u32).unwrap_or(0);
            alphas.clear += (clear & own).count_ones();
        }
    }
    if ALPHA {
        let (least, transparent) = match left_out {
            LeftOut::Transparent(cutoff) => (cutoff, true),
            LeftOut::Clear => (1, false),
        };
        let opaque = alpha.simd_ge(u8x64::splat(simd, least));
        if !opaque.all_true() {
            let (none, all) = (u8x64::splat(simd, 0), u8x64::splat(simd, 255));
            opaque.select(all, none).store_array(&mut batch.counts[y]);
            batch.weighted = true;
            if !transparent {
                // Black, so that a block doesn't turn on a colour that no one
                // sees.
                let shown = opaque.select(all, none);
                (first & shown).store_array(&mut batch.rows[RED][y]);
                (green & shown).store_array(&mut batch.rows[1][y]);
                (third & shown).store_array(&mut batch.rows[2 - RED][y]);
                return u32x16::splat(simd, 0);
            }
            return codes(simd, opaque.select(none, all)) << (8 * y as u32);
        }
    }
    u32x16::splat(simd, 0)
}

/// The 64 pixels of `row`, of four bytes each, a block's in the order of
/// their channels: four words a block.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fours<S: Simd>(simd: S, row: &[u8]) -> [u32x16<S>; 4] {
    const BY_CHANNEL: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    let by_channel = u8x64::block_splat(u8x16::load_array_ref(simd, &BY_CHANNEL));
    let chunks = row.as_chunks::<64>().0;
    let mut words = [u32x16::splat(simd, 0); 4];
    for (words, chunk) in words.iter_mut().zip(chunks) {
        let bytes = u8x64::load_array_ref(simd, chunk);
        *words = bytes.swizzle_dyn_within_blocks(by_channel).bitcast();
    }
    words
}

/// The same of pixels of three bytes each, whose fourth channel is nothing.
#[cfg_attr(not(debug_assertions), inline(always))]
fn threes<S: Simd>(simd: S, row: &[u8]) -> [u32x16<S>; 4] {
    const BY_CHANNEL: [u8; 16] = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, 0, 0, 0, 0];
    let by_channel = u8x16::load_array_ref(simd, &BY_CHANNEL);
    let mut wide = [[0; 64]; 4];
    let blocks = wide
        .iter_mut()
        .flat_map(|wide| wide.as_chunks_mut::<16>().0);
    for (n, wide) in blocks.enumerate() {
        // Twelve bytes are read as sixteen where the row has them.
        let bytes = if let Some(bytes) = row.get(12 * n..12 * n + 16) {
            u8x16::from_slice(simd, bytes)
        } else {
            let mut bytes = [0; 16];
            bytes[..12].copy_from_slice(&row[12 * n..]);
            u8x16::from_slice(simd, &bytes)
        };
        simd.swizzle_dyn_u8x16(bytes, by_channel).store_array(wide);
    }
    [
        u8x64::load_array_ref(simd, &wide[0]).bitcast(),
        u8x64::load_array_ref(simd, &wide[1]).bitcast(),
        u8x64::load_array_ref(simd, &wide[2]).bitcast(),
        u8x64::load_array_ref(simd, &wide[3]).bitcast(),
    ]
}
