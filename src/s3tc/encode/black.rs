//! Black for the dark pixels of BC1 without alpha: a block of three colours
//! has an opaque black beside them, which leaves the three to the rest.
//!
//! A block's pixels as dark as each of [`DARK`] are given the black in turn,
//! as [the fits](super::fit) give a transparent pixel its code, and the others
//! are fitted with three colours. The block is kept where its error, that of
//! the dark pixels in it, is less than without. An image that mixes black with
//! bright colours gains several dB by it, and one without such blocks nothing.
//!
//! More tries, between those two or over them, gain a tenth as much again.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{i16x32, i32x16, u8x64, u16x32, u32x16};

use super::fit::{Batch, Fits, How, LANES, Plan, codes};

/// The greatest value of any channel of a dark pixel, for each try.
const DARK: [u8; 2] = [8, 32];

/// `batch` fitted to `plan`, its dark pixels black where a block is nearer
/// so. Its errors are measured, whether or not `how` asks.
#[inline(always)]
pub(crate) fn blocks<S: Simd>(simd: S, batch: &Batch, plan: &Plan, how: &How) -> Fits {
    let how = &How {
        measured: true,
        ..*how
    };
    let mut fits = batch.blocks(simd, plan, how);
    let mut last = [0; LANES];
    for dark in DARK {
        let Some(tried) = Darkened::of(simd, batch, dark, how.weights) else {
            continue;
        };
        // As dark as they are, no more pixels are.
        if tried.batch.clear == last {
            continue;
        }
        last = tried.batch.clear;
        let found = tried.batch.blocks(simd, plan, how);
        for lane in 0..LANES {
            let error = found.errors[lane] + u64::from(tried.errors[lane]);
            if tried.some >> lane & 1 != 0 && error < fits.errors[lane] {
                fits.take(lane, &found, error);
            }
        }
    }
    fits
}

/// A batch whose dark pixels are to be black. A block without any is one of
/// nothing but black, which no search is spent on.
struct Darkened {
    batch: Batch,
    /// The blocks with a dark pixel, a bit each.
    some: u16,
    /// What the dark pixels of each come to: as dark as they are, no more
    /// than 32 bits by any weights.
    errors: [u32; LANES],
}

impl Darkened {
    /// `batch` with the pixels none of whose channels is over `dark`, by
    /// `weights`; none where it has no such pixel.
    #[inline(always)]
    fn of<S: Simd>(simd: S, batch: &Batch, dark: u8, weights: [u32; 3]) -> Option<Self> {
        let none = u8x64::splat(simd, 0);
        let mut counts = [none; 4];
        let mut black = [none; 4];
        let mut clear = u32x16::splat(simd, 0);
        for row in 0..4 {
            let red = u8x64::load_array_ref(simd, &batch.rows[0][row]);
            let green = u8x64::load_array_ref(simd, &batch.rows[1][row]);
            let blue = u8x64::load_array_ref(simd, &batch.rows[2][row]);
            let counted = u8x64::load_array_ref(simd, &batch.counts[row]);
            let is_dark = red.max(green).max(blue).simd_le(u8x64::splat(simd, dark));
            black[row] = is_dark.select(counted, none);
            counts[row] = is_dark.select(none, counted);
            clear |= codes(simd, black[row]) << (8 * row as u32);
        }
        let some = clear.simd_gt(u32x16::splat(simd, 0));
        if !some.any_true() {
            return None;
        }
        let mut errors = i32x16::splat(simd, 0);
        for (rows, weight) in batch.rows.iter().zip(weights) {
            let mut sum = i32x16::splat(simd, 0);
            for row in 0..4 {
                let x = u8x64::load_array_ref(simd, &rows[row]) & black[row];
                let pairs = x.bitcast::<u16x32<S>>();
                let even: i16x32<S> = (pairs & u16x32::splat(simd, 0xFF)).bitcast();
                let odd: i16x32<S> = (pairs >> 8).bitcast();
                sum += even.pairwise_dot_product(even) + odd.pairwise_dot_product(odd);
            }
            errors += sum * i32x16::splat(simd, weight as i32);
        }
        let mut darkened = Self {
            batch: Batch {
                weighted: true,
                ..batch.clone()
            },
            some: some.to_bitmask() as u16,
            errors: [0; LANES],
        };
        errors
            .bitcast::<u32x16<S>>()
            .store_array(&mut darkened.errors);
        let ones = u32x16::splat(simd, u32::MAX);
        some.select(clear, ones)
            .store_array(&mut darkened.batch.clear);
        let some = some
            .select(ones, u32x16::splat(simd, 0))
            .bitcast::<u8x64<S>>();
        for (to, counts) in darkened.batch.counts.iter_mut().zip(counts) {
            (counts & some).store_array(to);
        }
        Some(darkened)
    }
}
