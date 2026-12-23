//! How far the alpha of sixteen blocks of BC2 or BC3 decodes from the pixels':
//! what a report adds to the colours' error, which the fit gives.
//!
//! BC2's follows from the pixels alone. BC3's is worked out from the blocks:
//! the encoder of BC4 knows how far off its own are, but as BC4 decodes, to
//! fractions of a step, and BC3's alpha is rounded to eight bits.

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{i16x32, i32x16, u8x16, u8x64, u16x32, u32x16, u64x8};

use super::{Alphas, LANES};
use crate::format::Format;

/// The squared error of the alpha of each of the blocks `run`, up to sixteen
/// of `format`, BC2 or BC3, against the `alphas` of their pixels: of those
/// `there`, the pixels the image has of the run, across and down.
///
/// The blocks are as [`encode`](super::encode) makes them of such alphas.
#[inline(always)]
pub(in crate::s3tc::encode) fn errors<S: Simd>(
    simd: S,
    format: Format,
    alphas: &Alphas,
    there: [usize; 2],
    run: &[[u8; 16]],
) -> [u32; LANES] {
    let mut errors = [0; LANES];
    if format == Format::Bc2 {
        explicit(simd, alphas, &mut errors);
    } else if let Ok(run) = run.try_into() {
        interpolated(simd, alphas, there, run, &mut errors);
    } else {
        few(simd, alphas, there, run, &mut errors);
    }
    errors
}

/// [`errors`] of BC2: an alpha the image lacks is 0 here, and so exact.
#[inline(never)]
fn explicit<S: Simd>(simd: S, alphas: &Alphas, errors: &mut [u32; LANES]) {
    // An alpha whose high four bits are `a` and low four `b` is 17 times `a`,
    // and `b - a` over. Where the two are more than eight apart, the multiple
    // of 17 beside that one is nearer: 17 less that difference away. So how far
    // off the alpha is turns on how far apart they are alone. This is it,
    // squared.
    const SQUARES: [u8; 16] = [0, 1, 4, 9, 16, 25, 36, 49, 64, 64, 49, 36, 25, 16, 9, 4];
    simd.vectorize(
        #[inline(always)]
        || {
            let squares = u8x64::block_splat(u8x16::load_array_ref(simd, &SQUARES));
            let low = u8x64::splat(simd, 15);
            let mut sums = u16x32::splat(simd, 0);
            for row in &alphas.rows {
                let own = u8x64::load_array_ref(simd, row);
                let (a, b) = (own >> 4, own & low);
                let apart = a.max(b) - a.min(b);
                let pairs = squares.swizzle_dyn_within_blocks(apart);
                let pairs = pairs.bitcast::<u16x32<S>>();
                sums += (pairs & u16x32::splat(simd, 0xFF)) + (pairs >> 8);
            }
            let sums = sums.bitcast::<u32x16<S>>();
            let sums = (sums & u32x16::splat(simd, 0xFFFF)) + (sums >> 16);
            sums.store_array(errors);
        },
    );
}

/// [`errors`] of fewer than sixteen blocks of BC3.
#[inline(never)]
fn few<S: Simd>(
    simd: S,
    alphas: &Alphas,
    there: [usize; 2],
    run: &[[u8; 16]],
    errors: &mut [u32; LANES],
) {
    let mut filled = [[0; 16]; LANES];
    filled[..run.len()].copy_from_slice(run);
    interpolated(simd, alphas, there, &filled, errors);
}

/// [`errors`] of sixteen blocks of BC3.
#[inline(never)]
fn interpolated<S: Simd>(
    simd: S,
    alphas: &Alphas,
    [across, down]: [usize; 2],
    run: &[[u8; 16]; LANES],
    errors: &mut [u32; LANES],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            if alike(simd, alphas) {
                return;
            }
            let coded = Coded::of(simd, run);
            let counted = &COUNTED[4 * LANES - across..][..4 * LANES];
            let counted = u8x64::from_slice(simd, counted);
            let mut sums = i32x16::splat(simd, 0);
            for (y, own) in alphas.rows.iter().enumerate() {
                if y < down {
                    let own = u8x64::load_array_ref(simd, own);
                    let got = coded.row(simd, y);
                    let off = own.saturating_sub(got) | got.saturating_sub(own);
                    let pairs = (off & counted).bitcast::<u16x32<S>>();
                    sums += squares(pairs & u16x32::splat(simd, 0xFF));
                    sums += squares(pairs >> 8);
                }
            }
            sums.bitcast::<u32x16<S>>().store_array(errors);
        },
    );
}

/// 255 for as many pixels as a row may have, and 0 for as many.
const COUNTED: [u8; 8 * LANES] = {
    let mut counted = [0; 8 * LANES];
    counted
        .split_at_mut(4 * LANES)
        .0
        .copy_from_slice(&[255; 4 * LANES]);
    counted
};

/// Whether no two of `alphas` are more than seven apart, by how far each is
/// from the first: most of a texture is opaque, or clear. Every effort codes
/// such blocks exactly.
#[cfg_attr(not(debug_assertions), inline(always))]
fn alike<S: Simd>(simd: S, alphas: &Alphas) -> bool {
    let first = u8x64::splat(simd, alphas.rows[0][0]);
    let mut apart = u8x64::splat(simd, 0);
    for row in &alphas.rows {
        let own = u8x64::load_array_ref(simd, row);
        apart |= own.saturating_sub(first) | first.saturating_sub(own);
    }
    // The bits of numbers up to three set none of a greater one.
    apart.simd_le(u8x64::splat(simd, 3)).all_true()
}

/// The squares of a lane's two numbers, of eight bits each, added up.
#[cfg_attr(not(debug_assertions), inline(always))]
fn squares<S: Simd>(x: u16x32<S>) -> i32x16<S> {
    let x = x.bitcast::<i16x32<S>>();
    x.pairwise_dot_product(x)
}

/// The alpha of sixteen blocks of BC3, a block a lane.
struct Coded<S: Simd> {
    /// The block's first four bytes, its endpoints and the first codes, and
    /// the other four.
    words: [u32x16<S>; 2],
    /// What its codes stand for: a byte each of the first four, and of the
    /// others.
    values: [u8x64<S>; 2],
}

impl<S: Simd> Coded<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn of(simd: S, run: &[[u8; 16]; LANES]) -> Self {
        let (quarters, _) = run.as_flattened().as_chunks::<64>();
        let mut halves = [u64x8::splat(simd, 0); 2];
        for (half, two) in halves.iter_mut().zip(quarters.as_chunks::<2>().0) {
            let first = u8x64::load_array_ref(simd, &two[0]).bitcast::<u64x8<S>>();
            let second = u8x64::load_array_ref(simd, &two[1]).bitcast::<u64x8<S>>();
            *half = first.unzip_low(second);
        }
        let [first, second] = halves;
        let (first, second) = first
            .bitcast::<u32x16<S>>()
            .deinterleave(second.bitcast::<u32x16<S>>());
        Self {
            words: [first, second],
            values: Self::values(simd, first),
        }
    }

    /// The values of the blocks whose endpoints are the low bytes of `ends`, by
    /// the arithmetic of the exact profile: whole numbers, rounded to nearest.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn values(simd: S, ends: u32x16<S>) -> [u8x64<S>; 2] {
        let byte = u32x16::splat(simd, 0xFF);
        let (a, b) = (ends & byte, (ends >> 8) & byte);
        // Seven steps between the endpoints, or five, and then 0 and 255.
        let five = a.simd_le(b);
        let steps = five.select(u32x16::splat(simd, 5), u32x16::splat(simd, 7));
        let half = five.select(u32x16::splat(simd, 2), u32x16::splat(simd, 3));
        // A part of 2^16, rounded up: of numbers up to 1788, its products' high
        // bits are the whole quotients.
        let part = five.select(u32x16::splat(simd, 13108), u32x16::splat(simd, 9363));
        let step = b - a;
        // Each value lies in the third byte of its product.
        let mut products = [u32x16::splat(simd, 0); 6];
        let mut sum = a * steps + half;
        for product in &mut products {
            sum += step;
            *product = sum * part;
        }
        let [c, d, e, f, g, h] = products;
        let third = u32x16::splat(simd, 0xFF_0000);
        let last = u32x16::splat(simd, 0xFF00_0000);
        let first = (ends & u32x16::splat(simd, 0xFFFF)) | (c & third) | ((d << 8) & last);
        let low = (e >> 16) | ((f >> 8) & u32x16::splat(simd, 0xFF00));
        let high = five.select(last, (g & third) | ((h << 8) & last));
        [first.bitcast(), (low | high).bitcast()]
    }

    /// What the row `y` of each block decodes to.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn row(&self, simd: S, y: usize) -> u8x64<S> {
        const OWN: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
        let [first, second] = self.words;
        // Twelve bits, three a pixel.
        let row = match y {
            0 => first >> 16,
            1 => (first >> 28) | (second << 4),
            2 => second >> 8,
            _ => second >> 20,
        };
        let row = row & u32x16::splat(simd, 0xFFF);
        // Each pixel's to a byte of its own.
        let pairs = (row | (row << 10)) & u32x16::splat(simd, 0x003F_003F);
        let codes = (pairs | (pairs << 5)) & u32x16::splat(simd, 0x0707_0707);
        let codes = codes.bitcast::<u8x64<S>>();
        let own = u8x64::block_splat(u8x16::load_array_ref(simd, &OWN));
        let at = (codes & u8x64::splat(simd, 3)) | own;
        let [first, others] = self.values;
        codes.simd_ge(u8x64::splat(simd, 4)).select(
            others.swizzle_dyn_within_blocks(at),
            first.swizzle_dyn_within_blocks(at),
        )
    }
}
