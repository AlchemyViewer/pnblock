//! Reading an image's blocks for the fits, by [the rules](super::input):
//! sixteen blocks of a row at a time where the image has all of their pixels,
//! and one at a time at its edges ([`batch`]); or one block for the reference
//! search ([`texels`]).

#[cfg(test)]
pub(crate) mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, u8x64, u32x16};

use super::input::{self, MOST};
use super::quick::{Batch, LANES};
use super::texels::Texels;
use crate::pixels::{PixelFormat, Pixels};

type U<S> = u32x16<S>;

/// The values, red, green and blue, of the pixel `x` across and `y` down.
fn color(pixels: &Pixels<'_>, x: usize, y: usize, signed: bool) -> [i16; 3] {
    let size = pixels.format.bytes_per_pixel();
    let pixel = &pixels.data[pixels.start(y) + x * size..][..size];
    let half = |channel: usize| {
        if pixels.format == PixelFormat::Rgba32f {
            let bytes = pixel.as_chunks::<4>().0[channel];
            input::half(f32::from_le_bytes(bytes))
        } else {
            u16::from_le_bytes(pixel.as_chunks::<2>().0[channel])
        }
    };
    [0, 1, 2].map(|channel| input::value(half(channel), signed))
}

/// The block whose top left pixel is `left` across and `top` down. A pixel the
/// image lacks counts for nothing, and has the values of the nearest it has.
pub(crate) fn texels(pixels: &Pixels<'_>, left: usize, top: usize, signed: bool) -> Texels {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let place = |pixel: usize| (left + pixel % 4, top + pixel / 4);
    let mut texels = Texels::uniform(
        &core::array::from_fn(|pixel| {
            let (x, y) = place(pixel);
            color(pixels, x.min(width - 1), y.min(height - 1), signed)
        }),
        signed,
    );
    for pixel in 0..16 {
        let (x, y) = place(pixel);
        if x >= width || y >= height {
            for weights in &mut texels.weights {
                weights[pixel] = 0.0;
            }
        }
    }
    texels
}

/// Reads the `count` blocks from the one whose top left pixel is `left` across
/// and `top` down into `batch`, and the first of them into its other lanes.
#[inline(always)]
pub(crate) fn batch<S: Simd, const SIGNED: bool>(
    simd: S,
    pixels: &Pixels<'_>,
    [left, top]: [usize; 2],
    count: usize,
    batch: &mut Batch,
) {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    if left + 4 * LANES <= width && top + 4 <= height {
        batch.alike = u16::MAX;
        for y in 0..4 {
            let size = pixels.format.bytes_per_pixel();
            let row = &pixels.data[pixels.start(top + y) + left * size..][..4 * LANES * size];
            if pixels.format == PixelFormat::Rgba32f {
                singles::<S, SIGNED>(simd, row, y, batch);
            } else {
                halves::<S, SIGNED>(simd, row, y, batch);
            }
        }
        return;
    }
    for lane in 0..LANES {
        let n = if lane < count { lane } else { 0 };
        let texels = texels(pixels, left + 4 * n, top, SIGNED);
        put(&texels, lane, batch);
    }
}

/// Puts a block in the lane `lane` of `batch`, with its weights, the largest of
/// them made 1.
pub(crate) fn put(texels: &Texels, lane: usize, batch: &mut Batch) {
    let weights = texels.weights.as_flattened();
    let most = weights
        .iter()
        .fold(0.0f64, |most, &weight| most.max(weight));
    let alike = most > 0.0 && weights.iter().all(|&weight| weight >= most);
    batch.alike = batch.alike & !(1 << lane) | u16::from(alike) << lane;
    let over = if most > 0.0 { most } else { 1.0 };
    for channel in 0..3 {
        for pixel in 0..16 {
            batch.values[channel][pixel][lane] = texels.values[channel][pixel] as f32;
            batch.weights[channel][pixel][lane] = (texels.weights[channel][pixel] / over) as f32;
        }
    }
}

/// Reads the row `y` of sixteen blocks from `row`, its pixels as half floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn halves<S: Simd, const SIGNED: bool>(simd: S, row: &[u8], y: usize, batch: &mut Batch) {
    // Two halves a word: a pixel's red and green, and then its blue and alpha.
    let words = lanes::<S, 8>(simd, row);
    let low = U::splat(simd, 0xFFFF);
    for x in 0..4 {
        let [red_green, blue_alpha] = [words[2 * x], words[2 * x + 1]];
        let color = [red_green & low, red_green >> 16, blue_alpha & low];
        store::<S, SIGNED>(simd, color, 4 * y + x, batch);
    }
}

/// Reads the row `y` of sixteen blocks from `row`, its pixels as single
/// floats.
#[cfg_attr(not(debug_assertions), inline(always))]
fn singles<S: Simd, const SIGNED: bool>(simd: S, row: &[u8], y: usize, batch: &mut Batch) {
    let words = lanes::<S, 16>(simd, row);
    for x in 0..4 {
        let color = [
            half(simd, words[4 * x]),
            half(simd, words[4 * x + 1]),
            half(simd, words[4 * x + 2]),
        ];
        store::<S, SIGNED>(simd, color, 4 * y + x, batch);
    }
}

/// Puts the values of `color`, half floats, in the pixel `pixel` of `batch`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn store<S: Simd, const SIGNED: bool>(simd: S, color: [U<S>; 3], pixel: usize, batch: &mut Batch) {
    for (channel, half) in color.into_iter().enumerate() {
        value::<S, SIGNED>(simd, half).store_array(&mut batch.values[channel][pixel]);
    }
}

/// The words of `row`, sixteen blocks' `N` each, one block after another: the
/// first of each block's in the first vector, and so on.
#[cfg_attr(not(debug_assertions), inline(always))]
fn lanes<S: Simd, const N: usize>(simd: S, row: &[u8]) -> [U<S>; N] {
    let mut words = [U::splat(simd, 0); N];
    for (words, bytes) in words.iter_mut().zip(row.as_chunks::<64>().0) {
        *words = u8x64::load_array_ref(simd, bytes).bitcast();
    }
    // Each time the words of even places are put before those of odd ones, a
    // bit of a word's place in its block goes to the vector's.
    for _ in 0..N.trailing_zeros() {
        let mut apart = words;
        for pair in 0..N / 2 {
            let (even, odd) = words[2 * pair].deinterleave(words[2 * pair + 1]);
            apart[pair] = even;
            apart[pair + N / 2] = odd;
        }
        words = apart;
    }
    words
}

/// [`input::value`] of the half floats `half`, in lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn value<S: Simd, const SIGNED: bool>(simd: S, half: U<S>) -> f32x16<S> {
    let zero = U::splat(simd, 0);
    // Past infinity are the NaNs; and, unsigned, all that is under 0.
    let magnitude = if SIGNED {
        half & U::splat(simd, 0x7FFF)
    } else {
        half
    };
    let nothing = magnitude.simd_gt(U::splat(simd, 0x7C00));
    let clean = nothing.select(zero, magnitude.min(U::splat(simd, MOST as u32)));
    let clean = clean.bitcast::<i32x16<S>>();
    if SIGNED {
        let negative = (half << 16).bitcast::<i32x16<S>>() >> 31;
        f32x16::float_from((clean ^ negative) - negative)
    } else {
        f32x16::float_from(clean)
    }
}

/// [`input::half`] of the single floats whose bits are `single`, in lanes; but
/// that every NaN is one with no sign.
#[cfg_attr(not(debug_assertions), inline(always))]
fn half<S: Simd>(simd: S, single: U<S>) -> U<S> {
    let magnitude = single & U::splat(simd, 0x7FFF_FFFF);
    let sign = (single >> 16) & U::splat(simd, 0x8000);
    // A normal half: the exponent's bias, and thirteen bits rounded away.
    let wide = magnitude - U::splat(simd, (127 - 15) << 23);
    let odd = (wide >> 13) & U::splat(simd, 1);
    let normal = (wide + U::splat(simd, 0xFFF) + odd) >> 13;
    // Below them: the sum has a unit of 2^-24, the step of such halves.
    let unit = f32x16::splat(simd, 0.5);
    let small = (magnitude.bitcast::<f32x16<S>>() + unit).bitcast::<U<S>>();
    let small = small - U::splat(simd, 0.5f32.to_bits());
    let least = U::splat(simd, (127 - 14) << 23);
    let half = magnitude.simd_lt(least).select(small, normal);
    let over = magnitude.simd_ge(U::splat(simd, (127 + 16) << 23));
    let half = over.select(U::splat(simd, 0x7C00), half) | sign;
    let nan = magnitude.simd_gt(U::splat(simd, f32::INFINITY.to_bits()));
    nan.select(U::splat(simd, 0x7E00), half)
}
