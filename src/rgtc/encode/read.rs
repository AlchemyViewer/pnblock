//! Reading an image's blocks for the fits: a channel or two of its pixels,
//! sixteen blocks of a row at a time where the image has all of their pixels,
//! as [`floats`] or as [`bytes`], and one at a time at its edges
//! ([`Slot::block`]).

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, u8x16, u8x64, u32x16};

use super::fit::bytes::ByteBatch;
use super::fit::floats::FloatBatch;
use super::fit::{Batch, LANES};
use super::values::{Source, Values};
use crate::pixels::{PixelFormat, Pixels};

/// Where a channel's values lie in a pixel, and what they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) source: Source,
    /// The first of a value's bytes in its pixel; or none for a channel the
    /// image lacks, whose values are all the greatest.
    pub(crate) at: Option<u8>,
}

impl Slot {
    /// The value of the pixel `x` across and `y` down in `pixels`.
    fn value(self, pixels: &Pixels<'_>, x: usize, y: usize) -> i32 {
        let Some(at) = self.at else {
            return self.source.top();
        };
        let from = y * pixels.stride + x * pixels.format.bytes_per_pixel() + usize::from(at);
        let wide = || [pixels.data[from], pixels.data[from + 1]];
        match self.source {
            Source::Unorm8 => i32::from(pixels.data[from]),
            Source::Snorm8 => i32::from(pixels.data[from] as i8),
            Source::Unorm16 => i32::from(u16::from_le_bytes(wide())),
            Source::Snorm16 => i32::from(i16::from_le_bytes(wide())),
        }
    }

    /// The channel's values in the block whose top left pixel is `left`
    /// across and `top` down in `pixels`. A pixel the image lacks has a
    /// weight of 0, and the value of the nearest it has.
    pub(crate) fn block(self, pixels: &Pixels<'_>, left: usize, top: usize) -> Values {
        let (width, height) = (pixels.width as usize, pixels.height as usize);
        let place = |pixel: usize| (left + pixel % 4, top + pixel / 4);
        let values = core::array::from_fn(|pixel| {
            let (x, y) = place(pixel);
            self.value(pixels, x.min(width - 1), y.min(height - 1))
        });
        let weights = core::array::from_fn(|pixel| {
            let (x, y) = place(pixel);
            u8::from(x < width && y < height)
        });
        Values::new(self.source, values, weights)
    }
}

/// The bytes of the row `y` down from `top` of sixteen blocks, the first of
/// them `left` across, in `pixels` of `SIZE` bytes each, which has them all.
#[inline(always)]
fn row<'a, const SIZE: usize>(pixels: &Pixels<'a>, [left, top]: [usize; 2], y: usize) -> &'a [u8] {
    &pixels.data[(top + y) * pixels.stride + left * SIZE..][..4 * LANES * SIZE]
}

/// [`Batch::read`] of values of 16 bits, as floats.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn floats<S: Simd, const CHANNELS: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    at: [usize; 2],
    batches: &mut [FloatBatch; CHANNELS],
) {
    for batch in batches.iter_mut() {
        batch.clear();
    }
    match pixels.format.bytes_per_pixel() {
        2 => floats_of::<S, CHANNELS, 2>(simd, pixels, slots, at, batches),
        _ => floats_of::<S, CHANNELS, 4>(simd, pixels, slots, at, batches),
    }
}

/// [`floats`] of pixels of `SIZE` bytes, two or four.
#[cfg_attr(not(debug_assertions), inline(always))]
fn floats_of<S: Simd, const CHANNELS: usize, const SIZE: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    at: [usize; 2],
    batches: &mut [FloatBatch; CHANNELS],
) {
    let a_word = 4 / SIZE;
    for y in 0..4 {
        let words = words::<S, SIZE>(simd, row::<SIZE>(pixels, at, y));
        for x in 0..4 {
            let word = words[x / a_word];
            for channel in 0..CHANNELS {
                let slot = &slots[channel];
                let first = 8 * u32::from(slot.at.unwrap_or(0));
                let shift = 8 * (SIZE * (x % a_word)) as u32 + first;
                let steps = steps(simd, slot.source, word, shift);
                steps.store_array(&mut batches[channel].steps[4 * y + x]);
            }
        }
    }
}

/// [`Batch::read`] of values of 8 bits, as the bytes they are.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn bytes<S: Simd, const CHANNELS: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    at: [usize; 2],
    batches: &mut [ByteBatch; CHANNELS],
) {
    for batch in batches.iter_mut() {
        batch.clear();
    }
    match pixels.format.bytes_per_pixel() {
        1 => bytes_of::<S, CHANNELS, 1>(simd, pixels, slots, at, batches),
        2 => bytes_of::<S, CHANNELS, 2>(simd, pixels, slots, at, batches),
        3 => bytes_of::<S, CHANNELS, 3>(simd, pixels, slots, at, batches),
        _ => bytes_of::<S, CHANNELS, 4>(simd, pixels, slots, at, batches),
    }
}

/// [`bytes`] of pixels of `SIZE` bytes, from one to four.
#[cfg_attr(not(debug_assertions), inline(always))]
fn bytes_of<S: Simd, const CHANNELS: usize, const SIZE: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    at: [usize; 2],
    batches: &mut [ByteBatch; CHANNELS],
) {
    for y in 0..4 {
        let row = row::<SIZE>(pixels, at, y);
        let mut wide = [0; 16 * LANES];
        if SIZE == 3 {
            spread(simd, row, &mut wide);
        }
        for channel in 0..CHANNELS {
            let (slot, batch) = (&slots[channel], &mut batches[channel]);
            let mut plane = if SIZE == 3 {
                // Each has been given a fourth byte of 255.
                plane::<S, 4>(simd, &wide, slot.at.unwrap_or(3))
            } else {
                plane::<S, SIZE>(simd, row, slot.at.unwrap_or(0))
            };
            if slot.source.signed() {
                // -128 means -127, which is 0 here.
                plane ^= u8x64::splat(simd, 128);
                plane = plane.saturating_sub(u8x64::splat(simd, 1));
            }
            plane.store_array(&mut batch.rows[y]);
        }
    }
}

/// The byte `at` of each of the 64 pixels of `row`, of `SIZE` bytes each: one,
/// two or four.
#[cfg_attr(not(debug_assertions), inline(always))]
fn plane<S: Simd, const SIZE: usize>(simd: S, row: &[u8], at: u8) -> u8x64<S> {
    let chunks = row.as_chunks::<64>().0;
    let a = u8x64::load_array_ref(simd, &chunks[0]);
    if SIZE == 1 {
        return a;
    }
    let b = u8x64::load_array_ref(simd, &chunks[1]);
    let even = at.is_multiple_of(2);
    let half = if even {
        a.unzip_low(b)
    } else {
        a.unzip_high(b)
    };
    if SIZE == 2 {
        return half;
    }
    let c = u8x64::load_array_ref(simd, &chunks[2]);
    let d = u8x64::load_array_ref(simd, &chunks[3]);
    let later = if even {
        c.unzip_low(d)
    } else {
        c.unzip_high(d)
    };
    if at < 2 {
        half.unzip_low(later)
    } else {
        half.unzip_high(later)
    }
}

/// The value of 16 bits of `source` that starts `shift` bits up each of
/// `words`, in steps of an endpoint: [`Source::step`], in lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn steps<S: Simd>(simd: S, source: Source, words: u32x16<S>, shift: u32) -> f32x16<S> {
    // To the top of the word, and down again with the sign or with zeros.
    let high = words << (16 - shift);
    let values = if source.signed() {
        let values = high.bitcast::<i32x16<S>>() >> 16;
        f32x16::float_from(values).max(f32x16::splat(simd, -source.top() as f32))
    } else {
        f32x16::float_from(high >> 16)
    };
    values * f32x16::splat(simd, source.per_step())
}

/// The 64 pixels of `row`, of `SIZE` bytes each, two or four, as words of four
/// bytes with a block to a lane: the first word of each block's row in the
/// first, and so on.
#[cfg_attr(not(debug_assertions), inline(always))]
fn words<S: Simd, const SIZE: usize>(simd: S, row: &[u8]) -> [u32x16<S>; 4] {
    let chunks = row.as_chunks::<64>().0;
    let a = u8x64::load_array_ref(simd, &chunks[0]).bitcast::<u32x16<S>>();
    let b = u8x64::load_array_ref(simd, &chunks[1]).bitcast::<u32x16<S>>();
    if SIZE == 2 {
        let (first, second) = a.deinterleave(b);
        return [first, second, first, second];
    }
    let c = u8x64::load_array_ref(simd, &chunks[2]).bitcast::<u32x16<S>>();
    let d = u8x64::load_array_ref(simd, &chunks[3]).bitcast::<u32x16<S>>();
    let (even, odd) = a.deinterleave(b);
    let (later_even, later_odd) = c.deinterleave(d);
    let (first, third) = even.deinterleave(later_even);
    let (second, fourth) = odd.deinterleave(later_odd);
    [first, second, third, fourth]
}

/// Writes the 64 pixels of `row`, of three bytes each, to `wide`, each with a
/// fourth of 255 after it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn spread<S: Simd>(simd: S, row: &[u8], wide: &mut [u8; 16 * LANES]) {
    const SPREAD: [u8; 16] = [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0];
    const LAST: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    let spread = u8x16::from_slice(simd, &SPREAD);
    let last = u8x16::from_slice(simd, &LAST);
    let blocks = wide.as_chunks_mut::<16>().0.iter_mut();
    for (n, wide) in blocks.enumerate() {
        // Twelve bytes are read as sixteen where the row has them.
        let bytes = if let Some(bytes) = row.get(12 * n..12 * n + 16) {
            u8x16::from_slice(simd, bytes)
        } else {
            let mut bytes = [0; 16];
            bytes[..12].copy_from_slice(&row[12 * n..]);
            u8x16::from_slice(simd, &bytes)
        };
        (simd.swizzle_dyn_u8x16(bytes, spread) | last).store_array(wide);
    }
}

/// The slots of `CHANNELS` channels of `format`'s pixels, red first and then
/// green, or one of them at `first`; or none where the encoder doesn't read
/// such pixels, `signed` or not.
pub(crate) fn slots<const CHANNELS: usize>(
    format: PixelFormat,
    signed: bool,
    first: usize,
) -> Option<[Slot; CHANNELS]> {
    let narrow = if signed {
        Source::Snorm8
    } else {
        Source::Unorm8
    };
    let wide = if signed {
        Source::Snorm16
    } else {
        Source::Unorm16
    };
    // The bytes of red, green, blue and alpha, for the formats with colours.
    let (source, size, order) = match (format, CHANNELS, signed) {
        (PixelFormat::R8, 1, _) | (PixelFormat::Rg8, 2, _) => (narrow, 1, None),
        (PixelFormat::R16, 1, _) | (PixelFormat::Rg16, 2, _) => (wide, 2, None),
        (PixelFormat::Rgba8, _, false) => (narrow, 1, Some([Some(0), Some(1), Some(2), Some(3)])),
        (PixelFormat::Bgra8, _, false) => (narrow, 1, Some([Some(2), Some(1), Some(0), Some(3)])),
        (PixelFormat::Rgb8, _, false) => (narrow, 1, Some([Some(0), Some(1), Some(2), None])),
        _ => return None,
    };
    Some(core::array::from_fn(|channel| Slot {
        source,
        at: match order {
            Some(order) => order[first + channel],
            None => Some(size * channel as u8),
        },
    }))
}
