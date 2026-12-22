//! Reading an image's blocks for the fits: a channel or two of its pixels,
//! sixteen blocks of a row at a time where the image has all of their
//! pixels ([`whole`]), and one at a time at its edges ([`Slot::block`]).

#[cfg(test)]
mod tests;

use fearless_simd::prelude::*;
use fearless_simd::{f32x16, i32x16, u8x16, u8x64, u32x16};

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

/// Reads the `slots` of the sixteen blocks of a row whose first has its top
/// left pixel `left` across and `top` down in `pixels`, every pixel of
/// which the image has, into a batch each.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn whole<S: Simd, const CHANNELS: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    [left, top]: [usize; 2],
    batches: &mut [Batch; CHANNELS],
) {
    let size = pixels.format.bytes_per_pixel();
    for batch in batches.iter_mut() {
        if batch.weighted {
            batch.weights = [[1.0; LANES]; 16];
            batch.weighted = false;
        }
    }
    for y in 0..4 {
        let row = &pixels.data[(top + y) * pixels.stride + left * size..][..4 * LANES * size];
        let words = if size == 3 {
            spread(simd, row)
        } else {
            words(simd, row)
        };
        // A pixel of three bytes has been given a fourth.
        let bits = 8 * size.next_power_of_two() as u32;
        let a_word = (32 / bits) as usize;
        for x in 0..4 {
            let word = words[x / a_word];
            for (slot, batch) in slots.iter().zip(batches.iter_mut()) {
                let at = u32::from(slot.at.unwrap_or(3));
                let shift = bits * (x % a_word) as u32 + 8 * at;
                let steps = steps(simd, slot.source, word, shift);
                steps.store_array(&mut batch.steps[4 * y + x]);
            }
        }
    }
}

/// The value of `source` that starts `shift` bits up each of `words`, in
/// steps of an endpoint: [`Source::step`], in lanes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn steps<S: Simd>(simd: S, source: Source, words: u32x16<S>, shift: u32) -> f32x16<S> {
    let bits = if source.whole() { 8 } else { 16 };
    // To the top of the word, and down again with the sign or with zeros.
    let high = words << (32 - bits - shift);
    let values = if source.signed() {
        let values = high.bitcast::<i32x16<S>>() >> (32 - bits);
        f32x16::float_from(values).max(f32x16::splat(simd, -source.top() as f32))
    } else {
        f32x16::float_from(high >> (32 - bits))
    };
    if source.whole() {
        values
    } else {
        values * f32x16::splat(simd, source.per_step())
    }
}

/// The 64 pixels of `row`, of one, two or four bytes each, as words of four
/// bytes with a block to a lane: the first word of each block's row in the
/// first, and so on.
#[cfg_attr(not(debug_assertions), inline(always))]
fn words<S: Simd>(simd: S, row: &[u8]) -> [u32x16<S>; 4] {
    let mut words = [u32x16::splat(simd, 0); 4];
    for (word, bytes) in words.iter_mut().zip(row.as_chunks::<64>().0) {
        *word = u8x64::load_array_ref(simd, bytes).bitcast();
    }
    match row.len() / (4 * LANES) {
        1 => words,
        2 => {
            let (first, second) = words[0].deinterleave(words[1]);
            [first, second, first, second]
        }
        _ => {
            let (even, odd) = words[0].deinterleave(words[1]);
            let (later_even, later_odd) = words[2].deinterleave(words[3]);
            let (first, third) = even.deinterleave(later_even);
            let (second, fourth) = odd.deinterleave(later_odd);
            [first, second, third, fourth]
        }
    }
}

/// [`words`] of the 64 pixels of `row`, of three bytes each, with a fourth
/// of 255 after them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn spread<S: Simd>(simd: S, row: &[u8]) -> [u32x16<S>; 4] {
    const SPREAD: [u8; 16] = [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0];
    const LAST: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    let spread = u8x16::from_slice(simd, &SPREAD);
    let last = u8x16::from_slice(simd, &LAST);
    let mut wide = [0; 16 * LANES];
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
    words(simd, &wide)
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
