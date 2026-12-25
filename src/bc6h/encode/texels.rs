//! What a block is fitted to: [`Texels`], the [values](super::input) of its
//! sixteen pixels and what a squared error in each counts for.
//!
//! The weight is a number for each pixel and channel, not one for each
//! channel. A pixel that the image lacks has none. And a step of a value is
//! worth more light the brighter the value is, so an error counted by the
//! light it makes weighs the channels of a pixel, and the pixels of a block,
//! each its own way.

use super::Fitted;
use crate::bc6h::fields::Fields;
use crate::bc6h::palette::{between, unquantize, value};
use crate::bc6h::tables::MODES;
use crate::bptc;

/// The values of a block and their weights, a channel at a time: red, green
/// and blue, each in rows from the top left.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Texels {
    pub(crate) values: [[i32; 16]; 3],
    /// Zero or more, and finite.
    pub(crate) weights: [[f64; 16]; 3],
    /// Whether the values, and the format they are coded in, are signed.
    pub(crate) signed: bool,
}

impl Texels {
    /// The pixels `pixels`, red, green and blue, with every error counted
    /// alike.
    pub(crate) fn uniform(pixels: &[[i16; 3]; 16], signed: bool) -> Self {
        Self {
            values: core::array::from_fn(|c| pixels.map(|pixel| i32::from(pixel[c]))),
            weights: [[1.0; 16]; 3],
            signed,
        }
    }

    /// The one colour of all the pixels that count, if they are of one. A
    /// channel in which none counts has its first pixel's value.
    pub(crate) fn solid(&self) -> Option<[i16; 3]> {
        let mut color = [0; 3];
        for (color, (values, weights)) in
            color.iter_mut().zip(self.values.iter().zip(&self.weights))
        {
            let mut counted = values.iter().zip(weights).filter(|&(_, &w)| w > 0.0);
            let first = counted.next().map_or(values[0], |(&value, _)| value);
            if counted.any(|(&value, _)| value != first) {
                return None;
            }
            *color = first as i16;
        }
        Some(color)
    }

    /// Which pixels are of another colour than the first, if those that count
    /// are of two colours. One that doesn't count is with the first.
    pub(crate) fn second(&self) -> Option<[bool; 16]> {
        let counts = |pixel: usize| self.weights.iter().any(|weights| weights[pixel] > 0.0);
        let same = |a: usize, b: usize| {
            let mut channels = self.values.iter().zip(&self.weights);
            channels.all(|(values, w)| w[a] <= 0.0 || w[b] <= 0.0 || values[a] == values[b])
        };
        let first = (0..16).find(|&pixel| counts(pixel))?;
        let other = (0..16).find(|&pixel| counts(pixel) && !same(first, pixel))?;
        let with_first = |pixel: usize| !counts(pixel) || same(first, pixel);
        let two = (0..16).all(|pixel| with_first(pixel) || same(other, pixel));
        // The first pixel's index is the one with fewer bits, so the colours
        // are told apart from it.
        let turned = !with_first(0);
        two.then(|| core::array::from_fn(|pixel| with_first(pixel) == turned))
    }

    /// The block `fields`, with its error as it decodes.
    pub(crate) fn measured(&self, fields: Fields) -> Fitted {
        let m = &MODES[fields.row];
        let ends = fields.whole(self.signed);
        let subsets = bptc::partition(m.subsets() as u8, fields.partition);
        let weights = bptc::weights(m.index_bits());
        let mut error = 0.0;
        for channel in 0..3 {
            let ends = ends.map(|end| unquantize(end[channel], m.endpoint_bits, self.signed));
            for pixel in 0..16 {
                let first = 2 * usize::from(subsets[pixel]);
                let weight = i32::from(weights[usize::from(fields.indices[pixel])]);
                let i = between([ends[first], ends[first + 1]], weight);
                error += self.error(channel, pixel, value(i, self.signed));
            }
        }
        Fitted { fields, error }
    }

    /// What it costs for `pixel` to decode to `value` in `channel`.
    #[inline(always)]
    pub(crate) fn error(&self, channel: usize, pixel: usize, value: i32) -> f64 {
        let apart = f64::from(value - self.values[channel][pixel]);
        self.weights[channel][pixel] * (apart * apart)
    }
}
