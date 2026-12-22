//! What a block is fitted to: [`Values`], sixteen values of one channel
//! with a weight for each, and the error of a block against them.
//!
//! # The scale
//!
//! A block decodes to sevenths and fifths of the way between endpoints of
//! 255 or 127 steps, and a [`Source`]'s values have steps of their own. On
//! each source's [`Scale`] all of them are whole numbers, so a squared
//! error is exact, and errors in the two modes compare:
//!
//! | Source | The greatest value, 1 | A value's step | An endpoint's step |
//! |---|---|---|---|
//! | 8 bits, unsigned | 35 * 255 | 35 | 35 |
//! | 8 bits, signed | 35 * 127 | 35 | 35 |
//! | 16 bits, unsigned | 35 * 65,535 | 35 | 35 * 257 |
//! | 16 bits, signed | 5 * 127 * 32,767 | 5 * 127 | 5 * 32,767 |
//!
//! The last is the odd one: 127 does not divide 32,767, so the scale holds
//! both. It needs no factor of 7, which 32,767 has.
//!
//! Every number on a scale is below 2^25 in magnitude. A weight is a byte,
//! so the error of a block is below 2^63.

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
use crate::rgtc::block::Block;
use crate::rgtc::block::Mode;
#[cfg(test)]
use crate::rgtc::palette::signed_end;
use crate::rgtc::palette::{Place, place};

/// What the values of a block were in the image. A signed source is coded
/// in a signed format, and an unsigned one in an unsigned format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// 0 to 255.
    Unorm8,
    /// -127 to 127, and -128, which means -127.
    Snorm8,
    /// 0 to 65,535.
    Unorm16,
    /// -32,767 to 32,767, and -32,768, which means -32,767.
    Snorm16,
}

impl Source {
    /// Whether the values, and the format they are coded in, are signed.
    pub(crate) const fn signed(self) -> bool {
        matches!(self, Self::Snorm8 | Self::Snorm16)
    }

    /// The greatest value.
    pub(crate) const fn top(self) -> i32 {
        match self {
            Self::Unorm8 => 255,
            Self::Snorm8 => 127,
            Self::Unorm16 => 65_535,
            Self::Snorm16 => 32_767,
        }
    }

    /// What a value is multiplied by to be in steps of an endpoint. One
    /// multiplication by it, rounded, is exact at every whole step.
    pub(crate) const fn per_step(self) -> f32 {
        match self {
            Self::Unorm8 | Self::Snorm8 => 1.0,
            Self::Unorm16 => 1.0 / 257.0,
            Self::Snorm16 => 127.0 / 32_767.0,
        }
    }

    /// The image's own `value` in steps of an endpoint.
    pub(crate) fn step(self, value: i32) -> f32 {
        let value = if self.signed() {
            value.max(-self.top())
        } else {
            value
        };
        value as f32 * self.per_step()
    }

    /// Whether every value is a whole number of steps of an endpoint.
    pub(crate) const fn whole(self) -> bool {
        matches!(self, Self::Unorm8 | Self::Snorm8)
    }

    /// The scale the values and a block's palette are whole numbers on.
    pub(crate) const fn scale(self) -> &'static Scale {
        match self {
            Self::Unorm8 => const { &Scale::new(Source::Unorm8, 35 * 255) },
            Self::Snorm8 => const { &Scale::new(Source::Snorm8, 35 * 127) },
            Self::Unorm16 => const { &Scale::new(Source::Unorm16, 35 * 65_535) },
            Self::Snorm16 => const { &Scale::new(Source::Snorm16, 5 * 127 * 32_767) },
        }
    }
}

/// A scale on which a source's values, and all that a block of its format
/// decodes to, are whole numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    /// The channel's least value: 0, or -1 signed.
    pub(crate) least: i32,
    /// The channel's greatest value, 1.
    pub(crate) most: i32,
    /// The least endpoint and the greatest, in endpoints' own steps.
    pub(crate) ends: [i32; 2],
    /// A step of an endpoint.
    pub(crate) end: i32,
    /// A step of a value.
    pub(crate) value: i32,
}

impl Scale {
    /// The scale of `source` on which the greatest value is `most`.
    const fn new(source: Source, most: i32) -> Self {
        let top = if source.signed() { 127 } else { 255 };
        // A seventh and a fifth of an endpoint's step are whole.
        assert!(most % (35 * top) == 0 && most % source.top() == 0);
        let signed = source.signed() as i32;
        Self {
            least: -signed * most,
            most,
            ends: [-signed * top, top],
            end: most / top,
            value: most / source.top(),
        }
    }

    /// The eight values a block in `mode` picks from, its endpoints `ends`
    /// in the order they are stored.
    pub(crate) fn palette(&self, mode: Mode, ends: [i32; 2]) -> [i32; 8] {
        let seven = mode == Mode::Eight;
        core::array::from_fn(|code| match place(code, seven) {
            Place::Mix { k, m } => self.end / m * ((m - k) * ends[0] + k * ends[1]),
            Place::Least => self.least,
            Place::Most => self.most,
        })
    }
}

/// Sixteen values of one channel, in rows from the top left, and how much
/// the squared error of each counts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Values {
    source: Source,
    /// The values on the source's scale.
    scaled: [i32; 16],
    /// 0 for a pixel the image doesn't have.
    weights: [u8; 16],
}

impl Values {
    /// The values `values` of `source`, each as the image has it, whose
    /// errors count by `weights`.
    ///
    /// A value of weight 0 has no say in the block, but is coded as near as
    /// the block allows.
    pub(crate) fn new(source: Source, values: [i32; 16], weights: [u8; 16]) -> Self {
        let scale = source.scale();
        let scaled = values.map(|value| {
            debug_assert!(value <= source.top(), "{value} of {source:?}");
            debug_assert!(value * scale.value >= scale.least - scale.value);
            (value * scale.value).max(scale.least)
        });
        Self {
            source,
            scaled,
            weights,
        }
    }

    /// What the values were in the image.
    pub(crate) fn source(&self) -> Source {
        self.source
    }

    /// The value of `pixel` in steps of an endpoint.
    pub(crate) fn steps(&self, pixel: usize) -> f32 {
        self.source
            .step(self.scaled[pixel] / self.source.scale().value)
    }

    /// These values, their errors counting by `weights` instead.
    #[cfg(test)]
    pub(crate) fn weighed(self, weights: [u8; 16]) -> Self {
        Self { weights, ..self }
    }

    /// The weight of `pixel`.
    pub(crate) fn weight(&self, pixel: usize) -> u8 {
        self.weights[pixel]
    }

    /// The values that count, on the source's scale, and their weights.
    pub(crate) fn counted(&self) -> impl Iterator<Item = (i32, u8)> {
        let pixels = self.scaled.into_iter().zip(self.weights);
        pixels.filter(|&(_, weight)| weight != 0)
    }

    /// The error of `block` as it decodes, by which the tests check the
    /// fits' own accounts.
    #[cfg(test)]
    pub(crate) fn error(&self, block: &Block) -> u64 {
        let signed = self.source.signed();
        let ends = if signed {
            block.ends.map(signed_end)
        } else {
            block.ends.map(i32::from)
        };
        let palette = self.source.scale().palette(block.mode(signed), ends);
        let pixels = self.scaled.iter().zip(&self.weights);
        pixels
            .zip(&block.codes)
            .map(|((&value, &weight), &code)| {
                u64::from(weight) * squared(value, palette[usize::from(code)])
            })
            .sum()
    }

    /// The error with every value coded by the nearest of `palette`, if it
    /// is below `limit`. With `exact`, there is none if a value at the
    /// channel's least or greatest that counts would decode to another.
    pub(crate) fn nearest(&self, palette: &[i32; 8], exact: bool, limit: u64) -> Option<u64> {
        let scale = self.source.scale();
        let mut error = 0;
        for (value, weight) in self.counted() {
            let apart = palette.iter().map(|&entry| squared(value, entry)).min()?;
            if exact && apart != 0 && (value == scale.least || value == scale.most) {
                return None;
            }
            error += u64::from(weight) * apart;
            if error >= limit {
                return None;
            }
        }
        (error < limit).then_some(error)
    }

    /// Each value's code: the nearest of `palette`, and the lowest of codes
    /// as near.
    pub(crate) fn codes(&self, palette: &[i32; 8]) -> [u8; 16] {
        self.scaled.map(|value| {
            (0..8)
                .min_by_key(|&code| squared(value, palette[usize::from(code)]))
                .unwrap_or(0)
        })
    }
}

/// The square of the distance from `a` to `b`, two numbers on a scale.
pub(crate) fn squared(a: i32, b: i32) -> u64 {
    u64::from(a.abs_diff(b)).pow(2)
}
