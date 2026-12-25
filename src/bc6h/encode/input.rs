//! What an image's values become before any block is fitted to them. The
//! rules are here alone, so every path of the encoder and every instruction
//! set has the same.
//!
//! # The rules
//!
//! | In the image | Unsigned format | Signed format |
//! |---|---|---|
//! | NaN, of either sign | 0 | 0 |
//! | Infinity, or over 65,504 | 65,504 | 65,504 |
//! | Minus infinity, or under -65,504 | 0 | -65,504 |
//! | Any other number under 0 | 0 | As it is |
//! | -0 | +0 | +0 |
//!
//! 65,504 is the greatest half float, and the greatest a block of either
//! format decodes to but for one signed endpoint, which means minus infinity
//! and which no encode writes. Numbers below the least normal half are kept,
//! since the format holds them as well as any.
//!
//! A single float is first rounded to the nearest half, of two as near the
//! even one ([`half`]), which is what the processors' own conversions do.
//!
//! # Values
//!
//! What comes out is the half float's bits as a whole number, or minus the
//! bits of its magnitude ([`value`]). BC6H interpolates such numbers, not the
//! light they stand for, so they are what its blocks are fitted to. They run
//! from -[`MOST`] to [`MOST`], and from 0 in the unsigned format.

#[cfg(test)]
mod tests;

/// The greatest value: 65,504, the greatest finite half float.
pub(crate) const MOST: i16 = 0x7BFF;

/// The bits of infinity as a half float: over them are NaNs'.
const INFINITY: u16 = 0x7C00;

/// The bits of 2^-14 as a single float, the least normal half.
const LEAST_NORMAL: u32 = (127 - 14) << 23;

/// The bits of 2^16 as a single float, which is over every half.
const OVER: u32 = (127 + 16) << 23;

/// The bits of 2^-25 as a single float, halfway to the least half above 0.
const HALFWAY: u32 = (127 - 25) << 23;

/// The value that the half float of the bits `half` has in the format that
/// is signed where `signed` is set.
pub(crate) const fn value(half: u16, signed: bool) -> i16 {
    let magnitude = half & 0x7FFF;
    let negative = half >> 15 != 0;
    if magnitude > INFINITY || negative && !signed {
        return 0;
    }
    let magnitude = if magnitude == INFINITY {
        MOST
    } else {
        magnitude as i16
    };
    if negative { -magnitude } else { magnitude }
}

/// The bits of the half float nearest to `single`, and of two as near those
/// of the even one. A number of 65,520 or more, halfway from the greatest
/// half to where the next would be, becomes infinity, and a NaN stays one.
pub(crate) const fn half(single: f32) -> u16 {
    let bits = single.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let magnitude = bits & 0x7FFF_FFFF;
    let (wide, gone) = if magnitude > f32::INFINITY.to_bits() {
        return sign | INFINITY | 0x200;
    } else if magnitude >= OVER {
        return sign | INFINITY;
    } else if magnitude >= LEAST_NORMAL {
        // Only the exponent's bias differs, and the mantissa's last bits go.
        (magnitude - ((127 - 15) << 23), 13)
    } else if magnitude >= HALFWAY {
        // In steps of 2^-24, the mantissa with its implicit one.
        let exponent = magnitude >> 23;
        ((magnitude & 0x7F_FFFF) | 0x80_0000, 126 - exponent)
    } else {
        return sign;
    };
    // Rounded up by what goes where that is over half a step, or half of one
    // and the step below is odd. A carry out of the mantissa is the next
    // exponent's, as it should be.
    let (whole, rest) = (wide >> gone, wide & ((1 << gone) - 1));
    let halfway = 1 << (gone - 1);
    let up = rest > halfway || rest == halfway && whole & 1 == 1;
    sign | (whole + up as u32) as u16
}
