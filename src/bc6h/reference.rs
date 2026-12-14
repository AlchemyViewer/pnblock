//! The reference decoder: section 20.2 of the Khronos Data Format
//! Specification, a block and a step at a time, in integers. It is what the
//! fast decoder is held to, and what a target without SIMD runs.
//!
//! A block decodes in the section's steps:
//!
//! 1. Its fields, as table 135 places them ([`Fields::parse`]).
//! 2. Sign extension: of every endpoint where the format is signed, and of
//!    every endpoint but E0 where the mode is transformed, from the bits
//!    each is stored in.
//! 3. The transform: E0 added to each other endpoint, the sum wrapped at
//!    the mode's endpoint bits (EPB). In the signed format the sum wraps
//!    as a signed number of EPB bits: it is sign-extended from them, as
//!    every endpoint of that format is.
//! 4. Unquantizing to 16 bits, by the section's pseudocode for each
//!    format.
//! 5. Interpolation by the BPTC chapter's equation 2 and its weights,
//!    `((64 - w) * e0 + w * e1 + 32) >> 6`, where a signed value's shift
//!    rounds toward minus infinity.
//! 6. The final scaling to the bits of a half float: `(i * 31) >> 6`
//!    unsigned, and `(|i| * 31) >> 5` with the sign put back signed, but
//!    only on a magnitude that is not zero: -1 gives +0, as graphics
//!    hardware gives it, where the pseudocode taken word for word gives -0.
//!
//! Alpha is 1.0. A block of a reserved mode decodes to (0, 0, 0, 1).

use super::fields::Fields;
use super::tables::MODES;
use crate::decode::walk;
use crate::pixels::PixelFormat;
use crate::tables;

/// 1.0 as a half float: every pixel's alpha.
pub(crate) const ONE: u16 = 0x3C00;

/// `x`, of `bits` bits, sign-extended.
const fn sign_extend(x: i32, bits: u8) -> i32 {
    let unused = 32 - bits as u32;
    (x << unused) >> unused
}

/// The section's unquantization of `x`, an endpoint of `epb` bits once
/// transformed, to 16 bits.
const fn unquantize(x: i32, epb: u8, signed: bool) -> i32 {
    let epb = epb as i32;
    if !signed {
        if epb >= 15 {
            x
        } else if x == 0 {
            0
        } else if x == (1 << epb) - 1 {
            0xFFFF
        } else {
            ((x << 15) + 0x4000) >> (epb - 1)
        }
    } else if epb >= 16 {
        x
    } else {
        let (negative, x) = if x < 0 { (true, -x) } else { (false, x) };
        let unq = if x == 0 {
            0
        } else if x >= (1 << (epb - 1)) - 1 {
            0x7FFF
        } else {
            ((x << 15) + 0x4000) >> (epb - 1)
        };
        if negative { -unq } else { unq }
    }
}

/// The section's final unquantization of an interpolated value `i`: the
/// bits of a half float.
///
/// A signed value that scales to a magnitude of zero, -1, gives +0 and not
/// -0: the sign is put back only on a magnitude that is not zero.
const fn finish(i: i32, signed: bool) -> u16 {
    if signed {
        let magnitude = ((i.abs() * 31) >> 5) as u16;
        if i < 0 && magnitude != 0 {
            magnitude | 0x8000
        } else {
            magnitude
        }
    } else {
        ((i * 31) >> 6) as u16
    }
}

/// The sixteen pixels of the block `bytes`, of the signed format where
/// `signed` is set, as half floats, red, green, blue and alpha, in rows
/// from the top left.
pub(crate) fn texels(bytes: &[u8; 16], signed: bool) -> [[u16; 4]; 16] {
    let Some(fields) = Fields::parse(bytes) else {
        return [[0, 0, 0, ONE]; 16];
    };
    let m = &MODES[fields.row];
    let epb = m.endpoint_bits;

    let mut ends = [[0i32; 3]; 4];
    for (end, values) in ends.iter_mut().enumerate().take(m.endpoints()) {
        for (channel, value) in values.iter_mut().enumerate() {
            let x = i32::from(fields.endpoints[end][channel]);
            let extend = signed || (end > 0 && m.transformed);
            *value = if extend {
                sign_extend(x, m.bits(end, channel))
            } else {
                x
            };
        }
    }
    if m.transformed {
        let base = ends[0];
        for values in ends.iter_mut().take(m.endpoints()).skip(1) {
            for (value, base) in values.iter_mut().zip(base) {
                let wrapped = (base + *value) & ((1 << epb) - 1);
                *value = if signed {
                    sign_extend(wrapped, epb)
                } else {
                    wrapped
                };
            }
        }
    }
    let ends = ends.map(|values| values.map(|x| unquantize(x, epb, signed)));

    let subsets = tables::partition(m.subsets() as u8, fields.partition);
    let weights = tables::weights(m.index_bits());
    core::array::from_fn(|pixel| {
        let subset = usize::from(subsets[pixel]);
        let (low, high) = (ends[2 * subset], ends[2 * subset + 1]);
        let w = i32::from(weights[usize::from(fields.indices[pixel])]);
        let [red, green, blue] = core::array::from_fn(|channel| {
            finish(
                ((64 - w) * low[channel] + w * high[channel] + 32) >> 6,
                signed,
            )
        });
        [red, green, blue, ONE]
    })
}

/// The bits of the single float the half float `half` stands for, which
/// is exactly that value: zeros, values below the least normal half,
/// infinities and NaNs too. A NaN keeps its payload and is made quiet, as
/// the processors' conversions make it.
pub(crate) const fn single(half: u16) -> u32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let magnitude = (half & 0x7FFF) as u32;
    let bits = if magnitude >= 0x7C00 {
        // Infinity, or a NaN.
        let quiet = if magnitude > 0x7C00 { 0x0040_0000 } else { 0 };
        0x7F80_0000 | ((magnitude & 0x3FF) << 13) | quiet
    } else if magnitude >= 0x400 {
        // A normal half: the exponent's bias moves from 15 to 127.
        (magnitude << 13) + ((127 - 15) << 23)
    } else if magnitude == 0 {
        0
    } else {
        // Below the least normal half: `magnitude * 2^-24`, which is a
        // normal single. Its top bit becomes the implicit one.
        let shift = magnitude.leading_zeros() - 21;
        let mantissa = (magnitude << shift) & 0x3FF;
        ((113 - shift) << 23) | (mantissa << 13)
    };
    sign | bits
}

/// Decodes `blocks`, rows of them from the top, of the signed format where
/// `signed` is set, into the `width` by `height` pixels of `out`, whose
/// rows are `stride` bytes apart, as `pixels` lays a pixel out:
/// [`PixelFormat::Rgba16f`] or [`PixelFormat::Rgba32f`]. The caller has
/// checked the sizes.
pub(crate) fn image(
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    signed: bool,
    pixels: PixelFormat,
) {
    if pixels == PixelFormat::Rgba32f {
        walk::reference(blocks, width, height, out, stride, |bytes| {
            texels(bytes, signed).map(|texel| {
                let mut bytes = [0; 16];
                for (to, half) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(texel) {
                    *to = single(half).to_le_bytes();
                }
                bytes
            })
        });
    } else {
        walk::reference(blocks, width, height, out, stride, |bytes| {
            texels(bytes, signed).map(|texel| {
                let mut bytes = [0; 8];
                for (to, half) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(texel) {
                    *to = half.to_le_bytes();
                }
                bytes
            })
        });
    }
}
