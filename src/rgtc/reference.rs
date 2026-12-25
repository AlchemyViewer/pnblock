//! The reference decoder of BC4 and BC5: the RGTC chapter's, a block and a
//! field at a time, with no vector code. It is what the fast decoder is
//! held to, and what a target without SIMD runs.
//!
//! A channel's block is two endpoints and sixteen three-bit codes, each of
//! which picks one of eight values from the [palette] the endpoints make.
//! BC5 is two such blocks, red then green. Where the output has channels
//! the format lacks, red is alone in BC4's and red and green in BC5's, the
//! chapter's `(R, 0, 0, 1)` and `(R, G, 0, 1)`.

use super::palette::{self, Value};
use crate::decode::Image;
use crate::pixels::PixelFormat;
use crate::profile::Profile;
use crate::walk;

/// The sixteen codes of a channel's block, in rows from the top left: the
/// 48 bits after its two endpoints, three to a pixel from the lowest.
pub(crate) fn codes(bytes: &[u8; 8]) -> [usize; 16] {
    let mut bits = [0; 8];
    bits[..6].copy_from_slice(&bytes[2..]);
    let bits = u64::from_le_bytes(bits);
    core::array::from_fn(|pixel| (bits >> (3 * pixel)) as usize & 7)
}

/// The sixteen values of a channel's block `bytes`, signed or not, by
/// `profile`'s palette.
pub(crate) fn channel(profile: Profile, signed: bool, bytes: &[u8; 8]) -> [Value; 16] {
    let palette = if signed {
        palette::signed(profile, bytes[0], bytes[1])
    } else {
        palette::unsigned(profile, bytes[0], bytes[1])
    };
    codes(bytes).map(|code| palette[code])
}

/// The bytes of a value in a channel of `pixels`: one, two or four, and
/// how many.
fn put(value: Value, signed: bool, pixels: PixelFormat) -> ([u8; 4], usize) {
    let mut bytes = [0; 4];
    let width = match (pixels, signed) {
        (PixelFormat::R16 | PixelFormat::Rg16, false) => {
            bytes[..2].copy_from_slice(&value.unorm16().to_le_bytes());
            2
        }
        (PixelFormat::R16 | PixelFormat::Rg16, true) => {
            bytes[..2].copy_from_slice(&value.snorm16().to_le_bytes());
            2
        }
        (PixelFormat::R32f | PixelFormat::Rg32f, _) => {
            bytes = value.float().to_le_bytes();
            4
        }
        (_, false) => {
            bytes[0] = value.unorm8();
            1
        }
        (_, true) => {
            bytes[0] = value.snorm8() as u8;
            1
        }
    };
    (bytes, width)
}

/// A pixel of `pixels`, `PIXEL` bytes, from the values of its channels,
/// red and then green where the format has it.
fn pixel<const PIXEL: usize>(values: &[Value], signed: bool, pixels: PixelFormat) -> [u8; PIXEL] {
    let mut out = [0; PIXEL];
    match pixels {
        PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
            // Unsigned only: blue and green are 0 where missing, alpha 1.
            let mut rgba = [0, 0, 0, 255];
            for (to, value) in rgba.iter_mut().zip(values) {
                *to = value.unorm8();
            }
            if pixels == PixelFormat::Bgra8 {
                rgba.swap(0, 2);
            }
            out.copy_from_slice(&rgba[..PIXEL]);
        }
        _ => {
            let mut at = 0;
            for &value in values {
                let (bytes, width) = put(value, signed, pixels);
                out[at..at + width].copy_from_slice(&bytes[..width]);
                at += width;
            }
        }
    }
    out
}

/// Decodes `image`, of BC4 or BC5.
pub(crate) fn image(image: &mut Image<'_>) {
    let (profile, signed, pixels) = (image.profile, image.format.is_signed(), image.pixels);
    if image.format.block_bytes() == 8 {
        let one = |bytes: &[u8; 8]| channel(profile, signed, bytes);
        match pixels.bytes_per_pixel() {
            1 => walk::reference(image, |bytes| {
                one(bytes).map(|value| pixel::<1>(&[value], signed, pixels))
            }),
            2 => walk::reference(image, |bytes| {
                one(bytes).map(|value| pixel::<2>(&[value], signed, pixels))
            }),
            _ => walk::reference(image, |bytes| {
                one(bytes).map(|value| pixel::<4>(&[value], signed, pixels))
            }),
        }
    } else {
        let two = |bytes: &[u8; 16]| {
            let (red, green) = bytes.split_at(8);
            let red = channel(profile, signed, red.try_into().expect("eight bytes"));
            let green = channel(profile, signed, green.try_into().expect("eight bytes"));
            core::array::from_fn::<_, 16, _>(|n| [red[n], green[n]])
        };
        match pixels.bytes_per_pixel() {
            2 => walk::reference(image, |bytes| {
                two(bytes).map(|values| pixel::<2>(&values, signed, pixels))
            }),
            4 => walk::reference(image, |bytes| {
                two(bytes).map(|values| pixel::<4>(&values, signed, pixels))
            }),
            _ => walk::reference(image, |bytes| {
                two(bytes).map(|values| pixel::<8>(&values, signed, pixels))
            }),
        }
    }
}
