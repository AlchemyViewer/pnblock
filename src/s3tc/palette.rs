//! The palettes of S3TC's colour block, a function for each profile: the
//! four colours a block's two-bit codes pick from, made from its two
//! RGB565 endpoints in integers. The reference decoder reads them, and the
//! fast decoder's palettes in lanes are held to them.

#[cfg(test)]
pub(crate) mod tests;

use crate::profile::Profile;

/// An endpoint's three fields: red and blue of five bits, green of six.
pub(crate) const fn fields(color: u16) -> [u32; 3] {
    let color = color as u32;
    [color >> 11, (color >> 5) & 63, color & 31]
}

/// A field of `bits` widened to eight by repeating its top bits below it,
/// as every device measured does.
pub(crate) const fn widen(value: u32, bits: u32) -> u32 {
    (value << (8 - bits)) | (value >> (2 * bits - 8))
}

/// An endpoint widened to eight bits a channel, with an alpha of 255.
pub(crate) const fn wide(color: u16) -> [u32; 4] {
    let [r, g, b] = fields(color);
    [widen(r, 5), widen(g, 6), widen(b, 5), 255]
}

/// The four colours of a block whose endpoints are `color0` and `color1`,
/// RGBA: the endpoints and two thirds between them where `four`, and
/// otherwise the endpoints, their midpoint and transparent black, which
/// BC1 without alpha shows opaque. BC2's and BC3's blocks are always
/// `four`, and BC1's where `color0 > color1`.
pub(crate) fn colours(profile: Profile, color0: u16, color1: u16, four: bool) -> [[u8; 4]; 4] {
    let (e0, e1) = (wide(color0), wide(color1));
    let mut out = [[0; 4]; 4];
    for channel in 0..4 {
        let (a, b) = (e0[channel], e1[channel]);
        let mixed = match profile {
            Profile::Exact => exact(a, b, four),
        };
        out[0][channel] = a as u8;
        out[1][channel] = b as u8;
        out[2][channel] = mixed[0] as u8;
        out[3][channel] = mixed[1] as u8;
    }
    if !four {
        out[3] = [0; 4];
    }
    out
}

/// [`Profile::Exact`]'s colours between the endpoints `a` and `b` of a
/// channel: the exact thirds, or the midpoint, rounded to nearest, halves
/// up.
fn exact(a: u32, b: u32, four: bool) -> [u32; 2] {
    if four {
        [(2 * a + b + 1) / 3, (a + 2 * b + 1) / 3]
    } else {
        [(a + b).div_ceil(2), 0]
    }
}
