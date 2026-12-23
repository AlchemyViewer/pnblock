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

/// The bits of an endpoint's red, green and blue.
pub(crate) const BITS: [u32; 3] = [5, 6, 5];

/// The four colours of a block whose endpoints are `color0` and `color1`,
/// RGBA: the endpoints and two thirds between them where `four`, and
/// otherwise the endpoints, their midpoint and transparent black, which
/// BC1 without alpha shows opaque. BC2's and BC3's blocks are always
/// `four`, and BC1's where `color0 > color1`.
pub(crate) fn colors(profile: Profile, color0: u16, color1: u16, four: bool) -> [[u8; 4]; 4] {
    let (first, second) = (fields(color0), fields(color1));
    let ends = [wide(color0), wide(color1)].map(|end| end.map(|value| value as u8));
    // Alpha is 255 at both ends, and so between them.
    let mut out = [ends[0], ends[1], [255; 4], [255; 4]];
    for (channel, bits) in BITS.into_iter().enumerate() {
        let [c, d] = between(profile, bits, [first[channel], second[channel]], four);
        out[2][channel] = c as u8;
        out[3][channel] = d as u8;
    }
    if !four {
        out[3] = [0; 4];
    }
    out
}

/// The two values `profile` puts between the endpoints of a channel, `ends`
/// as they are stored in `bits`: the thirds where `four`, the first the
/// nearer to the first endpoint, and otherwise the midpoint and black's 0.
pub(crate) const fn between(profile: Profile, bits: u32, ends: [u32; 2], four: bool) -> [u32; 2] {
    let (a, b) = (widen(ends[0], bits), widen(ends[1], bits));
    match profile {
        Profile::Exact => exact(a, b, four),
        Profile::Intel => fixed(a, b, four, [85, 171], 128, 8),
        Profile::Amd | Profile::Apple => fixed(a, b, four, [21, 43], 32, 6),
        Profile::Nvidia => nvidia(ends, (a, b), bits == 6, four),
    }
}

/// [`Profile::Exact`]'s colours between the endpoints `a` and `b` of a
/// channel: the exact thirds, or the midpoint, rounded to nearest, halves
/// up.
pub(crate) const fn exact(a: u32, b: u32, four: bool) -> [u32; 2] {
    if four {
        [(2 * a + b + 1) / 3, (a + 2 * b + 1) / 3]
    } else {
        [(a + b).div_ceil(2), 0]
    }
}

/// Colours between the endpoints `a` and `b` of a channel in fixed point
/// of `shift` bits: the second endpoint's weight `thirds` (a third of the
/// way, then two) or `half`, rounded to nearest, halves up.
const fn fixed(a: u32, b: u32, four: bool, thirds: [u32; 2], half: u32, shift: u32) -> [u32; 2] {
    const fn mix(a: u32, b: u32, weight: u32, shift: u32) -> u32 {
        let one = 1 << shift;
        ((one - weight) * a + weight * b + one / 2) >> shift
    }
    if four {
        [mix(a, b, thirds[0], shift), mix(a, b, thirds[1], shift)]
    } else {
        [mix(a, b, half, shift), 0]
    }
}

/// [`Profile::Nvidia`]'s colours between the endpoints of a channel, from
/// the fields as stored and as widened. Red and blue come from the
/// five-bit fields, 255/93 taken as 22/8 and 255/62 as 33/8. Green comes
/// from the widened endpoints and their difference `d`, a third of it
/// taken as `80d + d/4` over 256, the quarter truncated toward zero, and
/// a half as `128d + d/4`.
const fn nvidia(
    [a, b]: [u32; 2],
    (wide_a, wide_b): (u32, u32),
    green: bool,
    four: bool,
) -> [u32; 2] {
    if !green {
        return if four {
            [((2 * a + b) * 22) >> 3, ((a + 2 * b) * 22) >> 3]
        } else {
            [((a + b) * 33) >> 3, 0]
        };
    }
    let (wide_a, wide_b) = (wide_a as i32, wide_b as i32);
    let d = wide_b - wide_a;
    // Integer division truncates toward zero; the shifts round down.
    let quarter = d / 4;
    if four {
        let third = 80 * d + quarter;
        [
            (wide_a + ((128 + third) >> 8)) as u32,
            (wide_b + ((128 - third) >> 8)) as u32,
        ]
    } else {
        [(wide_a + ((128 + 128 * d + quarter) >> 8)) as u32, 0]
    }
}
