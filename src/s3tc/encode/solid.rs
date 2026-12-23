//! Blocks of one colour, looked up. Endpoints have five bits or six, but
//! the colours between them reach values the endpoints alone can't, so the
//! best block of a colour is seldom the one between its nearest endpoints
//! and themselves.
//!
//! Every pixel takes the colour a third of the way between the endpoints,
//! or, in a block of three colours, the one halfway. Each channel's
//! endpoints then depend on nothing but its own value, and equal endpoints
//! give their own value too, so no block at all is nearer.
//!
//! Many pairs of endpoints are as near as each other by the exact profile.
//! Hardware rounds the colours between them in ways of its own, so of
//! those, a value has the pair that the furthest off of the vendors' is
//! nearest with, and then the pair the nearest each other.

#[cfg(test)]
mod tests;

use super::Fitted;
use super::colors::{Colors, Ends, Palette};
use crate::profile::Profile;
use crate::s3tc::palette::{BITS, between, widen};

/// The code every pixel has.
const CODE: u8 = 2;

/// The endpoints that decode nearest to a value of a channel.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct Nearest {
    /// The endpoints, widened to eight bits: as they are stored, they are the
    /// highest of these.
    wide: [u8; 2],
    /// What the pixels decode to by [`Profile::Exact`].
    decoded: u8,
    /// How far off they decode by the profile furthest off.
    furthest: u8,
}

impl Nearest {
    /// The endpoints, as they are stored in `bits`.
    const fn ends(&self, bits: u32) -> [u8; 2] {
        let [a, b] = self.wide;
        [a >> (8 - bits), b >> (8 - bits)]
    }

    /// The endpoints widened and what the pixels decode to, a byte each from
    /// the lowest, and something else in the highest: all in one load.
    #[inline(always)]
    pub(crate) const fn word(&self) -> u32 {
        let [a, b] = self.wide;
        u32::from_le_bytes([a, b, self.decoded, self.furthest])
    }
}

/// The nearest endpoints to each value, of five bits and then of six.
pub(crate) type Table = [[Nearest; 256]; 2];

/// The nearest endpoints of `bits` to each value, for a palette of four
/// colours or of three.
const fn table(bits: u32, four: bool) -> [Nearest; 256] {
    // Nothing is offered yet, and any pair is nearer than what is here.
    let mut table = [Nearest {
        wide: [0; 2],
        decoded: 0,
        furthest: u8::MAX,
    }; 256];
    let mut offs = [u8::MAX; 256];
    // The nearest pairs come first, so that of pairs as good they stay.
    let mut width = 0;
    while width < 1 << bits {
        let mut low = 0;
        while low + width < 1 << bits {
            let high = low + width;
            offer(&mut table, &mut offs, bits, [low, high], four);
            offer(&mut table, &mut offs, bits, [high, low], four);
            low += 1;
        }
        width += 1;
    }
    table
}

/// Puts `ends` in `table` at each value it is better for than what is
/// there, which decodes as far off as `offs` says.
const fn offer(
    table: &mut [Nearest; 256],
    offs: &mut [u8; 256],
    bits: u32,
    ends: [u32; 2],
    four: bool,
) {
    /// The furthest any value is from the pair nearest to it.
    const REACH: u32 = 2;
    let decoded = between(Profile::Exact, bits, ends, four)[0];
    let mut value = decoded.saturating_sub(REACH);
    while value <= decoded + REACH && value < 256 {
        let off = value.abs_diff(decoded) as u8;
        let entry = &mut table[value as usize];
        let best = offs[value as usize];
        if off <= best {
            let furthest = furthest(bits, ends, four, value);
            if off < best || furthest < entry.furthest {
                *entry = Nearest {
                    wide: [widen(ends[0], bits) as u8, widen(ends[1], bits) as u8],
                    decoded: decoded as u8,
                    furthest,
                };
                offs[value as usize] = off;
            }
        }
        value += 1;
    }
}

/// How far from `value` the colour of [`CODE`] between `ends` is by the
/// vendor's profile furthest off, whichever order the block has them in.
const fn furthest(bits: u32, ends: [u32; 2], four: bool, value: u32) -> u8 {
    const VENDORS: [Profile; 4] = [
        Profile::Intel,
        Profile::Amd,
        Profile::Nvidia,
        Profile::Apple,
    ];
    let mut furthest = 0;
    let mut vendor = 0;
    while vendor < VENDORS.len() {
        // Endpoints that change places take the third with them.
        let one = between(VENDORS[vendor], bits, ends, four)[0];
        let other = between(VENDORS[vendor], bits, [ends[1], ends[0]], four)[four as usize];
        let (one, other) = (one.abs_diff(value), other.abs_diff(value));
        let off = if one > other { one } else { other };
        if off > furthest {
            furthest = off;
        }
        vendor += 1;
    }
    furthest as u8
}

/// The nearest endpoints for four colours.
static THIRDS: Table = [table(5, true), table(6, true)];
/// The same for three.
static HALVES: Table = [table(5, false), table(6, false)];

/// The nearest endpoints for `palette`: the pixels take the colour at place 1
/// from the first, whose code is [`CODE`].
pub(crate) const fn nearest(palette: Palette) -> &'static Table {
    match palette {
        Palette::Thirds => &THIRDS,
        Palette::Half | Palette::HalfAndBlack => &HALVES,
    }
}

/// What a pixel of `color` decodes nearest by, of the `palettes` a block may
/// have: the palette, the endpoints and the error, by [`Profile::Exact`],
/// and of those as good, what the vendors' furthest off is nearest with.
pub(crate) fn ends(
    weights: [u32; 3],
    palettes: &[Palette],
    color: [u8; 3],
) -> (Palette, Ends, u32) {
    let found = palettes.iter().map(|&palette| {
        let table = nearest(palette);
        let nearest: [Nearest; 3] = core::array::from_fn(|channel| {
            table[(BITS[channel] - 5) as usize][usize::from(color[channel])]
        });
        let (mut error, mut furthest) = (0, 0);
        for channel in 0..3 {
            let off = u32::from(nearest[channel].decoded.abs_diff(color[channel]));
            error += weights[channel] * off * off;
            let off = u32::from(nearest[channel].furthest);
            furthest += weights[channel] * off * off;
        }
        let ends = core::array::from_fn(|channel| nearest[channel].ends(BITS[channel]));
        ((error, furthest), palette, ends)
    });
    // The first of the least, which is of four colours.
    let ((error, _), palette, ends) = found
        .min_by_key(|&(errors, ..)| errors)
        .expect("a format has a palette");
    (palette, ends, error)
}

/// The best block for `colors`, all of whose colours that count are
/// `color`.
pub(crate) fn block(colors: &Colors, color: [u8; 3]) -> Fitted {
    // A few steps off at most, which fits 32 bits by any weights.
    let (palette, ends, error) = ends(colors.weights(), colors.palettes(), color);
    let counted = colors.counted().count() as u32;
    Fitted {
        block: colors.block(palette, &ends, [CODE; 16]),
        error: u64::from(counted * error),
    }
}
