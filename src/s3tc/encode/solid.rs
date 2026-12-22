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
use super::colors::{Colors, Palette};
use crate::profile::Profile;
use crate::s3tc::palette::{BITS, between};

/// The code every pixel has.
const CODE: u8 = 2;

/// The endpoints that decode nearest to a value of a channel.
#[derive(Clone, Copy, Debug)]
struct Nearest {
    /// The endpoints, as they are stored.
    ends: [u8; 2],
    /// How far off they decode by [`Profile::Exact`].
    off: u8,
    /// How far off they decode by the profile furthest off.
    furthest: u8,
}

/// The nearest endpoints of `bits` to each value, for a palette of four
/// colours or of three.
const fn table(bits: u32, four: bool) -> [Nearest; 256] {
    let mut table = [Nearest {
        ends: [0; 2],
        off: u8::MAX,
        furthest: u8::MAX,
    }; 256];
    // The nearest pairs come first, so that of pairs as good they stay.
    let mut width = 0;
    while width < 1 << bits {
        let mut low = 0;
        while low + width < 1 << bits {
            let high = low + width;
            offer(&mut table, bits, [low, high], four);
            offer(&mut table, bits, [high, low], four);
            low += 1;
        }
        width += 1;
    }
    table
}

/// Puts `ends` in `table` at each value it is better for than what is
/// there.
const fn offer(table: &mut [Nearest; 256], bits: u32, ends: [u32; 2], four: bool) {
    /// The furthest any value is from the pair nearest to it.
    const REACH: u32 = 2;
    let decoded = between(Profile::Exact, bits, ends, four)[0];
    let mut value = decoded.saturating_sub(REACH);
    while value <= decoded + REACH && value < 256 {
        let off = value.abs_diff(decoded) as u8;
        let entry = &mut table[value as usize];
        if off <= entry.off {
            let furthest = furthest(bits, ends, four, value);
            if off < entry.off || furthest < entry.furthest {
                *entry = Nearest {
                    ends: [ends[0] as u8, ends[1] as u8],
                    off,
                    furthest,
                };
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

/// The nearest endpoints for four colours, of five bits and of six.
static THIRDS: [[Nearest; 256]; 2] = [table(5, true), table(6, true)];
/// The same for three.
static HALVES: [[Nearest; 256]; 2] = [table(5, false), table(6, false)];

/// The best block for `colors`, all of whose colours that count are
/// `color`: of the palettes it may have, the one that decodes nearest by
/// [`Profile::Exact`], then by the vendors' furthest off.
pub(crate) fn block(colors: &Colors, color: [u8; 3]) -> Fitted {
    let weights = colors.weights();
    let found = colors.palettes().iter().map(|&palette| {
        let table = match palette {
            Palette::Thirds => &THIRDS,
            Palette::Half | Palette::HalfAndBlack => &HALVES,
        };
        let nearest: [Nearest; 3] = core::array::from_fn(|channel| {
            table[(BITS[channel] - 5) as usize][usize::from(color[channel])]
        });
        let error = |off: fn(&Nearest) -> u8| -> u32 {
            let errors = nearest.iter().zip(weights).map(|(nearest, weight)| {
                let off = u32::from(off(nearest));
                weight * off * off
            });
            errors.sum()
        };
        let errors = (
            error(|nearest| nearest.off),
            error(|nearest| nearest.furthest),
        );
        (errors, palette, nearest.map(|nearest| nearest.ends))
    });
    // The first of the least, which is of four colours.
    let ((error, _), palette, ends) = found
        .min_by_key(|&(errors, ..)| errors)
        .expect("a format has a palette");
    let counted = colors.counted().count() as u32;
    Fitted {
        block: colors.block(palette, &ends, [CODE; 16]),
        error: counted * error,
    }
}
