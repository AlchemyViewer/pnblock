//! The palettes against a second statement of their rules, over every
//! pair of endpoint values of each channel's width.

use super::colours;
use crate::profile::Profile;

/// An RGB565 colour of its three fields.
pub(crate) fn pack(r: u32, g: u32, b: u32) -> u16 {
    (r << 11 | g << 5 | b) as u16
}

/// A field of five or six bits widened to eight by repeating its top bits:
/// `v * 8.25` or `v * 4.0625`, rounded down.
fn widened(v: u32, bits: u32) -> u32 {
    if bits == 5 { v * 33 / 4 } else { v * 65 / 16 }
}

/// `num / den` to the nearer integer; halfway, to the greater.
fn nearest(num: u32, den: u32) -> u32 {
    let below = num / den;
    if 2 * (num - below * den) >= den {
        below + 1
    } else {
        below
    }
}

/// The exact rule's colours of a channel from its stored endpoints `a`
/// and `b` of `bits`: the endpoints widened, then the chapter's thirds,
/// or its midpoint, of them, to the nearer level.
fn exact(a: u32, b: u32, bits: u32, four: bool) -> [u32; 4] {
    let (a, b) = (widened(a, bits), widened(b, bits));
    if four {
        [a, b, nearest(2 * a + b, 3), nearest(a + 2 * b, 3)]
    } else {
        [a, b, nearest(a + b, 2), 0]
    }
}

/// Every pair of endpoint values of each width, as colours whose other
/// fields are 0: `(a, b, bits, channel, color0, color1)`.
pub(crate) fn every_pair() -> impl Iterator<Item = (u32, u32, u32, usize, u16, u16)> {
    let five = (0..32).flat_map(|a| (0..32).map(move |b| (a, b)));
    let six = (0..64).flat_map(|a| (0..64).map(move |b| (a, b)));
    let red = five
        .clone()
        .map(|(a, b)| (a, b, 5, 0, pack(a, 0, 0), pack(b, 0, 0)));
    let blue = five.map(|(a, b)| (a, b, 5, 2, pack(0, 0, a), pack(0, 0, b)));
    let green = six.map(|(a, b)| (a, b, 6, 1, pack(0, a, 0), pack(0, b, 0)));
    red.chain(green).chain(blue)
}

#[test]
fn the_exact_colours_are_the_widened_endpoints_and_their_thirds_or_midpoint() {
    for (a, b, bits, channel, color0, color1) in every_pair() {
        for four in [true, false] {
            let found = colours(Profile::Exact, color0, color1, four);
            let expected = exact(a, b, bits, four);
            for code in 0..4 {
                assert_eq!(
                    u32::from(found[code][channel]),
                    expected[code],
                    "{bits}-bit {a}/{b}, four {four}, code {code}"
                );
            }
            // Alpha: opaque, but for the black of three colours.
            let alpha = found.map(|colour| colour[3]);
            assert_eq!(alpha, [255, 255, 255, if four { 255 } else { 0 }]);
            if !four {
                assert_eq!(found[3], [0; 4]);
            }
        }
    }
}

#[test]
fn a_channel_of_one_value_decodes_to_its_widened_value_at_every_code() {
    for bits in [5, 6] {
        for v in 0..1 << bits {
            let color = if bits == 5 {
                pack(v, 0, v)
            } else {
                pack(0, v, 0)
            };
            let found = colours(Profile::Exact, color, color, true);
            let channel = usize::from(bits == 6);
            assert!(
                found
                    .iter()
                    .all(|colour| u32::from(colour[channel]) == widened(v, bits))
            );
        }
    }
}
