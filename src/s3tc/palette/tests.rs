//! The palettes against a second statement of their rules, over every
//! pair of endpoint values of each channel's width.

use super::colors;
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
fn the_exact_colors_are_the_widened_endpoints_and_their_thirds_or_midpoint() {
    for (a, b, bits, channel, color0, color1) in every_pair() {
        for four in [true, false] {
            let found = colors(Profile::Exact, color0, color1, four);
            let expected = exact(a, b, bits, four);
            for code in 0..4 {
                assert_eq!(
                    u32::from(found[code][channel]),
                    expected[code],
                    "{bits}-bit {a}/{b}, four {four}, code {code}"
                );
            }
            // Alpha: opaque, but for the black of three colours.
            let alpha = found.map(|color| color[3]);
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
            let found = colors(Profile::Exact, color, color, true);
            let channel = usize::from(bits == 6);
            assert!(
                found
                    .iter()
                    .all(|color| u32::from(color[channel]) == widened(v, bits))
            );
        }
    }
}

/// A vendor's colour `code` of a channel whose stored endpoints are `a`
/// and `b` of `bits`, by the rules as the published description of each
/// vendor's hardware gives them, corrected where the hardware measured
/// differs, written out again.
fn vendor(profile: Profile, a: u32, b: u32, bits: u32, four: bool, code: usize) -> u32 {
    let (ea, eb) = (widened(a, bits), widened(b, bits));
    if code < 2 {
        return [ea, eb][code];
    }
    if !four && code == 3 {
        return 0;
    }
    // The near end and the far one.
    let (x, y, ex, ey) = if code == 2 {
        (a, b, ea, eb)
    } else {
        (b, a, eb, ea)
    };
    match (profile, four) {
        (Profile::Intel, true) => (ex * 171 + ey * 85 + 128) >> 8,
        (Profile::Amd | Profile::Apple, true) => (ex * 43 + ey * 21 + 32) >> 6,
        (Profile::Intel | Profile::Amd | Profile::Apple, false) => (ea + eb + 1) >> 1,
        (Profile::Nvidia, _) if bits == 5 => {
            if four {
                ((2 * x + y) * 22) >> 3
            } else {
                ((a + b) * 33) >> 3
            }
        }
        (Profile::Nvidia, _) => {
            let (ea, eb) = (ea as i32, eb as i32);
            let diff = eb - ea;
            // Truncated toward zero, where the description shifts.
            let quarter = diff / 4;
            let value = if !four {
                ea + ((128 + 128 * diff + quarter) >> 8)
            } else if code == 2 {
                ea + ((128 + 80 * diff + quarter) >> 8)
            } else {
                eb + ((128 - 80 * diff - quarter) >> 8)
            };
            value as u32
        }
        (_, _) => exact(a, b, bits, four)[code],
    }
}

const VENDORS: [Profile; 4] = [
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
    Profile::Apple,
];

#[test]
fn the_vendors_colors_are_their_rules_as_described() {
    for profile in VENDORS {
        for (a, b, bits, channel, color0, color1) in every_pair() {
            for four in [true, false] {
                let found = colors(profile, color0, color1, four);
                for (code, color) in found.iter().enumerate() {
                    assert_eq!(
                        u32::from(color[channel]),
                        vendor(profile, a, b, bits, four, code),
                        "{profile:?} {bits}-bit {a}/{b}, four {four}, code {code}"
                    );
                }
                let alpha = found.map(|color| color[3]);
                assert_eq!(alpha, [255, 255, 255, if four { 255 } else { 0 }]);
            }
        }
    }
}

#[test]
fn every_profiles_colors_lie_within_the_tolerance_of_the_exact_values() {
    // Less than a level plus 3% of the larger difference of the endpoints,
    // as stored or widened, from the exact value of the widened ones.
    for profile in VENDORS {
        for (a, b, bits, channel, color0, color1) in every_pair() {
            let top = f64::from((1 << bits) - 1);
            let (ea, eb) = (f64::from(widened(a, bits)), f64::from(widened(b, bits)));
            let spread = (f64::from(a) / top - f64::from(b) / top)
                .abs()
                .max((ea - eb).abs() / 255.0);
            for four in [true, false] {
                let found = colors(profile, color0, color1, four);
                let exact = if four {
                    [ea, eb, (2.0 * ea + eb) / 3.0, (ea + 2.0 * eb) / 3.0]
                } else {
                    [ea, eb, f64::midpoint(ea, eb), 0.0]
                };
                for code in 0..4 {
                    let distance = (f64::from(found[code][channel]) - exact[code]).abs() / 255.0;
                    assert!(
                        distance < 1.0 / 255.0 + 0.03 * spread,
                        "{profile:?} {bits}-bit {a}/{b}, four {four}, code {code}"
                    );
                }
            }
        }
    }
}
