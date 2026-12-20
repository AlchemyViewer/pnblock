//! The palettes against a second statement of their rules, over every
//! pair of endpoints and every code.

use super::{Value, alpha, signed, unsigned};
use crate::profile::Profile;

/// What the RGTC chapter's table gives for `code` of a block whose stored
/// endpoints are `red0` and `red1`, as a fraction `(num, den)` of the
/// channel's range, written from the table again: each endpoint is its
/// value over `top` (255, or 127 signed, where -128 means -1), the
/// endpoints are compared as they are read, and the codes between take
/// the table's weights.
fn table(red0: i64, red1: i64, top: i64, code: usize) -> (i64, i64) {
    let read = |red: i64| if red == -128 { -127 } else { red };
    let (red0, red1) = (read(red0), read(red1));
    let code = code as i64;
    match code {
        0 => (red0, top),
        1 => (red1, top),
        _ if red0 > red1 => ((8 - code) * red0 + (code - 1) * red1, 7 * top),
        2..=5 => ((6 - code) * red0 + (code - 1) * red1, 5 * top),
        6 => (if top == 127 { -1 } else { 0 }, 1),
        _ => (1, 1),
    }
}

/// `num / den` of `scale` levels, to the nearer of the two levels around
/// it; halfway, to the one away from zero. Also whether it was halfway.
fn nearest(num: i64, den: i64, scale: i64) -> (i64, bool) {
    let exact = num * scale;
    let below = exact.div_euclid(den);
    let (to_below, to_above) = (exact - below * den, (below + 1) * den - exact);
    let up = to_above < to_below || (to_above == to_below && below >= 0);
    (if up { below + 1 } else { below }, to_above == to_below)
}

/// The fraction to a float, by a division in doubles: within one part in
/// 2^53 of the quotient, which lies nowhere near halfway between two
/// floats, its denominator once reduced being odd or 1.
fn float(num: i64, den: i64) -> f32 {
    (num as f64 / den as f64) as f32
}

/// Holds `value` to the fraction `(num, den)` in every output.
fn holds(value: Value, (num, den): (i64, i64), signed: bool, what: (i64, i64, usize)) {
    assert_eq!(
        i64::from(value.num) * den,
        num * i64::from(value.den),
        "{what:?}: the fraction"
    );
    if signed {
        assert_eq!(
            i64::from(value.snorm8()),
            nearest(num, den, 127).0,
            "{what:?}"
        );
        assert_eq!(
            i64::from(value.snorm16()),
            nearest(num, den, 32_767).0,
            "{what:?}"
        );
    } else {
        assert_eq!(
            i64::from(value.unorm8()),
            nearest(num, den, 255).0,
            "{what:?}"
        );
        assert_eq!(
            i64::from(value.unorm16()),
            nearest(num, den, 65_535).0,
            "{what:?}"
        );
    }
    assert_eq!(
        value.float().to_bits(),
        float(num, den).to_bits(),
        "{what:?}"
    );
}

#[test]
fn the_exact_palettes_are_the_tables_fractions_in_every_output() {
    for red0 in 0..=255u8 {
        for red1 in 0..=255u8 {
            let found = unsigned(Profile::Exact, red0, red1);
            for (code, &value) in found.iter().enumerate() {
                let expected = table(i64::from(red0), i64::from(red1), 255, code);
                holds(
                    value,
                    expected,
                    false,
                    (i64::from(red0), i64::from(red1), code),
                );
            }
            let found = signed(Profile::Exact, red0, red1);
            let (red0, red1) = (i64::from(red0 as i8), i64::from(red1 as i8));
            for (code, &value) in found.iter().enumerate() {
                let expected = table(red0, red1, 127, code);
                holds(value, expected, true, (red0, red1, code));
            }
        }
    }
}

#[test]
fn no_exact_value_lies_halfway_between_two_levels() {
    let unsigned = (0..=255i64, 255, [255, 65_535]);
    let signed = (-128..=127i64, 127, [127, 32_767]);
    for (ends, top, scales) in [unsigned, signed] {
        for red0 in ends.clone() {
            for red1 in ends.clone() {
                for code in 0..8 {
                    let (num, den) = table(red0, red1, top, code);
                    for scale in scales {
                        assert!(!nearest(num, den, scale).1, "{red0}/{red1} code {code}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_signed_block_of_minus_127_and_minus_128_has_four_values_between() {
    // Read as -127 before the comparison, -128 makes the endpoints equal,
    // and the block is the shape of four values between them: every code
    // is -1 but the greatest.
    for (red0, red1) in [(-127i8, -128i8), (-128, -127), (-128, -128)] {
        let found = signed(Profile::Exact, red0 as u8, red1 as u8).map(Value::snorm16);
        assert_eq!(
            found,
            [
                -32_767, -32_767, -32_767, -32_767, -32_767, -32_767, -32_767, 32_767
            ]
        );
    }
}

/// The value of code `code` of a block with endpoints `a` and `b`, read
/// (-128 as -127, but by Apple's), by `profile`'s rules as the published
/// description of each vendor's hardware gives them, corrected where the
/// hardware measured differs, or for Apple's as measured, written out
/// again: as a fraction `(num, den)`.
fn vendor(profile: Profile, a: i64, b: i64, signed: bool, code: usize) -> (i64, i64) {
    let greater = a > b;
    // The codes between the ends, as k parts in m.
    let (k, m) = match code {
        0 => (0, 1),
        1 => (1, 1),
        _ if greater => (code as i64 - 1, 7),
        2..=5 => (code as i64 - 1, 5),
        6 => return (if signed { -1 } else { 0 }, 1),
        _ => return (1, 1),
    };
    // round(k * one / m), as the description writes the weights.
    let weight = |one: i64| ((k * one) as f64 / m as f64).round() as i64;
    match profile {
        Profile::Intel => {
            let w = weight(65_536);
            let t = ((65_536 - w) * a + w * b + 128).div_euclid(256);
            if signed {
                let r = t.abs() + t.abs() / 128 + t.abs() / 16_384;
                (t.signum() * r, 32_767)
            } else {
                (t + t / 256, 65_535)
            }
        }
        Profile::Amd => {
            let w = weight(64);
            ((64 - w) * a + w * b, if signed { 8_128 } else { 16_320 })
        }
        Profile::Apple => {
            let w = weight(64);
            let sum = (64 - w) * a + w * b;
            if signed {
                // An endpoint of -128 reaches below -1, which is clamped.
                (sum.clamp(-8_128, 8_128), 8_128)
            } else {
                (sum, 16_320)
            }
        }
        Profile::Nvidia => {
            let expand = |x: i64| {
                if signed {
                    x.signum() * (x.abs() * ((1 << 14) + (1 << 7) + 1) / 64)
                } else {
                    (x << 8) | x
                }
            };
            let (ea, eb, d) = (expand(a), expand(b), b - a);
            let step = if m == 7 { 36 } else { 48 };
            // The description's columns, from the near end by one, two
            // or four times the difference.
            let value = match (m, k) {
                (_, 0) => ea,
                (1, 1) => eb,
                // Six or four between: one and two steps from the first.
                (_, 1) => ea + step * d,
                (_, 2) => ea + step * 2 * d,
                (7, 3) => eb - step * 4 * d,
                (7, 4) => ea + step * 4 * d,
                (7, 5) | (5, 3) => eb - step * 2 * d,
                // (7, 6) and (5, 4): one step from the second.
                _ => eb - step * d,
            };
            (value, if signed { 32_767 } else { 65_535 })
        }
        Profile::Exact => ((m - k) * a + k * b, m * if signed { 127 } else { 255 }),
    }
}

/// BC3's alpha by `profile`'s rules as described, written out again.
fn vendor_alpha(profile: Profile, a: i64, b: i64, code: usize) -> i64 {
    let greater = a > b;
    let (k, m) = match code {
        0 => (0, 1),
        1 => (1, 1),
        _ if greater => (code as i64 - 1, 7),
        2..=5 => (code as i64 - 1, 5),
        6 => return 0,
        _ => return 255,
    };
    let weight = |one: i64| ((k * one) as f64 / m as f64).round() as i64;
    match profile {
        Profile::Exact => nearest((m - k) * a + k * b, m, 1).0,
        Profile::Intel => {
            let w = weight(256);
            ((256 - w) * a + w * b + 128) >> 8
        }
        Profile::Amd | Profile::Apple => {
            let w = weight(64);
            ((64 - w) * a + w * b + 32) >> 6
        }
        Profile::Nvidia => {
            let scale_and_round = |k: i64, d: i64| (k * d + (d >> 3) + 128) >> 8;
            let (step, d) = (if m == 7 { 36 } else { 48 }, b - a);
            match (m, k) {
                (_, 0) => a,
                (1, 1) => b,
                (_, 1) => a + scale_and_round(step, d),
                (_, 2) => a + scale_and_round(step, d * 2),
                (7, 3) => b + scale_and_round(step, -d * 4),
                (7, 4) => a + scale_and_round(step, d * 4),
                (7, 5) | (5, 3) => b + scale_and_round(step, -d * 2),
                _ => b + scale_and_round(step, -d),
            }
        }
    }
}

const VENDORS: [Profile; 4] = [
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
    Profile::Apple,
];

#[test]
fn the_vendors_palettes_are_their_rules_as_described_in_every_output() {
    for profile in VENDORS {
        for red0 in 0..=255u8 {
            for red1 in 0..=255u8 {
                let found = unsigned(profile, red0, red1);
                let (a, b) = (i64::from(red0), i64::from(red1));
                for (code, &value) in found.iter().enumerate() {
                    let expected = vendor(profile, a, b, false, code);
                    let what = (a, b, code);
                    // The float, a unit below where the hardware reads it
                    // so; the rest from the fraction.
                    let low = profile == Profile::Amd
                        && [
                            9, 13, 767, 1279, 1534, 1789, 2303, 2558, 2813, 3068, 3323, 3578, 3833,
                        ]
                        .contains(&expected.0)
                        && expected.1 == 16_320;
                    assert_eq!(value.low, low, "{profile:?} {what:?}");
                    holds(
                        Value {
                            low: false,
                            ..value
                        },
                        expected,
                        false,
                        what,
                    );
                }
                let found = alpha(profile, red0, red1);
                for (code, &value) in found.iter().enumerate() {
                    let expected = vendor_alpha(profile, a, b, code);
                    assert_eq!(
                        i64::from(value),
                        expected,
                        "{profile:?} alpha {a}/{b} code {code}"
                    );
                }
                let found = signed(profile, red0, red1);
                let least = if profile == Profile::Apple {
                    -128
                } else {
                    -127
                };
                let read = |x: u8| i64::from(x as i8).max(least);
                let (a, b) = (read(red0), read(red1));
                for (code, &value) in found.iter().enumerate() {
                    let expected = vendor(profile, a, b, true, code);
                    assert!(!value.low);
                    holds(value, expected, true, (a, b, code));
                }
            }
        }
    }
}

/// Apple's GPUs compare and mix a signed -128 as it is stored, and clamp
/// what comes out: values read back from an M1 and an M2 Max, in parts of
/// 8,128.
#[test]
fn apples_signed_minus_128_is_compared_and_mixed_as_stored() {
    for (red0, red1, parts) in [
        // Six between the ends, mixed from -128: a seventh of the way is 9
        // parts of it, where from -127 it would be -1,143.
        (
            0i8,
            -128i8,
            [0, -8_128, -1_152, -2_304, -3_456, -4_736, -5_888, -7_040],
        ),
        // Six between them, for -127 is the greater: all -1, the last code
        // too, which is 1 by every other profile.
        (-127, -128, [-8_128; 8]),
        // Four the other way round, then the least and the greatest.
        (
            -128,
            -127,
            [
                -8_128, -8_128, -8_128, -8_128, -8_128, -8_128, -8_128, 8_128,
            ],
        ),
    ] {
        let found = signed(Profile::Apple, red0 as u8, red1 as u8);
        let found = found.map(|value| i64::from(value.num) * 8_128 / i64::from(value.den));
        assert_eq!(found, parts, "{red0}/{red1}");
    }
    let others = signed(Profile::Amd, -127i8 as u8, -128i8 as u8);
    assert_eq!(others[7].snorm8(), 127);
}

/// But for a signed -128 and the floats a unit low, Apple's values are
/// AMD's.
#[test]
fn apples_values_are_amds_but_for_minus_128_and_the_low_floats() {
    for red0 in 0..=255u8 {
        for red1 in 0..=255u8 {
            let rounded = |value: Value| Value {
                low: false,
                ..value
            };
            let found = unsigned(Profile::Apple, red0, red1);
            assert_eq!(found, unsigned(Profile::Amd, red0, red1).map(rounded));
            let found = alpha(Profile::Apple, red0, red1);
            assert_eq!(found, alpha(Profile::Amd, red0, red1));
            if red0 != 0x80 && red1 != 0x80 {
                let found = signed(Profile::Apple, red0, red1);
                assert_eq!(found, signed(Profile::Amd, red0, red1));
            }
        }
    }
}

#[test]
fn the_exact_alpha_is_the_unsigned_channel_at_eight_bits() {
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let from_channel = unsigned(Profile::Exact, a, b).map(Value::unorm8);
            assert_eq!(alpha(Profile::Exact, a, b), from_channel);
            for (code, &value) in from_channel.iter().enumerate() {
                let expected = vendor_alpha(Profile::Exact, i64::from(a), i64::from(b), code);
                assert_eq!(i64::from(value), expected);
            }
        }
    }
}

/// Whether `found`, a value of code `code`, lies within the tolerance a
/// graphics API allows a decoder of `exact`, both fractions of the range:
/// less than `absolute` plus 3% of the endpoints' difference, and exact
/// where `exact` is 0, 1 or -1 at an endpoint or the least or the
/// greatest. A value between the endpoints that is exactly 0 need not be:
/// AMD's hardware gives 1/8128 for the signed endpoints 1 and -6.
fn within(found: f64, exact: (i64, i64), ends: (f64, f64), absolute: f64, code: usize) -> bool {
    let exact_value = exact.0 as f64 / exact.1 as f64;
    let stored = code < 2 || exact.1 == 1;
    if stored && (exact.0 == 0 || exact.0.abs() == exact.1) {
        return (found - exact_value).abs() < f64::MIN_POSITIVE;
    }
    (found - exact_value).abs() < absolute + 0.03 * (ends.0 - ends.1).abs()
}

#[test]
fn every_profile_lies_within_the_tolerance_of_the_exact_values() {
    for profile in VENDORS {
        for red0 in 0..=255u8 {
            for red1 in 0..=255u8 {
                let (a, b) = (i64::from(red0), i64::from(red1));
                let ends = (a as f64 / 255.0, b as f64 / 255.0);
                for (code, value) in unsigned(profile, red0, red1).iter().enumerate() {
                    let exact = table(a, b, 255, code);
                    let found = f64::from(value.float());
                    let ok = within(found, exact, ends, 1.0 / 65_535.0, code);
                    assert!(
                        ok,
                        "{profile:?} {a}/{b} code {code}: {found} against {exact:?}"
                    );
                    let found = f64::from(alpha(profile, red0, red1)[code]) / 255.0;
                    let ok = within(found, exact, ends, 1.0 / 255.0, code);
                    assert!(ok, "{profile:?} alpha {a}/{b} code {code}");
                }
                let (a, b) = (i64::from(red0 as i8), i64::from(red1 as i8));
                if profile == Profile::Apple && a.min(b) == -128 {
                    // Mixed as stored, which lies further off:
                    // `apples_signed_minus_128_is_compared_and_mixed_as_stored`.
                    continue;
                }
                let read = |x: i64| x.max(-127) as f64 / 127.0;
                let ends = (read(a), read(b));
                for (code, value) in signed(profile, red0, red1).iter().enumerate() {
                    let exact = table(a, b, 127, code);
                    let found = f64::from(value.float());
                    let ok = within(found, exact, ends, 1.0 / 32_767.0, code);
                    assert!(
                        ok,
                        "{profile:?} {a}/{b} code {code}: {found} against {exact:?}"
                    );
                }
            }
        }
    }
}
