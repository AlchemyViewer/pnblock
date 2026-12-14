//! The palettes against a second statement of their rules, over every
//! pair of endpoints and every code.

use super::{Value, signed, unsigned};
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
