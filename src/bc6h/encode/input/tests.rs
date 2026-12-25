//! The rules on every half float, and the rounding of singles around every
//! half and between.

use super::{INFINITY, MOST, half, value};
use crate::bc6h::reference::single;
use crate::bc7::block::tests::Random;
use crate::testing::fresh;

#[test]
fn every_half_float_has_its_value() {
    for bits in 0..=u16::MAX {
        let number = f32::from_bits(single(bits));
        for signed in [false, true] {
            let found = value(bits, signed);
            // The rules, by what the half float means.
            let clean = if number.is_nan() || (number < 0.0 && !signed) {
                0.0
            } else {
                number.clamp(-65_504.0, 65_504.0)
            };
            let magnitude = f32::from_bits(single(found.unsigned_abs()));
            let means = if found < 0 { -magnitude } else { magnitude };
            assert_eq!(means, clean, "{bits:#06x}, signed {signed}");
            assert!((-MOST..=MOST).contains(&found), "{bits:#06x}");
            assert!(signed || found >= 0, "{bits:#06x}");
        }
    }
    assert_eq!(f32::from_bits(single(MOST as u16)), 65_504.0);
}

#[test]
fn a_half_float_is_its_own_nearest() {
    for bits in 0..=u16::MAX {
        let found = half(f32::from_bits(single(bits)));
        if bits & 0x7FFF > INFINITY {
            assert!(found & 0x7FFF > INFINITY, "{bits:#06x}: {found:#06x}");
            assert_eq!(found >> 15, bits >> 15);
        } else {
            assert_eq!(found, bits);
        }
    }
}

/// Around the number halfway from each half float to the next, which a single
/// holds exactly: it goes to the even one, and the singles beside it to the
/// nearer.
#[test]
fn a_number_between_two_half_floats_goes_to_the_nearer() {
    for below in 0..INFINITY {
        let above = below + 1;
        let low = f64::from(f32::from_bits(single(below)));
        // After the greatest half comes what the next would be.
        let high = if above == INFINITY {
            65_536.0
        } else {
            f64::from(f32::from_bits(single(above)))
        };
        let halfway = f64::midpoint(low, high) as f32;
        assert_eq!(f64::from(halfway), f64::midpoint(low, high));
        let even = below + (below & 1);
        for (sign, bit) in [(1.0f32, 0), (-1.0, 0x8000)] {
            assert_eq!(half(sign * halfway), bit | even, "{below:#06x}");
            assert_eq!(
                half(sign * halfway.next_down()),
                bit | below,
                "{below:#06x}"
            );
            assert_eq!(half(sign * halfway.next_up()), bit | above, "{below:#06x}");
        }
    }
}

#[test]
fn any_single_goes_to_the_nearest_half_float() {
    let mut random = Random(fresh(61));
    let far = |bits: u16, number: f64| {
        let bits = bits & 0x7FFF;
        let near = if bits == INFINITY {
            65_536.0
        } else {
            f64::from(f32::from_bits(single(bits)))
        };
        (near - number).abs()
    };
    for _ in 0..400_000 {
        let number = f32::from_bits(random.next() as u32);
        let found = half(number);
        if number.is_nan() {
            assert!(found & 0x7FFF > INFINITY);
            continue;
        }
        assert_eq!(found >> 15 == 1, number.is_sign_negative(), "{number:e}");
        let magnitude = f64::from(number.abs()).min(65_536.0);
        let bits = found & 0x7FFF;
        assert!(bits <= INFINITY, "{number:e}");
        if bits > 0 {
            assert!(
                far(bits, magnitude) <= far(bits - 1, magnitude),
                "{number:e}"
            );
        }
        if bits < INFINITY {
            assert!(
                far(bits, magnitude) <= far(bits + 1, magnitude),
                "{number:e}"
            );
        }
    }
}

#[test]
fn the_robust_cases_by_name() {
    let of = |number: f32, signed| value(half(number), signed);
    let least = 5.960_464_5e-8; // 2^-24, the least half above 0.
    for (number, unsigned, signed) in [
        (f32::NAN, 0, 0),
        (-f32::NAN, 0, 0),
        (f32::INFINITY, MOST, MOST),
        (f32::NEG_INFINITY, 0, -MOST),
        (f32::MAX, MOST, MOST),
        (f32::MIN, 0, -MOST),
        (65_504.0, MOST, MOST),
        (65_520.0, MOST, MOST),
        (1.0, 0x3C00, 0x3C00),
        (-1.0, 0, -0x3C00),
        (0.0, 0, 0),
        (-0.0, 0, 0),
        (least, 1, 1),
        (-least, 0, -1),
        (f32::MIN_POSITIVE, 0, 0),
        (-f32::MIN_POSITIVE, 0, 0),
        (f32::from_bits(1), 0, 0),
    ] {
        assert_eq!(of(number, false), unsigned, "{number:e}");
        assert_eq!(of(number, true), signed, "{number:e}");
    }
}
