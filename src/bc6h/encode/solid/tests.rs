//! Every colour's block, by the reference decoder.

use super::block;
use crate::bc6h::encode::input::{MOST, half, value};
use crate::bc6h::reference::{ONE, single, texels};
use crate::format::Format;
use crate::pixels::{PixelFormat, PixelsMut};
use std::vec;
use std::vec::Vec;

/// The half float's bits that `value` stands for.
fn bits(value: i16) -> u16 {
    value.unsigned_abs() | (u16::from(value < 0) << 15)
}

#[test]
fn every_value_is_exact_in_each_channel() {
    for signed in [false, true] {
        let least = if signed { -MOST } else { 0 };
        let count = i32::from(MOST) - i32::from(least) + 1;
        for n in 0..count {
            // The three channels at unlike values, and each at every one.
            let at = |n: i32| (i32::from(least) + n % count) as i16;
            let color = [at(n), at(n + count / 3), at(n + 2 * count / 3)];
            let bytes = block(color, signed).pack();
            let [red, green, blue] = color.map(bits);
            assert_eq!(
                texels(&bytes, signed),
                [[red, green, blue, ONE]; 16],
                "{color:?}, signed {signed}"
            );
        }
    }
}

/// Every half float of the image, through the rules, a block of its own, and
/// the decoder a program gets.
#[test]
fn every_half_float_decodes_to_what_the_rules_make_of_it() {
    for signed in [false, true] {
        let halves: Vec<u16> = (0..=u16::MAX).collect();
        let blocks: Vec<u8> = halves
            .iter()
            .flat_map(|&bits| block([value(bits, signed); 3], signed).pack())
            .collect();
        let mut out = vec![0; 1024 * 1024 * 8];
        let format = if signed {
            Format::Bc6hSfloat
        } else {
            Format::Bc6hUfloat
        };
        let pixels = PixelsMut::new(&mut out, 1024, 1024, 1024 * 8, PixelFormat::Rgba16f);
        crate::decode(format, &blocks, pixels).expect("sizes that agree");
        for (at, pixel) in out.as_chunks::<8>().0.iter().enumerate() {
            let (x, y) = (at % 1024, at / 1024);
            let expected = value(halves[y / 4 * 256 + x / 4], signed);
            let [red, green, blue, alpha] = [0, 2, 4, 6].map(|n| [pixel[n], pixel[n + 1]]);
            for found in [red, green, blue] {
                assert_eq!(u16::from_le_bytes(found), bits(expected));
            }
            assert_eq!(u16::from_le_bytes(alpha), ONE);
        }
    }
}

#[test]
fn a_block_of_a_single_float_is_its_nearest_half() {
    for (number, expected) in [(0.1f32, 0.099_975_586), (1000.3, 1000.5), (3.0, 3.0)] {
        let value = value(half(number), false);
        let bytes = block([value; 3], false).pack();
        let [red, ..] = texels(&bytes, false)[0];
        assert_eq!(f32::from_bits(single(red)), expected);
    }
}
