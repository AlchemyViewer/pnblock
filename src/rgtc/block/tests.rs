//! A channel's fields against bytes made by hand, what the reference
//! decoder reads, and each other.

use crate::testing::fresh;
use std::vec::Vec;

use super::{Channel, Mode};
use crate::bc7::block::tests::Random;
use crate::format::Format;
use crate::pixels::{PixelFormat, PixelsMut};
use crate::profile::Profile;
use crate::rgtc::reference;

/// Every code, twice.
const EVERY_CODE: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7];

/// Every pair of endpoints.
fn every_pair() -> impl Iterator<Item = [u8; 2]> {
    (0..=u16::MAX).map(u16::to_le_bytes)
}

/// Sixteen random codes.
fn random_codes(random: &mut Random) -> [u8; 16] {
    let bits = random.next();
    core::array::from_fn(|pixel| (bits >> (4 * pixel)) as u8 & 7)
}

/// What `code` means between the endpoints `ends` in `mode`, whatever
/// their order, as a fraction `(num, den)` of the channel's range: the
/// RGTC chapter's table, its mode given and not read from the endpoints.
fn meant(mode: Mode, signed: bool, ends: [u8; 2], code: u8) -> (i64, i64) {
    let (top, least) = if signed { (127, -1) } else { (255, 0) };
    let [first, second] = ends.map(|end| match (signed, end) {
        (false, _) => i64::from(end),
        (true, 0x80) => -127,
        (true, _) => i64::from(end as i8),
    });
    let code = i64::from(code);
    match (mode, code) {
        (_, 0) => (first, top),
        (_, 1) => (second, top),
        (Mode::Eight, _) => ((8 - code) * first + (code - 1) * second, 7 * top),
        (Mode::Six, 2..=5) => ((6 - code) * first + (code - 1) * second, 5 * top),
        (Mode::Six, 6) => (least, 1),
        (Mode::Six, _) => (1, 1),
    }
}

/// Holds every pixel of `block`, as the reference decoder decodes it by the
/// exact profile, to what `codes` mean between `ends` in `mode`.
fn decodes_to(block: &Channel, mode: Mode, signed: bool, ends: [u8; 2], codes: &[u8; 16]) {
    let found = reference::channel(Profile::Exact, signed, &block.pack());
    for (value, &code) in found.iter().zip(codes) {
        let (num, den) = meant(mode, signed, ends, code);
        assert_eq!(
            i64::from(value.num) * den,
            num * i64::from(value.den),
            "code {code} between {ends:?}, signed {signed}, {mode:?}: {block:?}"
        );
    }
}

#[test]
fn every_bit_is_one_bit_of_one_field() {
    for bit in 0..64 {
        let mut expected = Channel {
            ends: [0; 2],
            codes: [0; 16],
        };
        if bit < 16 {
            expected.ends[bit / 8] = 1 << (bit % 8);
        } else {
            expected.codes[(bit - 16) / 3] = 1 << ((bit - 16) % 3);
        }
        let bytes = (1u64 << bit).to_le_bytes();
        assert_eq!(Channel::parse(&bytes), expected, "bit {bit}");
        assert_eq!(expected.pack(), bytes, "bit {bit}");
    }
}

#[test]
fn a_block_made_by_hand_has_its_fields() {
    // The codes 0 to 7 from the lowest bit up are the 24 bits
    // 111 110 101 100 011 010 001 000, or FA C6 88.
    let bytes = [0x12, 0xF4, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
    let block = Channel {
        ends: [0x12, 0xF4],
        codes: EVERY_CODE,
    };
    assert_eq!(Channel::parse(&bytes), block);
    assert_eq!(block.pack(), bytes);
    // 0xF4 is 244, or -12 signed: the greater endpoint, and the less.
    assert_eq!(block.mode(false), Mode::Six);
    assert_eq!(block.mode(true), Mode::Eight);
}

#[test]
fn fields_and_bytes_pack_and_parse_to_themselves() {
    let mut random = Random(fresh(501));
    for ends in every_pair() {
        let block = Channel {
            ends,
            codes: random_codes(&mut random),
        };
        assert_eq!(Channel::parse(&block.pack()), block);
        let bytes = random.next().to_le_bytes();
        assert_eq!(Channel::parse(&bytes).pack(), bytes);
    }
}

#[test]
fn a_block_decodes_to_what_its_fields_say() {
    let mut random = Random(fresh(502));
    for ends in every_pair() {
        let codes = random_codes(&mut random);
        let block = Channel { ends, codes };
        assert_eq!(
            reference::codes(&block.pack()),
            codes.map(usize::from),
            "{block:?}"
        );
        for signed in [false, true] {
            decodes_to(&block, block.mode(signed), signed, ends, &codes);
        }
    }
}

#[test]
fn a_pair_in_either_order_makes_a_block_of_the_mode_asked_for() {
    for ends in every_pair() {
        for signed in [false, true] {
            for mode in [Mode::Eight, Mode::Six] {
                let block = Channel::in_mode(mode, signed, ends, EVERY_CODE);
                decodes_to(&block, mode, signed, ends, &EVERY_CODE);
                let first = meant(mode, signed, ends, 0);
                if mode == Mode::Eight && first == meant(mode, signed, ends, 1) {
                    assert_eq!(block.codes, [0; 16], "{ends:?}, signed {signed}");
                } else {
                    assert_eq!(block.mode(signed), mode, "{ends:?}, signed {signed}");
                }
                assert!(
                    !(signed && block.ends.contains(&0x80)),
                    "{ends:?}: -128 is never written"
                );
            }
        }
    }
}

#[test]
fn a_block_already_in_its_mode_is_left_as_it_is() {
    let mut random = Random(fresh(503));
    for ends in every_pair() {
        let codes = random_codes(&mut random);
        let block = Channel { ends, codes };
        assert_eq!(
            Channel::in_mode(block.mode(false), false, ends, codes),
            block
        );
        if !ends.contains(&0x80) {
            assert_eq!(Channel::in_mode(block.mode(true), true, ends, codes), block);
        }
    }
}

#[test]
fn two_channels_side_by_side_are_a_block_of_bc5() {
    let mut random = Random(fresh(504));
    for (format, signed) in [(Format::Bc5Unorm, false), (Format::Bc5Snorm, true)] {
        for _ in 0..2_000 {
            let [red, green] = [(); 2].map(|()| Channel {
                ends: (random.next() as u16).to_le_bytes(),
                codes: random_codes(&mut random),
            });
            let bytes: Vec<u8> = [red.pack(), green.pack()].concat();
            let mut found = [0; 64];
            let pixels = PixelsMut::new(&mut found, 4, 4, 16, PixelFormat::Rg16);
            crate::decode(format, &bytes, pixels).expect("a block's size");
            let [red, green] =
                [red, green].map(|half| reference::channel(Profile::Exact, signed, &half.pack()));
            for (pixel, found) in found.as_chunks::<4>().0.iter().enumerate() {
                let expected = [red[pixel], green[pixel]].map(|value| {
                    if signed {
                        value.snorm16().to_le_bytes()
                    } else {
                        value.unorm16().to_le_bytes()
                    }
                });
                assert_eq!(found, expected.as_flattened(), "pixel {pixel} of {bytes:?}");
            }
        }
    }
}
