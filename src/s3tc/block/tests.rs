//! The blocks' fields against bytes made by hand, what the reference
//! decoder reads, and each other.

use crate::testing::fresh;
use std::vec::Vec;

use super::{Color, Explicit, Mode, endpoint};
use crate::bc7::block::tests::Random;
use crate::format::Format;
use crate::profile::Profile;
use crate::rgtc::block::Channel;
use crate::rgtc::palette::alpha;
use crate::s3tc::palette::{colors, fields};
use crate::s3tc::reference::texels;

/// Every code, four times.
const EVERY_CODE: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];

/// Sixteen random codes.
fn random_codes(random: &mut Random) -> [u8; 16] {
    let bits = random.next();
    core::array::from_fn(|pixel| (bits >> (2 * pixel)) as u8 & 3)
}

/// Sixteen random alphas.
fn random_alphas(random: &mut Random) -> Explicit {
    let bits = random.next();
    Explicit(core::array::from_fn(|pixel| {
        (bits >> (4 * pixel)) as u8 & 15
    }))
}

/// Pairs of endpoints: every one against itself and against the next, both
/// ways round, and random ones.
fn pairs(random: &mut Random) -> Vec<[u16; 2]> {
    let near = (0..=u16::MAX).flat_map(|end| {
        let next = end.wrapping_add(1);
        [[end, end], [end, next], [next, end]]
    });
    let far = (0..100_000).map(|_| {
        let bits = random.next();
        [bits as u16, (bits >> 16) as u16]
    });
    near.chain(far).collect()
}

/// Holds every pixel of `block`, as the reference decoder decodes it by the
/// exact profile in each format that can read it in `mode`, to what `codes`
/// mean between `ends` in `mode`.
fn decodes_to(block: &Color, mode: Mode, ends: [u16; 2], codes: &[u8; 16]) {
    let meant = colors(Profile::Exact, ends[0], ends[1], mode == Mode::Four);
    let meant = codes.map(|code| meant[usize::from(code)]);
    let opaque = meant.map(|[r, g, b, _]| [r, g, b, 255]);
    let bytes = block.pack();
    let what = || std::format!("{codes:?} between {ends:?}, {mode:?}: {block:?}");
    let found = texels(Profile::Exact, Format::Bc1Rgba, &bytes);
    assert_eq!(found, meant, "{}", what());
    let found = texels(Profile::Exact, Format::Bc1Rgb, &bytes);
    assert_eq!(found, opaque, "{}", what());
    if mode == Mode::Four {
        // An opaque alpha before it: BC2's fifteens, and BC3's 255s.
        let mut whole = [0xFF; 16];
        whole[8..].copy_from_slice(&bytes);
        for format in [Format::Bc2, Format::Bc3] {
            let found = texels(Profile::Exact, format, &whole);
            assert_eq!(found, opaque, "{format:?}: {}", what());
        }
    }
}

#[test]
fn an_endpoint_is_its_fields() {
    for color in 0..=u16::MAX {
        assert_eq!(endpoint(fields(color).map(|field| field as u8)), color);
    }
    assert_eq!(endpoint([31, 0, 0]), 0xF800);
    assert_eq!(endpoint([0, 63, 0]), 0x07E0);
    assert_eq!(endpoint([0, 0, 31]), 0x001F);
}

#[test]
fn every_bit_is_one_bit_of_one_field() {
    for bit in 0..64 {
        let bytes = (1u64 << bit).to_le_bytes();
        let mut color = Color {
            ends: [0; 2],
            codes: [0; 16],
        };
        if bit < 32 {
            color.ends[bit / 16] = 1 << (bit % 16);
        } else {
            color.codes[(bit - 32) / 2] = 1 << (bit % 2);
        }
        assert_eq!(Color::parse(&bytes), color, "bit {bit}");
        assert_eq!(color.pack(), bytes, "bit {bit}");
        let mut explicit = Explicit([0; 16]);
        explicit.0[bit / 4] = 1 << (bit % 4);
        assert_eq!(Explicit::parse(&bytes), explicit, "bit {bit}");
        assert_eq!(explicit.pack(), bytes, "bit {bit}");
    }
}

#[test]
fn blocks_made_by_hand_have_their_fields() {
    // Red, then blue. The codes 0 to 3 from the lowest bit up are the byte
    // 11 10 01 00.
    let bytes = [0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4];
    let block = Color {
        ends: [0xF800, 0x001F],
        codes: EVERY_CODE,
    };
    assert_eq!(Color::parse(&bytes), block);
    assert_eq!(block.pack(), bytes);
    assert_eq!(block.mode(), Mode::Four);
    let swapped = Color {
        ends: [0x001F, 0xF800],
        ..block
    };
    assert_eq!(swapped.mode(), Mode::Three);
    // The alphas 0 to 15 are the number FEDC BA98 7654 3210.
    let bytes = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
    let alphas = Explicit(core::array::from_fn(|pixel| pixel as u8));
    assert_eq!(Explicit::parse(&bytes), alphas);
    assert_eq!(alphas.pack(), bytes);
}

#[test]
fn fields_and_bytes_pack_and_parse_to_themselves() {
    let mut random = Random(fresh(601));
    for ends in pairs(&mut random) {
        let block = Color {
            ends,
            codes: random_codes(&mut random),
        };
        assert_eq!(Color::parse(&block.pack()), block);
        let bytes = random.next().to_le_bytes();
        assert_eq!(Color::parse(&bytes).pack(), bytes);
        assert_eq!(Explicit::parse(&bytes).pack(), bytes);
        let alphas = random_alphas(&mut random);
        assert_eq!(Explicit::parse(&alphas.pack()), alphas);
    }
}

#[test]
fn a_block_decodes_to_what_its_fields_say() {
    let mut random = Random(fresh(602));
    for ends in pairs(&mut random) {
        let codes = random_codes(&mut random);
        let block = Color { ends, codes };
        decodes_to(&block, block.mode(), ends, &codes);
    }
}

#[test]
fn a_pair_in_either_order_makes_a_block_of_the_mode_asked_for() {
    let mut random = Random(fresh(603));
    for ends in pairs(&mut random) {
        for mode in [Mode::Four, Mode::Three] {
            let block = Color::in_mode(mode, ends, EVERY_CODE);
            if mode == Mode::Four && ends[0] == ends[1] {
                // BC1 reads this block as three colours, and every other
                // format as four. Code 0 is the same colour in both.
                assert_eq!(block.codes, [0; 16], "{ends:?}");
            } else {
                assert_eq!(block.mode(), mode, "{ends:?}");
            }
            decodes_to(&block, mode, ends, &EVERY_CODE);
        }
    }
}

#[test]
fn a_block_already_in_its_mode_is_left_as_it_is() {
    let mut random = Random(fresh(604));
    for ends in pairs(&mut random) {
        let codes = random_codes(&mut random);
        let block = Color { ends, codes };
        assert_eq!(Color::in_mode(block.mode(), ends, codes), block);
    }
}

#[test]
fn an_alpha_block_before_a_color_block_is_a_block_of_bc2_or_bc3() {
    let mut random = Random(fresh(605));
    for _ in 0..20_000 {
        let color = random.next().to_le_bytes();
        let explicit = random_alphas(&mut random);
        let whole: Vec<u8> = [explicit.pack(), color].concat();
        let found = texels(Profile::Exact, Format::Bc2, &whole);
        assert_eq!(found.map(|pixel| pixel[3]), explicit.0.map(|a| 17 * a));

        let bits = random.next();
        let channel = Channel {
            ends: (random.next() as u16).to_le_bytes(),
            codes: core::array::from_fn(|pixel| (bits >> (3 * pixel)) as u8 & 7),
        };
        let whole: Vec<u8> = [channel.pack(), color].concat();
        let found = texels(Profile::Exact, Format::Bc3, &whole);
        let palette = alpha(Profile::Exact, channel.ends[0], channel.ends[1]);
        assert_eq!(
            found.map(|pixel| pixel[3]),
            channel.codes.map(|code| palette[usize::from(code)])
        );
    }
}
