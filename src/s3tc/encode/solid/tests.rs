//! The tables against every pair of endpoints there is, and the blocks
//! against the reference decoder.

use crate::testing::fresh;

use super::{HALVES, THIRDS, block};
use crate::bc7::block::tests::Random;
use crate::profile::Profile;
use crate::s3tc::block::{Mode, endpoint};
use crate::s3tc::encode::colors::tests::{WEIGHTS, at_an_edge, decoded_error, format, whole};
use crate::s3tc::encode::colors::{Colors, Palettes};
use crate::s3tc::palette::colors;

const VENDORS: [Profile; 4] = [
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
    Profile::Apple,
];

#[test]
fn no_endpoints_are_nearer_to_a_value() {
    for (four, tables) in [(true, &THIRDS), (false, &HALVES)] {
        for (channel, top, table) in [(0, 31, &tables[0]), (1, 63, &tables[1])] {
            // By value: how far the nearest is by the exact profile, by the
            // vendors' furthest, and how far apart its endpoints are, all
            // from the decoder's palettes.
            let mut least = [(u8::MAX, u8::MAX, u8::MAX); 256];
            let mut any = [u8::MAX; 256];
            for a in 0..=top {
                for b in 0..=top {
                    let end = |value: u8| {
                        endpoint(if channel == 0 {
                            [value, 0, 0]
                        } else {
                            [0, value, 0]
                        })
                    };
                    let (one, other) = (end(a), end(b));
                    let exact =
                        colors(Profile::Exact, one, other, four).map(|color| color[channel]);
                    let codes = if four { 4 } else { 3 };
                    let vendors = VENDORS.map(|vendor| {
                        let ways = [
                            colors(vendor, one, other, four)[2],
                            colors(vendor, other, one, four)[if four { 3 } else { 2 }],
                        ];
                        ways.map(|color| color[channel])
                    });
                    for value in 0..=255u8 {
                        let furthest = vendors
                            .as_flattened()
                            .iter()
                            .map(|off| off.abs_diff(value))
                            .max();
                        let found = (
                            exact[2].abs_diff(value),
                            furthest.expect("vendors"),
                            a.abs_diff(b),
                        );
                        let entry = &mut least[usize::from(value)];
                        *entry = (*entry).min(found);
                        for code in &exact[..codes] {
                            let entry = &mut any[usize::from(value)];
                            *entry = (*entry).min(code.abs_diff(value));
                        }
                    }
                }
            }
            for value in 0..256 {
                let found = &table[value];
                let [a, b] = found.ends(if top == 31 { 5 } else { 6 });
                let off = usize::from(found.decoded).abs_diff(value) as u8;
                assert_eq!(
                    (off, found.furthest, a.abs_diff(b)),
                    least[value],
                    "{value} of {top}, four {four}"
                );
                assert_eq!(off, any[value], "another code is nearer to {value}");
            }
        }
    }
}

#[test]
fn a_block_of_one_color_decodes_as_near_as_said() {
    let mut random = Random(fresh(550));
    let greys = (0..=255).map(|value| [value; 3]);
    let others: std::vec::Vec<_> = (0..2000)
        .map(|_| [(); 3].map(|()| random.next() as u8))
        .collect();
    for color in greys.chain(others) {
        let texels = whole([color; 16]);
        let edge = at_an_edge(&mut random, texels);
        for texels in [texels, edge] {
            let weights = WEIGHTS[random.below(WEIGHTS.len() as u64) as usize];
            let errors = [Palettes::Four, Palettes::Either, Palettes::Black].map(|palettes| {
                let colors = Colors::new(&texels, weights, palettes);
                let fitted = block(&colors, color);
                let coded = (format(palettes), &fitted.block);
                let decoded = decoded_error(&texels, weights, 0, coded);
                assert_eq!(decoded, fitted.error, "{color:?}, {palettes:?}");
                fitted.error
            });
            assert!(errors[1] <= errors[0] && errors[2] == errors[1]);
        }
    }
}

#[test]
fn a_block_with_nothing_to_show_is_transparent() {
    let texels = whole([[9, 200, 31]; 16]);
    let texels = crate::encode::color::texels::Texels {
        rgba: texels.rgba.map(|[r, g, b, _]| [r, g, b, 0]),
        ..texels
    };
    let colors = Colors::cut_out(&texels, [1; 3], 128);
    let fitted = block(&colors, colors.one().expect("nothing counts"));
    assert_eq!(fitted.error, 0);
    assert_eq!(fitted.block.mode(), Mode::Three);
    assert_eq!(fitted.block.codes, [3; 16]);
}
