//! The colours' error and blocks against the reference decoder, and the
//! blocks the encoder's tests are run on.

use crate::testing::fresh;
use std::vec::Vec;

use super::{Colors, Palette, Palettes};
use crate::bc7::block::tests::Random;
use crate::encode::color::texels::Texels;
use crate::format::Format;
use crate::profile::Profile;
use crate::s3tc::block::Color;
use crate::s3tc::palette::BITS;
use crate::s3tc::reference;

/// Weights of every kind: all alike, uneven, the heaviest of the light ones,
/// with channels that count for nothing, and heavy.
pub(crate) const WEIGHTS: [[u32; 3]; 11] = [
    [1; 3],
    [3, 10, 1],
    [85; 3],
    [253, 1, 1],
    [2, 0, 5],
    [0, 0, 1],
    [299, 587, 114],
    [65_535; 3],
    [65_535, 1, 256],
    [0, 65_535, 1],
    [86, 85, 85],
];

/// A block of pixels all there, each `rgb` and an alpha of 255.
pub(crate) fn whole(rgb: [[u8; 3]; 16]) -> Texels {
    Texels {
        rgba: rgb.map(|[r, g, b]| [r, g, b, 255]),
        mask: u16::MAX,
    }
}

/// Blocks of the kinds that end differently: near a line, near two colours,
/// a few levels apart, near black in part, and noise over `spread` levels.
pub(crate) fn blocks(random: &mut Random, spread: u64) -> Vec<Texels> {
    let color = |random: &mut Random| [(); 3].map(|()| random.below(256) as i32);
    let near = |random: &mut Random, at: [i32; 3], spread: u64| {
        at.map(|value| {
            (value + random.below(spread + 1) as i32 - spread as i32 / 2).clamp(0, 255) as u8
        })
    };
    let [one, other] = [(); 2].map(|()| color(random));
    let line = core::array::from_fn(|_| {
        let part = random.below(17) as i32;
        let at = [0, 1, 2].map(|c| one[c] + (other[c] - one[c]) * part / 16);
        near(random, at, 6)
    });
    let two = core::array::from_fn(|_| {
        let at = if random.below(3) == 0 { one } else { other };
        near(random, at, 4)
    });
    let close = core::array::from_fn(|_| near(random, one, 5));
    let dark = core::array::from_fn(|_| match random.below(3) {
        0 => near(random, [4; 3], 8),
        _ => near(random, other, 24),
    });
    let noise = core::array::from_fn(|_| near(random, [128; 3], spread));
    [line, two, close, dark, noise].map(whole).to_vec()
}

/// `texels` with some of the pixels absent, never all.
pub(crate) fn at_an_edge(random: &mut Random, mut texels: Texels) -> Texels {
    texels.mask = [0x3333, 0x00FF, 0x1111, 0x0007][random.below(4) as usize];
    for (pixel, rgba) in texels.rgba.iter_mut().enumerate() {
        if texels.mask >> pixel & 1 == 0 {
            *rgba = [0; 4];
        }
    }
    texels
}

/// The error of `block` for the pixels of `texels` whose alpha is at least
/// `threshold`, as the reference decoder decodes it in `format`.
pub(crate) fn decoded_error(
    texels: &Texels,
    weights: [u32; 3],
    threshold: u8,
    (format, block): (Format, &Color),
) -> u64 {
    let mut bytes = [0xFF; 16];
    bytes[8..].copy_from_slice(&block.pack());
    let bytes = if format.block_bytes() == 8 {
        &bytes[8..]
    } else {
        &bytes
    };
    let mut decoded = reference::texels(Profile::Exact, format, bytes);
    let mut texels = *texels;
    for (pixel, texel) in texels.rgba.iter().enumerate() {
        if texel[3] < threshold {
            texels.mask &= !(1 << pixel);
        }
        decoded[pixel][3] = 0;
    }
    let [r, g, b] = weights;
    texels.error(&decoded, &[r, g, b, 0])
}

/// The format whose blocks have `palettes`.
pub(crate) fn format(palettes: Palettes) -> Format {
    match palettes {
        Palettes::Four => Format::Bc3,
        Palettes::Either => Format::Bc1Rgba,
        Palettes::Black => Format::Bc1Rgb,
    }
}

#[test]
fn the_error_is_what_the_reference_decoder_makes_of_the_block() {
    let mut random = Random(fresh(540));
    for _ in 0..200 {
        let ends = BITS.map(|bits| [(); 2].map(|()| random.below(1 << bits) as u8));
        for texels in blocks(&mut random, 255) {
            let edge = at_an_edge(&mut random, texels);
            for texels in [texels, edge] {
                let weights = WEIGHTS[random.below(WEIGHTS.len() as u64) as usize];
                for palettes in [Palettes::Four, Palettes::Either, Palettes::Black] {
                    let colors = Colors::new(&texels, weights, palettes);
                    for &palette in colors.palettes() {
                        let (error, codes) = colors.nearest(palette, &ends);
                        let block = colors.block(palette, &ends, codes);
                        let coded = (format(palettes), &block);
                        assert_eq!(
                            decoded_error(&texels, weights, 0, coded),
                            error,
                            "{palette:?} between {ends:?}, {weights:?}: {texels:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn only_a_pixel_to_be_transparent_is() {
    let mut random = Random(fresh(541));
    for _ in 0..100 {
        let ends = BITS.map(|bits| [(); 2].map(|()| random.below(1 << bits) as u8));
        for mut texels in blocks(&mut random, 255) {
            for rgba in &mut texels.rgba {
                rgba[3] = [0, 127, 128, 255, random.next() as u8][random.below(5) as usize];
            }
            let threshold = [0, 1, 128, 255][random.below(4) as usize];
            let colors = Colors::cut_out(&texels, [1; 3], threshold);
            for &palette in colors.palettes() {
                let (error, codes) = colors.nearest(palette, &ends);
                let block = colors.block(palette, &ends, codes);
                let decoded = reference::texels(Profile::Exact, Format::Bc1Rgba, &block.pack());
                for (texel, decoded) in texels.rgba.iter().zip(decoded) {
                    let expected = if texel[3] < threshold { 0 } else { 255 };
                    assert_eq!(decoded[3], expected, "{threshold}: {texels:?}");
                }
                let coded = (Format::Bc1Rgba, &block);
                assert_eq!(decoded_error(&texels, [1; 3], threshold, coded), error);
            }
        }
    }
}

#[test]
fn a_palette_without_a_fourth_color_never_has_its_code() {
    for a in 0..=255 {
        for b in 0..=255 {
            let [first, second, third, fourth] = Palette::Half.values(a, b);
            assert_eq!([first, second, fourth], [a, b, third]);
        }
    }
    let mut random = Random(fresh(542));
    for texels in blocks(&mut random, 255) {
        let colors = Colors::new(&texels, [1; 3], Palettes::Either);
        let (_, codes) = colors.nearest(Palette::Half, &[[0, 31], [0, 63], [0, 31]]);
        assert!(!codes.contains(&3), "{codes:?}");
    }
}
