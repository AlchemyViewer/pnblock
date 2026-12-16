//! The fast decoder against the reference, at every instruction set the
//! host has, for every format, pixel format and profile.

use std::vec;
use std::vec::Vec;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch};

use super::{Amd, Colours, Ends, Exact, Intel, Nvidia, image, palette_bytes};
use crate::bc7::block::tests::Random;
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;
use crate::s3tc::palette::tests::{every_pair, pack};
use crate::s3tc::{palette, reference};

/// Half the stack of a Windows program's main thread, the least a main
/// thread has among the platforms the workspace is tested on.
const HALF_MAIN_STACK: usize = 512 * 1024;

const FORMATS: [Format; 4] = [Format::Bc1Rgb, Format::Bc1Rgba, Format::Bc2, Format::Bc3];

const PIXELS: [PixelFormat; 2] = [PixelFormat::Rgba8, PixelFormat::Bgra8];

const PROFILES: [Profile; 4] = [
    Profile::Exact,
    Profile::Intel,
    Profile::Amd,
    Profile::Nvidia,
];

/// Every instruction set level this host can run, best first, down to the
/// scalar fallback, which a target without SIMD runs.
fn host_levels() -> Vec<Level> {
    let best = Level::try_detect().unwrap_or(Level::baseline());
    let mut all = vec![best];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        all.extend(best.as_avx512().map(Level::Avx512));
        all.extend(best.as_avx2().map(Level::Avx2));
        all.extend(best.as_sse4_2().map(Level::Sse4_2));
        all.extend(best.as_sse2().map(Level::Sse2));
    };
    all.push(Level::baseline());
    all.push(Level::fallback());
    all
}

/// Decodes `blocks` of `format` as an image `across` blocks wide, by the
/// vector code at `level` or (`level` none) the reference.
fn decode(
    level: Option<Level>,
    profile: Profile,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    across: usize,
) -> Vec<u8> {
    let count = blocks.len() / format.block_bytes();
    let (width, height) = (4 * across, 4 * count / across);
    let mut out = vec![0x5A; 4 * width * height];
    if let Some(level) = level {
        // The vector code even where the decoder runs the reference: a
        // target with vectors this host cannot run compiles the same code.
        image(
            level,
            profile,
            format,
            pixels,
            blocks,
            width,
            height,
            &mut out,
            4 * width,
        );
    } else {
        out.fill(0xA5);
        reference::image(
            profile,
            format,
            pixels,
            blocks,
            width,
            height,
            &mut out,
            4 * width,
        );
    }
    out
}

/// Holds every level's decode of `blocks` of `format`, to each pixel
/// format and by each profile, to the reference's, and names the first
/// block that differs.
fn alike(format: Format, blocks: &[u8], across: usize) {
    let size = format.block_bytes();
    for profile in PROFILES {
        for pixels in PIXELS {
            let expected = decode(None, profile, format, pixels, blocks, across);
            for level in host_levels() {
                let found = decode(Some(level), profile, format, pixels, blocks, across);
                if found == expected {
                    continue;
                }
                for (n, one) in blocks.chunks_exact(size).enumerate() {
                    assert_eq!(
                        decode(Some(level), profile, format, pixels, one, 1),
                        decode(None, profile, format, pixels, one, 1),
                        "{format:?} block {n} to {pixels:?} by {profile:?} at {level:?}: {one:02x?}"
                    );
                }
                panic!("an image differs at {level:?} where none of its blocks does");
            }
        }
    }
}

/// A colour block of `color0` and `color1` whose rows each have codes 0
/// to 3, shifted by `turn` places.
fn colour(color0: u16, color1: u16, turn: u8) -> [u8; 8] {
    let row = (0..4).fold(0u8, |row, x| row | ((x + turn) % 4) << (2 * x));
    let [a, b] = color0.to_le_bytes();
    let [c, d] = color1.to_le_bytes();
    [
        a,
        b,
        c,
        d,
        row,
        row.rotate_left(2),
        row.rotate_left(4),
        row.rotate_left(6),
    ]
}

/// Colour blocks of every pair of endpoint values of each width, both
/// ways round, so that each appears with four colours and with three;
/// and every first endpoint against itself and its neighbours, `step`
/// apart.
fn colours(step: usize) -> Vec<[u8; 8]> {
    let mut blocks = Vec::new();
    // Red's lowest bit, set in one endpoint and clear in the other, makes
    // that one the greater where red is otherwise equal: green's and
    // blue's pairs both ways round in either shape.
    let red = pack(1, 0, 0);
    for (_, _, _, _, color0, color1) in every_pair() {
        blocks.push(colour(color0, color1, 0));
        blocks.push(colour(color0 | red, color1 & !red, 1));
        blocks.push(colour(color0 & !red, color1 | red, 2));
    }
    for color0 in (0..=u16::MAX).step_by(step) {
        for color1 in [color0.wrapping_sub(1), color0, color0.wrapping_add(1)] {
            blocks.push(colour(color0, color1, (color0 % 4) as u8));
        }
    }
    blocks
}

/// `colours` as blocks of `format`, each with an alpha block before it
/// where the format has one: for BC2 every alpha in every place, for BC3
/// every pair of alpha endpoints `step` apart in turn, with every code.
fn blocks(format: Format, colours: &[[u8; 8]], step: usize) -> Vec<u8> {
    let mut all = Vec::new();
    let pairs: Vec<(u8, u8)> = (0..=255u8)
        .step_by(step)
        .flat_map(|a| (0..=255u8).step_by(step).map(move |b| (a, b)))
        .collect();
    for (n, colour) in colours.iter().enumerate() {
        match format {
            Format::Bc2 => {
                let turn = n as u64 % 16;
                let alpha = (0..16).fold(0u64, |bits, pixel| {
                    bits | ((pixel + turn) % 16) << (4 * pixel)
                });
                all.extend_from_slice(&alpha.to_le_bytes());
            }
            Format::Bc3 => {
                let (a, b) = pairs[n % pairs.len()];
                let codes = (0..16u64).fold(0u64, |bits, pixel| {
                    bits | ((pixel + n as u64) % 8) << (3 * pixel)
                });
                let codes = codes.to_le_bytes();
                all.extend_from_slice(&[
                    a, b, codes[0], codes[1], codes[2], codes[3], codes[4], codes[5],
                ]);
            }
            _ => {}
        }
        all.extend_from_slice(colour);
    }
    all
}

/// The palette of `C` in lanes for the colour block `bytes`, as bytes.
fn in_lanes<C: Colours, S: Simd>(
    simd: S,
    bytes: &[u8; 8],
    three: bool,
    transparent: bool,
) -> [u8; 16] {
    *palette_bytes(C::colours(simd, Ends::read(bytes, three, transparent))).as_array()
}

/// Holds every palette of `C` in lanes, for every pair of each channel's
/// stored values, in each shape, to the reference colours of `profile`, at
/// every level the host has. The reference's are made outside the vector
/// code's instruction set.
fn palettes_in_lanes<C: Colours>(profile: Profile) {
    for level in host_levels() {
        for (a, b, bits, channel, color0, color1) in every_pair() {
            let mut bytes = [0; 8];
            bytes[..2].copy_from_slice(&color0.to_le_bytes());
            bytes[2..4].copy_from_slice(&color1.to_le_bytes());
            for (three, transparent) in [(false, false), (true, false), (true, true)] {
                let four = !three || color0 > color1;
                let mut expected = palette::colours(profile, color0, color1, four);
                if !four && !transparent {
                    // An opaque black.
                    expected[3][3] = 255;
                }
                let found =
                    dispatch!(level, simd => in_lanes::<C, _>(simd, &bytes, three, transparent));
                assert_eq!(
                    &found[..],
                    expected.as_flattened(),
                    "{profile:?} at {level:?}: {bits}-bit {a} and {b}, channel {channel}, three {three}, transparent {transparent}"
                );
            }
        }
    }
}

#[test]
fn every_palette_in_lanes_is_the_references_for_every_pair_of_each_channel() {
    palettes_in_lanes::<Exact>(Profile::Exact);
    palettes_in_lanes::<Intel>(Profile::Intel);
    palettes_in_lanes::<Amd>(Profile::Amd);
    palettes_in_lanes::<Nvidia>(Profile::Nvidia);
}

#[test]
fn every_pair_of_endpoints_and_every_code_decodes_as_the_reference() {
    // An unoptimised build's vector code takes many times an optimised
    // one's.
    let step = if cfg!(debug_assertions) { 61 } else { 1 };
    let colours = colours(step);
    for format in FORMATS {
        let blocks = blocks(format, &colours, step.min(7));
        let count = blocks.len() / format.block_bytes();
        // As many blocks across as divide the count.
        let across = (1..=64)
            .rev()
            .find(|&across| count.is_multiple_of(across))
            .expect("1 divides");
        alike(format, &blocks, across);
    }
}

/// `count` blocks of random bytes of `format`, and some whose endpoints
/// are equal.
fn random_blocks(random: &mut Random, format: Format, count: usize) -> Vec<u8> {
    let size = format.block_bytes();
    let mut blocks = vec![0; size * count];
    for block in blocks.as_chunks_mut::<8>().0 {
        *block = random.next().to_le_bytes();
        if random.below(8) == 0 {
            block[2] = block[0];
            block[3] = block[1];
        }
    }
    blocks
}

#[test]
fn random_blocks_decode_as_the_reference() {
    let count = if cfg!(debug_assertions) {
        1_024
    } else {
        65_536
    };
    let mut random = Random(31);
    for format in FORMATS {
        alike(format, &random_blocks(&mut random, format, count), 64);
    }
}

#[test]
#[ignore = "four million blocks of each format at every level: for an optimised build"]
fn random_blocks_decode_as_the_reference_at_length() {
    let mut random = Random(32);
    for _ in 0..16 {
        for format in FORMATS {
            alike(format, &random_blocks(&mut random, format, 1 << 16), 256);
        }
    }
}

#[test]
fn blocks_at_the_edges_are_cut_to_the_image() {
    let mut random = Random(33);
    for format in FORMATS {
        for pixels in PIXELS {
            for height in 1..=9usize {
                for width in 1..=13usize {
                    let (across, down) = (width.div_ceil(4), height.div_ceil(4));
                    let blocks = random_blocks(&mut random, format, across * down);
                    let whole = decode(None, Profile::Exact, format, pixels, &blocks, across);
                    for (pad, tail) in [(0, 0), (3, 0), (16, 5)] {
                        let stride = 4 * width + pad;
                        let len = stride * (height - 1) + 4 * width + tail;
                        let mut expected = vec![0xC3u8; len];
                        for y in 0..height {
                            let from = 16 * across * y;
                            expected[y * stride..y * stride + 4 * width]
                                .copy_from_slice(&whole[from..from + 4 * width]);
                        }
                        let mut out = vec![0xC3u8; len];
                        let blocks = &blocks;
                        reference::image(
                            Profile::Exact,
                            format,
                            pixels,
                            blocks,
                            width,
                            height,
                            &mut out,
                            stride,
                        );
                        assert_eq!(
                            out, expected,
                            "the reference at {width}x{height}, stride {stride}"
                        );
                        for level in host_levels() {
                            let mut out = vec![0xC3u8; len];
                            image(
                                level,
                                Profile::Exact,
                                format,
                                pixels,
                                blocks,
                                width,
                                height,
                                &mut out,
                                stride,
                            );
                            assert_eq!(
                                out, expected,
                                "{format:?} to {pixels:?} at {level:?}, {width}x{height}, stride {stride}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Decodes at every instruction set level the host has fit in half the
/// stack of a Windows program's main thread, in an unoptimised build too,
/// where the vector code's frame holds every value it ever names: each
/// kernel is dispatched on its own, so a frame holds one kernel's. The
/// fallback level runs the reference, as BC7's does.
#[test]
fn decodes_at_every_level_fit_a_main_threads_stack() {
    let mut random = Random(34);
    let inputs: Vec<(Format, Vec<u8>)> = FORMATS
        .into_iter()
        .map(|format| (format, random_blocks(&mut random, format, 40)))
        .collect();
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(move || {
            for (format, blocks) in &inputs {
                for profile in PROFILES {
                    for pixels in PIXELS {
                        for level in host_levels() {
                            // Five blocks across less a pixel, and eight
                            // down less one: whole blocks and both cut
                            // edges.
                            let (width, height) = (19, 31);
                            let mut out = vec![0; 4 * width * height];
                            crate::s3tc::DECODERS.image(
                                Some(level),
                                profile,
                                *format,
                                pixels,
                                blocks,
                                width,
                                height,
                                &mut out,
                                4 * width,
                            );
                        }
                    }
                }
            }
        })
        .expect("a thread starts")
        .join()
        .expect("the decodes fit the stack");
}
