//! The fast decoder against the reference, at every instruction set the
//! host has, for every format, pixel format and profile.

use std::vec;
use std::vec::Vec;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, i32x8};

use super::{Amd, Channel, Ends, Exact, Intel, Nvidia, Palette, image};
use crate::bc7::block::tests::Random;
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;
use crate::rgtc::palette::{self, AMD_LOW};
use crate::rgtc::reference;

/// Half the stack of a Windows program's main thread, the least a main
/// thread has among the platforms the workspace is tested on.
const HALF_MAIN_STACK: usize = 512 * 1024;

const FORMATS: [Format; 4] = [
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
];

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

/// An image `across` blocks wide of `blocks`: its width, height and
/// stride as `pixels` lays it out.
fn shape(
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    across: usize,
) -> (usize, usize, usize) {
    let count = blocks.len() / format.block_bytes();
    let (width, height) = (4 * across, 4 * count / across);
    (width, height, width * pixels.bytes_per_pixel())
}

/// Decodes `blocks` with the vector code at `level`, even at the scalar
/// fallback, where the decoder runs the reference instead: a target with
/// vectors this host cannot run compiles the same code.
fn fast(
    level: Level,
    profile: Profile,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    across: usize,
) -> Vec<u8> {
    let (width, height, stride) = shape(format, pixels, blocks, across);
    let mut out = vec![0x5A; stride * height];
    image(
        level, profile, format, pixels, blocks, width, height, &mut out, stride,
    );
    out
}

fn slow(
    profile: Profile,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    across: usize,
) -> Vec<u8> {
    let (width, height, stride) = shape(format, pixels, blocks, across);
    let mut out = vec![0xA5; stride * height];
    reference::image(
        profile, format, pixels, blocks, width, height, &mut out, stride,
    );
    out
}

/// Holds every level's decode of `blocks` of `format`, to each pixel
/// format and by each profile, to the reference's, and names the first
/// block that differs.
fn alike(format: Format, blocks: &[u8], across: usize, levels: &[Level]) {
    let size = format.block_bytes();
    for profile in PROFILES {
        for &pixels in format.pixel_formats() {
            let expected = slow(profile, format, pixels, blocks, across);
            for &level in levels {
                let found = fast(level, profile, format, pixels, blocks, across);
                if found == expected {
                    continue;
                }
                for (n, one) in blocks.chunks_exact(size).enumerate() {
                    assert_eq!(
                        fast(level, profile, format, pixels, one, 1),
                        slow(profile, format, pixels, one, 1),
                        "{format:?} block {n} to {pixels:?} by {profile:?} at {level:?}: {one:02x?}"
                    );
                }
                panic!("an image differs at {level:?} where none of its blocks does");
            }
        }
    }
}

/// A channel's block with endpoints `red0` and `red1` and each code twice,
/// shifted by `turn` places.
fn channel(red0: u8, red1: u8, turn: u64) -> [u8; 8] {
    let mut bits = 0u64;
    for pixel in 0..16 {
        bits |= ((pixel + turn) % 8) << (3 * pixel);
    }
    let codes = bits.to_le_bytes();
    [
        red0, red1, codes[0], codes[1], codes[2], codes[3], codes[4], codes[5],
    ]
}

/// Blocks of every pair of endpoints `step` apart, each code in each of
/// two places; BC5's green has the pair the other way round.
fn every_pair(format: Format, step: usize) -> Vec<u8> {
    let mut blocks = Vec::new();
    for red0 in (0..=255u8).step_by(step) {
        for red1 in (0..=255u8).step_by(step) {
            blocks.extend_from_slice(&channel(red0, red1, 0));
            if format.block_bytes() == 16 {
                blocks.extend_from_slice(&channel(red1, red0, 3));
            }
        }
    }
    blocks
}

/// The outputs a palette goes to, in the order of [`expected`] and
/// [`in_lanes`].
const OUTPUTS: [&str; 7] = [
    "unsigned to 8 bits",
    "unsigned to 16 bits",
    "unsigned to floats",
    "BC3's alpha",
    "signed to 8 bits",
    "signed to 16 bits",
    "signed to floats",
];

/// What each output takes from the reference palettes of `profile` for the
/// endpoints `a` and `b`, as the bits of each code's value.
fn expected(profile: Profile, a: u8, b: u8) -> [[u32; 8]; 7] {
    let unsigned = palette::unsigned(profile, a, b);
    let signed = palette::signed(profile, a, b);
    [
        unsigned.map(|value| u32::from(value.unorm8())),
        unsigned.map(|value| u32::from(value.unorm16())),
        unsigned.map(|value| value.float().to_bits()),
        palette::alpha(profile, a, b).map(u32::from),
        signed.map(|value| u32::from(value.snorm8() as u8)),
        signed.map(|value| u32::from(value.snorm16() as u16)),
        signed.map(|value| value.float().to_bits()),
    ]
}

/// What each output takes from the palettes of `P` in lanes for the
/// endpoints `a` and `b`: each lane's bytes as the output keeps them.
fn in_lanes<P: Palette, S: Simd>(simd: S, a: u8, b: u8) -> [[u32; 8]; 7] {
    let bytes = [a, b, 0x6C, 0x3B, 1, 2, 3, 4];
    let unsigned = Channel::one(simd, &bytes, Ends::read(a, b, false));
    let signed = Channel::one(simd, &bytes, Ends::read(a, b, true));
    let low8 = |lanes: i32x8<S>| lanes.as_array().map(|lane| u32::from(lane as u8));
    let low16 = |lanes: i32x8<S>| lanes.as_array().map(|lane| u32::from(lane as u16));
    [
        low8(P::unsigned8(simd, unsigned)),
        low16(P::unsigned16(simd, unsigned)),
        *P::unsigned32(simd, unsigned).as_array(),
        low8(P::alpha(simd, unsigned.ends)),
        low8(P::signed8(simd, signed)),
        low16(P::signed16(simd, signed)),
        *P::signed32(simd, signed).as_array(),
    ]
}

/// Holds every palette of `P` in lanes, to every output, for every pair of
/// endpoints, signed and not, to the reference palettes of `profile`, at
/// every level the host has. The reference's are made outside the vector
/// code's instruction set.
fn palettes_in_lanes<P: Palette>(profile: Profile) {
    for level in host_levels() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let found = dispatch!(level, simd => in_lanes::<P, _>(simd, a, b));
                let expected = expected(profile, a, b);
                for (output, (found, expected)) in found.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        found, expected,
                        "{profile:?} at {level:?}, endpoints {a} and {b}: {}",
                        OUTPUTS[output]
                    );
                }
            }
        }
    }
}

#[test]
fn every_palette_in_lanes_is_the_references_for_every_pair_of_endpoints() {
    palettes_in_lanes::<Exact>(Profile::Exact);
    palettes_in_lanes::<Intel>(Profile::Intel);
    palettes_in_lanes::<Amd>(Profile::Amd);
    palettes_in_lanes::<Nvidia>(Profile::Nvidia);
}

/// Whether each of the sums `first` to `first + 7` is among AMD's low ones,
/// as the lanes find it.
fn amd_low_in_lanes<S: Simd>(simd: S, first: i32) -> [bool; 8] {
    let sums: [i32; 8] = core::array::from_fn(|lane| first + lane as i32);
    let low = super::amd_low(simd, i32x8::load_array_ref(simd, &sums));
    low.as_array().map(|lane| {
        assert!(lane == 0 || lane == -1, "{lane}: all ones or none");
        lane == -1
    })
}

#[test]
fn amd_low_sums_are_found_by_their_buckets() {
    for level in host_levels() {
        for first in (0..16_384).step_by(8) {
            let found = dispatch!(level, simd => amd_low_in_lanes(simd, first));
            for (lane, found) in found.into_iter().enumerate() {
                let sum = first + lane as i32;
                assert_eq!(found, AMD_LOW.contains(&sum), "{sum} at {level:?}");
            }
        }
    }
}

/// The quotients by 257 of `first` to `first + 7`, as the lanes find them.
fn over257_in_lanes<S: Simd>(simd: S, first: i32) -> [i32; 8] {
    let x: [i32; 8] = core::array::from_fn(|lane| first + lane as i32);
    *super::over257(i32x8::load_array_ref(simd, &x)).as_array()
}

#[test]
fn every_quotient_by_257_is_a_multiplication() {
    for level in host_levels() {
        for first in (0..65_664).step_by(8) {
            let found = dispatch!(level, simd => over257_in_lanes(simd, first));
            for (lane, found) in found.into_iter().enumerate() {
                let x = first + lane as i32;
                assert_eq!(found, x / 257, "{x} at {level:?}");
            }
        }
    }
}

/// AMD's signed values of sixteen bits round `255m / 8128` of a sum's
/// magnitude `m` by a multiplication and a shift.
#[test]
fn amd_signed16_rounds_every_magnitude_by_a_shift() {
    for magnitude in 0..=8_128i64 {
        assert_eq!(
            (255 * magnitude + 4_064) / 8_128,
            (magnitude * 32_897 + 524_352) >> 20,
            "{magnitude}"
        );
    }
}

#[test]
fn every_pair_of_endpoints_and_every_code_decodes_as_the_reference() {
    // An unoptimised build's vector code takes many times an optimised
    // one's: a pair in seven both ways there, every pair here.
    let step = if cfg!(debug_assertions) { 7 } else { 1 };
    for format in FORMATS {
        let blocks = every_pair(format, step);
        let across = if step == 1 { 256 } else { 37 };
        alike(format, &blocks, across, &host_levels());
    }
}

/// `count` blocks of random bytes, and some with equal endpoints, or with
/// the signed endpoints -127 and -128 in either order.
fn random_blocks(random: &mut Random, format: Format, count: usize) -> Vec<u8> {
    let size = format.block_bytes();
    let mut blocks = vec![0; size * count];
    for block in blocks.as_chunks_mut::<8>().0 {
        *block = random.next().to_le_bytes();
        match random.below(8) {
            0 => block[1] = block[0],
            1 => (block[0], block[1]) = (0x81, 0x80),
            2 => (block[0], block[1]) = (0x80, 0x81),
            _ => {}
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
    let mut random = Random(21);
    for format in FORMATS {
        alike(
            format,
            &random_blocks(&mut random, format, count),
            64,
            &host_levels(),
        );
    }
}

#[test]
#[ignore = "four million blocks of each format at every level: for an optimised build"]
fn random_blocks_decode_as_the_reference_at_length() {
    let mut random = Random(22);
    for _ in 0..16 {
        for format in FORMATS {
            alike(
                format,
                &random_blocks(&mut random, format, 1 << 16),
                256,
                &host_levels(),
            );
        }
    }
}

#[test]
fn blocks_at_the_edges_are_cut_to_the_image() {
    let mut random = Random(23);
    for format in FORMATS {
        for &pixels in format.pixel_formats() {
            let bytes = pixels.bytes_per_pixel();
            for height in 1..=9usize {
                for width in 1..=13usize {
                    let (across, down) = (width.div_ceil(4), height.div_ceil(4));
                    let blocks = random_blocks(&mut random, format, across * down);
                    // A whole image of the blocks, to cut the expected
                    // pixels from.
                    let whole = slow(Profile::Exact, format, pixels, &blocks, across);
                    let row = bytes * width;
                    for (pad, tail) in [(0, 0), (3, 0), (16, 5)] {
                        let stride = row + pad;
                        let len = stride * (height - 1) + row + tail;
                        let mut expected = vec![0xC3u8; len];
                        for y in 0..height {
                            let from = 4 * across * bytes * y;
                            expected[y * stride..y * stride + row]
                                .copy_from_slice(&whole[from..from + row]);
                        }
                        let mut out = vec![0xC3u8; len];
                        reference::image(
                            Profile::Exact,
                            format,
                            pixels,
                            &blocks,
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
                                &blocks,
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
    let mut random = Random(24);
    let inputs: Vec<(Format, Vec<u8>)> = FORMATS
        .into_iter()
        .map(|format| (format, random_blocks(&mut random, format, 40)))
        .collect();
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(move || {
            for (format, blocks) in &inputs {
                for profile in PROFILES {
                    for &pixels in format.pixel_formats() {
                        for level in host_levels() {
                            // Five blocks across less a pixel, and eight
                            // down less one: whole blocks and both cut
                            // edges.
                            let (width, height) = (19, 31);
                            let stride = width * pixels.bytes_per_pixel();
                            let mut out = vec![0; stride * height];
                            crate::rgtc::DECODERS.image(
                                Some(level),
                                profile,
                                *format,
                                pixels,
                                blocks,
                                width,
                                height,
                                &mut out,
                                stride,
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
