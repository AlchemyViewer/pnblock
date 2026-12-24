//! The fast decoder against the reference, at every instruction set the
//! host has.

use crate::testing::{fallback, fresh};
use std::vec;
use std::vec::Vec;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch, u16x16};

use super::{decode, image, singles};
use crate::bc6h::fields::Fields;
use crate::bc6h::reference::{self, single};
use crate::bc6h::tables::MODES;
use crate::bc7::block::tests::Random;
use crate::level::vectors;
use crate::pixels::{PixelFormat, Rows};

/// Half the stack of a Windows program's main thread, the least a main
/// thread has among the platforms the workspace is tested on.
const HALF_MAIN_STACK: usize = 512 * 1024;

const PIXELS: [PixelFormat; 2] = [PixelFormat::Rgba16f, PixelFormat::Rgba32f];

/// Every instruction set level this host can run, best first, down to the
/// scalar fallback, which a target without SIMD runs, where the build has it.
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
    all.extend(fallback());
    all
}

/// Decodes `blocks` as an image `across` blocks wide with the fast decoder
/// at `level`. At a level where [`image`] runs the reference, with the
/// vector code as well: a target with vectors this host cannot run
/// compiles that same code.
fn fast(
    level: Level,
    blocks: &[[u8; 16]],
    across: usize,
    signed: bool,
    pixels: PixelFormat,
) -> Vec<u8> {
    let (width, height) = (4 * across, 4 * blocks.len() / across);
    let row = pixels.bytes_per_pixel() * width;
    let mut out = vec![0x5A; row * height];
    image(
        level,
        blocks,
        width,
        height,
        &mut out,
        Rows::upright(row),
        signed,
        pixels,
    );
    if !vectors(level) {
        let mut lanes = vec![0x5A; out.len()];
        dispatch!(level, simd => decode(simd, blocks, width, height, &mut lanes, Rows::upright(row), signed, pixels));
        assert_eq!(lanes, out, "the vector code at {level:?}");
    }
    out
}

fn slow(blocks: &[[u8; 16]], across: usize, signed: bool, pixels: PixelFormat) -> Vec<u8> {
    let (width, height) = (4 * across, 4 * blocks.len() / across);
    let row = pixels.bytes_per_pixel() * width;
    let mut out = vec![0xA5; row * height];
    reference::image(
        blocks,
        width,
        height,
        &mut out,
        Rows::upright(row),
        signed,
        pixels,
    );
    out
}

/// Holds every level's decode of `blocks` to the reference's, in both
/// formats and to both pixel formats, and names the first block that
/// differs.
fn alike(blocks: &[[u8; 16]], across: usize) {
    for signed in [false, true] {
        for pixels in PIXELS {
            let expected = slow(blocks, across, signed, pixels);
            for level in host_levels() {
                let found = fast(level, blocks, across, signed, pixels);
                if found == expected {
                    continue;
                }
                for (n, bytes) in blocks.iter().enumerate() {
                    let one = [*bytes];
                    assert_eq!(
                        fast(level, &one, 1, signed, pixels),
                        slow(&one, 1, signed, pixels),
                        "block {n} at {level:?}, signed {signed}, as {pixels:?}: {bytes:02x?}, {:?}",
                        Fields::parse(bytes)
                    );
                }
                panic!("an image differs at {level:?} where none of its blocks does");
            }
        }
    }
}

/// `bytes` with the mode of row `row` of [`MODES`].
fn with_mode(bytes: [u8; 16], row: usize) -> [u8; 16] {
    let mut bytes = bytes;
    let number = MODES[row].number;
    let bits = if number < 2 { 3 } else { 31 };
    bytes[0] = (bytes[0] & !bits) | number;
    bytes
}

/// Sixteen random bytes.
fn random_bytes(random: &mut Random) -> [u8; 16] {
    (u128::from(random.next()) << 64 | u128::from(random.next())).to_le_bytes()
}

/// `bytes` with the partition `partition`, the block's bits 77 to 81.
fn with_partition(bytes: [u8; 16], partition: u8) -> [u8; 16] {
    let bits = u128::from_le_bytes(bytes);
    ((bits & !(31 << 77)) | (u128::from(partition) << 77)).to_le_bytes()
}

#[test]
fn every_mode_and_partition_decodes_as_the_reference() {
    let mut random = Random(fresh(11));
    let mut blocks = Vec::new();
    for (row, m) in MODES.iter().enumerate() {
        let partitions = if m.subsets() == 2 { 32 } else { 1 };
        for partition in 0..partitions {
            for _ in 0..8 {
                let bytes = with_mode(random_bytes(&mut random), row);
                let bytes = if m.subsets() == 2 {
                    with_partition(bytes, partition)
                } else {
                    bytes
                };
                blocks.push(bytes);
            }
        }
    }
    assert_eq!(blocks.len(), 8 * (10 * 32 + 4));
    alike(&blocks, 8);
}

/// Each bit of each mode flipped in random blocks of it: every field's
/// bits are seen to land where the reference puts them, which the tables'
/// tests hold to the specification's tables 136 and 137, bit by bit.
#[test]
fn every_bit_of_every_mode_lands_where_the_reference_puts_it() {
    let mut random = Random(fresh(12));
    let count = if cfg!(debug_assertions) { 2 } else { 16 };
    for row in 0..MODES.len() {
        let mut blocks = Vec::new();
        for _ in 0..count {
            let base = with_mode(random_bytes(&mut random), row);
            blocks.push(base);
            for bit in 0..128 {
                let flipped = u128::from_le_bytes(base) ^ (1 << bit);
                blocks.push(flipped.to_le_bytes());
            }
        }
        alike(&blocks, 129);
    }
}

/// `count` blocks: one in four of random bytes, and the rest random but
/// for a mode drawn evenly from the fourteen.
fn random_blocks(random: &mut Random, count: usize) -> Vec<[u8; 16]> {
    (0..count)
        .map(|n| {
            let bytes = random_bytes(random);
            if n % 4 == 0 {
                bytes
            } else {
                with_mode(bytes, random.below(MODES.len() as u64) as usize)
            }
        })
        .collect()
}

#[test]
fn random_blocks_decode_as_the_reference() {
    // An unoptimised build's vector code takes many times an optimised
    // one's.
    let count = if cfg!(debug_assertions) {
        2_048
    } else {
        262_144
    };
    alike(&random_blocks(&mut Random(fresh(13)), count), 64);
}

#[test]
fn a_reserved_mode_decodes_to_zeros_and_an_alpha_of_one() {
    let mut random = Random(fresh(15));
    let blocks: Vec<[u8; 16]> = (0..64)
        .map(|n| {
            let mut bytes = random_bytes(&mut random);
            bytes[0] = (bytes[0] & !31) | [19, 23, 27, 31][n % 4];
            bytes
        })
        .collect();
    let halves: Vec<u8> = [0u16, 0, 0, 0x3C00]
        .iter()
        .flat_map(|half| half.to_le_bytes())
        .collect();
    let singles: Vec<u8> = [0f32, 0.0, 0.0, 1.0]
        .iter()
        .flat_map(|single| single.to_le_bytes())
        .collect();
    for signed in [false, true] {
        for pixels in PIXELS {
            let pixel = if pixels == PixelFormat::Rgba16f {
                &halves
            } else {
                &singles
            };
            let expected = pixel.repeat(16 * blocks.len());
            assert_eq!(slow(&blocks, 8, signed, pixels), expected);
            for level in host_levels() {
                assert_eq!(
                    fast(level, &blocks, 8, signed, pixels),
                    expected,
                    "{level:?}"
                );
            }
        }
    }
}

#[test]
fn blocks_at_the_edges_are_cut_to_the_image() {
    let mut random = Random(fresh(16));
    for pixels in PIXELS {
        let size = pixels.bytes_per_pixel();
        for height in 1..=9usize {
            for width in 1..=13usize {
                let (across, down) = (width.div_ceil(4), height.div_ceil(4));
                let blocks = random_blocks(&mut random, across * down);
                // A whole image of the blocks, to cut the expected pixels
                // from.
                let whole = slow(&blocks, across, true, pixels);
                for (pad, tail) in [(0, 0), (3, 0), (16, 5)] {
                    let stride = size * width + pad;
                    let len = stride * (height - 1) + size * width + tail;
                    let mut expected = vec![0xC3u8; len];
                    for y in 0..height {
                        let from = 4 * size * across * y;
                        expected[y * stride..y * stride + size * width]
                            .copy_from_slice(&whole[from..from + size * width]);
                    }
                    let mut out = vec![0xC3u8; len];
                    reference::image(
                        &blocks,
                        width,
                        height,
                        &mut out,
                        Rows::upright(stride),
                        true,
                        pixels,
                    );
                    assert_eq!(out, expected, "the reference at {width}x{height}");
                    for level in host_levels() {
                        let mut out = vec![0xC3u8; len];
                        image(
                            level,
                            &blocks,
                            width,
                            height,
                            &mut out,
                            Rows::upright(stride),
                            true,
                            pixels,
                        );
                        assert_eq!(out, expected, "{level:?} at {width}x{height}");
                    }
                    for level in fallback() {
                        let mut out = vec![0xC3u8; len];
                        dispatch!(level, simd => {
                            decode(simd, &blocks, width, height, &mut out, Rows::upright(stride), true, pixels);
                        });
                        assert_eq!(out, expected, "lanes at {width}x{height}");
                    }
                }
            }
        }
    }
}

/// The single float of every half float, by bit arithmetic and by F16C,
/// at every level, against the reference's.
#[test]
fn every_half_float_becomes_the_same_single_at_every_level() {
    let expected: Vec<u32> = (0..=u16::MAX).map(single).collect();
    for level in host_levels() {
        let mut found = vec![0u32; expected.len()];
        dispatch!(level, simd => {
            for (n, out) in found.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let halves: [u16; 16] = core::array::from_fn(|k| (16 * n + k) as u16);
                let row = singles(u16x16::from_slice(simd, &halves));
                for (out, bytes) in out.iter_mut().zip(row.as_array().as_chunks::<4>().0) {
                    *out = u32::from_le_bytes(*bytes);
                }
            }
        });
        for (half, (found, expected)) in found.iter().zip(&expected).enumerate() {
            assert_eq!(found, expected, "{half:#06x} at {level:?}");
        }
    }
}

/// The reference's conversion of half floats against the format's
/// definition, `(-1)^s * 2^(e - 15) * (1 + m / 1024)`, or `2^-14 * m /
/// 1024` where `e` is 0, in arithmetic of doubles, which holds each exactly.
#[test]
fn every_half_float_becomes_its_value() {
    for half in 0..=u16::MAX {
        let (sign, exponent, mantissa) = (half >> 15, (half >> 10) & 31, half & 0x3FF);
        let found = single(half);
        let sign_bit = u32::from(sign) << 31;
        if exponent == 31 {
            let quiet = if mantissa == 0 { 0 } else { 0x0040_0000 };
            let nan = sign_bit | 0x7F80_0000 | (u32::from(mantissa) << 13) | quiet;
            assert_eq!(found, nan, "{half:#06x}");
            continue;
        }
        let magnitude = if exponent == 0 {
            f64::from(mantissa) / 1024.0 / 16384.0
        } else {
            (1.0 + f64::from(mantissa) / 1024.0) * 2f64.powi(i32::from(exponent) - 15)
        };
        let value = if sign == 1 { -magnitude } else { magnitude };
        assert_eq!(found, (value as f32).to_bits(), "{half:#06x}");
    }
}

/// Decodes at every instruction set level the host has fit in half the
/// stack of a Windows program's main thread, in an unoptimised build too,
/// where the vector code's frame holds every value it ever names.
#[test]
fn decodes_at_every_level_fit_a_main_threads_stack() {
    let blocks = random_blocks(&mut Random(17), 40);
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(move || {
            for level in host_levels() {
                for signed in [false, true] {
                    for pixels in PIXELS {
                        // Five blocks across less a pixel, and eight down
                        // less one: whole blocks and both cut edges.
                        let (width, height) = (19, 31);
                        let row = pixels.bytes_per_pixel() * width;
                        let mut out = vec![0; row * height];
                        image(
                            level,
                            &blocks,
                            width,
                            height,
                            &mut out,
                            Rows::upright(row),
                            signed,
                            pixels,
                        );
                    }
                }
            }
        })
        .expect("a thread starts")
        .join()
        .expect("the decodes fit the stack");
}
