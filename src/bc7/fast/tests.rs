//! The fast decoder against the reference, at every instruction set the
//! host has.

use crate::testing::{fallback, fresh};
use std::vec;
use std::vec::Vec;

use fearless_simd::{Level, dispatch};

use super::{decode, image, shuffles};
use crate::bc7::block::tests::{Random, random_fields};
use crate::bc7::block::{Block, Mode};
use crate::bc7::reference;
use crate::pixels::{PixelFormat, Rows};

/// Half the stack of a Windows program's main thread, the least a main
/// thread has among the platforms the workspace is tested on.
const HALF_MAIN_STACK: usize = 512 * 1024;

const FORMATS: [PixelFormat; 2] = [PixelFormat::Rgba8, PixelFormat::Bgra8];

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
fn fast(level: Level, blocks: &[[u8; 16]], across: usize, format: PixelFormat) -> Vec<u8> {
    let (width, height) = (4 * across, 4 * blocks.len() / across);
    let mut out = vec![0x5A; 4 * width * height];
    image(
        level,
        blocks,
        width,
        height,
        &mut out,
        Rows::upright(4 * width),
        format,
    );
    if !shuffles(level) {
        let mut lanes = vec![0x5A; out.len()];
        dispatch!(level, simd => decode(simd, blocks, width, height, &mut lanes, Rows::upright(4 * width), format));
        assert_eq!(lanes, out, "the vector code at {level:?}");
    }
    out
}

fn slow(blocks: &[[u8; 16]], across: usize, format: PixelFormat) -> Vec<u8> {
    let (width, height) = (4 * across, 4 * blocks.len() / across);
    let mut out = vec![0xA5; 4 * width * height];
    reference::image(
        blocks,
        width,
        height,
        &mut out,
        Rows::upright(4 * width),
        format,
    );
    out
}

/// Holds every level's decode of `blocks` to the reference's, and names
/// the first block that differs.
fn alike(blocks: &[[u8; 16]], across: usize) {
    for format in FORMATS {
        let expected = slow(blocks, across, format);
        for level in host_levels() {
            let found = fast(level, blocks, across, format);
            if found == expected {
                continue;
            }
            for (n, bytes) in blocks.iter().enumerate() {
                let one = [*bytes];
                assert_eq!(
                    fast(level, &one, 1, format),
                    slow(&one, 1, format),
                    "block {n} at {level:?} as {format:?}: {bytes:02x?}, {:?}",
                    Block::parse(bytes)
                );
            }
            panic!("an image differs at {level:?} where none of its blocks does");
        }
    }
}

#[test]
fn every_mode_partition_rotation_and_selector_decodes_as_the_reference() {
    let mut random = Random(fresh(5));
    let mut blocks = Vec::new();
    for mode in Mode::ALL {
        for partition in 0..mode.partitions() {
            for rotation in 0..if mode.rotates() { 4 } else { 1 } {
                for selector in 0..=u8::from(mode.selects_indices()) {
                    for _ in 0..8 {
                        let mut block = random_fields(&mut random, mode);
                        block.partition = partition;
                        block.rotation = rotation;
                        block.index_selector = selector == 1;
                        block.order_anchors();
                        blocks.push(block.pack().expect("every field is in range"));
                    }
                }
            }
        }
    }
    // 16 partitions and 64 four times over, mode 4's eight rotations and
    // selectors, mode 5's four rotations, and mode 6.
    assert_eq!(blocks.len(), 8 * (16 + 4 * 64 + 8 + 4 + 1));
    alike(&blocks, 8);
}

#[test]
fn the_extremes_of_every_field_decode_as_the_reference() {
    let mut blocks = Vec::new();
    for mode in Mode::ALL {
        for fill in [0x00, 0xFF, 0x55, 0xAA] {
            for partition in 0..mode.partitions() {
                let bits = u128::from_le_bytes([fill; 16]);
                let mode_bit = 1u128 << mode.number();
                let bytes = ((bits & !(mode_bit - 1)) | mode_bit).to_le_bytes();
                let mut block = Block::parse(&bytes).expect("the first byte is not 0");
                block.partition = partition;
                block.order_anchors();
                blocks.push(block.pack().expect("a parsed block's fields are in range"));
            }
        }
    }
    let across = 4;
    blocks.truncate(blocks.len() / across * across);
    alike(&blocks, across);
}

/// `count` blocks: one in four of random bytes, whose modes thin out by
/// halves from mode 0, and the rest of a mode drawn evenly.
fn random_blocks(random: &mut Random, count: usize) -> Vec<[u8; 16]> {
    (0..count)
        .map(|n| {
            if n % 4 == 0 {
                (u128::from(random.next()) << 64 | u128::from(random.next())).to_le_bytes()
            } else {
                let mode = Mode::ALL[random.below(8) as usize];
                random.block(mode)
            }
        })
        .collect()
}

#[test]
fn random_blocks_decode_as_the_reference() {
    // An unoptimised build's vector code takes many times an optimised
    // one's.
    let count = if cfg!(debug_assertions) {
        4_096
    } else {
        262_144
    };
    alike(&random_blocks(&mut Random(fresh(6)), count), 64);
}

#[test]
fn a_reserved_block_decodes_to_zeros() {
    let mut random = Random(fresh(8));
    let blocks: Vec<[u8; 16]> = (0..64)
        .map(|_| {
            let mut bytes = random.block(Mode::ALL[0]);
            bytes[0] = 0;
            bytes
        })
        .collect();
    for format in FORMATS {
        for level in host_levels() {
            assert!(
                fast(level, &blocks, 8, format)
                    .iter()
                    .all(|&byte| byte == 0)
            );
        }
        assert!(slow(&blocks, 8, format).iter().all(|&byte| byte == 0));
    }
}

#[test]
fn blocks_at_the_edges_are_cut_to_the_image() {
    let mut random = Random(fresh(9));
    for height in 1..=9usize {
        for width in 1..=13usize {
            let (across, down) = (width.div_ceil(4), height.div_ceil(4));
            let blocks = random_blocks(&mut random, across * down);
            // A whole image of the blocks, to cut the expected pixels from.
            let whole = slow(&blocks, across, PixelFormat::Rgba8);
            for (pad, tail) in [(0, 0), (3, 0), (16, 5), (64, 64)] {
                let stride = 4 * width + pad;
                let len = stride * (height - 1) + 4 * width + tail;
                let mut expected = vec![0xC3u8; len];
                for y in 0..height {
                    let from = 16 * across * y;
                    expected[y * stride..y * stride + 4 * width]
                        .copy_from_slice(&whole[from..from + 4 * width]);
                }
                let mut out = vec![0xC3u8; len];
                reference::image(
                    &blocks,
                    width,
                    height,
                    &mut out,
                    Rows::upright(stride),
                    PixelFormat::Rgba8,
                );
                assert_eq!(
                    out, expected,
                    "the reference at {width}x{height}, stride {stride}"
                );
                for level in host_levels() {
                    let mut out = vec![0xC3u8; len];
                    image(
                        level,
                        &blocks,
                        width,
                        height,
                        &mut out,
                        Rows::upright(stride),
                        PixelFormat::Rgba8,
                    );
                    assert_eq!(
                        out, expected,
                        "{level:?} at {width}x{height}, stride {stride}"
                    );
                }
                for level in fallback() {
                    let mut out = vec![0xC3u8; len];
                    dispatch!(level, simd => {
                        decode(simd, &blocks, width, height, &mut out, Rows::upright(stride), PixelFormat::Rgba8);
                    });
                    assert_eq!(out, expected, "lanes at {width}x{height}, stride {stride}");
                }
            }
        }
    }
}

/// Decodes at every instruction set level the host has fit in half the
/// stack of a Windows program's main thread, in an unoptimised build too,
/// where the vector code's frame holds every value it ever names. The
/// vector code a lane at a time does not fit there unoptimised, which is
/// one more reason the fallback level runs the reference.
#[test]
fn decodes_at_every_level_fit_a_main_threads_stack() {
    let blocks = random_blocks(&mut Random(10), 40);
    std::thread::Builder::new()
        .stack_size(HALF_MAIN_STACK)
        .spawn(move || {
            for level in host_levels() {
                // Five blocks across less a pixel, and eight down less
                // one: whole blocks and both cut edges.
                let (width, height) = (19, 31);
                let mut out = vec![0; 4 * width * height];
                image(
                    level,
                    &blocks,
                    width,
                    height,
                    &mut out,
                    Rows::upright(4 * width),
                    PixelFormat::Bgra8,
                );
            }
        })
        .expect("a thread starts")
        .join()
        .expect("the decodes fit the stack");
}
