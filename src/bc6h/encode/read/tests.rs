//! The lanes against the rules a value at a time.

use fearless_simd::dispatch;
use fearless_simd::prelude::*;
use std::vec::Vec;

use super::{Batch, LANES, U, batch, half, texels, value};
use crate::bc6h::encode::input;
use crate::bc7::block::tests::Random;
use crate::pixels::{PixelFormat, Pixels};
use crate::testing::{fresh, host_levels};

#[test]
fn every_half_float_has_its_value_in_every_lane() {
    for level in host_levels() {
        dispatch!(level, simd => {
            for first in (0..=0xFFFFu32).step_by(16) {
                let halves: [u32; 16] = core::array::from_fn(|n| first + n as u32);
                let halves_in = U::load_array(simd, halves);
                let unsigned = value::<_, false>(simd, halves_in);
                let signed = value::<_, true>(simd, halves_in);
                for (n, bits) in halves.into_iter().enumerate() {
                    for (found, signed) in [(unsigned, false), (signed, true)] {
                        let expected = f32::from(input::value(bits as u16, signed));
                        let found = found.as_slice()[n];
                        assert_eq!(found.to_bits(), expected.to_bits(), "{bits:#06x} {level:?}");
                    }
                }
            }
        });
    }
}

#[test]
fn singles_are_rounded_in_lanes_as_one_at_a_time() {
    let mut random = Random(fresh(80));
    // Around each half float and halfway to the next, and any at all.
    let mut singles: Vec<u32> = Vec::new();
    for bits in 0..0x7C00u16 {
        let low = crate::bc6h::reference::single(bits);
        let high = crate::bc6h::reference::single(bits + 1);
        let middle = f32::midpoint(f32::from_bits(low), f32::from_bits(high.min(0x477F_FFFF)));
        for near in [
            low,
            middle.to_bits(),
            low + 1,
            middle.to_bits() + 1,
            middle.to_bits() - 1,
        ] {
            singles.push(near | (u32::from(bits & 1) << 31));
        }
    }
    singles.extend([
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFC0_0001,
        0x477F_F000,
        0x477F_EFFF,
    ]);
    let len = (singles.len() + 100_000).next_multiple_of(16);
    singles.resize_with(len, || random.next() as u32);
    for level in host_levels() {
        dispatch!(level, simd => {
            let (runs, rest) = singles.as_chunks::<16>();
            assert_eq!(rest, []);
            for run in runs {
                let found = half(simd, U::load_array(simd, *run));
                for (n, &bits) in run.iter().enumerate() {
                    let single = f32::from_bits(bits);
                    // A NaN is any: the rules make each the same.
                    let expected = if single.is_nan() { 0x7E00 } else { input::half(single) };
                    let found = found.as_slice()[n];
                    assert_eq!(found, u32::from(expected), "{bits:#010x} {level:?}");
                }
            }
        });
    }
}

/// An image of random half floats or singles, of every kind the rules name.
pub(crate) fn image(
    random: &mut Random,
    format: PixelFormat,
    [width, height]: [usize; 2],
    stride: usize,
) -> Vec<u8> {
    let mut data = Vec::new();
    data.resize(stride * height, 0xA5);
    for y in 0..height {
        for x in 0..width {
            for channel in 0..4 {
                let bits = random.next();
                let number = match bits % 16 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.0,
                    4 => 1e6,
                    5 => -(random.below(1000) as f32) / 100.0,
                    6 => random.below(1024) as f32 / 16_777_216.0,
                    _ => (1.0 + x as f32 + (bits >> 32) as f32 / 1e10) * (channel + 1) as f32,
                };
                if format == PixelFormat::Rgba32f {
                    let at = y * stride + 16 * x + 4 * channel;
                    data[at..at + 4].copy_from_slice(&number.to_le_bytes());
                } else {
                    let at = y * stride + 8 * x + 2 * channel;
                    data[at..at + 2].copy_from_slice(&input::half(number).to_le_bytes());
                }
            }
        }
    }
    data
}

#[test]
fn a_batch_has_the_blocks_one_at_a_time() {
    let mut random = Random(fresh(81));
    for format in [PixelFormat::Rgba16f, PixelFormat::Rgba32f] {
        // Whole, and short of a batch or of a block on either side.
        for size in [[64, 4], [70, 8], [61, 4], [64, 3], [5, 2]] {
            let stride = size[0] * format.bytes_per_pixel() + 12;
            let data = image(&mut random, format, size, stride);
            let [width, height] = size.map(|size| size as u32);
            for flipped in [false, true] {
                let mut pixels = Pixels::new(&data, width, height, stride, format);
                if flipped {
                    pixels = pixels.flipped();
                }
                for signed in [false, true] {
                    for level in host_levels() {
                        let count = LANES.min(size[0].div_ceil(4));
                        let mut found = Batch::new();
                        dispatch!(level, simd => {
                            if signed {
                                batch::<_, true>(simd, &pixels, [0, 0], count, &mut found);
                            } else {
                                batch::<_, false>(simd, &pixels, [0, 0], count, &mut found);
                            }
                        });
                        let whole = size[0] >= 64 && size[1] >= 4;
                        assert!(!whole || found.alike == u16::MAX);
                        for lane in 0..LANES {
                            let own = if lane < count { lane } else { 0 };
                            let expected = texels(&pixels, 4 * own, 0, signed);
                            let alike = expected.weights == [[1.0; 16]; 3];
                            assert_eq!(found.alike >> lane & 1 == 1, alike);
                            for channel in 0..3 {
                                for pixel in 0..16 {
                                    let value = found.values[channel][pixel][lane];
                                    let own = expected.values[channel][pixel];
                                    assert_eq!(value as i32, own, "{level:?} {format:?}");
                                    let weight = f64::from(found.weights[channel][pixel][lane]);
                                    let own = expected.weights[channel][pixel];
                                    assert!(whole || (weight - own).abs() < 0.1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
