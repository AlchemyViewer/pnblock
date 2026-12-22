//! Sixteen blocks read at once against each of them read alone, and a
//! block's values against the image's bytes.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::{Slot, slots, whole};
use crate::bc7::block::tests::Random;
use crate::level::every_level;
use crate::pixels::{PixelFormat, Pixels};
use crate::rgtc::encode::fit::{Batch, LANES};
use crate::rgtc::encode::values::Source;

const FORMATS: [PixelFormat; 7] = [
    PixelFormat::R8,
    PixelFormat::Rg8,
    PixelFormat::R16,
    PixelFormat::Rg16,
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::Rgb8,
];

/// Holds the blocks of `slots` read sixteen at a time from `pixels`, at every
/// place their first can have, to those read alone.
fn holds<const CHANNELS: usize>(pixels: &Pixels<'_>, slots: &[Slot; CHANNELS]) {
    let whole_width = 4 * LANES;
    for top in [0, pixels.height as usize - 4] {
        for left in [0, 1, pixels.width as usize - whole_width] {
            let expected = slots.map(|slot| {
                let blocks: Vec<_> = (0..LANES)
                    .map(|n| slot.block(pixels, left + 4 * n, top))
                    .collect();
                Batch::of(&blocks)
            });
            for level in every_level() {
                let mut found = slots.map(|slot| Batch::new(slot.source));
                // As a batch of an edge's blocks leaves it.
                found[0].weights[3][5] = 0.0;
                found[0].weighted = true;
                dispatch!(level, simd => whole(simd, pixels, slots, [left, top], &mut found));
                for (found, expected) in found.iter().zip(&expected) {
                    assert_eq!(
                        found.steps, expected.steps,
                        "{level:?}, {slots:?}: {pixels:?}"
                    );
                    assert_eq!(found.weights, expected.weights);
                    assert!(!found.weighted);
                }
            }
        }
    }
}

#[test]
fn sixteen_blocks_at_once_read_as_each_alone() {
    let mut random = Random(fresh(540));
    let (width, height) = (4 * LANES as u32 + 7, 9);
    for format in FORMATS {
        for past in [0, 5] {
            let stride = width as usize * format.bytes_per_pixel() + past;
            // The last row ends with its pixels.
            let len = stride * height as usize - past;
            let mut data: Vec<u8> = (0..len).map(|_| random.next() as u8).collect();
            // The least signed numbers of a width, which mean the ones over.
            data[..8].copy_from_slice(&[0x80, 0x80, 0x00, 0x80, 0x01, 0x80, 0xFF, 0x7F]);
            let pixels = Pixels::new(&data, width, height, stride, format);
            for signed in [false, true] {
                for first in 0..4 {
                    if let Some(slots) = slots::<1>(format, signed, first) {
                        holds(&pixels, &slots);
                    }
                }
                if let Some(slots) = slots::<2>(format, signed, 0) {
                    holds(&pixels, &slots);
                }
            }
        }
    }
}

#[test]
fn each_channel_is_read_from_its_own_bytes() {
    // Every byte of a pixel is another number, so a wrong one shows.
    let bytes = [10u8, 20, 30, 40];
    let read = |format: PixelFormat, signed, first| {
        let data = [bytes; 16].concat();
        let pixels = Pixels::new(&data, 4, 4, 16, format);
        let [slot] = slots::<1>(format, signed, first)?;
        Some(slot.value(&pixels, 0, 0))
    };
    let colors = |format| [0, 1, 2, 3].map(|first| read(format, false, first));
    assert_eq!(colors(PixelFormat::Rgba8), [10, 20, 30, 40].map(Some));
    assert_eq!(colors(PixelFormat::Bgra8), [30, 20, 10, 40].map(Some));
    assert_eq!(colors(PixelFormat::Rgb8), [10, 20, 30, 255].map(Some));
    // One channel is read whatever channel is asked for.
    assert_eq!(colors(PixelFormat::R8), [Some(10); 4]);
    assert_eq!(colors(PixelFormat::R16), [Some(256 * 20 + 10); 4]);
    // Colours are unsigned, and two channels are not one.
    for format in [
        PixelFormat::Rgba8,
        PixelFormat::Bgra8,
        PixelFormat::Rgb8,
        PixelFormat::Rg8,
        PixelFormat::Rg16,
    ] {
        assert_eq!(read(format, true, 0), None, "{format:?}");
    }
    let two = |format, signed| {
        slots::<2>(format, signed, 0).map(|slots| slots.map(|slot| (slot.source, slot.at)))
    };
    let unsigned = |a, b| Some([(Source::Unorm8, Some(a)), (Source::Unorm8, Some(b))]);
    assert_eq!(two(PixelFormat::Rg8, false), unsigned(0, 1));
    assert_eq!(two(PixelFormat::Rgba8, false), unsigned(0, 1));
    assert_eq!(two(PixelFormat::Bgra8, false), unsigned(2, 1));
    assert_eq!(
        two(PixelFormat::Rg16, true),
        Some([(Source::Snorm16, Some(0)), (Source::Snorm16, Some(2))])
    );
    assert_eq!(two(PixelFormat::R8, false), None);
}

#[test]
fn a_pixel_the_image_lacks_is_its_nearest_and_does_not_count() {
    let data: Vec<u8> = (0..6 * 5).collect();
    let pixels = Pixels::new(&data, 6, 5, 6, PixelFormat::R8);
    let [slot] = slots::<1>(PixelFormat::R8, false, 0).expect("a format read");
    // The block at the bottom right has two pixels: 28 and 29.
    let block = slot.block(&pixels, 4, 4);
    for pixel in 0..16 {
        let expected = if pixel % 4 == 0 { 28.0 } else { 29.0 };
        assert_eq!(block.steps(pixel), expected, "pixel {pixel}");
        assert_eq!(block.weight(pixel), u8::from(pixel < 2), "pixel {pixel}");
    }
}
