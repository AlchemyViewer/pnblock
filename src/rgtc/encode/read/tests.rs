//! Sixteen blocks read at once against each of them read alone, and a
//! block's values against the image's bytes.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::{Slot, slots};
use crate::bc7::block::tests::Random;
use crate::level::every_level;
use crate::pixels::{PixelFormat, Pixels};
use crate::rgtc::encode::fit::bytes::ByteBatch;
use crate::rgtc::encode::fit::floats::FloatBatch;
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
/// place their first can have, to those read alone. `spoil` leaves a batch as
/// one of an edge's blocks does, and `same` compares two.
fn holds<B: Batch, const CHANNELS: usize>(
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    spoil: fn(&mut B),
    same: fn(&B, &B) -> bool,
) {
    let whole_width = 4 * LANES;
    for top in [0, pixels.height as usize - 4] {
        for left in [0, 1, pixels.width as usize - whole_width] {
            let expected = slots.map(|slot| {
                let mut batch = B::new(slot.source);
                batch.put((0..LANES).map(|n| slot.block(pixels, left + 4 * n, top)));
                batch
            });
            for level in every_level() {
                let mut found = slots.map(|slot| B::new(slot.source));
                spoil(&mut found[0]);
                dispatch!(level, simd => B::read(simd, pixels, slots, [left, top], &mut found));
                for (found, expected) in found.iter().zip(&expected) {
                    assert!(same(found, expected), "{level:?}, {slots:?}: {pixels:?}");
                }
            }
        }
    }
}

/// [`holds`] for whichever kind of batch the values of `slots` go in.
fn read_as_alone<const CHANNELS: usize>(pixels: &Pixels<'_>, slots: &[Slot; CHANNELS]) {
    if slots[0].source.whole() {
        holds::<ByteBatch, CHANNELS>(
            pixels,
            slots,
            |batch| {
                batch.counts[2][7] = 0;
                batch.weighted = true;
            },
            |a, b| (a.rows, a.counts, a.weighted) == (b.rows, b.counts, b.weighted),
        );
    } else {
        holds::<FloatBatch, CHANNELS>(
            pixels,
            slots,
            |batch| {
                batch.weights[3][5] = 0.0;
                batch.weighted = true;
            },
            |a, b| (a.steps, a.weights, a.weighted) == (b.steps, b.weights, b.weighted),
        );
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
                        read_as_alone(&pixels, &slots);
                    }
                }
                if let Some(slots) = slots::<2>(format, signed, 0) {
                    read_as_alone(&pixels, &slots);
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
