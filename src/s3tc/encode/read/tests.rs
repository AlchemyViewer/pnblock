//! Blocks read together against each of them cut from the image alone.

use crate::testing::fresh;
use std::vec::Vec;

use fearless_simd::dispatch;

use super::batch;
use crate::bc7::block::tests::Random;
use crate::encode::color::texels::Texels;
use crate::level::every_level;
use crate::pixels::{PixelFormat, Pixels};
use crate::s3tc::encode::alpha::Alphas;
use crate::s3tc::encode::colors::{Colors, Palettes};
use crate::s3tc::encode::fit::{Batch, LANES};
use crate::s3tc::encode::settings::LeftOut;

/// The batch of the `count` blocks from `at` on, each cut alone.
fn alone(
    pixels: &Pixels<'_>,
    [left, top]: [usize; 2],
    count: usize,
    left_out: Option<LeftOut>,
) -> Batch {
    let blocks: Vec<_> = (0..count)
        .map(|n| {
            let texels = Texels::cut(pixels, left + 4 * n, top);
            match left_out {
                Some(LeftOut::Transparent(cutoff)) => Colors::cut_out(&texels, [1; 3], cutoff),
                Some(LeftOut::Clear) => Colors::shown(&texels, [1; 3], Palettes::Four),
                None => Colors::new(&texels, [1; 3], Palettes::Either),
            }
        })
        .collect();
    let mut batch = Batch::new();
    batch.put(&blocks);
    batch
}

/// Holds `alphas` to those of the `count` blocks from `at` on, and where asked,
/// how many of them are `clear`.
fn alphas_hold(alphas: &Alphas, clear: bool, pixels: &Pixels<'_>, at: [usize; 2], count: usize) {
    let mut none = 0;
    for n in 0..count {
        let texels = Texels::cut(pixels, at[0] + 4 * n, at[1]);
        for (pixel, own) in texels.rgba.iter().enumerate() {
            let found = alphas.rows[pixel / 4][4 * n + pixel % 4];
            assert_eq!(found, own[3], "block {n}, pixel {pixel} of {pixels:?}");
            none += u32::from(texels.has(pixel) && found == 0);
        }
    }
    assert_eq!(alphas.clear, if clear { none } else { 0 }, "{pixels:?}");
}

#[test]
fn blocks_read_together_as_each_alone() {
    let mut random = Random(fresh(580));
    let (width, height) = (4 * LANES as u32 + 7, 9);
    for format in [PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Rgb8] {
        for past in [0, 5] {
            let stride = width as usize * format.bytes_per_pixel() + past;
            // The last row ends with its pixels.
            let len = stride * height as usize - past;
            // An eighth of the alphas, and of the rest, are 0.
            let data: Vec<u8> = (0..len)
                .map(|_| random.next() as u8)
                .map(|value| if value < 32 { 0 } else { value })
                .collect();
            let pixels = Pixels::new(&data, width, height, stride, format);
            let under = |cutoff| Some(LeftOut::Transparent(cutoff));
            let each = [
                None,
                under(0),
                under(1),
                under(128),
                under(255),
                Some(LeftOut::Clear),
            ];
            for left_out in each {
                for top in [0, 1, 4, 8] {
                    // Sixteen whole blocks, fewer, and those cut at an edge.
                    for (left, count) in
                        [(0, 16), (1, 16), (7, 16), (0, 3), (64, 2), (68, 1), (32, 9)]
                    {
                        let at = [left, top];
                        let expected = alone(&pixels, at, count, left_out);
                        for level in every_level() {
                            let mut found = Batch::new();
                            let mut alphas = Alphas::new();
                            // What a batch at an edge leaves behind.
                            found.counts[2][7] = 0;
                            found.clear[3] = 12;
                            found.weighted = true;
                            dispatch!(level, simd => {
                                batch(
                                    simd,
                                    &pixels,
                                    at,
                                    count,
                                    left_out,
                                    Some(&mut alphas),
                                    &mut found,
                                );
                            });
                            let what = (level, at, count, left_out, pixels);
                            // What lies in the lanes past the blocks is let be.
                            let own = |rows: &[[u8; 4 * LANES]; 4]| {
                                rows.map(|row| row[..4 * count].to_vec())
                            };
                            for (found, expected) in found.rows.iter().zip(&expected.rows) {
                                assert_eq!(own(found), own(expected), "{what:?}");
                            }
                            assert_eq!(own(&found.counts), own(&expected.counts), "{what:?}");
                            assert_eq!(found.clear[..count], expected.clear[..count], "{what:?}");
                            assert!(found.weighted || !expected.weighted, "{what:?}");
                            assert_eq!(found.transparent(count), expected.transparent(count));
                            if format != PixelFormat::Rgb8 {
                                alphas_hold(&alphas, left_out.is_some(), &pixels, at, count);
                            }
                        }
                    }
                }
            }
        }
    }
}
