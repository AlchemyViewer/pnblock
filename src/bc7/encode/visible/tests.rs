use super::*;
use crate::testing::fresh;
use std::vec::Vec;

/// The tables' values at their ends and on either side of a rounding.
#[test]
fn the_scales_round_to_the_nearest_32nd() {
    assert_eq!(Visible::Linear.of(255), (32, 32));
    assert_eq!(Visible::Linear.of(0), (0, 32));
    assert_eq!(Visible::Linear.of(3), (0, 32));
    assert_eq!(Visible::Linear.of(4), (1, 32));
    assert_eq!(Visible::Root.of(255), (32, 32));
    assert_eq!(Visible::Root.of(0), (0, 32));
    assert_eq!(Visible::Floor(8).of(0), (0, 8));
    assert_eq!(Visible::Floor(8).of(255), (32, 32));
    for v in 0..=255u8 {
        let x = 32.0 * f64::from(v) / 255.0;
        let (s, _) = Visible::Linear.of(v);
        assert!((f64::from(s) - x).abs() <= 0.5, "linear {v}");
        let r = 32.0 * (f64::from(v) / 255.0).sqrt();
        let (s, _) = Visible::Root.of(v);
        assert!((f64::from(s) - r).abs() <= 0.5 + 1e-9, "root {v}");
    }
}

/// A block's scales are each pixel's by the largest alpha in its 3x3
/// square of the whole image, as the measuring hooks read it.
#[test]
fn a_blocks_scales_read_each_pixels_square() {
    let (width, height) = (11usize, 9usize);
    let mut seed = fresh(0x9E37_79B9) as u32 | 1;
    let rgba: Vec<u8> = (0..4 * width * height)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            // Mostly clear or opaque, as cut-outs are.
            match seed % 5 {
                0 => 0,
                1 => 255,
                _ => (seed >> 8) as u8,
            }
        })
        .collect();
    let pixels = Pixels::rgba8(&rgba, width as u32, height as u32, 4 * width);
    for kind in [Visible::Linear, Visible::Root, Visible::Floor(8)] {
        for top in (0..height).step_by(4) {
            for left in (0..width).step_by(4) {
                let scales = kind.scales(&pixels, left, top);
                for pixel in 0..16 {
                    let (x, y) = (left + pixel % 4, top + pixel / 4);
                    let expected = if x < width && y < height {
                        kind.of(crate::bc7::encode::metrics::visibility(
                            &pixels, x as u32, y as u32,
                        ))
                    } else {
                        (0, 0)
                    };
                    assert_eq!(
                        (scales.color[pixel], scales.alpha[pixel]),
                        expected,
                        "{kind:?} at {x}, {y}"
                    );
                }
            }
        }
    }
}
