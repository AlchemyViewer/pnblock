//! Colour counted by how much of it can show, in 32nds: each pixel's
//! colour error is taken by a scale from the largest alpha among it and its
//! eight neighbours, and its alpha error by a scale of its own.
//!
//! With straight alpha, filtering blends a clear pixel's colour into the
//! opaque pixel beside it, so a clear pixel's colour shows round a cut-out
//! unless it is fitted too; only a pixel that is clear with every neighbour
//! clear never shows. For `v`, the largest alpha in a pixel's 3x3 square,
//! cut at the image's edge, a pixel's error is `s` times its colour's and
//! `a` times its alpha's, both in 32nds:
//!
//! - [`Visible::Linear`]: `s = 32 v / 255` rounded, and `a = 32`;
//! - [`Visible::Root`]: `s = 32 sqrt(v / 255)` rounded, a shallower slope,
//!   and `a = 32`;
//! - [`Visible::Floor`]: `s` as linear, and alpha as much as colour but no
//!   less than the floor, `a = max(s, floor)`.
//!
//! A block of pixels that all show in full, `s = a = 32`, is the base
//! metric's block, its error 32 times.

use crate::pixels::{Order, Pixels};

/// How a pixel's colour and alpha are scaled by how much of it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "made by the measuring hooks alone so far")
)]
pub(crate) enum Visible {
    /// Colour by what shows, alpha in full.
    Linear,
    /// Colour by the root of what shows, alpha in full.
    Root,
    /// Colour by what shows, alpha as much but no less than the floor, in
    /// 32nds.
    Floor(u8),
}

/// Each pixel's colour scale and alpha scale, in 32nds: the pixels of a
/// block in rows from the top.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scales {
    pub(crate) colour: [u8; 16],
    pub(crate) alpha: [u8; 16],
}

impl Scales {
    /// Every pixel shown in full.
    pub(crate) const FULL: Self = Self {
        colour: [32; 16],
        alpha: [32; 16],
    };

    /// Whether every pixel shows in full.
    pub(crate) fn full(&self) -> bool {
        *self == Self::FULL
    }

    /// Whether no pixel's colour counts.
    pub(crate) fn hidden(&self) -> bool {
        self.colour == [0; 16]
    }
}

/// `32 v / 255`, rounded, for each `v`.
const LINEAR: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut v = 0;
    while v < 256 {
        table[v] = ((64 * v + 255) / 510) as u8;
        v += 1;
    }
    table
};

/// `32 sqrt(v / 255)`, rounded, for each `v`: the greatest `k` with
/// `(k - 1/2)^2 <= 1024 v / 255`, that is `255 (2k - 1)^2 <= 4096 v`.
const ROOT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut v = 0;
    while v < 256 {
        let mut k = 0usize;
        while k < 32 && 255 * (2 * k + 1) * (2 * k + 1) <= 4096 * v {
            k += 1;
        }
        table[v] = k as u8;
        v += 1;
    }
    table
};

impl Visible {
    /// The colour scale and the alpha scale of a pixel whose 3x3 square's
    /// largest alpha is `v`.
    pub(crate) const fn of(self, v: u8) -> (u8, u8) {
        match self {
            Self::Linear => (LINEAR[v as usize], 32),
            Self::Root => (ROOT[v as usize], 32),
            Self::Floor(floor) => {
                let s = LINEAR[v as usize];
                (s, if s > floor { s } else { floor })
            }
        }
    }

    /// The scales of the pixels of the block whose top left pixel is
    /// `left` across and `top` down in `pixels`, each pixel's square read
    /// from the whole image; a pixel the image lacks counts nothing.
    pub(crate) fn scales(self, pixels: &Pixels<'_>, left: usize, top: usize) -> Scales {
        let (width, height) = (pixels.width as usize, pixels.height as usize);
        let alpha = |x: usize, y: usize| match pixels.order {
            Order::Rgba | Order::Bgra => pixels.data[y * pixels.stride + 4 * x + 3],
            Order::Rgb => 255,
        };
        // Each of the six rows about the block, the largest alpha of each
        // pixel's three across.
        let mut across = [[0u8; 4]; 6];
        for (row, across) in across.iter_mut().enumerate() {
            let Some(y) = (top + row).checked_sub(1) else {
                continue;
            };
            if y >= height {
                continue;
            }
            for (column, most) in across.iter_mut().enumerate() {
                let x = left + column;
                if x >= width {
                    continue;
                }
                let mut m = alpha(x, y);
                if x > 0 {
                    m = m.max(alpha(x - 1, y));
                }
                if x + 1 < width {
                    m = m.max(alpha(x + 1, y));
                }
                *most = m;
            }
        }
        let mut scales = Scales {
            colour: [0; 16],
            alpha: [0; 16],
        };
        for pixel in 0..16 {
            let (column, row) = (pixel % 4, pixel / 4);
            if left + column >= width || top + row >= height {
                continue;
            }
            let v = across[row][column]
                .max(across[row + 1][column])
                .max(across[row + 2][column]);
            (scales.colour[pixel], scales.alpha[pixel]) = self.of(v);
        }
        scales
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let mut seed = 0x9E37_79B9u32;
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
                            kind.of(crate::encode::metrics::visibility(
                                &pixels, x as u32, y as u32,
                            ))
                        } else {
                            (0, 0)
                        };
                        assert_eq!(
                            (scales.colour[pixel], scales.alpha[pixel]),
                            expected,
                            "{kind:?} at {x}, {y}"
                        );
                    }
                }
            }
        }
    }
}
