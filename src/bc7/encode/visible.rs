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

use crate::encode::color::source::Order;
use crate::pixels::Pixels;

/// How a pixel's colour and alpha are scaled by how much of it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub(crate) color: [u8; 16],
    pub(crate) alpha: [u8; 16],
}

impl Scales {
    /// Every pixel shown in full.
    pub(crate) const FULL: Self = Self {
        color: [32; 16],
        alpha: [32; 16],
    };

    /// Whether every pixel shows in full.
    pub(crate) fn full(&self) -> bool {
        *self == Self::FULL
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
        let alpha = |x: usize, y: usize| match Order::of(pixels) {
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
            color: [0; 16],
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
            (scales.color[pixel], scales.alpha[pixel]) = self.of(v);
        }
        scales
    }
}

#[cfg(test)]
mod tests;
