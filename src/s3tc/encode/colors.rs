//! What a colour block is fitted to: [`Colors`], and the palettes it may
//! have.

#[cfg(test)]
pub(crate) mod tests;

use crate::encode::color::texels::Texels;
use crate::s3tc::block::{Color, Mode, endpoint};
use crate::s3tc::palette::{BITS, exact, widen};

/// The palettes a format's block may have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Palettes {
    /// Four colours only: BC2 and BC3 read every block so.
    Four,
    /// Four or three, as the order of the endpoints says: BC1.
    Either,
    /// Four or three, and an opaque pixel may take the black that comes
    /// with three: BC1 where nothing reads its alpha.
    Black,
}

/// What the codes of a block pick from, as a fit sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Palette {
    /// The endpoints and the thirds between them.
    Thirds,
    /// The endpoints and the colour halfway.
    Half,
    /// The endpoints, the colour halfway and black.
    HalfAndBlack,
}

impl Palette {
    /// The mode of a block that has it.
    pub(crate) const fn mode(self) -> Mode {
        match self {
            Self::Thirds => Mode::Four,
            Self::Half | Self::HalfAndBlack => Mode::Three,
        }
    }

    /// A channel's values, by code, between the endpoints `a` and `b`,
    /// widened to eight bits. A palette without a fourth colour has the
    /// third again, which no pixel takes for the first of the nearest.
    #[inline(always)]
    pub(crate) const fn values(self, a: u32, b: u32) -> [u32; 4] {
        let [c, d] = exact(a, b, matches!(self, Self::Thirds));
        [a, b, c, if matches!(self, Self::Half) { c } else { d }]
    }
}

/// A block's endpoints, each channel's two as they are stored.
pub(crate) type Ends = [[u8; 2]; 3];

/// The sixteen colours a block is fitted to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Colors {
    /// Each pixel's red, green and blue.
    pub(super) rgb: [[u8; 3]; 16],
    /// A bit a pixel, the lowest the first: set where the pixel's colour
    /// counts.
    counted: u16,
    /// The same, set where the pixel is to be transparent. None of these
    /// counts.
    pub(super) clear: u16,
    /// What a unit of squared error counts for in each channel.
    weights: [u32; 3],
    palettes: Palettes,
}

impl Colors {
    /// Whether `weights` sum to 255 at most: the error of a block is then
    /// below 2^28, and twice it still fits 32 bits. By heavier ones, of 16
    /// bits each, it is below 2^38.
    pub(crate) const fn light(weights: [u32; 3]) -> bool {
        weights[0] + weights[1] + weights[2] <= 255
    }

    /// The colours of `texels`, the pixels the image has, by `weights`, for
    /// a block with one of `palettes`.
    pub(crate) fn new(texels: &Texels, weights: [u32; 3], palettes: Palettes) -> Self {
        debug_assert!(weights.iter().all(|&w| w >> 16 == 0), "{weights:?}");
        Self {
            rgb: texels.rgba.map(|[r, g, b, _]| [r, g, b]),
            counted: texels.mask,
            clear: 0,
            weights,
            palettes,
        }
    }

    /// The same of BC1 with alpha: the pixels whose alpha in `texels` is
    /// under `threshold` are to be transparent, and the others opaque.
    pub(crate) fn cut_out(texels: &Texels, weights: [u32; 3], threshold: u8) -> Self {
        let mut colors = Self::new(texels, weights, Palettes::Either);
        for (pixel, texel) in texels.rgba.iter().enumerate() {
            if texels.has(pixel) && texel[3] < threshold {
                colors.clear |= 1 << pixel;
            }
        }
        colors.counted &= !colors.clear;
        colors
    }

    /// The same but for the pixels whose alpha in `texels` is 0, whose colour
    /// doesn't count, and is black here whatever it is.
    pub(crate) fn shown(texels: &Texels, weights: [u32; 3], palettes: Palettes) -> Self {
        let mut colors = Self::new(texels, weights, palettes);
        for (pixel, texel) in texels.rgba.iter().enumerate() {
            if texel[3] == 0 {
                colors.counted &= !(1 << pixel);
                colors.rgb[pixel] = [0; 3];
            }
        }
        colors
    }

    /// The palettes a block for these colours may have.
    pub(crate) fn palettes(&self) -> &'static [Palette] {
        match self.palettes {
            // Only a block of three colours has a transparent code.
            _ if self.clear != 0 => &[Palette::Half],
            Palettes::Four => &[Palette::Thirds],
            Palettes::Either => &[Palette::Thirds, Palette::Half],
            Palettes::Black => &[Palette::Thirds, Palette::HalfAndBlack],
        }
    }

    /// The same, as they were given.
    pub(crate) const fn allowed(&self) -> Palettes {
        self.palettes
    }

    /// What a unit of squared error counts for in each channel.
    pub(crate) const fn weights(&self) -> [u32; 3] {
        self.weights
    }

    /// Whether `pixel`'s colour counts.
    pub(crate) const fn counts(&self, pixel: usize) -> bool {
        self.counted >> pixel & 1 != 0
    }

    /// The colours that count, each with its pixel.
    pub(crate) fn counted(&self) -> impl Iterator<Item = (usize, [u8; 3])> + Clone {
        let colors = self.rgb.iter().copied().enumerate();
        colors.filter(|&(pixel, _)| self.counts(pixel))
    }

    /// The one colour all that count are, black where none does; `None`
    /// where they differ in a channel that has a weight.
    pub(crate) fn one(&self) -> Option<[u8; 3]> {
        let mut counted = self.counted().map(|(_, color)| color);
        let Some(first) = counted.next() else {
            return Some([0; 3]);
        };
        let weights = self.weights;
        let same = |color: [u8; 3]| (0..3).all(|c| weights[c] == 0 || color[c] == first[c]);
        counted.all(same).then_some(first)
    }

    /// The nearest code to each colour that counts of `palette` between
    /// `ends`, the least of those as near, 0 for the rest, and the error.
    pub(crate) fn nearest(&self, palette: Palette, ends: &Ends) -> (u64, [u8; 16]) {
        let mut between = [[0; 3]; 4];
        for (channel, ends) in ends.iter().enumerate() {
            let [a, b] = ends.map(|end| widen(u32::from(end), BITS[channel]));
            for (color, value) in between.iter_mut().zip(palette.values(a, b)) {
                color[channel] = value;
            }
        }
        let (mut error, mut codes) = (0, [0; 16]);
        for (pixel, color) in self.counted() {
            let mut nearest = (u64::MAX, 0);
            for (code, between) in (0..).zip(&between) {
                let apart = (0..3)
                    .map(|channel| {
                        let apart = u32::from(color[channel]).abs_diff(between[channel]);
                        u64::from(self.weights[channel]) * u64::from(apart * apart)
                    })
                    .sum();
                if apart < nearest.0 {
                    nearest = (apart, code);
                }
            }
            error += nearest.0;
            codes[pixel] = nearest.1;
        }
        (error, codes)
    }

    /// The block of `palette` between `ends` whose pixels take `codes`, but
    /// for the ones to be transparent.
    pub(crate) fn block(&self, palette: Palette, ends: &Ends, codes: [u8; 16]) -> Color {
        let ends = [0, 1].map(|end| endpoint(ends.map(|channel| channel[end])));
        let mut block = Color::in_mode(palette.mode(), ends, codes);
        for (pixel, code) in block.codes.iter_mut().enumerate() {
            if self.clear >> pixel & 1 != 0 {
                *code = 3;
            }
        }
        block
    }
}
