//! One block's pixels as an encoder holds them: [`Texels`], cut from a
//! caller's image, with the pixels the image lacks marked absent.

use fearless_simd::prelude::*;
use fearless_simd::u8x16;

use crate::encode::color::source::Order;
use crate::pixels::Pixels;

/// The four rows of the whole block whose top left pixel is `left` across
/// and `top` down in `pixels`, an image of three bytes a pixel whose sizes
/// the caller has checked, each as four pixels of red, green, blue and an
/// alpha of 255: the bytes [`Texels::cut`] makes of them, in vectors.
///
/// A row's twelve bytes are read as sixteen where the image has them, and
/// each pixel's three are spread over four, the fourth set.
#[inline(always)]
pub(crate) fn rgb_rows<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    left: usize,
    top: usize,
) -> [u8x16<S>; 4] {
    const SPREAD: [u8; 16] = [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0];
    const ALPHA: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    debug_assert_eq!(Order::of(pixels), Order::Rgb);
    let (spread, alpha) = (
        u8x16::from_slice(simd, &SPREAD),
        u8x16::from_slice(simd, &ALPHA),
    );
    let mut rows = [u8x16::splat(simd, 0); 4];
    for (y, row) in rows.iter_mut().enumerate() {
        let from = (top + y) * pixels.stride + 3 * left;
        let bytes = if let Some(bytes) = pixels.data.get(from..from + 16) {
            u8x16::from_slice(simd, bytes)
        } else {
            // The image's last row ends inside the vector.
            let mut bytes = [0u8; 16];
            bytes[..12].copy_from_slice(&pixels.data[from..from + 12]);
            u8x16::from_slice(simd, &bytes)
        };
        *row = simd.swizzle_dyn_u8x16(bytes, spread) | alpha;
    }
    rows
}

/// The four rows of the whole block whose top left pixel is `left` across
/// and `top` down in `pixels`, an image of blue, green, red and alpha
/// whose sizes the caller has checked, each as four pixels of red, green,
/// blue and alpha: the bytes [`Texels::cut`] makes of them, in vectors.
///
/// Each row's sixteen bytes are read whole, and each pixel's blue and red
/// change places.
#[inline(always)]
pub(crate) fn bgra_rows<S: Simd>(
    simd: S,
    pixels: &Pixels<'_>,
    left: usize,
    top: usize,
) -> [u8x16<S>; 4] {
    const SWAP: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    debug_assert_eq!(Order::of(pixels), Order::Bgra);
    let swap = u8x16::from_slice(simd, &SWAP);
    let mut rows = [u8x16::splat(simd, 0); 4];
    for (y, row) in rows.iter_mut().enumerate() {
        let from = (top + y) * pixels.stride + 4 * left;
        let bytes = u8x16::from_slice(simd, &pixels.data[from..from + 16]);
        *row = simd.swizzle_dyn_u8x16(bytes, swap);
    }
    rows
}

/// The sixteen pixels of a block as RGBA, in rows from the top left, and
/// which of them the image has.
///
/// A block at the right or the bottom edge of an image that is not whole
/// blocks reaches past it. The pixels it has there are not the image's:
/// nothing is fitted to them and no error is counted on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Texels {
    /// Each pixel's red, green, blue and alpha. An absent pixel is zeros.
    pub(crate) rgba: [[u8; 4]; 16],
    /// A bit a pixel, the lowest the first: set where the image has it.
    /// Never 0: a block with no pixel of the image is not one of its
    /// blocks.
    pub(crate) mask: u16,
}

impl Texels {
    /// The block whose top left pixel is `left` across and `top` down in
    /// `pixels`, an image whose sizes the caller has checked.
    pub(crate) fn cut(pixels: &Pixels<'_>, left: usize, top: usize) -> Self {
        let (width, height) = (pixels.width as usize, pixels.height as usize);
        let order = Order::of(pixels);
        let bytes = pixels.format.bytes_per_pixel();
        let mut texels = Self {
            rgba: [[0; 4]; 16],
            mask: 0,
        };
        // A whole block of RGBA, as most are: four rows of sixteen bytes.
        if order == Order::Rgba && left + 4 <= width && top + 4 <= height {
            for (y, row) in texels.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let from = &pixels.data[(top + y) * pixels.stride + 4 * left..][..16];
                for (texel, from) in row.iter_mut().zip(from.as_chunks::<4>().0) {
                    *texel = *from;
                }
            }
            texels.mask = u16::MAX;
            return texels;
        }
        for y in top..height.min(top + 4) {
            let row = &pixels.data[y * pixels.stride..];
            for x in left..width.min(left + 4) {
                let from = &row[bytes * x..bytes * (x + 1)];
                let pixel = 4 * (y - top) + (x - left);
                texels.rgba[pixel] = match order {
                    Order::Rgba => [from[0], from[1], from[2], from[3]],
                    Order::Bgra => [from[2], from[1], from[0], from[3]],
                    Order::Rgb => [from[0], from[1], from[2], 255],
                };
                texels.mask |= 1 << pixel;
            }
        }
        texels
    }

    /// Whether the image has `pixel`.
    pub(crate) const fn has(&self, pixel: usize) -> bool {
        self.mask >> pixel & 1 != 0
    }

    /// The pixels the image has, in order.
    pub(crate) fn present(&self) -> impl Iterator<Item = &[u8; 4]> {
        (0..16)
            .filter(|&pixel| self.has(pixel))
            .map(|pixel| &self.rgba[pixel])
    }

    /// The pixels as an encode that counts error by `weights` sees them:
    /// opaque where alpha has no weight, as an image without alpha has them.
    /// But a block of one colour keeps its alpha, which it can hold exactly.
    pub(crate) fn weighed(&self, weights: &[u32; 4]) -> Self {
        let mut texels = *self;
        if weights[3] == 0 && self.solid().is_none() {
            for pixel in (0..16).filter(|&pixel| self.has(pixel)) {
                texels.rgba[pixel][3] = 255;
            }
        }
        texels
    }

    /// Whether every pixel the image has is opaque, its alpha 255.
    pub(crate) fn opaque(&self) -> bool {
        self.present().all(|texel| texel[3] == 255)
    }

    /// Whether the pixels the image has take at most two colours, their
    /// alpha apart.
    pub(crate) fn two_colors(&self) -> bool {
        let mut present = self.present().map(|texel| [texel[0], texel[1], texel[2]]);
        let Some(first) = present.next() else {
            return true;
        };
        let mut second = None;
        present.all(|color| color == first || *second.get_or_insert(color) == color)
    }

    /// The one colour of the block, where every pixel the image has is the
    /// same.
    pub(crate) fn solid(&self) -> Option<[u8; 4]> {
        let mut present = self.present();
        let first = present.next()?;
        present.all(|texel| texel == first).then_some(*first)
    }

    /// The squared error of the colours of `decoded` as they show, against
    /// the pixels the image has: each pixel's by its alpha, in 255ths, and
    /// each channel's by its weight.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn shown_error(&self, decoded: &[[u8; 4]; 16], weights: &[u32; 4]) -> u64 {
        // A channel's sum is under 2^32: sixteen pixels' 255 cubed.
        let mut sums = [0u32; 3];
        for (pixel, (texel, decoded)) in self.rgba.iter().zip(decoded).enumerate() {
            let alpha = if self.has(pixel) {
                u32::from(texel[3])
            } else {
                0
            };
            for (channel, sum) in sums.iter_mut().enumerate() {
                let off = u32::from(texel[channel].abs_diff(decoded[channel]));
                *sum += alpha * off * off;
            }
        }
        sums.iter()
            .zip(weights)
            .map(|(&sum, &weight)| u64::from(weight) * u64::from(sum))
            .sum()
    }

    /// The squared error of `decoded` against the pixels the image has,
    /// each channel's by its weight.
    pub(crate) fn error(&self, decoded: &[[u8; 4]; 16], weights: &[u32; 4]) -> u64 {
        let mut error = 0;
        for pixel in 0..16 {
            if !self.has(pixel) {
                continue;
            }
            for (channel, &weight) in weights.iter().enumerate() {
                let difference =
                    u64::from(self.rgba[pixel][channel].abs_diff(decoded[pixel][channel]));
                error += u64::from(weight) * difference * difference;
            }
        }
        error
    }
}
