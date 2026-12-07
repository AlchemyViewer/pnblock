//! One block's pixels as the encoder holds them: [`Texels`], cut from a
//! caller's image, with the pixels the image lacks marked absent.

use crate::pixels::{Order, Pixels};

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
        let bytes = pixels.order.bytes();
        let mut texels = Self {
            rgba: [[0; 4]; 16],
            mask: 0,
        };
        // A whole block of RGBA, as most are: four rows of sixteen bytes.
        if pixels.order == Order::Rgba && left + 4 <= width && top + 4 <= height {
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
                texels.rgba[pixel] = match pixels.order {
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

    /// Whether every pixel the image has is opaque, its alpha 255.
    pub(crate) fn opaque(&self) -> bool {
        self.present().all(|texel| texel[3] == 255)
    }

    /// The one colour of the block, where every pixel the image has is the
    /// same.
    pub(crate) fn solid(&self) -> Option<[u8; 4]> {
        let mut present = self.present();
        let first = present.next()?;
        present.all(|texel| texel == first).then_some(*first)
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
