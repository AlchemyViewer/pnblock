//! One block's statistics: [`Stats`], made in one pass over its pixels,
//! and the [`Moments`] of any subset of them.
//!
//! Everything the predictor decides by comes from here: a subset's count
//! of pixels, the sum of each channel, and the sum of each product of two
//! channels. Those are whole numbers that fit 32 bits, and from them comes
//! the subset's scatter matrix, the sums of products about its mean.
//! Nothing is taken of any channel's least or greatest value.
//!
//! The pixels are held as four planes of sixteen bytes, a plane a channel,
//! which is how vector code wants them: a subset is then a mask of sixteen
//! bits, and its moments are sums under the mask of the products the one
//! pass made. The other subset of a partition into two is the block's
//! totals less the first.

use crate::encode::texels::Texels;
use crate::tables::PARTITIONS2;

/// Which of a subset's ten sums of products is that of two channels: the
/// upper triangle of a symmetric four by four matrix, row by row.
pub(crate) const PAIR: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];

/// The two channels of each of the ten sums of products.
const PAIRS: [[usize; 2]; 10] = [
    [0, 0],
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 1],
    [1, 2],
    [1, 3],
    [2, 2],
    [2, 3],
    [3, 3],
];

/// For each partition into two, the pixels of its second subset: a bit a
/// pixel, the lowest the first.
pub(crate) static SECOND: [u16; 64] = {
    let mut masks = [0; 64];
    let mut partition = 0;
    while partition < 64 {
        let mut pixel = 0;
        while pixel < 16 {
            masks[partition] |= (PARTITIONS2[partition][pixel] as u16) << pixel;
            pixel += 1;
        }
        partition += 1;
    }
    masks
};

/// What the predictor knows of some pixels: how many they are, and the
/// sums of their channels and of the products of their channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Moments {
    /// The pixels counted.
    pub(crate) n: u32,
    /// The sum of each channel: at most 4,080.
    pub(crate) sum: [u32; 4],
    /// The sum of each product of two channels, in the order of [`PAIR`]:
    /// at most 1,040,400.
    pub(crate) products: [u32; 10],
}

impl Moments {
    /// These moments less those of `part`, which is some of the same
    /// pixels: the moments of the rest.
    pub(crate) fn less(&self, part: &Self) -> Self {
        Self {
            n: self.n - part.n,
            sum: core::array::from_fn(|channel| self.sum[channel] - part.sum[channel]),
            products: core::array::from_fn(|pair| self.products[pair] - part.products[pair]),
        }
    }

    /// The pixels' count times the sum of the products of channels `c` and
    /// `d` about their means: an entry of the scatter matrix, times the
    /// count so that it is a whole number. At most 16,646,400, which a
    /// 32-bit float holds exactly.
    pub(crate) const fn scatter(&self, c: usize, d: usize) -> i32 {
        (self.n * self.products[PAIR[c][d]]) as i32 - (self.sum[c] * self.sum[d]) as i32
    }
}

/// A block's pixels as planes, and what one pass over them made.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stats {
    /// Each channel's sixteen values: red, green, blue, alpha. A pixel
    /// the image lacks is zeros.
    pub(crate) x: [[u8; 16]; 4],
    /// A bit a pixel, set where the image has it.
    pub(crate) mask: u16,
    /// Each pixel's ten products of two channels.
    products: [[u16; 16]; 10],
    /// The moments of every pixel the image has.
    pub(crate) whole: Moments,
}

impl Stats {
    /// The statistics of `texels`.
    pub(crate) fn of(texels: &Texels) -> Self {
        let mut stats = Self {
            x: [[0; 16]; 4],
            mask: texels.mask,
            products: [[0; 16]; 10],
            whole: Moments::default(),
        };
        // The block's own sums are made in the same pass, each pixel's
        // terms by whether the image has it.
        let mut whole = Moments {
            n: texels.mask.count_ones(),
            ..Moments::default()
        };
        for (pixel, texel) in texels.rgba.iter().enumerate() {
            let has = u32::from(texels.mask >> pixel & 1);
            for ((plane, sum), &value) in stats.x.iter_mut().zip(&mut whole.sum).zip(texel) {
                plane[pixel] = value;
                *sum += has * u32::from(value);
            }
            for ((products, sum), [c, d]) in stats
                .products
                .iter_mut()
                .zip(&mut whole.products)
                .zip(PAIRS)
            {
                let product = u16::from(texel[c]) * u16::from(texel[d]);
                products[pixel] = product;
                *sum += has * u32::from(product);
            }
        }
        stats.whole = whole;
        debug_assert_eq!(stats.whole, stats.subset(u16::MAX));
        stats
    }

    /// [`Stats::subset`], from the block's own moments where `mask` holds
    /// every pixel the image has: the same sums, made once.
    pub(crate) fn moments(&self, mask: u16) -> Moments {
        if mask & self.mask == self.mask {
            self.whole
        } else {
            self.subset(mask)
        }
    }

    /// The moments of the pixels of `mask` that the image has.
    ///
    /// The sums are of whole numbers, so their order does not matter: a
    /// pixel at a time, of the mask's pixels only.
    pub(crate) fn subset(&self, mask: u16) -> Moments {
        let mask = mask & self.mask;
        let mut moments = Moments {
            n: mask.count_ones(),
            sum: [0; 4],
            products: [0; 10],
        };
        let mut bits = mask;
        while bits != 0 {
            // Under 16, which the bounds of the planes need not check.
            let pixel = (bits.trailing_zeros() & 15) as usize;
            bits &= bits - 1;
            for (sum, values) in moments.sum.iter_mut().zip(&self.x) {
                *sum += u32::from(values[pixel]);
            }
            for (sum, products) in moments.products.iter_mut().zip(&self.products) {
                *sum += u32::from(products[pixel]);
            }
        }
        moments
    }
}
