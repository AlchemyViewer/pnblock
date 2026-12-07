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
//! bits, and its moments are sums under the mask of the terms the one pass
//! made, each pixel's packed into six 64-bit numbers. The other subset of a
//! partition into two is the block's totals less the first.

use crate::encode::texels::Texels;
use crate::tables::PARTITIONS2;

/// Which of a subset's ten sums of products is that of two channels: the
/// upper triangle of a symmetric four by four matrix, row by row.
pub(crate) const PAIR: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];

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

/// A block's pixels as planes, what one pass over them made, and the
/// moments of all of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stats {
    /// Each channel's sixteen values: red, green, blue, alpha. A pixel
    /// the image lacks is zeros.
    pub(crate) x: [[u8; 16]; 4],
    /// A bit a pixel, set where the image has it.
    pub(crate) mask: u16,
    /// Each pixel's terms of the moments, packed so that a subset's sums
    /// are six additions a pixel (see [`Terms`]).
    terms: [Terms; 16],
    /// The moments of every pixel the image has.
    pub(crate) whole: Moments,
}

/// One pixel's terms of the moments, packed: its four channels in the
/// 16-bit quarters of the first number, and its ten products of two
/// channels in the 32-bit halves of the other five, low half first: red
/// by red and green, red by blue and alpha, green by green and blue,
/// alpha by green and alpha, blue by blue and alpha.
///
/// A sum of sixteen channels is under 2^12 and of sixteen products under
/// 2^21, so terms added in their packed form never carry from one part
/// into the next. A pair of products is one multiplication, of a channel
/// by the other two in the halves of a number.
type Terms = [u64; 6];

/// The terms of the pixel `[r, g, b, a]`.
fn terms(r: u8, g: u8, b: u8, a: u8) -> Terms {
    let (r, g, b, a) = (u64::from(r), u64::from(g), u64::from(b), u64::from(a));
    [
        r | g << 16 | b << 32 | a << 48,
        r * (r | g << 32),
        r * (b | a << 32),
        g * (g | b << 32),
        a * (g | a << 32),
        b * (b | a << 32),
    ]
}

impl Stats {
    /// The statistics of `texels`.
    pub(crate) fn of(texels: &Texels) -> Self {
        let mut stats = Self::EMPTY;
        stats.fill(texels);
        stats
    }

    /// Statistics of no block, to be filled.
    pub(crate) const EMPTY: Self = Self {
        x: [[0; 16]; 4],
        mask: 0,
        terms: [[0; 6]; 16],
        whole: Moments {
            n: 0,
            sum: [0; 4],
            products: [0; 10],
        },
    };

    /// Makes these the statistics of `texels`, every field written: what
    /// [`Stats::of`] gives, in a place an encode keeps from block to block
    /// rather than a new one to clear and copy each time.
    pub(crate) fn fill(&mut self, texels: &Texels) {
        self.mask = texels.mask;
        for (pixel, (&[r, g, b, a], terms_of)) in
            texels.rgba.iter().zip(&mut self.terms).enumerate()
        {
            self.x[0][pixel] = r;
            self.x[1][pixel] = g;
            self.x[2][pixel] = b;
            self.x[3][pixel] = a;
            *terms_of = terms(r, g, b, a);
        }
        self.whole = self.subset(texels.mask);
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
    /// pixel at a time, of the mask's pixels only, its packed terms added
    /// as they are and taken apart at the end.
    pub(crate) fn subset(&self, mask: u16) -> Moments {
        let mask = mask & self.mask;
        let mut total = [0u64; 6];
        let mut bits = mask;
        while bits != 0 {
            // Under 16, which the bounds of the terms need not check.
            let pixel = (bits.trailing_zeros() & 15) as usize;
            bits &= bits - 1;
            for (total, &term) in total.iter_mut().zip(&self.terms[pixel]) {
                *total += term;
            }
        }
        let [sums, rr_rg, rb_ra, gg_gb, ga_aa, bb_ba] = total;
        let quarter = |at: u32| (sums >> at) as u32 & 0xFFFF;
        let (low, high) = (|pair: u64| pair as u32, |pair: u64| (pair >> 32) as u32);
        Moments {
            n: mask.count_ones(),
            sum: [quarter(0), quarter(16), quarter(32), quarter(48)],
            products: [
                low(rr_rg),
                high(rr_rg),
                low(rb_ra),
                high(rb_ra),
                low(gg_gb),
                high(gg_gb),
                low(ga_aa),
                low(bb_ba),
                high(bb_ba),
                high(ga_aa),
            ],
        }
    }
}
