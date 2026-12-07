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

/// The moments of the second subset of each partition into two in a
/// block's first `N` channels, a lane a partition: its count of pixels the
/// image has, each channel's sum, and the sum of the products of each pair
/// of channels, the pairs in the order of the upper triangle of an `N` by
/// `N` matrix, row by row, the rest of the ten at nothing.
pub(crate) struct Seconds<const N: usize> {
    /// The pixels.
    pub(crate) n: [i32; 64],
    /// Each channel's sum.
    pub(crate) sums: [[i32; 64]; N],
    /// Each pair's sum of products.
    pub(crate) products: [[i32; 64]; 10],
}

/// Where a subset's sum of the products of two channels lies in its packed
/// sums, in the order of [`PAIR`]: which number, and how far up it.
const PLACES: [(usize, u32); 10] = [
    (1, 0),
    (1, 32),
    (2, 0),
    (2, 32),
    (3, 0),
    (3, 32),
    (4, 0),
    (5, 0),
    (5, 32),
    (4, 32),
];

/// The sum of `channel` in the packed sums `terms`.
#[inline(always)]
fn channel_sum(terms: &Terms, channel: usize) -> u32 {
    (terms[0] >> (16 * channel)) as u32 & 0xFFFF
}

/// The sum of the products of the pair of channels whose place in [`PAIR`]
/// is `pair`, in the packed sums `terms`.
#[inline(always)]
fn pair_sum(terms: &Terms, pair: usize) -> u32 {
    let (number, shift) = PLACES[pair];
    (terms[number] >> shift) as u32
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

    /// The moments of the second subset of every partition into two in
    /// the block's first `N` channels, a lane a partition.
    ///
    /// Each four pixels' sixteen subsets are summed once, each from a
    /// smaller one and a pixel; a partition's subset is then four of those
    /// added. A pixel the image lacks has no terms, so only the counts
    /// leave it out.
    pub(crate) fn seconds<const N: usize>(&self) -> Seconds<N> {
        let mut quarters = [[[0u64; 6]; 16]; 4];
        let mut counts = [[0i32; 16]; 4];
        for (quarter, (sums, counts)) in quarters.iter_mut().zip(&mut counts).enumerate() {
            for subset in 1..16usize {
                let smaller = subset & (subset - 1);
                let pixel = 4 * quarter + (subset.trailing_zeros() & 3) as usize;
                let terms = &self.terms[pixel];
                sums[subset] = core::array::from_fn(|at| sums[smaller][at] + terms[at]);
                counts[subset] = counts[smaller] + i32::from(self.mask >> pixel & 1 != 0);
            }
        }
        let mut seconds = Seconds {
            n: [0; 64],
            sums: [[0; 64]; N],
            products: [[0; 64]; 10],
        };
        for (partition, &mask) in SECOND.iter().enumerate() {
            let nibble = |quarter: usize| usize::from(mask >> (4 * quarter) & 15);
            let [a, b, c, d] = [0, 1, 2, 3].map(nibble);
            let terms: Terms = core::array::from_fn(|at| {
                quarters[0][a][at] + quarters[1][b][at] + quarters[2][c][at] + quarters[3][d][at]
            });
            seconds.n[partition] = counts[0][a] + counts[1][b] + counts[2][c] + counts[3][d];
            for (channel, sums) in seconds.sums.iter_mut().enumerate() {
                sums[partition] = channel_sum(&terms, channel) as i32;
            }
            let mut pair = 0;
            for (c, row) in PAIR.iter().enumerate().take(N) {
                for &at in &row[c..N] {
                    seconds.products[pair][partition] = pair_sum(&terms, at) as i32;
                    pair += 1;
                }
            }
        }
        seconds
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
