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
//! the pixels the image lacks at nothing, which is how vector code wants
//! them: a subset is then a mask of sixteen bits, and its moments are four
//! sums and ten dot products of sixteen lanes, the planes cleared outside
//! the mask. The other subset of a partition into two is the block's totals
//! less the first. Where every partition's subsets are summed at once
//! ([`Stats::seconds`]), each pixel's terms are packed into six 64-bit
//! numbers first, so that a sum of pixels is six additions.

use core::cell::OnceCell;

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

/// A block's pixels as planes, and the moments of all of them: what an
/// encode reads of every block, in the first two of the cache's lines.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Stats {
    /// Each channel's sixteen values: red, green, blue, alpha. A pixel
    /// the image lacks is zeros.
    pub(crate) x: [[u8; 16]; 4],
    /// The moments of every pixel the image has.
    pub(crate) whole: Moments,
    /// A bit a pixel, set where the image has it.
    pub(crate) mask: u16,
    /// Each pixel's terms of the moments, packed (see [`Terms`]): made
    /// only where every partition's subsets are summed at once
    /// ([`Stats::seconds`]), and from then on what a subset's sums are
    /// made of, six additions a pixel.
    terms: OnceCell<[Terms; 16]>,
}

/// The two channels of each sum of products, in the order of [`PAIR`].
const PAIRS: [(usize, usize); 10] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
];

/// The sum of the sixteen lanes of `a` by those of `b`: a dot product of
/// whole numbers, each product under 2^16 and the sum under 2^21.
#[inline(always)]
fn dot(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    let mut total = 0;
    for (&a, &b) in a.iter().zip(b) {
        total += u32::from(a) * u32::from(b);
    }
    total
}

/// The sum of the sixteen lanes of `a`: in the four 16-bit lanes of a
/// number, pairs of bytes from each half, and those four added by a
/// multiplication into the top lane.
#[inline(always)]
fn total(a: &[u8; 16]) -> u32 {
    const EVEN: u64 = 0x00FF_00FF_00FF_00FF;
    let [low, high] = [0, 8].map(|at| {
        let mut half = [0; 8];
        half.copy_from_slice(&a[at..at + 8]);
        u64::from_le_bytes(half)
    });
    let pairs = (low & EVEN) + (low >> 8 & EVEN) + (high & EVEN) + (high >> 8 & EVEN);
    (pairs.wrapping_mul(0x0001_0001_0001_0001) >> 48) as u32
}

/// Makes `moments` those of the pixels of the planes `x`, of which there
/// are `n`, every other lane at nothing: four sums and ten dot products of
/// sixteen lanes, each written where it is kept.
///
/// Made apart from its callers: as a loop over planes it reads from
/// memory, the compiler makes each dot product a vector's lanes at a time,
/// and where it sees the planes being made it does not.
#[inline(never)]
fn moments_into(x: &[[u8; 16]; 4], n: u32, moments: &mut Moments) {
    moments.n = n;
    for (sum, plane) in moments.sum.iter_mut().zip(x) {
        *sum = total(plane);
    }
    for (product, &(c, d)) in moments.products.iter_mut().zip(&PAIRS) {
        *product = dot(&x[c], &x[d]);
    }
}

/// The moments of the pixels of the planes `x`, of which there are `n`:
/// see [`moments_into`].
#[inline(always)]
fn moments_of(x: &[[u8; 16]; 4], n: u32) -> Moments {
    let mut moments = Moments::default();
    moments_into(x, n, &mut moments);
    moments
}

/// The planes `x` with every lane outside `mask` cleared: each a 128-bit
/// number and a byte of all ones or of none for each bit of the mask.
#[inline(always)]
fn masked(x: &[[u8; 16]; 4], mask: u16) -> [[u8; 16]; 4] {
    // Each byte's own bit picked out of copies of a half of the mask,
    // carried into its top place by adding 127, and spread down.
    let half = |bits: u16| {
        let picked = (u64::from(bits & 0xFF) * 0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
        let tops = (picked + 0x7F7F_7F7F_7F7F_7F7F) & 0x8080_8080_8080_8080;
        (tops >> 7) * 0xFF
    };
    let keep = u128::from(half(mask)) | u128::from(half(mask >> 8)) << 64;
    x.map(|plane| (u128::from_le_bytes(plane) & keep).to_le_bytes())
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
    #[expect(
        clippy::declare_interior_mutable_const,
        reason = "a new value each time, for a place an encode keeps and fills"
    )]
    pub(crate) const EMPTY: Self = Self {
        x: [[0; 16]; 4],
        whole: Moments {
            n: 0,
            sum: [0; 4],
            products: [0; 10],
        },
        mask: 0,
        terms: OnceCell::new(),
    };

    /// Makes these the statistics of `texels`, every field written: what
    /// [`Stats::of`] gives, in a place an encode keeps from block to block
    /// rather than a new one to clear and copy each time.
    pub(crate) fn fill(&mut self, texels: &Texels) {
        let mask = texels.mask;
        self.mask = mask;
        // The planes. (Taken as bytes of each pixel's number, the first
        // plane is made and stored in pieces.)
        for (channel, plane) in self.x.iter_mut().enumerate() {
            for (value, pixel) in plane.iter_mut().zip(&texels.rgba) {
                *value = pixel[channel];
            }
        }
        // Each pixel the image lacks at nothing, whatever the texels hold
        // there: at an image's edge only.
        if mask != u16::MAX {
            self.x = masked(&self.x, mask);
        }
        moments_into(&self.x, count(mask), &mut self.whole);
        self.terms = OnceCell::new();
    }

    /// Each pixel's terms, made the first time they are asked for.
    fn terms(&self) -> &[Terms; 16] {
        self.terms.get_or_init(|| {
            let x = &self.x;
            core::array::from_fn(|pixel| terms(x[0][pixel], x[1][pixel], x[2][pixel], x[3][pixel]))
        })
    }

    /// The moments of the second subset of every partition into two in
    /// the block's first `N` channels, a lane a partition.
    ///
    /// Each pixel's terms are packed first ([`Terms`]), and kept for every
    /// subset asked for after. Each four pixels' sixteen subsets are summed
    /// once, each from a smaller one and a pixel; a partition's subset is
    /// then four of those added. A pixel the image lacks has no terms, so
    /// only the counts leave it out.
    pub(crate) fn seconds<const N: usize>(&self) -> Seconds<N> {
        let each = self.terms();
        let mut quarters = [[[0u64; 6]; 16]; 4];
        let mut counts = [[0i32; 16]; 4];
        for (quarter, (sums, counts)) in quarters.iter_mut().zip(&mut counts).enumerate() {
            for subset in 1..16usize {
                let smaller = subset & (subset - 1);
                let pixel = 4 * quarter + (subset.trailing_zeros() & 3) as usize;
                let terms = &each[pixel];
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
    /// The sums are of whole numbers, so their order does not matter.
    /// Where the pixels' packed terms are made, a pixel at a time, of the
    /// mask's pixels only, its terms added as they are and taken apart at
    /// the end; otherwise the planes cleared outside the mask, and their
    /// sums and dot products over all sixteen lanes, which costs less than
    /// making the terms for a few subsets.
    pub(crate) fn subset(&self, mask: u16) -> Moments {
        let mask = mask & self.mask;
        let Some(terms) = self.terms.get() else {
            return moments_of(&masked(&self.x, mask), count(mask));
        };
        let mut total = [0u64; 6];
        let mut bits = mask;
        while bits != 0 {
            // Under 16, which the bounds of the terms need not check.
            let pixel = (bits.trailing_zeros() & 15) as usize;
            bits &= bits - 1;
            for (total, &term) in total.iter_mut().zip(&terms[pixel]) {
                *total += term;
            }
        }
        let [sums, rr_rg, rb_ra, gg_gb, ga_aa, bb_ba] = total;
        let quarter = |at: u32| (sums >> at) as u32 & 0xFFFF;
        let (low, high) = (|pair: u64| pair as u32, |pair: u64| (pair >> 32) as u32);
        Moments {
            n: count(mask),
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

/// The count of set bits of `x`: by pairs, fours, eights and the two
/// halves, which is fewer steps than a count of one bit at a time where
/// the target has no instruction for it.
#[inline(always)]
pub(crate) fn count(x: u16) -> u32 {
    #[cfg(target_feature = "popcnt")]
    {
        x.count_ones()
    }
    #[cfg(not(target_feature = "popcnt"))]
    {
        let x = x - ((x >> 1) & 0x5555);
        let x = (x & 0x3333) + ((x >> 2) & 0x3333);
        let x = (x + (x >> 4)) & 0x0F0F;
        u32::from((x + (x >> 8)) & 0x001F)
    }
}
