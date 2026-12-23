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

use crate::bptc::{PARTITIONS2, PARTITIONS3};
use crate::encode::color::texels::Texels;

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
    /// The sum of each pixel's `(255 - a)^2`, its alpha `a`: what alpha
    /// costs a mode that stores none, which decodes it to 255. It is
    /// `255^2 n - 510 s + q`, from the count, the sum and the sum of
    /// squares of alpha.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn below_opaque(&self) -> u64 {
        let squares = u64::from(self.products[PAIR[3][3]]);
        65_025 * u64::from(self.n) + squares - 510 * u64::from(self.sum[3])
    }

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

    /// The colours each equal to another colour on every pixel counted, a
    /// bit each, red's the lowest ([`tied`]).
    pub(crate) fn tied(&self) -> u8 {
        let p = &self.products;
        // The sum of the squares of two channels' differences, which is 0
        // only where they are equal on every pixel.
        let equal = |c: usize, d: usize| p[PAIR[c][c]] + p[PAIR[d][d]] == 2 * p[PAIR[c][d]];
        tied(equal(0, 1), equal(0, 2), equal(1, 2))
    }
}

/// The colours each equal to another on every pixel of a block, a bit
/// each, red's the lowest, of whether red and green are equal, red and
/// blue, and green and blue. A rotation that puts one of them alone
/// ([`parts`]) gives it indices of its own, and so parts it from the
/// colour it equals; a block whose colours are equal keeps them equal.
pub(crate) const fn tied(red_green: bool, red_blue: bool, green_blue: bool) -> u8 {
    (red_green | red_blue) as u8
        | ((red_green | green_blue) as u8) << 1
        | ((red_blue | green_blue) as u8) << 2
}

/// Whether `rotation` of modes 5 and 4 would part a colour from one it
/// equals on every pixel of a block whose colours `tied` are so
/// ([`tied`]): whether the channel it puts alone is one of them.
pub(crate) const fn parts(tied: u8, rotation: usize) -> bool {
    rotation != 0 && tied >> (rotation - 1) & 1 != 0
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
    /// Some of the pixels the image has whose moments were made elsewhere
    /// ([`Stats::know`]), a bit each; none where none are.
    known: u16,
    /// Each pixel's terms of the moments, packed (see [`Terms`]): made
    /// only where every partition's subsets are summed at once
    /// ([`Stats::seconds`]), and from then on what a subset's sums are
    /// made of, six additions a pixel.
    terms: OnceCell<[Terms; 16]>,
    /// The moments of the pixels of `known`: what [`Stats::moments`] gives
    /// for those pixels, and, taken from the block's, for the rest.
    known_moments: Moments,
}

/// The moments of no pixel.
const NOTHING: Moments = Moments {
    n: 0,
    sum: [0; 4],
    products: [0; 10],
};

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
pub(crate) fn moments_into(x: &[[u8; 16]; 4], n: u32, moments: &mut Moments) {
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

/// One pixel's terms of the moments in a block's first three channels
/// (`W` 3) or four (`W` 5), packed for [`Stats::seconds`]: `present` says
/// the image has the pixel, and it counts one.
///
/// The channels are in 16-bit quarters of the first number, after the
/// count where there are three; the products of two channels, in the order
/// of the upper triangle of the channels' matrix row by row, three to a
/// number in 21-bit thirds of the rest, and where there are four the count
/// after the last. A sum of sixteen channels is under 2^12 and of sixteen
/// products under 2^21, so terms added in their packed form never carry
/// from one part into the next; a number's products are one
/// multiplication or two, of a channel by others in its parts.
#[inline(always)]
fn packed<const W: usize>(r: u8, g: u8, b: u8, a: u8, present: bool) -> [u64; W] {
    let (r, g, b, a) = (u64::from(r), u64::from(g), u64::from(b), u64::from(a));
    let n = u64::from(present);
    let mut terms = [0; W];
    if W == 3 {
        terms[0] = n | r << 16 | g << 32 | b << 48;
        terms[1] = r * (r | g << 21 | b << 42);
        terms[2] = (g * (g | b << 21)) | ((b * b) << 42);
    } else {
        terms[0] = r | g << 16 | b << 32 | a << 48;
        terms[1] = r * (r | g << 21 | b << 42);
        terms[2] = (r * a) | (g * (g << 21 | b << 42));
        terms[3] = (g * a) | (b * (b << 21 | a << 42));
        terms[W - 1] = (a * a) | (n << 21);
    }
    terms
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
        known: 0,
        terms: OnceCell::new(),
        known_moments: NOTHING,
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
        self.known = 0;
    }

    /// Makes these the statistics of the block whose planes are `x`, the
    /// pixels the image lacks at nothing, of which the image has those of
    /// `mask`, and whose moments are `whole`: what [`Stats::fill`] makes
    /// of the block's texels, the moments made elsewhere.
    pub(crate) fn set(&mut self, x: &[[u8; 16]; 4], mask: u16, whole: &Moments) {
        self.x = *x;
        self.mask = mask;
        self.whole = *whole;
        self.terms = OnceCell::new();
        self.known = 0;
    }

    /// Takes `moments` as those of the pixels of `mask` that the image
    /// has, made elsewhere, for [`Stats::moments`] to give for them and for
    /// the rest of the block's pixels.
    pub(crate) fn know(&mut self, mask: u16, moments: &Moments) {
        let mask = mask & self.mask;
        debug_assert_eq!(*moments, self.subset(mask), "the moments of the mask");
        self.known = mask;
        self.known_moments = *moments;
    }

    /// Each pixel's terms, made the first time they are asked for.
    fn terms(&self) -> &[Terms; 16] {
        self.terms.get_or_init(|| {
            let x = &self.x;
            core::array::from_fn(|pixel| terms(x[0][pixel], x[1][pixel], x[2][pixel], x[3][pixel]))
        })
    }

    /// The moments of the second subset of every partition into two in
    /// the block's first `N` channels, three or four, a lane a partition.
    ///
    /// Each pixel's terms are packed first, in as few numbers as the
    /// channels need ([`packed`]). Each four pixels' sixteen subsets are
    /// summed once, each from a smaller one and a pixel; a partition's
    /// subset is then four of those added, and taken apart.
    pub(crate) fn seconds<const N: usize>(&self) -> Seconds<N> {
        if N == 3 {
            self.seconds_in::<N, 3>()
        } else {
            self.seconds_in::<N, 5>()
        }
    }

    /// [`Stats::seconds`] with each pixel's terms packed in `W` numbers:
    /// three for three channels, five for four.
    #[inline(always)]
    fn seconds_in<const N: usize, const W: usize>(&self) -> Seconds<N> {
        // A sum's part of sixteen bits, and a product's of 21.
        const LOW: u64 = 0xFFFF;
        const WIDE: u64 = (1 << 21) - 1;
        // Each pixel's terms of every moment, kept for the subsets asked
        // for from here on (see `Stats::subset`).
        self.terms();
        let x = &self.x;
        let each: [[u64; W]; 16] = core::array::from_fn(|pixel| {
            let present = self.mask >> pixel & 1 != 0;
            packed::<W>(x[0][pixel], x[1][pixel], x[2][pixel], x[3][pixel], present)
        });
        let mut quarters = [[[0u64; W]; 16]; 4];
        for (quarter, sums) in quarters.iter_mut().enumerate() {
            for subset in 1..16usize {
                let smaller = subset & (subset - 1);
                let pixel = 4 * quarter + (subset.trailing_zeros() & 3) as usize;
                let terms = &each[pixel];
                let mut sum = sums[smaller];
                for (sum, &term) in sum.iter_mut().zip(terms) {
                    *sum += term;
                }
                sums[subset] = sum;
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
            let mut terms = [0u64; W];
            for (at, terms) in terms.iter_mut().enumerate() {
                *terms = quarters[0][a][at]
                    + quarters[1][b][at]
                    + quarters[2][c][at]
                    + quarters[3][d][at];
            }
            if W == 3 {
                seconds.n[partition] = (terms[0] & LOW) as i32;
                for (channel, sums) in seconds.sums.iter_mut().enumerate() {
                    sums[partition] = (terms[0] >> (16 * channel + 16) & LOW) as i32;
                }
            } else {
                seconds.n[partition] = (terms[W - 1] >> 21) as i32;
                for (channel, sums) in seconds.sums.iter_mut().enumerate() {
                    sums[partition] = (terms[0] >> (16 * channel) & LOW) as i32;
                }
            }
            for (pair, products) in seconds.products[..N * (N + 1) / 2].iter_mut().enumerate() {
                products[partition] = (terms[1 + pair / 3] >> (21 * (pair % 3)) & WIDE) as i32;
            }
        }
        seconds
    }

    /// [`Stats::subset`], from the block's own moments where `mask` holds
    /// every pixel the image has: the same sums, made once.
    ///
    /// Those of pixels whose moments are known ([`Stats::know`]) are those
    /// known, and those of the rest of the block's pixels the block's less
    /// those: sums of whole numbers, the same in any order.
    pub(crate) fn moments(&self, mask: u16) -> Moments {
        let mask = mask & self.mask;
        let known = self.known;
        if mask == self.mask {
            self.whole
        } else if known != 0 && mask == known {
            self.known_moments
        } else if known != 0 && mask == self.mask & !known {
            self.whole.less(&self.known_moments)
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

/// For each partition into three, the pixels of its second subset and of
/// its third: a bit a pixel, the lowest the first.
pub(in crate::bc7::encode::analytic) static THIRD: [[u16; 2]; 64] = {
    let mut masks = [[0; 2]; 64];
    let mut partition = 0;
    while partition < 64 {
        let mut pixel = 0;
        while pixel < 16 {
            let subset = PARTITIONS3[partition][pixel];
            if subset != 0 {
                masks[partition][subset as usize - 1] |= 1 << pixel;
            }
            pixel += 1;
        }
        partition += 1;
    }
    masks
};

/// [`THIRD`] a lane a partition: the second subsets' masks, then the
/// third's.
pub(in crate::bc7::encode::analytic) static THIRD_LANES: [[u16; 64]; 2] = {
    let mut lanes = [[0; 64]; 2];
    let mut partition = 0;
    while partition < 64 {
        lanes[0][partition] = THIRD[partition][0];
        lanes[1][partition] = THIRD[partition][1];
        partition += 1;
    }
    lanes
};

/// The partitions into three that best match `parts`, three masks of the
/// pixels of `present`: of the first sixteen, and of all. A partition is
/// scored by how many pixels it puts with the same others, under the best
/// of the six ways to match its subsets to the parts, and of two alike the
/// lower is taken.
pub(in crate::bc7::encode::analytic) fn matched(parts: [u16; 3], present: u16) -> (u8, u8) {
    let rows = parts.map(ones);
    // Each partition's score over the count of those after it, as one key:
    // the greatest key is of the first partition of the best score. A lane
    // a partition, in numbers of sixteen bits.
    let mut keys = [0i16; 64];
    for (partition, key) in keys.iter_mut().enumerate() {
        // How many pixels of each part each subset holds: six counts, and
        // the other three by what is left of a part's or a subset's own
        // count, every part lying within the pixels the image has.
        let one = THIRD_LANES[0][partition] & present;
        let two = THIRD_LANES[1][partition] & present;
        let (c01, c02) = (ones(parts[0] & one), ones(parts[0] & two));
        let (c11, c12) = (ones(parts[1] & one), ones(parts[1] & two));
        let c00 = rows[0] - c01 - c02;
        let c10 = rows[1] - c11 - c12;
        let c21 = ones(one) - c01 - c11;
        let c22 = ones(two) - c02 - c12;
        let c20 = rows[2] - c21 - c22;
        // The best of the six ways to match parts to subsets.
        let score = (c00 + c11 + c22)
            .max(c00 + c12 + c21)
            .max(c01 + c10 + c22)
            .max(c01 + c12 + c20)
            .max(c02 + c10 + c21)
            .max(c02 + c11 + c20);
        *key = score << 6 | (63 - partition as i16);
    }
    let first = |keys: &[i16]| 63 - (keys.iter().fold(0, |most, &key| most.max(key)) & 63) as u8;
    (first(&keys[..16]), first(&keys))
}

/// The count of set bits of `x`, as a number of sixteen bits: by pairs,
/// fours, eights and the two halves, the same steps in every lane of a
/// vector.
#[inline(always)]
fn ones(x: u16) -> i16 {
    let x = x - ((x >> 1) & 0x5555);
    let x = (x & 0x3333) + ((x >> 2) & 0x3333);
    let x = (x + (x >> 4)) & 0x0F0F;
    ((x + (x >> 8)) & 0x001F) as i16
}

/// The first partition into two nearest the split of the pixels of
/// `present` into those of `upper` and the rest: the one that, either way
/// round, puts the fewest of them on the other side, of two alike the
/// lower. What the shortlist keeps, by the score, when it keeps one.
pub(in crate::bc7::encode::analytic) fn nearest(upper: u16, present: u16) -> u8 {
    let n = present.count_ones() as u16;
    // Each partition's score over its number, as one key: the least key
    // is of the first partition of the least score.
    let keys: [u16; 64] = core::array::from_fn(|partition| {
        let apart = ((upper ^ SECOND[partition]) & present).count_ones() as u16;
        apart.min(n - apart) << 6 | partition as u16
    });
    (keys.iter().fold(u16::MAX, |least, &key| least.min(key)) & 63) as u8
}
