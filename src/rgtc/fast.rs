//! The fast decoder of BC4 and BC5: a block's sixteen pixels in vector
//! code, through [`fearless_simd`], with no branch on what the block holds.
//!
//! A channel's block is decoded in three steps, each of which gives what
//! [the reference](super::reference) gives:
//!
//! 1. **The palette.** Its eight values are made in eight 32-bit lanes,
//!    one a code, by the profile's arithmetic: a [`Palette`], which the
//!    kernels take as a type parameter. Whether the block has six values
//!    between its endpoints or four is read by the scalar part, a block
//!    ahead, and picks a row of the profile's weights. For most palettes,
//!    the endpoints come to every lane in a pair of 16-bit halves, by a
//!    shuffle of the block's bytes, and a multiplication of pairs mixes
//!    them by a row's weights. [`Exact`]'s eight- and sixteen-bit
//!    palettes, [`Intel`]'s signed sixteen-bit one and every profile's
//!    BC3 alpha take the scalar part's endpoints instead: each is copied
//!    to every lane and multiplied by its row of weights.
//! 2. **The codes.** Each pixel's three bits lie within two neighbouring
//!    bytes of the block. A shuffle brings the two to a 16-bit lane, and a
//!    multiplication by a power of two lifts the code to the lane's top
//!    three bits.
//! 3. **The lookup.** One byte shuffle picks each pixel's value from the
//!    palette: a byte a code for eight-bit outputs, two for sixteen-bit
//!    ones. A float's four bytes are its low and its high sixteen bits,
//!    looked up apart from tables in every block of 16 bytes and paired
//!    within those blocks, so that only the tables' making shuffles across
//!    them; where a level shuffles bytes across 64 (AVX-512), a float's
//!    four bytes are looked up together, a block's four rows of a channel
//!    at once.
//!
//! The palettes of floats divide in floats. A numerator `n` and a
//! denominator `d` below 2^24 are exact as floats, and a float division
//! rounds their quotient to nearest, as the reference's does. The values
//! of eight and sixteen bits divide by none: each profile's are sums and
//! shifts, multiplications that stand in for divisions (each shown exact
//! where it is made, or held by a test of every value), and [`Exact`]'s
//! sums of floats. Every level computes alike, so every level gives the
//! same bytes.
//!
//! Each profile's palettes are a type of their own: [`Exact`], [`Intel`],
//! [`Amd`], [`Nvidia`] and [`Apple`], their weights in tables made from the
//! chapter's when the crate is compiled. AMD's floats are a unit in the
//! last place lower for thirteen sums. Lifted by a constant, each lies in
//! a bucket of 256 of its own, and a lane compares its sum with its
//! bucket's. Apple's palettes are AMD's without those, and read a signed
//! endpoint of -128 as it is stored, where every other reads -127. Unsigned
//! to eight or sixteen bits the two are alike, and share their kernels.
//!
//! Only the scalar fallback runs the reference instead
//! ([`vectors`](crate::level::vectors)). At x86's SSE2, below SSE4.2, each
//! shuffle of bytes takes a byte at a time, and this decoder still takes a
//! seventeenth of the reference's time.

#[cfg(test)]
mod tests;

use core::marker::PhantomData;

use fearless_simd::prelude::*;
use fearless_simd::{Level, f32x8, i16x16, i32x8, u8x16, u8x32, u8x64, u16x16, u16x32, u32x8};

use super::palette::{
    AMD_LOW, NVIDIA_WIDEN, Place, nvidia_step, nvidia_steps, place, signed_end, weight,
};
use crate::decode::walk::{Kernel, block8, run};
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;

/// A channel's endpoints as a palette reads them, and its shape, as the
/// scalar part of a block's decode reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends {
    /// The first endpoint: 0 to 255, or -127 to 127 signed, with -128
    /// read as -127 but by [`Apple`].
    pub(crate) a: i32,
    /// The second.
    pub(crate) b: i32,
    /// 0 where the first endpoint is the greater, six values lying
    /// between them; 1 where four do, then the least and the greatest.
    pub(crate) five: usize,
}

impl Ends {
    /// The endpoints `a` and `b`, and the shape they make.
    #[inline(always)]
    fn new(a: i32, b: i32) -> Self {
        Self {
            a,
            b,
            five: usize::from(a <= b),
        }
    }

    /// The endpoints of the channel whose block begins with `a` and `b`,
    /// signed or not, -128 read as -127.
    #[inline(always)]
    pub(crate) fn read(a: u8, b: u8, signed: bool) -> Self {
        if signed {
            Self::new(signed_end(a), signed_end(b))
        } else {
            Self::new(i32::from(a), i32::from(b))
        }
    }

    /// [`Ends::read`] with a signed -128 kept as it is.
    #[inline(always)]
    fn stored(a: u8, b: u8, signed: bool) -> Self {
        if signed {
            Self::new(i32::from(a as i8), i32::from(b as i8))
        } else {
            Self::new(i32::from(a), i32::from(b))
        }
    }
}

/// A channel's block as a palette reads it: the scalar part's [`Ends`],
/// and the block's bytes in a vector, the channel's `at` bytes in.
#[derive(Clone, Copy)]
pub(crate) struct Channel<S: Simd> {
    /// The endpoints and the shape.
    pub(crate) ends: Ends,
    /// The channel's eight bytes twice, or BC5's red then green.
    pub(crate) block: u8x16<S>,
    /// Where the channel's eight bytes begin: 0, or 8 for BC5's green.
    pub(crate) at: usize,
}

impl<S: Simd> Channel<S> {
    /// The channel of the eight bytes `bytes`, whose scalar part is
    /// `ends`.
    #[inline(always)]
    fn one(simd: S, bytes: &[u8; 8], ends: Ends) -> Self {
        Self {
            ends,
            block: block8(simd, bytes),
            at: 0,
        }
    }

    /// The codes, as `spreads`' spread for the channel's place spreads
    /// them.
    #[inline(always)]
    fn codes(self, simd: S, spreads: &[Spread; 2]) -> u16x16<S> {
        codes_at_top(simd, self.block, &spreads[self.at / 8])
    }

    /// The endpoints in every 32-bit lane as two 16-bit ones, the first in
    /// the low half: unsigned as they are, or signed and lifted by 256,
    /// with -128 read as -127.
    #[inline(always)]
    fn pairs(self, simd: S, signed: bool) -> i16x16<S> {
        let stored = self.stored_pairs(simd, signed);
        if signed {
            stored.max(i16x16::splat(simd, -127 * 256))
        } else {
            stored
        }
    }

    /// [`Channel::pairs`] with a signed -128 kept as it is. A shuffle
    /// brings each endpoint's byte to both bytes of its half, and a mask
    /// keeps the one wanted.
    #[inline(always)]
    fn stored_pairs(self, simd: S, signed: bool) -> i16x16<S> {
        let twice: u16x16<S> = u8x32::block_splat(self.block)
            .swizzle_dyn_within_blocks(u8x32::load_array_ref(simd, &PICKS.0[self.at / 8]))
            .bitcast();
        let wanted = if signed { 0xFF00 } else { 0x00FF };
        (twice & u16x16::splat(simd, wanted)).bitcast()
    }
}

/// What brings a channel's endpoints to every 32-bit lane (see
/// [`Channel::pairs`]): each endpoint's byte to both bytes of a 16-bit
/// half, the first endpoint's to the low half. A channel at the start of
/// sixteen bytes, then one eight bytes in.
#[repr(C, align(32))]
struct Picks([[u8; 32]; 2]);

static PICKS: Picks = {
    let mut picks = [[0; 32]; 2];
    let mut byte = 0;
    while byte < 32 {
        let end = (byte % 4 / 2) as u8;
        picks[0][byte] = end;
        picks[1][byte] = 8 + end;
        byte += 1;
    }
    Picks(picks)
};

/// A palette's eight lanes as products of a channel's endpoints in pairs
/// (see [`Channel::pairs`]), with a constant: for each code, the weights
/// of the first endpoint and the second, then the constant.
#[repr(C, align(32))]
struct Dot {
    weights: [i16; 16],
    c: [i32; 8],
}

const NO_DOT: Dot = Dot {
    weights: [0; 16],
    c: [0; 8],
};

/// The products of `pairs` by `row`'s weights, two to a lane, with its
/// constant.
#[inline(always)]
fn dot<S: Simd>(simd: S, pairs: i16x16<S>, row: &Dot) -> i32x8<S> {
    pairs.pairwise_dot_product(i16x16::load_array_ref(simd, &row.weights))
        + i32x8::load_array_ref(simd, &row.c)
}

/// A profile's palettes of a channel, in eight 32-bit lanes, a code a
/// lane: each is what [`palette`](super::palette) gives for the profile,
/// in an output's precision. The fast kernels take one as a type
/// parameter, and each profile is compiled on its own.
pub(crate) trait Palette: Copy {
    /// The endpoints of the channel whose block begins with `a` and `b`,
    /// signed or not, as the palette reads them.
    #[inline(always)]
    fn ends(a: u8, b: u8, signed: bool) -> Ends {
        Ends::read(a, b, signed)
    }
    /// Unsigned, to eight bits: 0 to 255.
    fn unsigned8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S>;
    /// Unsigned, to sixteen bits: 0 to 65,535.
    fn unsigned16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S>;
    /// Unsigned, to a float, as its bits.
    fn unsigned32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S>;
    /// Signed, to eight bits: -127 to 127.
    fn signed8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S>;
    /// Signed, to sixteen bits: -32,767 to 32,767.
    fn signed16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S>;
    /// Signed, to a float, as its bits.
    fn signed32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S>;
    /// BC3's alpha: 0 to 255.
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S>;
}

/// `x / 257` rounded down, for `0 <= x < 65,664`, by a multiplication:
/// 257 times 65,281 is 2^24 + 1, so `x * 65281 / 2^24` exceeds `x / 257`
/// by `x / (257 * 2^24)`, less than 1/257, by which no fraction of
/// 257ths reaches the next whole number. The product fits 32 bits.
#[inline(always)]
fn over257<S: Simd>(x: i32x8<S>) -> i32x8<S> {
    ((x.bitcast::<u32x8<S>>() * 65_281) >> 24).bitcast()
}

/// `n / d` rounded to nearest, as a float's bits, for `|n| < 2^24` and a
/// whole `d` below 2^24.
#[inline(always)]
fn quotient<S: Simd>(n: i32x8<S>, d: f32) -> u32x8<S> {
    quotient_by(n, f32x8::splat(n.simd, d))
}

/// [`quotient`] by `d` in lanes.
#[inline(always)]
fn quotient_by<S: Simd>(n: i32x8<S>, d: f32x8<S>) -> u32x8<S> {
    (n.to_float::<f32x8<S>>() / d).bitcast()
}

/// [`Profile::Exact`]'s floats for a shape of block: each code's value in
/// parts of `m` (7 or 5) of 255, unsigned, or of 127 lifted by 256, signed
/// (see [`Channel::pairs`]), and what each divides by. A quotient of the
/// lifted parts is the quotient of the parts: both are below 2^24.
#[repr(C, align(32))]
struct Parts {
    unsigned: Dot,
    signed: Dot,
    /// 255 `m`, then 256 times 127 `m`, in each lane.
    den: [[f32; 8]; 2],
}

const fn parts(seven: bool) -> Parts {
    let m = if seven { 7 } else { 5 };
    let mut p = Parts {
        unsigned: NO_DOT,
        signed: NO_DOT,
        den: [[(255 * m) as f32; 8], [(256 * 127 * m) as f32; 8]],
    };
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                p.unsigned.weights[2 * code] = (m - k) as i16;
                p.unsigned.weights[2 * code + 1] = k as i16;
                p.signed.weights[2 * code] = (m - k) as i16;
                p.signed.weights[2 * code + 1] = k as i16;
            }
            Place::Least => p.signed.c[code] = -256 * 127 * m,
            Place::Most => {
                p.unsigned.c[code] = 255 * m;
                p.signed.c[code] = 256 * 127 * m;
            }
        }
        code += 1;
    }
    p
}

/// [`Parts`] for six values between the endpoints, then four.
static EXACT_PARTS: [Parts; 2] = [parts(true), parts(false)];

/// [`Profile::Exact`]'s palette to one output for a shape of block, in
/// floats: each code's value in the output's units as
/// `a * first + b * second + c` of the block's endpoints.
#[repr(C, align(32))]
struct Units {
    a: [f32; 8],
    b: [f32; 8],
    c: [f32; 8],
}

/// [`Units`] for each output but floats, for a shape of block.
#[repr(C, align(32))]
struct ExactUnits {
    /// Unsigned to eight bits, with half a unit in `c`: truncated, the sum
    /// is rounded to nearest.
    unsigned8: Units,
    /// Unsigned to sixteen bits, likewise.
    unsigned16: Units,
    /// Signed to eight bits, likewise, and lifted by 127.
    signed8: Units,
    /// Signed to sixteen bits: each weight's whole 256ths, whose sums are
    /// exact.
    signed16_high: Units,
    /// The rest of each weight, with half a unit in `c`.
    signed16_low: Units,
}

/// `num / den` rounded to nearest, halves away from zero.
const fn nearest(num: i64, den: i64) -> i64 {
    let up = (2 * num.abs() + den) / (2 * den);
    if num < 0 { -up } else { up }
}

const fn exact_units(seven: bool) -> ExactUnits {
    const NONE: Units = Units {
        a: [0.0; 8],
        b: [0.0; 8],
        c: [0.0; 8],
    };
    let mut u = ExactUnits {
        unsigned8: NONE,
        unsigned16: NONE,
        signed8: NONE,
        signed16_high: NONE,
        signed16_low: NONE,
    };
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let (k, m) = (k as i64, m as i64);
                // The endpoints' weights, (m - k) / m and k / m, of 255 or
                // 127, then of 65535 (times 257).
                u.unsigned8.a[code] = (m - k) as f32 / m as f32;
                u.unsigned8.b[code] = k as f32 / m as f32;
                u.unsigned8.c[code] = 0.5;
                u.unsigned16.a[code] = (257 * (m - k)) as f32 / m as f32;
                u.unsigned16.b[code] = (257 * k) as f32 / m as f32;
                u.unsigned16.c[code] = 0.5;
                u.signed8.a[code] = u.unsigned8.a[code];
                u.signed8.b[code] = u.unsigned8.b[code];
                u.signed8.c[code] = 127.5;
                // Signed to sixteen bits, a weight `w` of `m - k` and `k`
                // is `w * 32767 / 127m`: its whole 256ths, and the rest.
                let den = 127 * m;
                let mut end = 0;
                while end < 2 {
                    let w = if end == 0 { m - k } else { k };
                    let high = nearest(w * 32_767 * 256, den);
                    let low = w * 32_767 * 256 - high * den;
                    let high = high as f32 / 256.0;
                    let low = low as f32 / (256 * den) as f32;
                    if end == 0 {
                        u.signed16_high.a[code] = high;
                        u.signed16_low.a[code] = low;
                    } else {
                        u.signed16_high.b[code] = high;
                        u.signed16_low.b[code] = low;
                    }
                    end += 1;
                }
                u.signed16_low.c[code] = 0.5;
            }
            Place::Least => {
                u.unsigned8.c[code] = 0.5;
                u.unsigned16.c[code] = 0.5;
                u.signed8.c[code] = 0.5;
                u.signed16_high.c[code] = -32_767.0;
                u.signed16_low.c[code] = 0.5;
            }
            Place::Most => {
                u.unsigned8.c[code] = 255.5;
                u.unsigned16.c[code] = 65_535.5;
                u.signed8.c[code] = 254.5;
                u.signed16_high.c[code] = 32_767.0;
                u.signed16_low.c[code] = 0.5;
            }
        }
        code += 1;
    }
    u
}

/// [`ExactUnits`] for six values between the endpoints, then four.
static EXACT_UNITS: [ExactUnits; 2] = [exact_units(true), exact_units(false)];

/// The palette of [`Profile::Exact`]: the chapter's fractions, rounded to
/// each output's precision.
///
/// The outputs of eight and sixteen bits weigh the endpoints in floats,
/// in the output's units, and round by truncating a sum with half a unit
/// in it, where a division by 7 or 5 would do. The weights and the sums
/// round, by a fiftieth of a unit at most, while every value is a whole
/// number of sevenths or fifths of a unit, none within a fourteenth of a
/// half: the test of every pair of endpoints holds each to the exact
/// fraction. Signed to sixteen bits, the values are whole numbers of
/// 889ths or 635ths of a unit, which floats of 24 bits do not resolve
/// near 32767: there each weight is split into its whole 256ths, whose
/// products and sums are exact, and the rest, whose sum is small, and the
/// first sum's whole part is set aside before its fraction is added to the
/// second.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Exact;

impl Exact {
    /// Each code's value in `units`: `a * first + b * second + c`.
    #[inline(always)]
    fn units<S: Simd>(simd: S, ends: Ends, units: &Units) -> f32x8<S> {
        f32x8::splat(simd, ends.a as f32) * f32x8::load_array_ref(simd, &units.a)
            + f32x8::splat(simd, ends.b as f32) * f32x8::load_array_ref(simd, &units.b)
            + f32x8::load_array_ref(simd, &units.c)
    }

    /// Unsigned to eight bits, which BC3's alpha shares.
    #[inline(always)]
    fn eight<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let units = &EXACT_UNITS[ends.five & 1].unsigned8;
        Self::units(simd, ends, units).to_int::<i32x8<S>>()
    }
}

impl Palette for Exact {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Self::eight(simd, channel.ends)
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        let ends = channel.ends;
        let units = &EXACT_UNITS[ends.five & 1].unsigned16;
        Self::units(simd, ends, units).to_int::<i32x8<S>>()
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        let row = &EXACT_PARTS[channel.ends.five & 1];
        quotient_by(
            dot(simd, channel.pairs(simd, false), &row.unsigned),
            f32x8::load_array_ref(simd, &row.den[0]),
        )
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // Lifted by 127 to be truncated as nearest, then lowered again.
        let ends = channel.ends;
        let units = &EXACT_UNITS[ends.five & 1].signed8;
        Self::units(simd, ends, units).to_int::<i32x8<S>>() - 127
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        let ends = channel.ends;
        let row = &EXACT_UNITS[ends.five & 1];
        let high = Self::units(simd, ends, &row.signed16_high);
        let low = Self::units(simd, ends, &row.signed16_low);
        // The sum of high and low with half a unit, rounded down: low is
        // above 0 and below 1.
        let whole = high.floor();
        (whole + ((high - whole) + low).floor()).to_int::<i32x8<S>>()
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        let row = &EXACT_PARTS[channel.ends.five & 1];
        quotient_by(
            dot(simd, channel.pairs(simd, true), &row.signed),
            f32x8::load_array_ref(simd, &row.den[1]),
        )
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Self::eight(simd, ends)
    }
}

/// A palette's eight lanes as `a * first + b * second + c` of a block's
/// endpoints, for one profile and one shape of block, and per lane two
/// more numbers a profile may need.
#[repr(C, align(32))]
struct Mix {
    a: [i32; 8],
    b: [i32; 8],
    c: [i32; 8],
    x: [i32; 8],
    y: [i32; 8],
}

const NO_MIX: Mix = Mix {
    a: [0; 8],
    b: [0; 8],
    c: [0; 8],
    x: [0; 8],
    y: [0; 8],
};

/// `a * first + b * second + c` by `rows`' row for the block's shape.
#[inline(always)]
fn mix<S: Simd>(simd: S, ends: Ends, rows: &[Mix; 2]) -> i32x8<S> {
    let row = &rows[ends.five & 1];
    i32x8::splat(simd, ends.a) * i32x8::load_array_ref(simd, &row.a)
        + i32x8::splat(simd, ends.b) * i32x8::load_array_ref(simd, &row.b)
        + i32x8::load_array_ref(simd, &row.c)
}

/// Lanes of `sign` times `magnitude`, where `sign` is negative.
#[inline(always)]
fn signed_as<S: Simd>(sign: i32x8<S>, magnitude: i32x8<S>) -> i32x8<S> {
    let simd = sign.simd;
    sign.simd_lt(i32x8::splat(simd, 0))
        .select(-magnitude, magnitude)
}

/// [`Profile::Intel`]'s rows for the scalar part's endpoints: weights of
/// `k` in `m` of `one`, rounded, with half of 256 to round the shift by 8
/// that follows, and the least and the greatest as the sums that shift to
/// them.
const fn intel_mix(seven: bool, one: i32, least: i32, most: i32) -> Mix {
    let mut row = NO_MIX;
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let w = weight(k, m, one);
                row.a[code] = one - w;
                row.b[code] = w;
                row.c[code] = 128;
            }
            Place::Least => row.c[code] = least,
            Place::Most => row.c[code] = most,
        }
        code += 1;
    }
    row
}

/// BC3's alpha, of 256ths.
static INTEL_ALPHA: [Mix; 2] = [
    intel_mix(true, 256, 0, 255 << 8),
    intel_mix(false, 256, 0, 255 << 8),
];

/// Signed, of 65,536ths, for the values of sixteen bits.
static INTEL_SIGNED_MIX: [Mix; 2] = [
    intel_mix(true, 65_536, -32_512 << 8, 32_512 << 8),
    intel_mix(false, 65_536, -32_512 << 8, 32_512 << 8),
];

/// [`Profile::Intel`]'s rows of its channels: the weights of `k` in `m` of
/// 65,536, rounded, which 16 bits do not hold, as their whole 256ths
/// (`high`) and the rest (`low`). `low`'s constants are half of 256, to
/// round the shift by 8 that follows, and the least and the greatest as
/// the sums that shift to them.
#[repr(C, align(32))]
struct Split {
    high: Dot,
    low: Dot,
}

const fn intel(seven: bool, least: i32, most: i32) -> Split {
    let mut row = Split {
        high: NO_DOT,
        low: NO_DOT,
    };
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let w = weight(k, m, 65_536);
                let first = 65_536 - w;
                row.high.weights[2 * code] = (first >> 8) as i16;
                row.high.weights[2 * code + 1] = (w >> 8) as i16;
                row.low.weights[2 * code] = (first & 255) as i16;
                row.low.weights[2 * code + 1] = (w & 255) as i16;
                row.low.c[code] = 128;
            }
            Place::Least => row.low.c[code] = least,
            Place::Most => row.low.c[code] = most,
        }
        code += 1;
    }
    row
}

static INTEL_UNSIGNED: [Split; 2] = [intel(true, 0, 65_280 << 8), intel(false, 0, 65_280 << 8)];
static INTEL_SIGNED: [Split; 2] = [
    intel(true, -32_512 << 8, 32_512 << 8),
    intel(false, -32_512 << 8, 32_512 << 8),
];

/// The palette of [`Profile::Intel`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Intel;

impl Intel {
    /// The endpoints mixed by [`Split`]'s rows, with the constant: the
    /// products of the 256ths lifted by 256 (signed endpoints come lifted,
    /// and are lowered for the rest's), then the rest's.
    #[inline(always)]
    fn sum<S: Simd>(simd: S, channel: Channel<S>, signed: bool) -> i32x8<S> {
        let rows = if signed {
            &INTEL_SIGNED
        } else {
            &INTEL_UNSIGNED
        };
        let row = &rows[channel.ends.five & 1];
        let pairs = channel.pairs(simd, signed);
        let high = pairs.pairwise_dot_product(i16x16::load_array_ref(simd, &row.high.weights));
        if signed {
            high + dot(simd, pairs >> 8, &row.low)
        } else {
            (high << 8) + dot(simd, pairs, &row.low)
        }
    }

    /// The sixteen-bit values: unsigned, the mix over 256, `t`, widened
    /// to `t + (t >> 8)`.
    #[inline(always)]
    fn unsigned<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        let t = Self::sum(simd, channel, false) >> 8;
        t + (t >> 8)
    }

    /// Signed: the mix over 256, rounded down, `t`, and its magnitude
    /// widened to `|t| + (|t| >> 7) + (|t| >> 14)`.
    #[inline(always)]
    fn widened<S: Simd>(sum: i32x8<S>) -> i32x8<S> {
        let magnitude = (sum >> 8).abs();
        magnitude + (magnitude >> 7) + (magnitude >> 14)
    }
}

impl Palette for Intel {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // The widened value `v` of the mix `s` over 256 is `t + (t >> 8)`,
        // and `v * 255 / 65535` rounded is `(t + 128) >> 8`, which is `(s
        // + 32768) >> 16`, for every pair of endpoints: the tests hold
        // each. The greatest comes to 255.
        (Self::sum(simd, channel, false) + 32_768) >> 16
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Self::unsigned(simd, channel)
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        quotient(Self::unsigned(simd, channel), 65_535.0)
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // The widened value `v` of the mix `s` over 256, times 127 / 32767
        // and rounded away from zero, is `(s + 32768) >> 16`, the mix over
        // 65,536 rounded half up, for every pair of endpoints: the tests
        // hold each. The least and the greatest come to -127 and 127.
        (Self::sum(simd, channel, true) + 32_768) >> 16
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // The widened magnitude with the sign put back: the sum's, which
        // is the shifted sum's. Here the scalar part's endpoints mixed in
        // 32-bit lanes ran faster than the pairs at AVX-512 and SSE4.2.
        let sum = mix(simd, channel.ends, &INTEL_SIGNED_MIX);
        signed_as(sum, Self::widened(sum))
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        // A division rounds alike on either side of 0: the magnitude's
        // quotient, with the sum's sign bit. A sum that is negative widens
        // to a magnitude of 1 or more, so no quotient is -0.
        let sum = Self::sum(simd, channel, true);
        quotient(Self::widened(sum), 32_767.0)
            | (sum.bitcast::<u32x8<S>>() & u32x8::splat(simd, 0x8000_0000))
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        mix(simd, ends, &INTEL_ALPHA) >> 8
    }
}

/// [`Profile::Amd`]'s rows of BC3's alpha: weights of `k` in `m` of 64,
/// rounded, and the greatest as a sum of 64 parts.
const fn amd_alpha(seven: bool) -> Mix {
    let mut row = NO_MIX;
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let w = weight(k, m, 64);
                row.a[code] = 64 - w;
                row.b[code] = w;
            }
            Place::Least => {}
            Place::Most => row.c[code] = 16_320,
        }
        code += 1;
    }
    row
}

static AMD_ALPHA: [Mix; 2] = [amd_alpha(true), amd_alpha(false)];

/// [`Profile::Amd`]'s rows of its channels: weights of `k` in `m` of 64,
/// rounded, and the least and the greatest as sums of 64 parts, of 255, or
/// of 127 lifted by 256 as signed endpoints come (see [`Channel::pairs`]).
const fn amd(seven: bool, signed: bool) -> Dot {
    let mut row = NO_DOT;
    let (least, most) = if signed {
        (-8_128 * 256, 8_128 * 256)
    } else {
        (0, 16_320)
    };
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let w = weight(k, m, 64);
                row.weights[2 * code] = (64 - w) as i16;
                row.weights[2 * code + 1] = w as i16;
            }
            Place::Least => row.c[code] = least,
            Place::Most => row.c[code] = most,
        }
        code += 1;
    }
    row
}

static AMD_UNSIGNED: [Dot; 2] = [amd(true, false), amd(false, false)];
static AMD_SIGNED: [Dot; 2] = [amd(true, true), amd(false, true)];

/// What [`AMD_LOW`]'s sums are lifted by: each then lies in a bucket of
/// 256 of its own, the sixteen buckets below 4096.
const AMD_LIFT: i32 = 246;

/// For each bucket of 256 sums lifted by [`AMD_LIFT`], the low byte of the
/// one of [`AMD_LOW`] it holds, and its high byte, the bucket's number; a
/// bucket that holds none has a high byte no sum's is.
#[repr(C, align(16))]
struct Buckets {
    low: [u8; 16],
    high: [u8; 16],
}

static AMD_BUCKETS: Buckets = {
    let mut b = Buckets {
        low: [0; 16],
        high: [0x80; 16],
    };
    let mut n = 0;
    while n < AMD_LOW.len() {
        let lifted = AMD_LOW[n] + AMD_LIFT;
        let bucket = (lifted >> 8) as usize;
        assert!(bucket < 16 && b.high[bucket] == 0x80, "a bucket each");
        b.low[bucket] = lifted as u8;
        b.high[bucket] = bucket as u8;
        n += 1;
    }
    b
};

/// All ones in the lanes whose sums are among [`AMD_LOW`]'s, and zeros
/// elsewhere: each lane looks up the bucket its lifted sum lies in, and
/// compares the sum with the bucket's. A sum of 4096 and up, lifted, has a
/// high byte no bucket's is.
#[inline(always)]
fn amd_low<S: Simd>(simd: S, t: i32x8<S>) -> i32x8<S> {
    let lifted = t + AMD_LIFT;
    let at: u8x32<S> = ((lifted >> 8) & 15).bitcast();
    let low: i32x8<S> = u8x32::block_splat(u8x16::load_array_ref(simd, &AMD_BUCKETS.low))
        .swizzle_dyn_within_blocks(at)
        .bitcast();
    let high: i32x8<S> = u8x32::block_splat(u8x16::load_array_ref(simd, &AMD_BUCKETS.high))
        .swizzle_dyn_within_blocks(at)
        .bitcast();
    let sum = (low & 0xFF) | ((high & 0xFF) << 8);
    lifted
        .simd_eq(sum)
        .select(i32x8::splat(simd, -1), i32x8::splat(simd, 0))
}

/// The palette of [`Profile::Amd`]: sums of 64 parts of 255 (or 127),
/// each rounded from its fraction of 16,320 (or 8,128).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Amd;

impl Amd {
    /// The unsigned sums.
    #[inline(always)]
    fn unsigned<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        dot(
            simd,
            channel.pairs(simd, false),
            &AMD_UNSIGNED[channel.ends.five & 1],
        )
    }

    /// The signed sums, lifted by 256.
    #[inline(always)]
    fn signed<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        dot(
            simd,
            channel.pairs(simd, true),
            &AMD_SIGNED[channel.ends.five & 1],
        )
    }

    /// The signed sums `t`, lifted by 256, to eight bits.
    #[inline(always)]
    fn to_signed8<S: Simd>(t: i32x8<S>) -> i32x8<S> {
        // t * 127 / 8128 is t / 64, away from zero where halfway: of the
        // sum lifted by 256, over 16,384.
        signed_as(t, (t.abs() + 32 * 256) >> 14)
    }

    /// The signed sums `t`, lifted by 256, to sixteen bits.
    #[inline(always)]
    fn to_signed16<S: Simd>(t: i32x8<S>) -> i32x8<S> {
        // t * 32767 / 8128 is 4t + 255t / 8128, the second rounded away
        // from zero where halfway: of the magnitude `m`, `(255m + 4064) /
        // 8128` rounded down is `(32897m + 524352) >> 20` for every `m` to
        // 8128, which a test holds.
        let magnitude = t.abs() >> 8;
        signed_as(t, (magnitude << 2) + ((magnitude * 32_897 + 524_352) >> 20))
    }

    /// The signed sums `t`, lifted by 256, to floats: they and their
    /// denominator, lifted alike, are both below 2^24.
    #[inline(always)]
    fn to_signed32<S: Simd>(t: i32x8<S>) -> u32x8<S> {
        quotient(t, (8_128 * 256) as f32)
    }
}

impl Palette for Amd {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // t * 255 / 16320 is t / 64.
        (Self::unsigned(simd, channel) + 32) >> 6
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // t * 65535 / 16320 is t * 257 / 64.
        (Self::unsigned(simd, channel) * 257 + 32) >> 6
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        // The float below the quotient: its bits less one, or plus all
        // ones.
        let t = Self::unsigned(simd, channel);
        quotient(t, 16_320.0) + amd_low(simd, t).bitcast::<u32x8<S>>()
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Self::to_signed8(Self::signed(simd, channel))
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Self::to_signed16(Self::signed(simd, channel))
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        Self::to_signed32(Self::signed(simd, channel))
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        (mix(simd, ends, &AMD_ALPHA) + 32) >> 6
    }
}

/// The palette of [`Profile::Apple`]: [`Amd`]'s sums, whose floats are all
/// the quotients rounded, and whose signed endpoints are read as stored,
/// -128 too, with no value below -1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Apple;

impl Apple {
    /// The signed sums, lifted by 256: an endpoint of -128 can take one
    /// below -8,128, which is -1.
    #[inline(always)]
    fn signed<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        dot(
            simd,
            channel.stored_pairs(simd, true),
            &AMD_SIGNED[channel.ends.five & 1],
        )
        .max(i32x8::splat(simd, -8_128 * 256))
    }
}

impl Palette for Apple {
    #[inline(always)]
    fn ends(a: u8, b: u8, signed: bool) -> Ends {
        Ends::stored(a, b, signed)
    }

    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Amd::unsigned8(simd, channel)
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Amd::unsigned16(simd, channel)
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        quotient(Amd::unsigned(simd, channel), 16_320.0)
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Amd::to_signed8(Self::signed(simd, channel))
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Amd::to_signed16(Self::signed(simd, channel))
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        Amd::to_signed32(Self::signed(simd, channel))
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Amd::alpha(simd, ends)
    }
}

/// [`Profile::Nvidia`]'s rows. Unsigned (`kind` 0): the endpoints times
/// 257 and steps of 36 (48 for four between) a level of difference, as
/// weights of the endpoints. Signed (1): those steps as weights, and `x`
/// and `y` the weights of the endpoints widened. BC3's alpha (2): `x` and
/// `y` the weights of the endpoints, `a` how many times the difference a
/// value steps, and `b` the step.
const fn nvidia(seven: bool, kind: usize) -> Mix {
    let mut row = NO_MIX;
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let (from_b, times) = nvidia_steps(k, m);
                let step = nvidia_step(m);
                let (times, first, second) = if k == 0 {
                    (0, 1, 0)
                } else if k == m {
                    (0, 0, 1)
                } else if from_b {
                    (-times, 0, 1)
                } else {
                    (times, 1, 0)
                };
                match kind {
                    0 => {
                        row.a[code] = 257 * first - step * times;
                        row.b[code] = 257 * second + step * times;
                    }
                    1 => {
                        row.a[code] = -step * times;
                        row.b[code] = step * times;
                        row.x[code] = first;
                        row.y[code] = second;
                    }
                    _ => {
                        row.x[code] = first;
                        row.y[code] = second;
                        row.a[code] = times;
                        row.b[code] = step;
                    }
                }
            }
            Place::Least => {
                row.c[code] = match kind {
                    1 => -32_767,
                    _ => 0,
                };
            }
            Place::Most => {
                row.c[code] = match kind {
                    0 => 65_535,
                    1 => 32_767,
                    _ => 255,
                };
            }
        }
        code += 1;
    }
    row
}

/// [`Profile::Nvidia`]'s unsigned rows as weights of endpoints in pairs.
const fn nvidia_unsigned(seven: bool) -> Dot {
    let mix = nvidia(seven, 0);
    let mut row = NO_DOT;
    let mut code = 0;
    while code < 8 {
        row.weights[2 * code] = mix.a[code] as i16;
        row.weights[2 * code + 1] = mix.b[code] as i16;
        row.c[code] = mix.c[code];
        code += 1;
    }
    row
}

/// [`Profile::Nvidia`]'s signed rows. A value `D` times the difference of
/// the endpoints from the endpoint `e` it steps from, `e` widened to
/// `(|e| * 16513) >> 6` with its sign, is `(16513 e + 64 D (b - a)) >> 6`
/// rounded toward zero where `e` is negative, as the widening rounds `|e|`
/// down. The first row's weights are those of `a` and `b` in that sum,
/// and its constants the least and the greatest times 64; the second's
/// pick `e`. Both are of endpoints lifted by 256 (see [`Channel::pairs`]).
const fn nvidia_signed(seven: bool) -> [Dot; 2] {
    let mix = nvidia(seven, 1);
    let (mut value, mut from) = (NO_DOT, NO_DOT);
    let mut code = 0;
    while code < 8 {
        value.weights[2 * code] = (NVIDIA_WIDEN * mix.x[code] + 64 * mix.a[code]) as i16;
        value.weights[2 * code + 1] = (NVIDIA_WIDEN * mix.y[code] + 64 * mix.b[code]) as i16;
        value.c[code] = mix.c[code] * 64 * 256;
        from.weights[2 * code] = mix.x[code] as i16;
        from.weights[2 * code + 1] = mix.y[code] as i16;
        code += 1;
    }
    [value, from]
}

static NVIDIA_UNSIGNED: [Dot; 2] = [nvidia_unsigned(true), nvidia_unsigned(false)];
static NVIDIA_SIGNED: [[Dot; 2]; 2] = [nvidia_signed(true), nvidia_signed(false)];
static NVIDIA_ALPHA: [Mix; 2] = [nvidia(true, 2), nvidia(false, 2)];

/// The palette of [`Profile::Nvidia`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nvidia;

impl Nvidia {
    /// The unsigned values of sixteen bits.
    #[inline(always)]
    fn unsigned<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        dot(
            simd,
            channel.pairs(simd, false),
            &NVIDIA_UNSIGNED[channel.ends.five & 1],
        )
    }

    /// The signed values of sixteen bits, by [`nvidia_signed`]'s rows: the
    /// sum lifted by 256 over 16,384, rounded down, after a bias of 16,383
    /// where the endpoint stepped from is negative, which rounds toward
    /// zero there. The endpoint, lifted, is below 2^18 in magnitude: its
    /// bits shifted down by 18 are the bias. Any bias from 16,129 to 16,383
    /// does, the sum being a whole number of 256ths.
    #[inline(always)]
    fn signed<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        let [value, from] = &NVIDIA_SIGNED[channel.ends.five & 1];
        let pairs = channel.pairs(simd, true);
        let bias = dot(simd, pairs, from).bitcast::<u32x8<S>>() >> 18;
        (dot(simd, pairs, value) + bias.bitcast::<i32x8<S>>()) >> 14
    }
}

impl Palette for Nvidia {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // v * 255 / 65535 is v / 257, which no value has halfway.
        over257(Self::unsigned(simd, channel) + 128)
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Self::unsigned(simd, channel)
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        quotient(Self::unsigned(simd, channel), 65_535.0)
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        // v * 127 / 32767, rounded away from zero, is `(254v + 32768) >>
        // 16` for every pair of endpoints: the tests hold each.
        (Self::signed(simd, channel) * 254 + 32_768) >> 16
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, channel: Channel<S>) -> i32x8<S> {
        Self::signed(simd, channel)
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, channel: Channel<S>) -> u32x8<S> {
        quotient(Self::signed(simd, channel), 32_767.0)
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // An endpoint, and a step of `times` the difference `d`:
        // `(step * d + (d >> 3) + 128) >> 8`, which is 0 where `times` is.
        let row = &NVIDIA_ALPHA[ends.five & 1];
        let d = i32x8::splat(simd, ends.b - ends.a) * i32x8::load_array_ref(simd, &row.a);
        let step = (d * i32x8::load_array_ref(simd, &row.b) + (d >> 3) + 128) >> 8;
        i32x8::splat(simd, ends.a) * i32x8::load_array_ref(simd, &row.x)
            + i32x8::splat(simd, ends.b) * i32x8::load_array_ref(simd, &row.y)
            + i32x8::load_array_ref(simd, &row.c)
            + step
    }
}

/// Where each pixel's code lies in a channel's block: for its 16-bit lane,
/// the two bytes of the block it lies within, and the power of two that
/// lifts it from there to the lane's high byte.
#[repr(C, align(32))]
pub(crate) struct Spread {
    from: [u8; 32],
    lift: [u16; 16],
}

/// The pixels in their order: lane `n` holds pixel `n`.
const IN_ORDER: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// The pixels in the order BC5's floats are made in without a shuffle
/// across blocks of 16 bytes (see [`Pair32`]): the first two of each row
/// in the first eight lanes, the last two in the second eight.
const PAIRED: [usize; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];

/// A [`Spread`] for this module's own decodes (see [`codes_at_top`]), for
/// the channel whose block begins `at` bytes into a vector of sixteen,
/// lane `n` holding the code of the pixel `order[n]`: two bytes that hold
/// the code at their bit 1 to 8, never at bit 0, and the power of two that
/// lifts it from there to the lane's top three bits.
const fn top_spread(at: usize, order: &[usize; 16]) -> Spread {
    let mut s = Spread {
        from: [0; 32],
        lift: [0; 16],
    };
    let mut lane = 0;
    while lane < 16 {
        // The codes begin after the two endpoints, at bit 16. A code at a
        // byte's bit 0 is read from the byte before, at bit 8.
        let first = 16 + 3 * order[lane];
        let (mut byte, mut shift) = (first / 8, first % 8);
        if shift == 0 {
            byte -= 1;
            shift = 8;
        }
        s.from[2 * lane] = (at + byte) as u8;
        // A code that ends its block's last byte has no next to read.
        s.from[2 * lane + 1] = (at + if byte < 7 { byte + 1 } else { 7 }) as u8;
        s.lift[lane] = 1 << (13 - shift);
        lane += 1;
    }
    s
}

/// [`top_spread`]s with the pixels in their order, for a block at the
/// start of a vector of sixteen bytes and for one halfway: BC5's red and
/// green.
pub(crate) static TOP: [Spread; 2] = [top_spread(0, &IN_ORDER), top_spread(8, &IN_ORDER)];

/// [`TOP`] with the pixels in the order of [`PAIRED`].
static PAIRED_TOP: [Spread; 2] = [top_spread(0, &PAIRED), top_spread(8, &PAIRED)];

/// The sixteen codes of the channel `spread`, a [`top_spread`], finds in
/// `block`, a 16-bit lane each, 0 to 7: each lane's two bytes lifted to
/// put its code in the lane's top three bits, and shifted down. With no
/// lift of 256 or more by which a lane's bytes would be shifted out whole
/// (a code at bit 0 lifted to bit 8, to the lane's high byte), LLVM keeps
/// the multiplication one, where such a lift takes a high multiplication,
/// a blend for those lanes and two masks. It is the one extractor of
/// codes, BC3's alpha's too.
#[inline(always)]
pub(crate) fn codes_at_top<S: Simd>(simd: S, block: u8x16<S>, spread: &Spread) -> u16x16<S> {
    let pairs: u16x16<S> = u8x32::block_splat(block)
        .swizzle_dyn_within_blocks(u8x32::load_array_ref(simd, &spread.from))
        .bitcast();
    (pairs * u16x16::load_array_ref(simd, &spread.lift)) >> 13
}

/// Eight lanes' low 16 bits: sixteen bytes.
#[inline(always)]
fn words<S: Simd>(palette: i32x8<S>) -> u8x16<S> {
    let (low, high) = palette.split();
    low.narrow(high).bitcast()
}

/// Two palettes' eight lanes' low bytes, one palette's after the other's.
#[inline(always)]
pub(crate) fn low_bytes<S: Simd>(first: i32x8<S>, second: i32x8<S>) -> u8x16<S> {
    let (first, second) = (words(first), words(second));
    let first: u16x16<S> = first.combine(second).bitcast();
    let (first, second) = first.split();
    first.narrow(second)
}

/// The codes to bytes: sixteen of 0 to 7.
#[inline(always)]
fn code_bytes<S: Simd>(codes: u16x16<S>) -> u8x16<S> {
    let (low, high) = codes.split();
    low.narrow(high)
}

/// Each pixel's value at eight bits, from a palette of eight bytes at
/// the start of `palette`.
#[inline(always)]
pub(crate) fn look8<S: Simd>(palette: u8x16<S>, codes: u16x16<S>) -> u8x16<S> {
    palette.swizzle_dyn_within_blocks(code_bytes(codes))
}

/// Each pixel's value at eight bits for two channels: `palette` the first
/// channel's eight bytes then the second's.
#[inline(always)]
fn look8_two<S: Simd>(
    simd: S,
    palette: u8x16<S>,
    first: u16x16<S>,
    second: u16x16<S>,
) -> (u8x16<S>, u8x16<S>) {
    let at = code_bytes(first).combine(code_bytes(second) + u8x16::splat(simd, 8));
    u8x32::block_splat(palette)
        .swizzle_dyn_within_blocks(at)
        .split()
}

/// The two bytes of each pixel's 16-bit entry of a palette of eight.
#[inline(always)]
fn at16<S: Simd>(simd: S, codes: u16x16<S>) -> u8x32<S> {
    (codes * u16x16::splat(simd, 0x0202) + u16x16::splat(simd, 0x0100)).bitcast()
}

/// Each pixel's value from two palettes of eight 16-bit entries, by the
/// codes of each: sixteen lanes from `first` by `codes0`, then sixteen
/// from `second` by `codes1`.
#[inline(always)]
fn look16_two<S: Simd>(
    simd: S,
    first: u8x16<S>,
    second: u8x16<S>,
    codes0: u16x16<S>,
    codes1: u16x16<S>,
) -> u16x32<S> {
    let table = first.combine(first).combine(second.combine(second));
    let at = at16(simd, codes0).combine(at16(simd, codes1));
    table.swizzle_dyn_within_blocks(at).bitcast()
}

/// A palette of eight floats' bits as two tables of eight 16-bit entries,
/// each in every block of 16 bytes: the floats' low halves, then their
/// high halves. (Written as masks, shifts and a narrowing, which LLVM
/// lowers at AVX2 to one byte shuffle and two permutes of 64-bit lanes;
/// a table of bytes for the shuffle comes out longer.)
#[inline(always)]
fn halves<S: Simd>(simd: S, palette: u32x8<S>) -> (u8x32<S>, u8x32<S>) {
    let low = palette & u32x8::splat(simd, 0xFFFF);
    let high = palette >> 16;
    let halves: u8x32<S> = low.narrow(high).bitcast();
    let (low, high) = halves.split();
    (low.combine(low), high.combine(high))
}

/// The lanes of `first` and `second` in pairs within each block of 16
/// bytes: those of each block's first half, then of its second.
#[inline(always)]
fn unpack16<S: Simd>(first: u16x16<S>, second: u16x16<S>) -> (u32x8<S>, u32x8<S>) {
    let ((first0, first1), (second0, second1)) = (first.split(), second.split());
    (
        first0
            .zip_low(second0)
            .combine(first1.zip_low(second1))
            .bitcast(),
        first0
            .zip_high(second0)
            .combine(first1.zip_high(second1))
            .bitcast(),
    )
}

/// [`unpack16`] for 32-bit lanes.
#[inline(always)]
fn unpack32<S: Simd>(first: u32x8<S>, second: u32x8<S>) -> (u8x32<S>, u8x32<S>) {
    let ((first0, first1), (second0, second1)) = (first.split(), second.split());
    (
        first0
            .zip_low(second0)
            .combine(first1.zip_low(second1))
            .bitcast(),
        first0
            .zip_high(second0)
            .combine(first1.zip_high(second1))
            .bitcast(),
    )
}

/// Each pixel's float, from a palette of eight floats' bits, by codes in
/// 16-bit lanes: in each block of 16 bytes, the floats of the block's
/// first four codes, then of its last four. Each float's halves are
/// looked up apart, and paired within blocks of 16 bytes, so no shuffle
/// crosses them but the tables' making.
#[inline(always)]
fn look32<S: Simd>(simd: S, palette: u32x8<S>, codes: u16x16<S>) -> (u32x8<S>, u32x8<S>) {
    let (low, high) = halves(simd, palette);
    let at = at16(simd, codes);
    unpack16(
        low.swizzle_dyn_within_blocks(at).bitcast(),
        high.swizzle_dyn_within_blocks(at).bitcast(),
    )
}

/// Whether `simd` shuffles the bytes of 64 across all of them in one
/// instruction, as AVX-512's permutes of bytes do: where it does, a
/// block's floats are looked up whole, four rows at a time.
#[inline(always)]
fn across<S: Simd>(simd: S) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        return true;
    }
    let _ = simd;
    false
}

/// What looks up a block's floats whole, by bytes, from a table of 64: for
/// each byte of a row of pixels, the byte of the pixels' codes, times four
/// and in 16-bit lanes, that holds its pixel's code, and its place in its
/// float. One channel's four rows, then two channels' first two rows and
/// their last two.
#[repr(C, align(64))]
struct Across {
    one: [u8; 64],
    two: [[u8; 64]; 2],
    place: [u8; 64],
}

static ACROSS: Across = {
    let mut a = Across {
        one: [0; 64],
        two: [[0; 64]; 2],
        place: [0; 64],
    };
    let mut byte = 0;
    while byte < 64 {
        a.one[byte] = (2 * (byte / 4)) as u8;
        // Eight bytes a pixel, red's float then green's; green's codes are
        // the second 32 bytes.
        let (pixel, channel) = (byte / 8, byte / 4 % 2);
        a.two[0][byte] = (32 * channel + 2 * pixel) as u8;
        a.two[1][byte] = (32 * channel + 2 * (pixel + 8)) as u8;
        a.place[byte] = (byte % 4) as u8;
        byte += 1;
    }
    a
};

/// Each pixel's float, from a palette of eight floats' bits, by bytes
/// across 64 (see [`across`]): the block's four rows.
#[inline(always)]
fn look32_across<S: Simd>(simd: S, palette: u32x8<S>, codes: u16x16<S>) -> u8x64<S> {
    let table: u8x32<S> = palette.bitcast();
    let fours: u8x32<S> = (codes << 2).bitcast();
    let at = fours
        .combine(fours)
        .swizzle_dyn(u8x64::load_array_ref(simd, &ACROSS.one))
        | u8x64::load_array_ref(simd, &ACROSS.place);
    table.combine(table).swizzle_dyn(at)
}

/// Each pixel's pair of floats, red's and green's, from their palettes of
/// eight floats' bits, by bytes across 64 (see [`across`]): the block's
/// first two rows, then its last two.
#[inline(always)]
fn look32_two_across<S: Simd>(
    simd: S,
    red: u32x8<S>,
    green: u32x8<S>,
    red_codes: u16x16<S>,
    green_codes: u16x16<S>,
) -> (u8x64<S>, u8x64<S>) {
    let table = red
        .bitcast::<u8x32<S>>()
        .combine(green.bitcast::<u8x32<S>>());
    // Green's floats are the table's second 32 bytes.
    let fours: u8x32<S> = (red_codes << 2).bitcast();
    let fours_green: u8x32<S> = ((green_codes << 2) + 32).bitcast();
    let fours = fours.combine(fours_green);
    let place = u8x64::load_array_ref(simd, &ACROSS.place);
    let top = fours.swizzle_dyn(u8x64::load_array_ref(simd, &ACROSS.two[0])) | place;
    let bottom = fours.swizzle_dyn(u8x64::load_array_ref(simd, &ACROSS.two[1])) | place;
    (table.swizzle_dyn(top), table.swizzle_dyn(bottom))
}

/// What makes RGBA8 or BGRA8 rows from a block's values at eight bits:
/// for each byte of the four rows, the value it takes, and whether it
/// keeps it; the bytes it does not keep are 0, and alpha's then 255.
#[repr(C, align(64))]
struct Fill {
    at: [u8; 64],
    keep: [u8; 64],
}

/// A [`Fill`] for one channel's values, a byte a pixel (`two` false), or
/// for two channels' as pairs, eight pixels' to sixteen bytes; RGBA8, or
/// BGRA8 (`bgra`).
const fn fill(two: bool, bgra: bool) -> Fill {
    let mut f = Fill {
        at: [0; 64],
        keep: [0; 64],
    };
    let mut byte = 0;
    while byte < 64 {
        let (row, pixel, channel) = (byte / 16, byte / 4 % 4, byte % 4);
        // Red's place and green's: BGRA8 has red third.
        let red = if bgra { 2 } else { 0 };
        let at = if two {
            // Each sixteen bytes of pairs are two rows.
            let pair = 2 * (4 * (row % 2) + pixel);
            if channel == 1 {
                f.keep[byte] = 0xFF;
                pair + 1
            } else {
                if channel == red {
                    f.keep[byte] = 0xFF;
                }
                pair
            }
        } else {
            if channel == red {
                f.keep[byte] = 0xFF;
            }
            4 * row + pixel
        };
        f.at[byte] = at as u8;
        byte += 1;
    }
    f
}

/// Alpha's bytes of four rows of RGBA8 or BGRA8: 255, and 0 for the rest.
#[repr(C, align(64))]
struct Alpha([u8; 64]);

static ALPHA: Alpha = {
    let mut alpha = [0; 64];
    let mut byte = 3;
    while byte < 64 {
        alpha[byte] = 0xFF;
        byte += 4;
    }
    Alpha(alpha)
};

/// [`Fill`]s: one channel to RGBA8 and to BGRA8, then two channels.
static FILLS: [[Fill; 2]; 2] = [
    [fill(false, false), fill(false, true)],
    [fill(true, false), fill(true, true)],
];

/// The four rows of RGBA8 or BGRA8 pixels from `values`, as `fill` reads
/// them: each sixteen bytes of `values` for the row `fill` takes it to.
#[inline(always)]
fn rgba<S: Simd>(simd: S, values: u8x64<S>, fill: &Fill) -> [u8x16<S>; 4] {
    let rows = (values.swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &fill.at))
        & u8x64::load_array_ref(simd, &fill.keep))
        | u8x64::load_array_ref(simd, &ALPHA.0);
    let (top, bottom) = rows.split();
    let ((row0, row1), (row2, row3)) = (top.split(), bottom.split());
    [row0, row1, row2, row3]
}

/// A block's sixteen bytes as four rows of four.
#[inline(always)]
fn fours(all: &[u8; 16]) -> [[u8; 4]; 4] {
    let ([row0, row1, row2, row3], []) = all.as_chunks::<4>() else {
        unreachable!("sixteen bytes are four fours");
    };
    [*row0, *row1, *row2, *row3]
}

/// Thirty-two bytes as four rows of eight.
#[inline(always)]
fn eights(all: &[u8; 32]) -> [[u8; 8]; 4] {
    let ([row0, row1, row2, row3], []) = all.as_chunks::<8>() else {
        unreachable!("thirty-two bytes are four eights");
    };
    [*row0, *row1, *row2, *row3]
}

/// BC4 to R8: a byte a pixel, signed or not.
#[derive(Clone, Copy)]
struct Red8<P, const SIGNED: bool>(PhantomData<P>);

impl<P: Palette, const SIGNED: bool> Kernel<8, 4> for Red8<P, SIGNED> {
    type Parsed = Ends;
    type Row<S: Simd> = [u8; 4];

    #[inline(always)]
    fn parse(self, bytes: &[u8; 8]) -> Ends {
        P::ends(bytes[0], bytes[1], SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [[u8; 4]; 4] {
        let channel = Channel::one(simd, bytes, parsed);
        let palette = if SIGNED {
            P::signed8(simd, channel)
        } else {
            P::unsigned8(simd, channel)
        };
        let codes = channel.codes(simd, &TOP);
        let values = look8(low_bytes(palette, palette), codes);
        fours(values.as_array())
    }

    #[inline(always)]
    fn store<S: Simd>(row: [u8; 4], out: &mut [u8; 4]) {
        *out = row;
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &[u8; 4]) -> &[u8; 4] {
        row
    }
}

/// BC4 to R16: two bytes a pixel, signed or not.
#[derive(Clone, Copy)]
struct Red16<P, const SIGNED: bool>(PhantomData<P>);

impl<P: Palette, const SIGNED: bool> Kernel<8, 8> for Red16<P, SIGNED> {
    type Parsed = Ends;
    type Row<S: Simd> = [u8; 8];

    #[inline(always)]
    fn parse(self, bytes: &[u8; 8]) -> Ends {
        P::ends(bytes[0], bytes[1], SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [[u8; 8]; 4] {
        let channel = Channel::one(simd, bytes, parsed);
        let palette = words(if SIGNED {
            P::signed16(simd, channel)
        } else {
            P::unsigned16(simd, channel)
        });
        let codes = channel.codes(simd, &TOP);
        let values = u8x32::block_splat(palette).swizzle_dyn_within_blocks(at16(simd, codes));
        eights(values.as_array())
    }

    #[inline(always)]
    fn store<S: Simd>(row: [u8; 8], out: &mut [u8; 8]) {
        *out = row;
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &[u8; 8]) -> &[u8; 8] {
        row
    }
}

/// BC4 to R32f: a float a pixel, signed or not.
#[derive(Clone, Copy)]
struct Red32<P, const SIGNED: bool>(PhantomData<P>);

impl<P: Palette, const SIGNED: bool> Kernel<8, 16> for Red32<P, SIGNED> {
    type Parsed = Ends;
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 8]) -> Ends {
        P::ends(bytes[0], bytes[1], SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [u8x16<S>; 4] {
        let channel = Channel::one(simd, bytes, parsed);
        let palette = if SIGNED {
            P::signed32(simd, channel)
        } else {
            P::unsigned32(simd, channel)
        };
        let codes = channel.codes(simd, &TOP);
        if across(simd) {
            let (top, bottom) = look32_across(simd, palette, codes).split();
            let ((row0, row1), (row2, row3)) = (top.split(), bottom.split());
            return [row0, row1, row2, row3];
        }
        // Rows 0 and 2, then 1 and 3.
        let (even, odd) = look32(simd, palette, codes);
        let ((row0, row2), (row1, row3)) = (even.split(), odd.split());
        [
            row0.bitcast(),
            row1.bitcast(),
            row2.bitcast(),
            row3.bitcast(),
        ]
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x16<S>, out: &mut [u8; 16]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x16<S>) -> &[u8; 16] {
        row.as_array()
    }
}

/// BC4, unsigned, to RGBA8 or BGRA8: red, then 0, 0 and 255.
#[derive(Clone, Copy)]
struct RedRgba<P> {
    fill: &'static Fill,
    palette: PhantomData<P>,
}

impl<P: Palette> Kernel<8, 16> for RedRgba<P> {
    type Parsed = Ends;
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 8]) -> Ends {
        P::ends(bytes[0], bytes[1], false)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [u8x16<S>; 4] {
        let channel = Channel::one(simd, bytes, parsed);
        let palette = P::unsigned8(simd, channel);
        let codes = channel.codes(simd, &TOP);
        let values = look8(low_bytes(palette, palette), codes);
        rgba(simd, u8x64::block_splat(values), self.fill)
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x16<S>, out: &mut [u8; 16]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x16<S>) -> &[u8; 16] {
        row.as_array()
    }
}

/// A BC5 block's two channels, red's and green's, as the scalar part
/// reads them.
#[inline(always)]
fn ends_two<P: Palette>(bytes: &[u8; 16], signed: bool) -> [Ends; 2] {
    [
        P::ends(bytes[0], bytes[1], signed),
        P::ends(bytes[8], bytes[9], signed),
    ]
}

/// A BC5 block's channels, red and green, from its bytes and the scalar
/// part's [`Ends`]. Where a level shuffles bytes across 64 (see
/// [`across`]), one load of the sixteen bytes serves both; elsewhere each
/// channel's eight are loaded apart, to every 64-bit lane at once, so
/// that no shuffle across halves of a vector spreads them first.
#[inline(always)]
fn channels<S: Simd>(simd: S, bytes: &[u8; 16], [red, green]: [Ends; 2]) -> [Channel<S>; 2] {
    if across(simd) {
        let block = u8x16::load_array_ref(simd, bytes);
        return [
            Channel {
                ends: red,
                block,
                at: 0,
            },
            Channel {
                ends: green,
                block,
                at: 8,
            },
        ];
    }
    let ([first, second], []) = bytes.as_chunks::<8>() else {
        unreachable!("sixteen bytes are two eights");
    };
    [
        Channel::one(simd, first, red),
        Channel::one(simd, second, green),
    ]
}

/// The codes of `red` and `green`, as `spreads` spread them.
#[inline(always)]
fn codes_two<S: Simd>(
    simd: S,
    [red, green]: [Channel<S>; 2],
    spreads: &[Spread; 2],
) -> (u16x16<S>, u16x16<S>) {
    (red.codes(simd, spreads), green.codes(simd, spreads))
}

/// A BC5 block's values at eight bits, red's and green's, in pairs: eight
/// pixels' in each sixteen bytes.
#[inline(always)]
fn pairs8<P: Palette, S: Simd, const SIGNED: bool>(
    simd: S,
    bytes: &[u8; 16],
    parsed: [Ends; 2],
) -> (u8x16<S>, u8x16<S>) {
    let both = channels(simd, bytes, parsed);
    let (red_codes, green_codes) = codes_two(simd, both, &TOP);
    let [red, green] = both;
    let (red, green) = if SIGNED {
        (P::signed8(simd, red), P::signed8(simd, green))
    } else {
        (P::unsigned8(simd, red), P::unsigned8(simd, green))
    };
    let (red, green) = look8_two(simd, low_bytes(red, green), red_codes, green_codes);
    (red.zip_low(green), red.zip_high(green))
}

/// BC5 to RG8: two bytes a pixel, signed or not.
#[derive(Clone, Copy)]
struct Pair8<P, const SIGNED: bool>(PhantomData<P>);

impl<P: Palette, const SIGNED: bool> Kernel<16, 8> for Pair8<P, SIGNED> {
    type Parsed = [Ends; 2];
    type Row<S: Simd> = [u8; 8];

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> [Ends; 2] {
        ends_two::<P>(bytes, SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: [Ends; 2]) -> [[u8; 8]; 4] {
        let (top, bottom) = pairs8::<P, S, SIGNED>(simd, bytes, parsed);
        eights(top.combine(bottom).as_array())
    }

    #[inline(always)]
    fn store<S: Simd>(row: [u8; 8], out: &mut [u8; 8]) {
        *out = row;
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &[u8; 8]) -> &[u8; 8] {
        row
    }
}

/// BC5 to RG16: four bytes a pixel, signed or not.
#[derive(Clone, Copy)]
struct Pair16<P, const SIGNED: bool>(PhantomData<P>);

impl<P: Palette, const SIGNED: bool> Kernel<16, 16> for Pair16<P, SIGNED> {
    type Parsed = [Ends; 2];
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> [Ends; 2] {
        ends_two::<P>(bytes, SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: [Ends; 2]) -> [u8x16<S>; 4] {
        let both = channels(simd, bytes, parsed);
        let (red_codes, green_codes) = codes_two(simd, both, &TOP);
        let [red, green] = both;
        let (red, green) = if SIGNED {
            (P::signed16(simd, red), P::signed16(simd, green))
        } else {
            (P::unsigned16(simd, red), P::unsigned16(simd, green))
        };
        let both = look16_two(simd, words(red), words(green), red_codes, green_codes);
        let (red, green): (u16x16<S>, u16x16<S>) = both.split();
        let ((red0, red1), (green0, green1)) = (red.split(), green.split());
        [
            red0.zip_low(green0).bitcast(),
            red0.zip_high(green0).bitcast(),
            red1.zip_low(green1).bitcast(),
            red1.zip_high(green1).bitcast(),
        ]
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x16<S>, out: &mut [u8; 16]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x16<S>) -> &[u8; 16] {
        row.as_array()
    }
}

/// BC5 to RG32f: eight bytes a pixel, signed or not.
#[derive(Clone, Copy)]
struct Pair32<P, const SIGNED: bool>(PhantomData<P>);

impl<P: Palette, const SIGNED: bool> Kernel<16, 32> for Pair32<P, SIGNED> {
    type Parsed = [Ends; 2];
    type Row<S: Simd> = u8x32<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> [Ends; 2] {
        ends_two::<P>(bytes, SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: [Ends; 2]) -> [u8x32<S>; 4] {
        let both = channels(simd, bytes, parsed);
        let [red, green] = both;
        let (red, green) = if SIGNED {
            (P::signed32(simd, red), P::signed32(simd, green))
        } else {
            (P::unsigned32(simd, red), P::unsigned32(simd, green))
        };
        if across(simd) {
            let (red_codes, green_codes) = codes_two(simd, both, &TOP);
            let (top, bottom) = look32_two_across(simd, red, green, red_codes, green_codes);
            let ((row0, row1), (row2, row3)) = (top.split(), bottom.split());
            return [row0, row1, row2, row3];
        }
        // In the order of PAIRED, each block of 16 bytes of floats holds
        // the two pixels of two rows that the same half of each row's
        // pairs of floats holds: no shuffle crosses blocks.
        let (red_codes, green_codes) = codes_two(simd, both, &PAIRED_TOP);
        let (red_top, red_bottom) = look32(simd, red, red_codes);
        let (green_top, green_bottom) = look32(simd, green, green_codes);
        let (row0, row1) = unpack32(red_top, green_top);
        let (row2, row3) = unpack32(red_bottom, green_bottom);
        [row0, row1, row2, row3]
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x32<S>, out: &mut [u8; 32]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x32<S>) -> &[u8; 32] {
        row.as_array()
    }
}

/// BC5, unsigned, to RGBA8 or BGRA8: red, green, then 0 and 255.
#[derive(Clone, Copy)]
struct PairRgba<P> {
    fill: &'static Fill,
    palette: PhantomData<P>,
}

impl<P: Palette> Kernel<16, 16> for PairRgba<P> {
    type Parsed = [Ends; 2];
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> [Ends; 2] {
        ends_two::<P>(bytes, false)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: [Ends; 2]) -> [u8x16<S>; 4] {
        let (top, bottom) = pairs8::<P, S, false>(simd, bytes, parsed);
        rgba(
            simd,
            top.combine(top).combine(bottom.combine(bottom)),
            self.fill,
        )
    }

    #[inline(always)]
    fn store<S: Simd>(row: u8x16<S>, out: &mut [u8; 16]) {
        row.store_array(out);
    }

    #[inline(always)]
    fn bytes<S: Simd>(row: &u8x16<S>) -> &[u8; 16] {
        row.as_array()
    }
}

/// Decodes `blocks` of `format`, BC4 or BC5, rows of them from the top,
/// into the `width` by `height` pixels of `out`, whose rows are `stride`
/// bytes apart, as `pixels`, by `profile`'s palettes at `level`'s
/// instruction set. The caller has checked the sizes and the pair, and
/// that `level` has the shuffle of bytes the code is built on.
#[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
pub(crate) fn image(
    level: Level,
    profile: Profile,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
) {
    let at = (level, format, pixels, blocks, width, height, out, stride);
    let unsigned = matches!(format, Format::Bc4Unorm | Format::Bc5Unorm);
    if unsigned && !matches!(pixels, PixelFormat::R32f | PixelFormat::Rg32f) {
        match profile {
            Profile::Exact => narrow_by::<Exact>(at),
            Profile::Intel => narrow_by::<Intel>(at),
            // Apple's differ from AMD's only in floats and where signed.
            Profile::Amd | Profile::Apple => narrow_by::<Amd>(at),
            Profile::Nvidia => narrow_by::<Nvidia>(at),
        }
    } else {
        match profile {
            Profile::Exact => image_by::<Exact>(at),
            Profile::Intel => image_by::<Intel>(at),
            Profile::Amd => image_by::<Amd>(at),
            Profile::Nvidia => image_by::<Nvidia>(at),
            Profile::Apple => image_by::<Apple>(at),
        }
    }
}

/// An image to decode, and how: [`image`]'s arguments but the profile.
type Image<'a> = (
    Level,
    Format,
    PixelFormat,
    &'a [u8],
    usize,
    usize,
    &'a mut [u8],
    usize,
);

/// [`image`] by the palettes `P`, unsigned to eight or sixteen bits: apart
/// from the rest, so that two profiles whose palettes are alike there take
/// the same kernels, compiled once.
fn narrow_by<P: Palette>((level, format, pixels, blocks, width, height, out, stride): Image<'_>) {
    use Format::{Bc4Unorm, Bc5Unorm};
    use PixelFormat::{Bgra8, R8, R16, Rg8, Rg16, Rgba8};
    let fill = usize::from(pixels == Bgra8);
    match (format, pixels) {
        (Bc4Unorm, R8) => run(
            level,
            Red8::<P, false>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc4Unorm, R16) => run(
            level,
            Red16::<P, false>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc4Unorm, Rgba8 | Bgra8) => {
            let kernel = RedRgba::<P> {
                fill: &FILLS[0][fill],
                palette: PhantomData,
            };
            run(level, kernel, blocks, width, height, out, stride);
        }
        (Bc5Unorm, Rg8) => run(
            level,
            Pair8::<P, false>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc5Unorm, Rg16) => run(
            level,
            Pair16::<P, false>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc5Unorm, Rgba8 | Bgra8) => {
            let kernel = PairRgba::<P> {
                fill: &FILLS[1][fill],
                palette: PhantomData,
            };
            run(level, kernel, blocks, width, height, out, stride);
        }
        _ => unreachable!("{format:?} does not decode to {pixels:?}, and was refused"),
    }
}

/// [`image`] by the palettes `P`, to what [`narrow_by`] does not take:
/// signed, or to floats.
fn image_by<P: Palette>((level, format, pixels, blocks, width, height, out, stride): Image<'_>) {
    use Format::{Bc4Snorm, Bc4Unorm, Bc5Snorm, Bc5Unorm};
    use PixelFormat::{R8, R16, R32f, Rg8, Rg16, Rg32f};
    match (format, pixels) {
        (Bc4Snorm, R8) => run(
            level,
            Red8::<P, true>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc4Snorm, R16) => run(
            level,
            Red16::<P, true>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc4Unorm, R32f) => run(
            level,
            Red32::<P, false>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc4Snorm, R32f) => run(
            level,
            Red32::<P, true>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc5Snorm, Rg8) => run(
            level,
            Pair8::<P, true>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc5Snorm, Rg16) => run(
            level,
            Pair16::<P, true>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc5Unorm, Rg32f) => run(
            level,
            Pair32::<P, false>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        (Bc5Snorm, Rg32f) => run(
            level,
            Pair32::<P, true>(PhantomData),
            blocks,
            width,
            height,
            out,
            stride,
        ),
        _ => unreachable!("{format:?} does not decode to {pixels:?}, and was refused"),
    }
}
