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
//!    ahead, and picks a row of the profile's weights.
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
//! The palettes divide in floats where they divide at all. A numerator `n`
//! and a denominator `d` below 2^24 are exact as floats, and their
//! quotient, rounded to nearest, lies within one part in 2^24 of the true
//! one: within `1/d`, the quotient being below `2^24/d`, which is no more
//! than the true quotient's distance from any integer it is not. So the
//! float quotient truncated is the integer quotient. Every level divides
//! alike, so every level gives the same bytes. [`Exact`]'s values of eight
//! and sixteen bits multiply and add in floats instead, which every level
//! also does alike.
//!
//! Each profile's palettes are a type of their own: [`Exact`], [`Intel`],
//! [`Amd`] and [`Nvidia`], their weights in tables made from the chapter's
//! when the crate is compiled. AMD's floats are a unit in the last place
//! lower for thirteen sums. Lifted by a constant, each lies in a bucket of
//! 256 of its own, and a lane compares its sum with its bucket's.
//!
//! The levels that run the reference instead are BC7's: the scalar
//! fallback and x86 below SSE4.2.

#[cfg(test)]
mod tests;

use core::marker::PhantomData;

use fearless_simd::prelude::*;
use fearless_simd::{
    Level, dispatch, f32x8, i32x8, u8x16, u8x32, u8x64, u16x16, u16x32, u32x8, u64x2,
};

use super::palette::{AMD_LOW, Place, place, signed_end};
use crate::decode::walk::{self, Kernel};
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;

/// A channel's endpoints as a palette reads them, and its shape, as the
/// scalar part of a block's decode reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends {
    /// The first endpoint: 0 to 255, or -127 to 127 signed, with -128
    /// read as -127.
    pub(crate) a: i32,
    /// The second.
    pub(crate) b: i32,
    /// 0 where the first endpoint is the greater, six values lying
    /// between them; 1 where four do, then the least and the greatest.
    pub(crate) five: usize,
}

impl Ends {
    /// The endpoints of the channel whose block begins with `a` and `b`,
    /// signed or not.
    #[inline(always)]
    pub(crate) fn read(a: u8, b: u8, signed: bool) -> Self {
        let (a, b) = if signed {
            (signed_end(a), signed_end(b))
        } else {
            (i32::from(a), i32::from(b))
        };
        Self {
            a,
            b,
            five: usize::from(a <= b),
        }
    }
}

/// A profile's palettes of a channel, in eight 32-bit lanes, a code a
/// lane: each is what [`palette`](super::palette) gives for the profile,
/// in an output's precision. The fast kernels take one as a type
/// parameter, and each profile is compiled on its own.
pub(crate) trait Palette: Copy {
    /// Unsigned, to eight bits: 0 to 255.
    fn unsigned8<S: Simd>(simd: S, ends: Ends) -> i32x8<S>;
    /// Unsigned, to sixteen bits: 0 to 65,535.
    fn unsigned16<S: Simd>(simd: S, ends: Ends) -> i32x8<S>;
    /// Unsigned, to a float, as its bits.
    fn unsigned32<S: Simd>(simd: S, ends: Ends) -> u32x8<S>;
    /// Signed, to eight bits: -127 to 127.
    fn signed8<S: Simd>(simd: S, ends: Ends) -> i32x8<S>;
    /// Signed, to sixteen bits: -32,767 to 32,767.
    fn signed16<S: Simd>(simd: S, ends: Ends) -> i32x8<S>;
    /// Signed, to a float, as its bits.
    fn signed32<S: Simd>(simd: S, ends: Ends) -> u32x8<S>;
    /// BC3's alpha: 0 to 255.
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S>;
}

/// `n / d` rounded down, lane by lane, for `0 <= n < 2^24` and
/// `0 < d < 2^24`: in floats, as the module's documentation shows.
#[inline(always)]
fn div<S: Simd>(n: i32x8<S>, d: i32) -> i32x8<S> {
    let simd = n.simd;
    (n.to_float::<f32x8<S>>() / f32x8::splat(simd, d as f32)).to_int::<i32x8<S>>()
}

/// `n / d` rounded to nearest, as a float's bits.
#[inline(always)]
fn quotient<S: Simd>(n: i32x8<S>, d: i32) -> u32x8<S> {
    let simd = n.simd;
    (n.to_float::<f32x8<S>>() / f32x8::splat(simd, d as f32)).bitcast()
}

/// [`Profile::Exact`]'s weights for a shape of block: for each code, the
/// parts of `m` it takes of each endpoint, and a constant for the least
/// and the greatest, unsigned and signed.
#[repr(C, align(32))]
struct Weights {
    a: [i32; 8],
    b: [i32; 8],
    unsigned: [i32; 8],
    signed: [i32; 8],
    /// The parts: 7 or 5.
    m: i32,
}

const fn weights(seven: bool) -> Weights {
    let mut w = Weights {
        a: [0; 8],
        b: [0; 8],
        unsigned: [0; 8],
        signed: [0; 8],
        m: if seven { 7 } else { 5 },
    };
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                w.a[code] = m - k;
                w.b[code] = k;
            }
            Place::Least => w.signed[code] = -127 * w.m,
            Place::Most => {
                w.unsigned[code] = 255 * w.m;
                w.signed[code] = 127 * w.m;
            }
        }
        code += 1;
    }
    w
}

/// [`Weights`] for six values between the endpoints, then four.
static EXACT: [Weights; 2] = [weights(true), weights(false)];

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
    /// Each code's value in parts of `m` (of 255 or 127), and `m`.
    #[inline(always)]
    fn parts<S: Simd>(simd: S, ends: Ends, signed: bool) -> (i32x8<S>, i32) {
        let w = &EXACT[ends.five & 1];
        let constant = if signed { &w.signed } else { &w.unsigned };
        let parts = i32x8::splat(simd, ends.a) * i32x8::load_array_ref(simd, &w.a)
            + i32x8::splat(simd, ends.b) * i32x8::load_array_ref(simd, &w.b)
            + i32x8::load_array_ref(simd, constant);
        (parts, w.m)
    }

    /// Each code's value in `units`: `a * first + b * second + c`.
    #[inline(always)]
    fn units<S: Simd>(simd: S, ends: Ends, units: &Units) -> f32x8<S> {
        f32x8::splat(simd, ends.a as f32) * f32x8::load_array_ref(simd, &units.a)
            + f32x8::splat(simd, ends.b as f32) * f32x8::load_array_ref(simd, &units.b)
            + f32x8::load_array_ref(simd, &units.c)
    }
}

impl Palette for Exact {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let units = &EXACT_UNITS[ends.five & 1].unsigned8;
        Self::units(simd, ends, units).to_int::<i32x8<S>>()
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let units = &EXACT_UNITS[ends.five & 1].unsigned16;
        Self::units(simd, ends, units).to_int::<i32x8<S>>()
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        let (parts, m) = Self::parts(simd, ends, false);
        quotient(parts, 255 * m)
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // Lifted by 127 to be truncated as nearest, then lowered again.
        let units = &EXACT_UNITS[ends.five & 1].signed8;
        Self::units(simd, ends, units).to_int::<i32x8<S>>() - 127
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let row = &EXACT_UNITS[ends.five & 1];
        let high = Self::units(simd, ends, &row.signed16_high);
        let low = Self::units(simd, ends, &row.signed16_low);
        // The sum of high and low with half a unit, rounded down: low is
        // above 0 and below 1.
        let whole = high.floor();
        (whole + ((high - whole) + low).floor()).to_int::<i32x8<S>>()
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        let (parts, m) = Self::parts(simd, ends, true);
        quotient(parts, 127 * m)
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Self::unsigned8(simd, ends)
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

/// Sixteen-bit signed values to eight bits: `v * 127 / 32767` rounded to
/// nearest, away from zero, where no value lies halfway.
#[inline(always)]
fn signed8_of16<S: Simd>(value: i32x8<S>) -> i32x8<S> {
    signed_as(value, div(value.abs() * 127 + 16_383, 32_767))
}

/// [`Profile::Intel`]'s rows: weights of `k` in `m` of `one`, rounded,
/// with half of 256 to round the shift by 8 that follows, and the least
/// and the greatest as the sums that shift to them.
const fn intel(seven: bool, one: i32, least: i32, most: i32) -> Mix {
    let mut row = NO_MIX;
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let w = (2 * k * one + m) / (2 * m);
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

static INTEL_UNSIGNED: [Mix; 2] = [
    intel(true, 65_536, 0, 65_280 << 8),
    intel(false, 65_536, 0, 65_280 << 8),
];
static INTEL_SIGNED: [Mix; 2] = [
    intel(true, 65_536, -32_512 << 8, 32_512 << 8),
    intel(false, 65_536, -32_512 << 8, 32_512 << 8),
];
static INTEL_ALPHA: [Mix; 2] = [
    intel(true, 256, 0, 255 << 8),
    intel(false, 256, 0, 255 << 8),
];

/// The palette of [`Profile::Intel`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Intel;

impl Intel {
    /// The sixteen-bit values: unsigned, the mix over 256, `t`, widened
    /// to `t + (t >> 8)`.
    #[inline(always)]
    fn unsigned<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let t = mix(simd, ends, &INTEL_UNSIGNED) >> 8;
        t + (t >> 8)
    }

    /// Signed: the mix over 256, rounded down, `t`, its magnitude widened
    /// to `|t| + (|t| >> 7) + (|t| >> 14)`, and the sign put back.
    #[inline(always)]
    fn signed<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let t = mix(simd, ends, &INTEL_SIGNED) >> 8;
        let magnitude = t.abs();
        signed_as(t, magnitude + (magnitude >> 7) + (magnitude >> 14))
    }
}

impl Palette for Intel {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // v * 255 / 65535 is v / 257, which no value has halfway.
        div(Self::unsigned(simd, ends) + 128, 257)
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Self::unsigned(simd, ends)
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        quotient(Self::unsigned(simd, ends), 65_535)
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        signed8_of16(Self::signed(simd, ends))
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Self::signed(simd, ends)
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        quotient(Self::signed(simd, ends), 32_767)
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        mix(simd, ends, &INTEL_ALPHA) >> 8
    }
}

/// [`Profile::Amd`]'s rows: weights of `k` in `m` of 64, rounded, and the
/// least and the greatest as sums of 64 parts.
const fn amd(seven: bool, signed: bool) -> Mix {
    let mut row = NO_MIX;
    let (least, most) = if signed { (-8_128, 8_128) } else { (0, 16_320) };
    let mut code = 0;
    while code < 8 {
        match place(code, seven) {
            Place::Mix { k, m } => {
                let w = (2 * k * 64 + m) / (2 * m);
                row.a[code] = 64 - w;
                row.b[code] = w;
            }
            Place::Least => row.c[code] = least,
            Place::Most => row.c[code] = most,
        }
        code += 1;
    }
    row
}

static AMD_UNSIGNED: [Mix; 2] = [amd(true, false), amd(false, false)];
static AMD_SIGNED: [Mix; 2] = [amd(true, true), amd(false, true)];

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

impl Palette for Amd {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // t * 255 / 16320 is t / 64.
        (mix(simd, ends, &AMD_UNSIGNED) + 32) >> 6
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // t * 65535 / 16320 is t * 257 / 64.
        (mix(simd, ends, &AMD_UNSIGNED) * 257 + 32) >> 6
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        // The float below the quotient: its bits less one, or plus all
        // ones.
        let t = mix(simd, ends, &AMD_UNSIGNED);
        quotient(t, 16_320) + amd_low(simd, t).bitcast::<u32x8<S>>()
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // t * 127 / 8128 is t / 64, away from zero where halfway.
        let t = mix(simd, ends, &AMD_SIGNED);
        signed_as(t, (t.abs() + 32) >> 6)
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        // t * 32767 / 8128 is 4t + 255t / 8128, the second rounded away
        // from zero where halfway.
        let t = mix(simd, ends, &AMD_SIGNED);
        let magnitude = t.abs();
        signed_as(t, magnitude * 4 + div(magnitude * 255 + 4_064, 8_128))
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        quotient(mix(simd, ends, &AMD_SIGNED), 8_128)
    }

    #[inline(always)]
    fn alpha<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Self::unsigned8(simd, ends)
    }
}

/// [`Profile::Nvidia`]'s rows for `k` in `m`: from which endpoint a value
/// steps, and by how many times the difference.
const fn nvidia_steps(k: i32, m: i32) -> (bool, i32) {
    match (m, k) {
        (7, 1 | 2 | 4) | (5, 1 | 2) => (false, k),
        _ => (true, m - k),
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
                let step = if m == 7 { 36 } else { 48 };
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

static NVIDIA_UNSIGNED: [Mix; 2] = [nvidia(true, 0), nvidia(false, 0)];
static NVIDIA_SIGNED: [Mix; 2] = [nvidia(true, 1), nvidia(false, 1)];
static NVIDIA_ALPHA: [Mix; 2] = [nvidia(true, 2), nvidia(false, 2)];

/// The palette of [`Profile::Nvidia`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nvidia;

impl Nvidia {
    /// The sixteen-bit signed values: the endpoints widened to
    /// `(|x| * 16513) >> 6` with the sign put back, and steps from them.
    #[inline(always)]
    fn signed<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        let widen = |x: i32| x.signum() * ((x.abs() * 16_513) >> 6);
        let row = &NVIDIA_SIGNED[ends.five & 1];
        mix(simd, ends, &NVIDIA_SIGNED)
            + i32x8::splat(simd, widen(ends.a)) * i32x8::load_array_ref(simd, &row.x)
            + i32x8::splat(simd, widen(ends.b)) * i32x8::load_array_ref(simd, &row.y)
    }
}

impl Palette for Nvidia {
    #[inline(always)]
    fn unsigned8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        div(mix(simd, ends, &NVIDIA_UNSIGNED) + 128, 257)
    }

    #[inline(always)]
    fn unsigned16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        mix(simd, ends, &NVIDIA_UNSIGNED)
    }

    #[inline(always)]
    fn unsigned32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        quotient(mix(simd, ends, &NVIDIA_UNSIGNED), 65_535)
    }

    #[inline(always)]
    fn signed8<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        signed8_of16(Self::signed(simd, ends))
    }

    #[inline(always)]
    fn signed16<S: Simd>(simd: S, ends: Ends) -> i32x8<S> {
        Self::signed(simd, ends)
    }

    #[inline(always)]
    fn signed32<S: Simd>(simd: S, ends: Ends) -> u32x8<S> {
        quotient(Self::signed(simd, ends), 32_767)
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

/// A [`Spread`] for the channel whose block begins `at` bytes into a
/// vector of sixteen.
const fn spread(at: usize) -> Spread {
    let mut s = Spread {
        from: [0; 32],
        lift: [0; 16],
    };
    let mut pixel = 0;
    while pixel < 16 {
        // The codes begin after the two endpoints, at bit 16.
        let first = 16 + 3 * pixel;
        let (byte, shift) = (first / 8, first % 8);
        s.from[2 * pixel] = (at + byte) as u8;
        // A code that ends its block's last byte has no next to read.
        s.from[2 * pixel + 1] = (at + if byte < 7 { byte + 1 } else { 7 }) as u8;
        s.lift[pixel] = 1 << (8 - shift);
        pixel += 1;
    }
    s
}

/// [`Spread`]s for a block at the start of a vector of sixteen bytes and
/// for one halfway: BC5's red and green.
pub(crate) static SPREADS: [Spread; 2] = [spread(0), spread(8)];

/// The sixteen codes of the channel `spread` finds in `block`, a 16-bit
/// lane each, 0 to 7.
#[inline(always)]
pub(crate) fn codes<S: Simd>(simd: S, block: u8x16<S>, spread: &Spread) -> u16x16<S> {
    let pairs: u16x16<S> = u8x32::block_splat(block)
        .swizzle_dyn_within_blocks(u8x32::load_array_ref(simd, &spread.from))
        .bitcast();
    ((pairs * u16x16::load_array_ref(simd, &spread.lift)) & u16x16::splat(simd, 0x0700)) >> 8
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
static TOP: [Spread; 2] = [top_spread(0, &IN_ORDER), top_spread(8, &IN_ORDER)];

/// [`TOP`] with the pixels in the order of [`PAIRED`].
static PAIRED_TOP: [Spread; 2] = [top_spread(0, &PAIRED), top_spread(8, &PAIRED)];

/// The sixteen codes of the channel `spread`, a [`top_spread`], finds in
/// `block`, a 16-bit lane each, 0 to 7: each lane's two bytes lifted to
/// put its code in the lane's top three bits, and shifted down. With no
/// lift of 256 or more by which a lane's bytes would be shifted out whole
/// (a code at bit 0 lifted to bit 8, as [`codes`] has it), LLVM keeps the
/// multiplication one, where [`codes`] takes a high multiplication, a
/// blend for those lanes and two masks.
#[inline(always)]
fn codes_at_top<S: Simd>(simd: S, block: u8x16<S>, spread: &Spread) -> u16x16<S> {
    let pairs: u16x16<S> = u8x32::block_splat(block)
        .swizzle_dyn_within_blocks(u8x32::load_array_ref(simd, &spread.from))
        .bitcast();
    (pairs * u16x16::load_array_ref(simd, &spread.lift)) >> 13
}

/// A block of eight bytes in the low half of a vector of sixteen, and
/// again in the high half.
#[inline(always)]
pub(crate) fn block8<S: Simd>(simd: S, bytes: &[u8; 8]) -> u8x16<S> {
    u64x2::splat(simd, u64::from_le_bytes(*bytes)).bitcast()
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
        Ends::read(bytes[0], bytes[1], SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [[u8; 4]; 4] {
        let palette = if SIGNED {
            P::signed8(simd, parsed)
        } else {
            P::unsigned8(simd, parsed)
        };
        let codes = codes_at_top(simd, block8(simd, bytes), &TOP[0]);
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
        Ends::read(bytes[0], bytes[1], SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [[u8; 8]; 4] {
        let palette = words(if SIGNED {
            P::signed16(simd, parsed)
        } else {
            P::unsigned16(simd, parsed)
        });
        let codes = codes_at_top(simd, block8(simd, bytes), &TOP[0]);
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
        Ends::read(bytes[0], bytes[1], SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [u8x16<S>; 4] {
        let palette = if SIGNED {
            P::signed32(simd, parsed)
        } else {
            P::unsigned32(simd, parsed)
        };
        let codes = codes_at_top(simd, block8(simd, bytes), &TOP[0]);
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
        Ends::read(bytes[0], bytes[1], false)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [u8x16<S>; 4] {
        let palette = P::unsigned8(simd, parsed);
        let codes = codes_at_top(simd, block8(simd, bytes), &TOP[0]);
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
fn ends_two(bytes: &[u8; 16], signed: bool) -> [Ends; 2] {
    [
        Ends::read(bytes[0], bytes[1], signed),
        Ends::read(bytes[8], bytes[9], signed),
    ]
}

/// A BC5 block's codes, red's and green's, as `spreads` spread them.
/// Where a level shuffles bytes across 64 (see [`across`]), one load of
/// the sixteen bytes serves both channels; elsewhere each channel's eight
/// are loaded apart, to every 64-bit lane at once, so that no shuffle
/// across halves of a vector spreads them first.
#[inline(always)]
fn codes_two<S: Simd>(simd: S, bytes: &[u8; 16], spreads: &[Spread; 2]) -> (u16x16<S>, u16x16<S>) {
    if across(simd) {
        let block = u8x16::load_array_ref(simd, bytes);
        return (
            codes_at_top(simd, block, &spreads[0]),
            codes_at_top(simd, block, &spreads[1]),
        );
    }
    let ([red, green], []) = bytes.as_chunks::<8>() else {
        unreachable!("sixteen bytes are two eights");
    };
    (
        codes_at_top(simd, block8(simd, red), &spreads[0]),
        codes_at_top(simd, block8(simd, green), &spreads[0]),
    )
}

/// A BC5 block's values at eight bits, red's and green's, in pairs: eight
/// pixels' in each sixteen bytes.
#[inline(always)]
fn pairs8<P: Palette, S: Simd, const SIGNED: bool>(
    simd: S,
    bytes: &[u8; 16],
    [red, green]: [Ends; 2],
) -> (u8x16<S>, u8x16<S>) {
    let (red, green) = if SIGNED {
        (P::signed8(simd, red), P::signed8(simd, green))
    } else {
        (P::unsigned8(simd, red), P::unsigned8(simd, green))
    };
    let (red_codes, green_codes) = codes_two(simd, bytes, &TOP);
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
        ends_two(bytes, SIGNED)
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
        ends_two(bytes, SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], [red, green]: [Ends; 2]) -> [u8x16<S>; 4] {
        let (red, green) = if SIGNED {
            (P::signed16(simd, red), P::signed16(simd, green))
        } else {
            (P::unsigned16(simd, red), P::unsigned16(simd, green))
        };
        let (red_codes, green_codes) = codes_two(simd, bytes, &TOP);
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
        ends_two(bytes, SIGNED)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], [red, green]: [Ends; 2]) -> [u8x32<S>; 4] {
        let (red, green) = if SIGNED {
            (P::signed32(simd, red), P::signed32(simd, green))
        } else {
            (P::unsigned32(simd, red), P::unsigned32(simd, green))
        };
        if across(simd) {
            let (red_codes, green_codes) = codes_two(simd, bytes, &TOP);
            let (top, bottom) = look32_two_across(simd, red, green, red_codes, green_codes);
            let ((row0, row1), (row2, row3)) = (top.split(), bottom.split());
            return [row0, row1, row2, row3];
        }
        // In the order of PAIRED, each block of 16 bytes of floats holds
        // the two pixels of two rows that the same half of each row's
        // pairs of floats holds: no shuffle crosses blocks.
        let (red_codes, green_codes) = codes_two(simd, bytes, &PAIRED_TOP);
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
        ends_two(bytes, false)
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

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows are `stride` bytes apart, with
/// `kernel` at `level`'s instruction set: each kernel is dispatched on its
/// own, so that an unoptimised build's frame holds one kernel's values.
pub(crate) fn run<K: Kernel<BLOCK, ROW>, const BLOCK: usize, const ROW: usize>(
    level: Level,
    kernel: K,
    blocks: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
) {
    let (blocks, _) = blocks.as_chunks::<BLOCK>();
    dispatch!(level, simd => walk::image(simd, kernel, blocks, width, height, out, stride));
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
    match profile {
        Profile::Exact => {
            image_by::<Exact>(level, format, pixels, blocks, width, height, out, stride);
        }
        Profile::Intel => {
            image_by::<Intel>(level, format, pixels, blocks, width, height, out, stride);
        }
        Profile::Amd => image_by::<Amd>(level, format, pixels, blocks, width, height, out, stride),
        Profile::Nvidia => {
            image_by::<Nvidia>(level, format, pixels, blocks, width, height, out, stride);
        }
    }
}

/// [`image`] by the palettes `P`.
#[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
fn image_by<P: Palette>(
    level: Level,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
) {
    use Format::{Bc4Snorm, Bc4Unorm, Bc5Snorm, Bc5Unorm};
    use PixelFormat::{Bgra8, R8, R16, R32f, Rg8, Rg16, Rg32f, Rgba8};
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
        (Bc4Snorm, R8) => run(
            level,
            Red8::<P, true>(PhantomData),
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
        (Bc5Snorm, Rg8) => run(
            level,
            Pair8::<P, true>(PhantomData),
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
