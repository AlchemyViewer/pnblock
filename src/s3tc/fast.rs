//! The fast decoder of BC1, BC2 and BC3: a block's sixteen pixels in
//! vector code, through [`fearless_simd`], with no branch on what the
//! block holds.
//!
//! A colour block is decoded in three steps, each of which gives what
//! [the reference](super::reference) gives:
//!
//! 1. **The palette.** Its four colours are made in sixteen 16-bit lanes,
//!    a colour's four channels to four lanes, by the profile's arithmetic:
//!    a [`Colors`], which the kernels take as a type parameter. The
//!    scalar part, a block ahead, reads the endpoints and the block's shape
//!    (four colours, or three and black), which picks a row of the
//!    profile's weights; the lanes widen each endpoint's fields to eight
//!    bits, each lane its own channel's, by a multiplication that lifts
//!    the field to the top bits and the high half of another.
//! 2. **The codes.** Each pixel's two bits lie in the byte of its row. A
//!    shuffle brings that byte to each 16-bit lane of the pixel's four
//!    bytes, and a multiplication by a power of two lifts the code to the
//!    lane's high byte. The code times four, plus each byte's channel, is
//!    where the byte lies in the palette: the output's order of channels
//!    is no more than which channel each byte adds.
//! 3. **The lookup.** One byte shuffle picks every byte of the block's
//!    sixteen pixels from the palette's sixteen.
//!
//! Each profile's palette is a type of its own, but for Apple's, whose
//! hardware decodes these formats as AMD's does. [`Exact`], [`Intel`] and
//! [`Amd`] share one form, an affine sum of the endpoints rounded by the
//! high half of a product, whose weights each fills its tables with.
//! [`Nvidia`]'s takes red's and blue's colours between the ends from the
//! fields as stored, which the lanes keep beside the widened ones, and
//! green's from the widened endpoints' difference: each value is the high
//! byte of one sum of products, modulo 2^16.
//!
//! BC2's alphas are spread to the alpha bytes as the codes are, and
//! multiplied by 17 by a shift and an or. BC3's alpha is an RGTC channel,
//! decoded as [RGTC's fast decoder](crate::rgtc::fast) decodes one.
//!
//! The levels that run the reference instead are those without the shuffle
//! of bytes this decoder is built on
//! ([`shuffles`](crate::level::shuffles)): the scalar fallback and x86
//! below SSE4.2, where a byte of each shuffle at a time takes the vector
//! code 1.1 to 1.6 times the reference's time.

#[cfg(test)]
mod tests;

use core::marker::PhantomData;

use fearless_simd::prelude::*;
use fearless_simd::{Level, i16x16, u8x16, u8x64, u16x16, u16x32, u32x16};

use crate::decode::walk::{Kernel, block8, run};
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;
use crate::rgtc::fast::{self as channel, TOP, codes_at_top, look8, low_bytes};

/// A colour block's endpoints and shape, as the scalar part of a block's
/// decode reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends {
    /// The first endpoint as stored, in RGB565.
    pub(crate) color0: u16,
    /// The second.
    pub(crate) color1: u16,
    /// 0 for four colours; 1 for three and opaque black; 2 for three and
    /// transparent black.
    pub(crate) shape: usize,
}

impl Ends {
    /// The endpoints of the colour block `bytes`, of three colours where
    /// its first endpoint is not the greater and `three` allows, its black
    /// transparent where `transparent`.
    #[inline(always)]
    pub(crate) fn read(bytes: &[u8], three: bool, transparent: bool) -> Self {
        let color0 = u16::from_le_bytes([bytes[0], bytes[1]]);
        let color1 = u16::from_le_bytes([bytes[2], bytes[3]]);
        let shape = if !three || color0 > color1 {
            0
        } else {
            1 + usize::from(transparent)
        };
        Self {
            color0,
            color1,
            shape,
        }
    }
}

/// A profile's palette of a colour block, in sixteen 16-bit lanes, a
/// colour's red, green, blue and alpha to four, the colour of code 0
/// first: what [`palette::colors`](super::palette::colors) gives for the
/// profile, with the black of an opaque three-colour block's alpha 255,
/// each value in its lane's low byte. The fast kernels take one as a type
/// parameter, and each profile is compiled on its own.
pub(crate) trait Colors: Copy {
    fn colors<S: Simd>(simd: S, ends: Ends) -> u16x16<S>;
}

/// What widens an endpoint's fields in a palette's 16-bit lanes, a
/// colour's red, green, blue and alpha to four: the power of two that
/// lifts the lane's field to the lane's top bits, its bits there, and the
/// multiplier whose product's high half widens it to eight bits, by
/// repeating its top bits below it, as [`wide`](super::palette::wide)
/// does; and alpha's 255.
#[repr(C, align(32))]
struct Widen {
    lift: [u16; 16],
    mask: [u16; 16],
    by: [u16; 16],
    alpha: [u16; 16],
}

static WIDEN: Widen = {
    let mut w = Widen {
        lift: [0; 16],
        mask: [0; 16],
        by: [0; 16],
        alpha: [0; 16],
    };
    let mut lane = 0;
    while lane < 16 {
        // Five bits `f` at the top are `f << 11`, and `(f << 11) * 264`'s
        // high half is `f * 33 / 4`; six are `f << 10`, and 260 gives
        // `f * 65 / 16`.
        (w.lift[lane], w.mask[lane], w.by[lane], w.alpha[lane]) = match lane % 4 {
            0 => (1, 0xF800, 264, 0),
            1 => (1 << 5, 0xFC00, 260, 0),
            2 => (1 << 11, 0xF800, 264, 0),
            _ => (0, 0, 0, 255),
        };
        lane += 1;
    }
    w
};

/// Each lane's channel of the endpoint `color`: its field at the lane's top
/// bits, and the field widened to eight bits (alpha 255).
#[inline(always)]
fn widen<S: Simd>(simd: S, color: u16) -> (u16x16<S>, u16x16<S>) {
    let field = (u16x16::splat(simd, color) * u16x16::load_array_ref(simd, &WIDEN.lift))
        & u16x16::load_array_ref(simd, &WIDEN.mask);
    let wide = high_product(field, u16x16::load_array_ref(simd, &WIDEN.by))
        | u16x16::load_array_ref(simd, &WIDEN.alpha);
    (field, wide)
}

/// The high half of each lane of `x` times the same lane of `by`.
#[inline(always)]
fn high_product<S: Simd>(x: u16x16<S>, by: u16x16<S>) -> u16x16<S> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if x.simd.level().as_sse4_2().is_some() {
        return x86::high_product(x, by);
    }
    let (low, high) = x.widening_mul(by);
    (low >> 16).narrow(high >> 16)
}

/// The product's high halves by x86's own instruction. Each function is
/// for a token whose level has it: the caller has asked the token.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::{__m128i, __m256i, _mm_mulhi_epu16, _mm256_mulhi_epu16};
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{__m128i, __m256i, _mm_mulhi_epu16, _mm256_mulhi_epu16};

    use fearless_simd::prelude::*;
    use fearless_simd::{u16x8, u16x16};

    fearless_simd::kernel!(
        #[inline(always)]
        fn high_256(token: Avx2, x: __m256i, by: __m256i) -> __m256i {
            let _ = token;
            _mm256_mulhi_epu16(x, by)
        }
    );

    fearless_simd::kernel!(
        #[inline(always)]
        fn high_128(token: Sse4_2, x: __m128i, by: __m128i) -> __m128i {
            let _ = token;
            _mm_mulhi_epu16(x, by)
        }
    );

    /// [`high_product`](super::high_product), for a token that has SSE4.2.
    #[inline(always)]
    pub(super) fn high_product<S: Simd>(x: u16x16<S>, by: u16x16<S>) -> u16x16<S> {
        let simd = x.simd;
        if let Some(token) = simd.level().as_avx2() {
            return high_256(token, x.into(), by.into()).simd_into(simd);
        }
        let Some(token) = simd.level().as_sse4_2() else {
            unreachable!("the caller found SSE4.2");
        };
        let ((x0, x1), (by0, by1)) = (x.split(), by.split());
        let low: u16x8<S> = high_128(token, x0.into(), by0.into()).simd_into(simd);
        let high: u16x8<S> = high_128(token, x1.into(), by1.into()).simd_into(simd);
        low.combine(high)
    }
}

/// A palette's sixteen lanes as the high half of
/// `(a * first + b * second + c) * m` of each lane's channels of the two
/// endpoints, widened, for one profile and one shape of block: every sum
/// is below 2^16.
#[repr(C, align(32))]
struct Affine {
    a: [u16; 16],
    b: [u16; 16],
    c: [u16; 16],
    m: [u16; 16],
}

/// An [`Affine`] whose colours between the endpoints are
/// `((den - w) * first + w * second + den / 2) / den`, `den` a power of two
/// `2^shift` and `w` the weight of each, or (`shift` 0) the exact thirds
/// and midpoint, rounded halves up: for the shape `shape` of [`Ends`].
const fn affine(shape: usize, thirds: [u16; 2], half: u16, shift: u32) -> Affine {
    let mut f = Affine {
        a: [0; 16],
        b: [0; 16],
        c: [0; 16],
        m: [0; 16],
    };
    let mut lane = 0;
    while lane < 16 {
        let (code, alpha) = (lane / 4, lane % 4 == 3);
        // (weight of the first, of the second, the constant, the divisor
        // as a multiplier of 2^16). An endpoint itself is 256 times it,
        // over 256.
        let (a, b, c, m) = if shift == 0 {
            // Exact: the high half of `x * m` divides by 3 or 2 the sums
            // here, all below 2^15.
            match (code, shape) {
                (0, _) => (256, 0, 0, 256),
                (1, _) => (0, 256, 0, 256),
                (2, 0) => (2, 1, 1, 21_846),
                (3, 0) => (1, 2, 1, 21_846),
                (2, _) => (1, 1, 1, 1 << 15),
                _ => (0, 0, 0, 0),
            }
        } else {
            let (den, m) = (1 << shift, 1 << (16 - shift));
            match (code, shape) {
                (0, _) => (den, 0, den / 2, m),
                (1, _) => (0, den, den / 2, m),
                (2, 0) => (den - thirds[0], thirds[0], den / 2, m),
                (3, 0) => (den - thirds[1], thirds[1], den / 2, m),
                (2, _) => (den - half, half, den / 2, m),
                _ => (0, 0, 0, 0),
            }
        };
        f.a[lane] = a;
        f.b[lane] = b;
        f.c[lane] = c;
        f.m[lane] = m;
        if alpha && code == 3 && shape == 1 {
            // An opaque black: 255.
            f.c[lane] = 255 << 8;
            f.m[lane] = 256;
        }
        lane += 1;
    }
    f
}

/// A profile's [`Affine`]s for the three shapes of [`Ends`].
const fn shapes(thirds: [u16; 2], half: u16, shift: u32) -> [Affine; 3] {
    [
        affine(0, thirds, half, shift),
        affine(1, thirds, half, shift),
        affine(2, thirds, half, shift),
    ]
}

/// The palette `rows` gives for the block `ends`.
#[inline(always)]
fn affine_colors<S: Simd>(simd: S, ends: Ends, rows: &[Affine; 3]) -> u16x16<S> {
    let f = &rows[ends.shape % 3];
    let (_, first) = widen(simd, ends.color0);
    let (_, second) = widen(simd, ends.color1);
    let sum = first * u16x16::load_array_ref(simd, &f.a)
        + second * u16x16::load_array_ref(simd, &f.b)
        + u16x16::load_array_ref(simd, &f.c);
    high_product(sum, u16x16::load_array_ref(simd, &f.m))
}

static EXACT: [Affine; 3] = shapes([0, 0], 0, 0);

/// The palette of [`Profile::Exact`]: the endpoints widened, and the exact
/// thirds and midpoint between them, rounded halves up.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Exact;

impl Colors for Exact {
    #[inline(always)]
    fn colors<S: Simd>(simd: S, ends: Ends) -> u16x16<S> {
        affine_colors(simd, ends, &EXACT)
    }
}

static INTEL: [Affine; 3] = shapes([85, 171], 128, 8);

/// The palette of [`Profile::Intel`]: the endpoints widened, and mixed in
/// eight bits of fixed point, rounded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Intel;

impl Colors for Intel {
    #[inline(always)]
    fn colors<S: Simd>(simd: S, ends: Ends) -> u16x16<S> {
        affine_colors(simd, ends, &INTEL)
    }
}

static AMD: [Affine; 3] = shapes([21, 43], 32, 6);

/// The palette of [`Profile::Amd`]: the endpoints widened, and mixed in
/// six bits of fixed point, rounded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Amd;

impl Colors for Amd {
    #[inline(always)]
    fn colors<S: Simd>(simd: S, ends: Ends) -> u16x16<S> {
        affine_colors(simd, ends, &AMD)
    }
}

/// [`Profile::Nvidia`]'s palette's sixteen lanes, for one shape of block:
/// each lane's value is the high byte of
/// `w1 * first + w2 * second + w3 * stored0 + w4 * stored1 + q * quarter + w0`
/// of its channels of the endpoints, widened and as stored, and `quarter`,
/// a quarter of the widened endpoints' difference truncated toward zero,
/// all modulo 2^16.
///
/// The reference's values are `e + ((x + 128) >> 8)` for green between the
/// ends, `e` an endpoint widened and `x` its steps, and `((s * k) >> 3)` for
/// red and blue, `s` a sum of the stored fields: the same as the high bytes
/// of `256e + x + 128` and of `32sk`, which no wrapping of 16 bits changes.
#[repr(C, align(32))]
struct Nv {
    w1: [u16; 16],
    w2: [u16; 16],
    w3: [u16; 16],
    w4: [u16; 16],
    q: [u16; 16],
    w0: [u16; 16],
}

const fn nv(shape: usize) -> Nv {
    let mut f = Nv {
        w1: [0; 16],
        w2: [0; 16],
        w3: [0; 16],
        w4: [0; 16],
        q: [0; 16],
        w0: [0; 16],
    };
    let mut lane = 0;
    while lane < 16 {
        let (code, channel) = (lane / 4, lane % 4);
        let (green, alpha) = (channel == 1, channel == 3);
        match (code, shape) {
            (0, _) => f.w1[lane] = 256,
            (1, _) => f.w2[lane] = 256,
            (2 | 3, 0) => {
                let near = code == 2;
                if alpha {
                    f.w0[lane] = 255 << 8;
                } else if green {
                    // 80 256ths of the difference, and a quarter's 256th,
                    // from the near end toward the far one.
                    f.w1[lane] = if near { 256 - 80 } else { 80 };
                    f.w2[lane] = if near { 80 } else { 256 - 80 };
                    f.q[lane] = if near { 1 } else { u16::MAX };
                    f.w0[lane] = 128;
                } else {
                    // `((2 * near + far) * 22) >> 3`.
                    f.w3[lane] = if near { 2 * 22 * 32 } else { 22 * 32 };
                    f.w4[lane] = if near { 22 * 32 } else { 2 * 22 * 32 };
                }
            }
            (2, _) => {
                if alpha {
                    f.w0[lane] = 255 << 8;
                } else if green {
                    f.w1[lane] = 128;
                    f.w2[lane] = 128;
                    f.q[lane] = 1;
                    f.w0[lane] = 128;
                } else {
                    // `((first + second) * 33) >> 3`.
                    f.w3[lane] = 33 * 32;
                    f.w4[lane] = 33 * 32;
                }
            }
            _ => {
                // Black, opaque in the shape that has it so.
                if alpha && shape == 1 {
                    f.w0[lane] = 255 << 8;
                }
            }
        }
        lane += 1;
    }
    f
}

static NVIDIA: [Nv; 3] = [nv(0), nv(1), nv(2)];

/// The palette of [`Profile::Nvidia`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nvidia;

impl Colors for Nvidia {
    #[inline(always)]
    fn colors<S: Simd>(simd: S, ends: Ends) -> u16x16<S> {
        let f = &NVIDIA[ends.shape % 3];
        let (field0, first) = widen(simd, ends.color0);
        let (field1, second) = widen(simd, ends.color1);
        // Red's and blue's fields as stored; green's and alpha's lanes
        // weigh them by 0.
        let (stored0, stored1) = (field0 >> 11, field1 >> 11);
        // The quarter truncated toward zero: a negative difference's
        // remainder carried up first.
        let d: i16x16<S> = (second - first).bitcast();
        let quarter: u16x16<S> = ((d + ((d >> 15) & 3)) >> 2).bitcast();
        let sum = first * u16x16::load_array_ref(simd, &f.w1)
            + second * u16x16::load_array_ref(simd, &f.w2)
            + stored0 * u16x16::load_array_ref(simd, &f.w3)
            + stored1 * u16x16::load_array_ref(simd, &f.w4)
            + quarter * u16x16::load_array_ref(simd, &f.q)
            + u16x16::load_array_ref(simd, &f.w0);
        sum >> 8
    }
}

/// A palette's sixteen lanes to its sixteen bytes.
#[inline(always)]
fn palette_bytes<S: Simd>(palette: u16x16<S>) -> u8x16<S> {
    let (low, high) = palette.split();
    low.narrow(high)
}

/// Where each byte of a block's four rows of pixels lies in its palette:
/// for each 16-bit lane, two bytes of one pixel, the byte of the block
/// that holds the pixel's code, twice, the power of two that lifts the
/// code to the lane's high byte, and the two bytes' channels.
#[repr(C, align(64))]
struct Pick {
    from: [u8; 64],
    lift: [u16; 32],
    channels: [u16; 32],
}

/// A [`Pick`] for the colour block `at` bytes into a vector of sixteen,
/// to RGBA8, or BGRA8 (`bgra`).
const fn pick(at: usize, bgra: bool) -> Pick {
    let mut p = Pick {
        from: [0; 64],
        lift: [0; 32],
        channels: [0; 32],
    };
    let mut lane = 0;
    while lane < 32 {
        let (pixel, half) = (lane / 2, lane % 2);
        // The codes follow the endpoints, a byte a row.
        let byte = (at + 4 + pixel / 4) as u8;
        p.from[2 * lane] = byte;
        p.from[2 * lane + 1] = byte;
        p.lift[lane] = 1 << (8 - 2 * (pixel % 4));
        p.channels[lane] = (channel(2 * half, bgra) | channel(2 * half + 1, bgra) << 8) as u16;
        lane += 1;
    }
    p
}

/// The channel of the palette that byte `out` of a pixel takes: BGRA8
/// swaps red and blue.
const fn channel(out: usize, bgra: bool) -> usize {
    if bgra && out != 1 && out != 3 {
        2 - out
    } else {
        out
    }
}

/// [`Pick`]s for a colour block at the start of a vector of sixteen and
/// for one halfway (BC2's and BC3's), each to RGBA8 and to BGRA8.
static PICKS: [[Pick; 2]; 2] = [
    [pick(0, false), pick(0, true)],
    [pick(8, false), pick(8, true)],
];

/// The four rows of a block's pixels, RGBA8 or BGRA8 as `pick` orders
/// them, from its colour block in `block` and its palette's bytes.
#[inline(always)]
fn color_rows<S: Simd>(simd: S, block: u8x16<S>, pick: &Pick, palette: u8x16<S>) -> u8x64<S> {
    let pairs: u16x32<S> = u8x64::block_splat(block)
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &pick.from))
        .bitcast();
    let codes =
        ((pairs * u16x32::load_array_ref(simd, &pick.lift)) & u16x32::splat(simd, 0x0300)) >> 8;
    let at = codes * u16x32::splat(simd, 0x0404) + u16x32::load_array_ref(simd, &pick.channels);
    u8x64::block_splat(palette).swizzle_dyn_within_blocks(at.bitcast::<u8x64<S>>())
}

/// A row of bytes as sixteen-byte rows.
#[inline(always)]
fn split_rows<S: Simd>(rows: u8x64<S>) -> [u8x16<S>; 4] {
    let (top, bottom) = rows.split();
    let ((row0, row1), (row2, row3)) = (top.split(), bottom.split());
    [row0, row1, row2, row3]
}

/// What spreads BC2's sixteen alphas of four bits to the alpha bytes of
/// four rows of pixels: for each 16-bit lane, two bytes of one pixel, the
/// byte of the block that holds the pixel's alpha, twice, the power of
/// two that lifts it to the lane's top four bits, and those bits where the
/// lane holds the alpha byte.
#[repr(C, align(64))]
struct Explicit {
    from: [u8; 64],
    lift: [u16; 32],
    keep: [u16; 32],
}

static EXPLICIT: Explicit = {
    let mut e = Explicit {
        from: [0; 64],
        lift: [0; 32],
        keep: [0; 32],
    };
    let mut lane = 0;
    while lane < 32 {
        let pixel = lane / 2;
        e.from[2 * lane] = (pixel / 2) as u8;
        e.from[2 * lane + 1] = (pixel / 2) as u8;
        // The low four bits of the high copy rise by four; the high four
        // are there already.
        e.lift[lane] = if pixel % 2 == 0 { 16 } else { 1 };
        // Alpha is the fourth byte of each pixel, the high one of its
        // second lane, in either order.
        e.keep[lane] = if lane % 2 == 1 { 0xF000 } else { 0 };
        lane += 1;
    }
    e
};

/// Each pixel's alpha byte from BC2's alpha block, the first eight bytes
/// of `block`, at the alpha bytes of four rows of pixels, and zeros
/// elsewhere.
#[inline(always)]
fn explicit<S: Simd>(simd: S, block: u8x16<S>) -> u8x64<S> {
    let pairs: u16x32<S> = u8x64::block_splat(block)
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &EXPLICIT.from))
        .bitcast();
    let alpha = (pairs * u16x32::load_array_ref(simd, &EXPLICIT.lift))
        & u16x32::load_array_ref(simd, &EXPLICIT.keep);
    // Four bits times 17 is the four bits twice.
    (alpha | (alpha >> 4)).bitcast()
}

/// For the bytes of four rows of pixels: which pixel's alpha each alpha
/// byte takes, among sixteen in a row, and the bytes alpha holds.
#[repr(C, align(64))]
struct Alphas {
    at: [u8; 64],
    keep: [u8; 64],
}

static ALPHAS: Alphas = {
    let mut a = Alphas {
        at: [0; 64],
        keep: [0; 64],
    };
    let mut byte = 0;
    while byte < 64 {
        a.at[byte] = (byte / 4) as u8;
        if byte % 4 == 3 {
            a.keep[byte] = 0xFF;
        }
        byte += 1;
    }
    a
};

/// Each pixel's alpha byte from sixteen alphas in a row, at the alpha
/// bytes of four rows of pixels, and zeros elsewhere.
#[inline(always)]
fn spread_alpha<S: Simd>(simd: S, alpha: u8x16<S>) -> u8x64<S> {
    u8x64::block_splat(alpha).swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &ALPHAS.at))
        & u8x64::load_array_ref(simd, &ALPHAS.keep)
}

/// The rows `colors` with their alpha bytes in place of `alpha`'s.
#[inline(always)]
fn with_alpha<S: Simd>(simd: S, colors: u8x64<S>, alpha: u8x64<S>) -> u8x64<S> {
    let color = u32x16::splat(simd, 0x00FF_FFFF).bitcast::<u8x64<S>>();
    (colors & color) | alpha
}

/// BC1, with alpha or without, to RGBA8 or BGRA8.
#[derive(Clone, Copy)]
struct Bc1<C> {
    pick: &'static Pick,
    transparent: bool,
    colors: PhantomData<C>,
}

impl<C: Colors> Kernel<8, 16> for Bc1<C> {
    type Parsed = Ends;
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 8]) -> Ends {
        Ends::read(bytes, true, self.transparent)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [u8x16<S>; 4] {
        let palette = palette_bytes(C::colors(simd, parsed));
        split_rows(color_rows(simd, block8(simd, bytes), self.pick, palette))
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

/// BC2, to RGBA8 or BGRA8.
#[derive(Clone, Copy)]
struct Bc2<C> {
    pick: &'static Pick,
    colors: PhantomData<C>,
}

impl<C: Colors> Kernel<16, 16> for Bc2<C> {
    type Parsed = Ends;
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> Ends {
        Ends::read(&bytes[8..], false, false)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: Ends) -> [u8x16<S>; 4] {
        let block = u8x16::load_array_ref(simd, bytes);
        let palette = palette_bytes(C::colors(simd, parsed));
        let colors = color_rows(simd, block, self.pick, palette);
        split_rows(with_alpha(simd, colors, explicit(simd, block)))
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

/// BC3, to RGBA8 or BGRA8: colours by `C`, alpha by the channel's `A`.
#[derive(Clone, Copy)]
struct Bc3<C, A> {
    pick: &'static Pick,
    palettes: PhantomData<(C, A)>,
}

impl<C: Colors, A: channel::Palette> Kernel<16, 16> for Bc3<C, A> {
    type Parsed = (Ends, channel::Ends);
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> (Ends, channel::Ends) {
        (
            Ends::read(&bytes[8..], false, false),
            channel::Ends::read(bytes[0], bytes[1], false),
        )
    }

    #[inline(always)]
    fn rows<S: Simd>(
        self,
        simd: S,
        bytes: &[u8; 16],
        (parsed, alpha): (Ends, channel::Ends),
    ) -> [u8x16<S>; 4] {
        let block = u8x16::load_array_ref(simd, bytes);
        let palette = palette_bytes(C::colors(simd, parsed));
        let colors = color_rows(simd, block, self.pick, palette);
        let alpha = A::alpha(simd, alpha);
        let alpha = look8(low_bytes(alpha, alpha), codes_at_top(simd, block, &TOP[0]));
        split_rows(with_alpha(simd, colors, spread_alpha(simd, alpha)))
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

/// Decodes `blocks` of `format`, BC1 to BC3, rows of them from the top,
/// into the `width` by `height` pixels of `out`, whose rows are `stride`
/// bytes apart, as `pixels`, RGBA8 or BGRA8, by `profile`'s palettes at
/// `level`'s instruction set. The caller has checked the sizes and the
/// pair, and that `level` has the shuffle of bytes the code is built on.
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
    match profile {
        Profile::Exact => image_by::<Exact, channel::Exact>(at),
        Profile::Intel => image_by::<Intel, channel::Intel>(at),
        Profile::Amd | Profile::Apple => image_by::<Amd, channel::Amd>(at),
        Profile::Nvidia => image_by::<Nvidia, channel::Nvidia>(at),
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

/// [`image`] by the colours `C` and BC3's alpha by `A`.
fn image_by<C: Colors, A: channel::Palette>(
    (level, format, pixels, blocks, width, height, out, stride): Image<'_>,
) {
    let bgra = usize::from(pixels == PixelFormat::Bgra8);
    match format {
        Format::Bc1Rgb | Format::Bc1Rgba => {
            let kernel = Bc1::<C> {
                pick: &PICKS[0][bgra],
                transparent: format == Format::Bc1Rgba,
                colors: PhantomData,
            };
            run(level, kernel, blocks, width, height, out, stride);
        }
        Format::Bc2 => {
            let kernel = Bc2::<C> {
                pick: &PICKS[1][bgra],
                colors: PhantomData,
            };
            run(level, kernel, blocks, width, height, out, stride);
        }
        _ => {
            let kernel = Bc3::<C, A> {
                pick: &PICKS[1][bgra],
                palettes: PhantomData,
            };
            run(level, kernel, blocks, width, height, out, stride);
        }
    }
}
