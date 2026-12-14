//! The fast decoder of BC1, BC2 and BC3: a block's sixteen pixels in
//! vector code, through [`fearless_simd`], with no branch on what the
//! block holds.
//!
//! A colour block is decoded in three steps, each of which gives what
//! [the reference](super::reference) gives:
//!
//! 1. **The palette.** Its four colours are made in sixteen 32-bit lanes,
//!    a colour's four channels to four lanes, by the profile's arithmetic:
//!    a [`Colours`], which the kernels take as a type parameter. The
//!    scalar part, a block ahead, widens the endpoints to eight bits a
//!    channel and reads the block's shape (four colours, or three and
//!    black), which picks a row of the profile's weights.
//! 2. **The codes.** Each pixel's two bits lie in the byte of its row. A
//!    shuffle brings that byte to each 16-bit lane of the pixel's four
//!    bytes, and a multiplication by a power of two lifts the code to the
//!    lane's high byte. The code times four, plus each byte's channel, is
//!    where the byte lies in the palette: the output's order of channels
//!    is no more than which channel each byte adds.
//! 3. **The lookup.** One byte shuffle picks every byte of the block's
//!    sixteen pixels from the palette's sixteen.
//!
//! Each profile's palette is a type of its own. [`Exact`], [`Intel`] and
//! [`Amd`] share one form, an affine sum of the endpoints rounded by a
//! multiplication and a shift, whose weights each fills its tables with.
//! [`Nvidia`]'s takes red's and blue's colours between the ends from the
//! fields as stored, which the scalar part keeps beside the widened ones,
//! and green's from the widened endpoints' difference.
//!
//! BC2's alphas are spread to the alpha bytes as the codes are, and
//! multiplied by 17 by a shift and an or. BC3's alpha is an RGTC channel,
//! decoded as [RGTC's fast decoder](crate::rgtc::fast) decodes one.
//!
//! The levels that run the reference instead are BC7's: the scalar
//! fallback and x86 below SSE4.2.

#[cfg(test)]
mod tests;

use core::marker::PhantomData;

use fearless_simd::prelude::*;
use fearless_simd::{Level, i32x16, u8x16, u8x64, u16x16, u16x32, u32x16, u64x2};

use super::palette::{fields, wide};
use crate::decode::walk::Kernel;
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;
use crate::rgtc::fast::{self as channel, SPREADS, block8, codes, look8, low_bytes, run};

/// A colour block's endpoints and shape, as the scalar part of a block's
/// decode reads them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ends {
    /// Both endpoints widened to eight bits a channel, red, green, blue,
    /// and an alpha of 255: the first endpoint's in the low 32 bits.
    pub(crate) wide: u64,
    /// Both endpoints' fields as they are stored, a byte each: red, green,
    /// blue, and 0.
    pub(crate) stored: u64,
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
        let pack = |[r, g, b, a]: [u32; 4]| u64::from(r | g << 8 | b << 16 | a << 24);
        let [r0, g0, b0] = fields(color0);
        let [r1, g1, b1] = fields(color1);
        Self {
            wide: pack(wide(color0)) | pack(wide(color1)) << 32,
            stored: pack([r0, g0, b0, 0]) | pack([r1, g1, b1, 0]) << 32,
            shape,
        }
    }
}

/// A profile's palette of a colour block, in sixteen 32-bit lanes, a
/// colour's red, green, blue and alpha to four, the colour of code 0
/// first: what [`palette::colours`](super::palette::colours) gives for the
/// profile, with the black of an opaque three-colour block's alpha 255.
/// The fast kernels take one as a type parameter, and each profile is
/// compiled on its own.
pub(crate) trait Colours: Copy {
    fn colours<S: Simd>(simd: S, ends: Ends) -> i32x16<S>;
}

/// For each 32-bit lane of a palette, the byte of [`Ends::wide`] or
/// [`Ends::stored`] that holds its channel of the first endpoint, and of
/// the second.
#[repr(C, align(64))]
struct Lanes([u8; 64]);

const fn lanes(second: bool) -> Lanes {
    let mut at = [0; 64];
    let mut byte = 0;
    while byte < 64 {
        let channel = byte / 4 % 4;
        at[byte] = (channel + if second { 4 } else { 0 }) as u8;
        byte += 1;
    }
    Lanes(at)
}

static FIRST: Lanes = lanes(false);
static SECOND: Lanes = lanes(true);

/// Each lane's channel of the first endpoint and of the second, from two
/// endpoints' bytes, `both`: 0 to 255.
#[inline(always)]
fn endpoints<S: Simd>(simd: S, both: u64) -> (i32x16<S>, i32x16<S>) {
    let bytes = u8x64::block_splat(u64x2::splat(simd, both).bitcast::<u8x16<S>>());
    let low = u32x16::splat(simd, 0xFF);
    let first: u32x16<S> = bytes
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &FIRST.0))
        .bitcast();
    let second: u32x16<S> = bytes
        .swizzle_dyn_within_blocks(u8x64::load_array_ref(simd, &SECOND.0))
        .bitcast();
    ((first & low).bitcast(), (second & low).bitcast())
}

/// A palette's sixteen lanes as `((a * first + b * second + c) * m) >> 16`
/// of each lane's channels of the two endpoints, for one profile and one
/// shape of block.
#[repr(C, align(64))]
struct Affine {
    a: [i32; 16],
    b: [i32; 16],
    c: [i32; 16],
    m: [i32; 16],
}

/// An [`Affine`] whose colours between the endpoints are
/// `((den - w) * first + w * second + den / 2) / den`, `den` a power of two
/// `2^shift` and `w` the weight of each, or (`shift` 0) the exact thirds
/// and midpoint, rounded halves up: for the shape `shape` of [`Ends`].
const fn affine(shape: usize, thirds: [i32; 2], half: i32, shift: u32) -> Affine {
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
        // as a multiplier of 2^16).
        let (a, b, c, m) = if shift == 0 {
            // Exact: `(x * m) >> 16` divides by 1, 3 or 2 for the sums
            // here, all below 2^15.
            match (code, shape) {
                (0, _) => (1, 0, 0, 1 << 16),
                (1, _) => (0, 1, 0, 1 << 16),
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
            // An opaque black.
            f.c[lane] = 255;
            f.m[lane] = 1 << 16;
        }
        lane += 1;
    }
    f
}

/// A profile's [`Affine`]s for the three shapes of [`Ends`].
const fn shapes(thirds: [i32; 2], half: i32, shift: u32) -> [Affine; 3] {
    [
        affine(0, thirds, half, shift),
        affine(1, thirds, half, shift),
        affine(2, thirds, half, shift),
    ]
}

/// The palette `rows` gives for the block `ends`.
#[inline(always)]
fn affine_colours<S: Simd>(simd: S, ends: Ends, rows: &[Affine; 3]) -> i32x16<S> {
    let f = &rows[ends.shape % 3];
    let (first, second) = endpoints(simd, ends.wide);
    let sum = first * i32x16::load_array_ref(simd, &f.a)
        + second * i32x16::load_array_ref(simd, &f.b)
        + i32x16::load_array_ref(simd, &f.c);
    (sum * i32x16::load_array_ref(simd, &f.m)) >> 16
}

static EXACT: [Affine; 3] = shapes([0, 0], 0, 0);

/// The palette of [`Profile::Exact`]: the endpoints widened, and the exact
/// thirds and midpoint between them, rounded halves up.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Exact;

impl Colours for Exact {
    #[inline(always)]
    fn colours<S: Simd>(simd: S, ends: Ends) -> i32x16<S> {
        affine_colours(simd, ends, &EXACT)
    }
}

static INTEL: [Affine; 3] = shapes([85, 171], 128, 8);

/// The palette of [`Profile::Intel`]: the endpoints widened, and mixed in
/// eight bits of fixed point, rounded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Intel;

impl Colours for Intel {
    #[inline(always)]
    fn colours<S: Simd>(simd: S, ends: Ends) -> i32x16<S> {
        affine_colours(simd, ends, &INTEL)
    }
}

static AMD: [Affine; 3] = shapes([21, 43], 32, 6);

/// The palette of [`Profile::Amd`]: the endpoints widened, and mixed in
/// six bits of fixed point, rounded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Amd;

impl Colours for Amd {
    #[inline(always)]
    fn colours<S: Simd>(simd: S, ends: Ends) -> i32x16<S> {
        affine_colours(simd, ends, &AMD)
    }
}

/// [`Profile::Nvidia`]'s palette's sixteen lanes, for one shape of block,
/// as the sum of three parts of a lane's channel. The first is
/// `a * first + b * second + c` of the widened endpoints. The second,
/// red's and blue's colours between the ends, is
/// `((s * first + t * second) * k) >> 3` of the stored ones. The third,
/// green's, is `(128 + g * d + q * (d / 4)) >> 8` of the widened ones'
/// difference `d`, the quarter truncated toward zero. A part a lane has
/// not is 0.
#[repr(C, align(64))]
struct Nv {
    a: [i32; 16],
    b: [i32; 16],
    c: [i32; 16],
    s: [i32; 16],
    t: [i32; 16],
    k: [i32; 16],
    g: [i32; 16],
    q: [i32; 16],
}

const fn nv(shape: usize) -> Nv {
    let mut f = Nv {
        a: [0; 16],
        b: [0; 16],
        c: [0; 16],
        s: [0; 16],
        t: [0; 16],
        k: [0; 16],
        g: [0; 16],
        q: [0; 16],
    };
    let mut lane = 0;
    while lane < 16 {
        let (code, channel) = (lane / 4, lane % 4);
        let (green, alpha) = (channel == 1, channel == 3);
        match (code, shape) {
            (0, _) => f.a[lane] = 1,
            (1, _) => f.b[lane] = 1,
            (2 | 3, 0) => {
                let near = code == 2;
                if alpha {
                    f.c[lane] = 255;
                } else if green {
                    // From the near end, toward the far one.
                    if near {
                        f.a[lane] = 1;
                        f.g[lane] = 80;
                        f.q[lane] = 1;
                    } else {
                        f.b[lane] = 1;
                        f.g[lane] = -80;
                        f.q[lane] = -1;
                    }
                } else {
                    f.s[lane] = if near { 2 } else { 1 };
                    f.t[lane] = if near { 1 } else { 2 };
                    f.k[lane] = 22;
                }
            }
            (2, _) => {
                if alpha {
                    f.c[lane] = 255;
                } else if green {
                    f.a[lane] = 1;
                    f.g[lane] = 128;
                    f.q[lane] = 1;
                } else {
                    f.s[lane] = 1;
                    f.t[lane] = 1;
                    f.k[lane] = 33;
                }
            }
            _ => {
                // Black, opaque in the shape that has it so.
                if alpha && shape == 1 {
                    f.c[lane] = 255;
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

impl Colours for Nvidia {
    #[inline(always)]
    fn colours<S: Simd>(simd: S, ends: Ends) -> i32x16<S> {
        let f = &NVIDIA[ends.shape % 3];
        let (first, second) = endpoints(simd, ends.wide);
        let (stored0, stored1) = endpoints(simd, ends.stored);
        let d = second - first;
        // The quarter truncated toward zero: a negative difference's
        // remainder carried up first.
        let quarter = (d + ((d >> 31) & 3)) >> 2;
        let ends = first * i32x16::load_array_ref(simd, &f.a)
            + second * i32x16::load_array_ref(simd, &f.b)
            + i32x16::load_array_ref(simd, &f.c);
        let stored = ((stored0 * i32x16::load_array_ref(simd, &f.s)
            + stored1 * i32x16::load_array_ref(simd, &f.t))
            * i32x16::load_array_ref(simd, &f.k))
            >> 3;
        let green = (d * i32x16::load_array_ref(simd, &f.g)
            + quarter * i32x16::load_array_ref(simd, &f.q)
            + 128)
            >> 8;
        ends + stored + green
    }
}

/// A palette's sixteen lanes to its sixteen bytes.
#[inline(always)]
fn palette_bytes<S: Simd>(palette: i32x16<S>) -> u8x16<S> {
    let (low, high) = palette.split();
    let words: u16x16<S> = low.narrow(high).bitcast();
    let (low, high) = words.split();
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
fn colour_rows<S: Simd>(simd: S, block: u8x16<S>, pick: &Pick, palette: u8x16<S>) -> u8x64<S> {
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

/// The rows `colours` with their alpha bytes in place of `alpha`'s.
#[inline(always)]
fn with_alpha<S: Simd>(simd: S, colours: u8x64<S>, alpha: u8x64<S>) -> u8x64<S> {
    let colour = u32x16::splat(simd, 0x00FF_FFFF).bitcast::<u8x64<S>>();
    (colours & colour) | alpha
}

/// BC1, with alpha or without, to RGBA8 or BGRA8.
#[derive(Clone, Copy)]
struct Bc1<C> {
    pick: &'static Pick,
    transparent: bool,
    colours: PhantomData<C>,
}

impl<C: Colours> Kernel<8, 16> for Bc1<C> {
    type Parsed = Ends;
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 8]) -> Ends {
        Ends::read(bytes, true, self.transparent)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 8], parsed: Ends) -> [u8x16<S>; 4] {
        let palette = palette_bytes(C::colours(simd, parsed));
        split_rows(colour_rows(simd, block8(simd, bytes), self.pick, palette))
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
    colours: PhantomData<C>,
}

impl<C: Colours> Kernel<16, 16> for Bc2<C> {
    type Parsed = Ends;
    type Row<S: Simd> = u8x16<S>;

    #[inline(always)]
    fn parse(self, bytes: &[u8; 16]) -> Ends {
        Ends::read(&bytes[8..], false, false)
    }

    #[inline(always)]
    fn rows<S: Simd>(self, simd: S, bytes: &[u8; 16], parsed: Ends) -> [u8x16<S>; 4] {
        let block = u8x16::load_array_ref(simd, bytes);
        let palette = palette_bytes(C::colours(simd, parsed));
        let colours = colour_rows(simd, block, self.pick, palette);
        split_rows(with_alpha(simd, colours, explicit(simd, block)))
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

impl<C: Colours, A: channel::Palette> Kernel<16, 16> for Bc3<C, A> {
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
        let palette = palette_bytes(C::colours(simd, parsed));
        let colours = colour_rows(simd, block, self.pick, palette);
        let alpha = A::alpha(simd, alpha);
        let alpha = look8(low_bytes(alpha, alpha), codes(simd, block, &SPREADS[0]));
        split_rows(with_alpha(simd, colours, spread_alpha(simd, alpha)))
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
        Profile::Amd => image_by::<Amd, channel::Amd>(at),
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
fn image_by<C: Colours, A: channel::Palette>(
    (level, format, pixels, blocks, width, height, out, stride): Image<'_>,
) {
    let bgra = usize::from(pixels == PixelFormat::Bgra8);
    match format {
        Format::Bc1Rgb | Format::Bc1Rgba => {
            let kernel = Bc1::<C> {
                pick: &PICKS[0][bgra],
                transparent: format == Format::Bc1Rgba,
                colours: PhantomData,
            };
            run(level, kernel, blocks, width, height, out, stride);
        }
        Format::Bc2 => {
            let kernel = Bc2::<C> {
                pick: &PICKS[1][bgra],
                colours: PhantomData,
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
