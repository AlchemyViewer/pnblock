//! Whose arithmetic a decode follows where a format allows more than one
//! answer: [`Profile`], and [`Profiled`], the decoders of the families whose
//! arithmetic it says.

use crate::format::Format;
use crate::pixels::PixelFormat;

/// How a [`Decoder`](crate::Decoder) rounds BC1 to BC5, where the formats
/// leave it open.
///
/// The BC1 to BC5 specifications define values as real numbers, and each
/// decoder rounds them its own way, GPUs included. BC6H and BC7 are exact
/// by their specifications, in integer steps, and decode the same under
/// every profile. The one exception is a BC7 block in the reserved mode,
/// which no encoder should write: its alpha is 255 under
/// [`Profile::Apple`], and 0 under the others.
///
/// - [`Profile::Exact`] is the default, for when you aren't matching any
///   particular hardware.
/// - The vendor profiles give what that vendor's GPUs give. Use one to see
///   the pixels a GPU would show, or to measure an encoder's error as such
///   a GPU would decode its blocks.
///
/// Every vendor profile stays within one unit of its precision, plus 3% of
/// the endpoints' difference, of [`Profile::Exact`]'s values, as graphics
/// APIs allow a decoder. Only [`Profile::Apple`] goes further, and only
/// where a signed endpoint is -128.
///
/// Each profile works at its hardware's precision. BC1 to BC3, and BC3's
/// alpha, are 8 bits under all of them. BC4 and BC5 are 16 bits, except
/// under [`Profile::Amd`] and [`Profile::Apple`], whose values lie between
/// 16-bit levels.
/// [`PixelFormat::R32f`](crate::PixelFormat::R32f) and
/// [`PixelFormat::Rg32f`](crate::PixelFormat::Rg32f) hold a profile's
/// values exactly as the hardware reads them back. Narrower outputs round
/// them to nearest, with halves rounding up, or away from zero when
/// signed.
///
/// Every profile but [`Profile::Apple`] reads a signed endpoint of -128 as
/// -127, before the endpoints are compared.
///
/// Decoders use [`Profile::Exact`] unless
/// [`Decoder::with_profile`](crate::Decoder::with_profile) sets another.
///
/// # How the vendor profiles were checked
///
/// [`Profile::Amd`] and [`Profile::Nvidia`] were each checked on a GPU in
/// December 2026, through both Vulkan and Direct3D 12. [`Profile::Intel`]
/// was checked on two GPUs, through Vulkan with Linux's Mesa driver, and
/// [`Profile::Apple`] on two, through Metal, Vulkan and OpenGL.
///
/// The GPU decoded textures of BC1, BC2, BC3, BC4 and BC5 blocks, unsigned
/// and signed, covering every pair of endpoints with every code. A compute
/// shader read every texel back as a float, which was compared bit for bit
/// with the profile's decode of the same blocks: as the byte the float
/// holds for BC1 to BC3, and as the float itself for BC4 and BC5. None
/// differed, on any of them.
///
/// BC6H and BC7 leave no rounding open, so no profile has rules of its own
/// for their values. Random blocks of every mode were checked on the same
/// GPUs, and differed only in the alpha of BC7's reserved mode, on
/// Apple's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Profile {
    /// Exact values, rounded to nearest.
    ///
    /// BC1 to BC3's colours widen to 8 bits by repeating their top bits,
    /// and the thirds and halves between them round halves up. BC3's
    /// alpha, BC4 and BC5 take exact sevenths and fifths, rounded to the
    /// output's precision.
    /// [The crate's docs](crate#how-the-default-profile-rounds) give the
    /// rules in full.
    #[default]
    Exact,
    /// Decodes as Intel's GPUs do.
    ///
    /// This profile was written from a public description of Intel's
    /// hardware, then checked on the Intel Graphics of an Alder Lake-N
    /// (ADL-N) and the Intel UHD Graphics of a Comet Lake (CML GT2),
    /// through Vulkan with Mesa 25.0.7 on Linux. It matches both on every
    /// value of BC1 to BC5, floats bit for bit.
    ///
    /// BC1 to BC3's colours widen by repeating their top bits, and mix in
    /// 8-bit fixed point, by 85, 171 and 128 in 256, rounded. BC3's alpha
    /// mixes by sevenths and fifths of 256, rounded, and BC4 and BC5 by
    /// sevenths and fifths of 65,536, to 16 bits. Where a signed sum is
    /// negative, its shift by 8 rounds down, which the description leaves
    /// open.
    Intel,
    /// Decodes as AMD's GPUs do.
    ///
    /// This profile was checked on the Radeon graphics (RDNA 2) of a Ryzen
    /// 9 9950X3D, driver 32.0.21045.29003 (Vulkan driver 26.11.2), through
    /// Vulkan and Direct3D 12. It matches that GPU on every value of BC1 to
    /// BC5, floats bit for bit.
    ///
    /// BC1 to BC3's colours widen by repeating their top bits, and mix by
    /// 21, 43 and 32 in 64, rounded. BC3's alpha, BC4 and BC5 mix by
    /// sevenths and fifths of 64, rounded.
    ///
    /// BC4's and BC5's values are those sums divided by 16,320 (8,128 when
    /// signed), as floats. Thirteen of them are one unit in the last place
    /// below the rounded quotient, as the hardware gives them. They lie off
    /// the 16-bit grid, so [`PixelFormat::R32f`](crate::PixelFormat::R32f)
    /// and [`PixelFormat::Rg32f`](crate::PixelFormat::Rg32f) keep them
    /// exactly, while narrower outputs round them.
    ///
    /// Because the weights are sevenths and fifths of 64, rounded, a signed
    /// value between the endpoints whose exact value is 0 can come out as
    /// 1/8128 or -1/8128, as the hardware gives it. For example, endpoints
    /// of 1 and -6 give 1/8128 a seventh of the way along.
    Amd,
    /// Decodes as NVIDIA's GPUs do.
    ///
    /// This profile was checked on a GeForce RTX 4080 (Ada), driver 621.14,
    /// through Vulkan and Direct3D 12. It matches that GPU on every value
    /// of BC1 to BC5, floats bit for bit.
    ///
    /// BC1 to BC3's red and blue mix from their 5-bit fields by 22 or 33 in
    /// 8. Green widens to 8 bits and mixes by about 80.25 in 256, with the
    /// quarter of the difference truncated toward zero.
    ///
    /// BC3's alpha, BC4 and BC5 step from one endpoint by once, twice or
    /// four times a step: 36 parts in 256 of the difference where six
    /// values lie between the endpoints, or 48 where four do. BC3's alpha
    /// adds an eighth of the difference to that, making 36.125 or 48.125
    /// parts in 256, and rounds. BC4 and BC5 widen their endpoints to 16
    /// bits first, and step by 36 or 48 for each unit of difference
    /// between the 8-bit endpoints.
    Nvidia,
    /// Decodes as Apple's GPUs do.
    ///
    /// This profile was written from the values two GPUs gave: an M1 (G13G
    /// B1), through Vulkan and OpenGL, and an M2 Max, through Metal. Both
    /// gave the same values through all three. The profile matches them on
    /// every value of BC1 to BC5, floats bit for bit, and on BC7's
    /// reserved blocks.
    ///
    /// BC1 to BC3, alpha included, decode as under [`Profile::Amd`]. BC4
    /// and BC5 mix by the same weights, with these differences:
    ///
    /// - Every float is the quotient rounded to nearest, with none a unit
    ///   below.
    /// - A signed endpoint of -128 stays -128 when the endpoints are
    ///   compared and when they're mixed. A value that comes out below -1
    ///   is then -1. For example, endpoints of -127 and -128 have six
    ///   values between them, all -1, where the other profiles read them as
    ///   equal and give 1 for the last code.
    ///
    /// A BC7 block in the reserved mode decodes to opaque black. The other
    /// profiles give it an alpha of 0. BC7's specification allows both.
    Apple,
}

/// The decoders of a family of formats whose arithmetic a [`Profile`]
/// says, S3TC's or RGTC's: of an image, the fast one at a level, and the
/// reference.
#[derive(Clone, Copy)]
pub(crate) struct Profiled {
    /// The fast decoder, at a level where `runs` says it beats the
    /// reference.
    pub(crate) fast: FastImage,
    /// The reference decoder.
    pub(crate) reference: ReferenceImage,
    /// Whether the fast decoder runs at a level: S3TC's, built on the
    /// shuffle of bytes, where the level has it as an instruction
    /// ([`shuffles`](crate::level::shuffles)); RGTC's wherever there are
    /// vectors ([`vectors`](crate::level::vectors)).
    pub(crate) runs: fn(fearless_simd::Level) -> bool,
}

/// A family's fast decoder of an image: at a level, by a profile, the
/// blocks of a format into pixels of a width and height, rows a stride
/// apart.
type FastImage =
    fn(fearless_simd::Level, Profile, Format, PixelFormat, &[u8], usize, usize, &mut [u8], usize);

/// A family's reference decoder of an image, as [`FastImage`] but for the
/// level.
type ReferenceImage = fn(Profile, Format, PixelFormat, &[u8], usize, usize, &mut [u8], usize);

impl Profiled {
    /// Decodes `blocks` of `format`, rows of them from the top, into the
    /// `width` by `height` pixels of `out`, whose rows are `stride` bytes
    /// apart, as `pixels`, by `profile`'s arithmetic: with the fast decoder
    /// at `level` where the family's `runs` says so, or with the reference.
    /// The caller has checked the sizes, and that `format` decodes to
    /// `pixels`.
    #[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
    pub(crate) fn image(
        self,
        level: Option<fearless_simd::Level>,
        profile: Profile,
        format: Format,
        pixels: PixelFormat,
        blocks: &[u8],
        width: usize,
        height: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        match level {
            Some(level) if (self.runs)(level) => {
                (self.fast)(
                    level, profile, format, pixels, blocks, width, height, out, stride,
                );
            }
            _ => (self.reference)(profile, format, pixels, blocks, width, height, out, stride),
        }
    }
}

impl core::fmt::Debug for Profiled {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Profiled").finish_non_exhaustive()
    }
}
