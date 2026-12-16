//! Whose arithmetic a decode follows where a format allows more than one
//! answer: [`Profile`].

/// Whose arithmetic a [`Decoder`](crate::Decoder) follows where a
/// format leaves the rounding open.
///
/// BC1 to BC5's specifications give real numbers, which decoders round as
/// they choose, and graphics processors each in their own way. BC6H and
/// BC7 are exact by theirs, in integer steps, and decode alike under every
/// profile.
///
/// [`Profile::Exact`] is the default, for a caller who names no hardware.
/// The others give what a vendor's graphics processors give, for a caller
/// who wants the pixels a GPU would show, or an encoder that measures its
/// error as one would decode. Each lies within a level and 3% of the
/// endpoints' difference of [`Profile::Exact`]'s values, as graphics APIs
/// allow a decoder.
///
/// A profile gives its hardware's precision. BC1 to BC3 and BC3's alpha
/// are eight bits on all of them; BC4 and BC5 are sixteen, but for
/// [`Profile::Amd`]'s, whose values lie between sixteen-bit levels.
/// [`PixelFormat::R32f`](crate::PixelFormat::R32f) and
/// [`PixelFormat::Rg32f`](crate::PixelFormat::Rg32f) hold a profile's
/// values as the hardware reads them back; the narrower outputs hold them
/// rounded to nearest, halves up, or away from zero where signed.
///
/// Every profile reads a signed endpoint of -128 as -127, before the
/// endpoints are compared.
///
/// A decoder takes [`Profile::Exact`] unless
/// [`Decoder::with_profile`](crate::Decoder::with_profile) sets another.
///
/// # How the vendors' profiles were checked
///
/// [`Profile::Amd`] and [`Profile::Nvidia`] were checked on graphics
/// processors in December 2026, each through Vulkan and through Direct3D
/// 12, and [`Profile::Intel`] on two, through Vulkan with Linux's Mesa
/// driver. Blocks of BC1, BC2, BC3, BC4 and BC5, unsigned and signed,
/// holding every pair of endpoints with every code, were decoded by the
/// GPU as textures. Every texel was read back in a compute shader, as a float,
/// and compared bit for bit with the profile's decode of the same blocks:
/// BC1 to BC3's as the byte the float holds, BC4's and BC5's as the float
/// itself. None differed, on any of them.
///
/// BC6H and BC7 decode the same under every profile, so the checks need
/// not cover them: their specifications leave no rounding open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Profile {
    /// Each value is the exact one, rounded to nearest. BC1 to BC3's
    /// colours widen to eight bits by repeating their top bits, and their
    /// thirds and halves round halves up. BC3's alpha and BC4 and BC5
    /// take exact sevenths and fifths, rounded to the output's precision.
    /// [The crate's docs](crate#how-the-default-profile-rounds) give the
    /// rules in full.
    #[default]
    Exact,
    /// As Intel's graphics processors decode: written from a public
    /// description of Intel's hardware, then checked on the Intel Graphics
    /// of an Alder Lake-N (ADL-N) and the Intel UHD Graphics of a Comet
    /// Lake (CML GT2), through Vulkan with Mesa 25.0.7 on Linux, and equal
    /// to both on every value of BC1 to BC5, floats bit for bit.
    ///
    /// BC1 to BC3's colours widen by repeating their top bits and mix in
    /// eight bits of fixed point, by 85, 171 and 128 in 256, rounded.
    /// BC3's alpha mixes by sevenths and fifths of 256, rounded; BC4 and
    /// BC5 by sevenths and fifths of 65,536, to sixteen bits. Where a
    /// signed sum is negative, its shift by eight rounds down, which the
    /// description leaves open.
    Intel,
    /// As AMD's graphics processors decode: checked on the Radeon
    /// graphics (RDNA 2) of a Ryzen 9 9950X3D, driver 32.0.21045.29003
    /// (Vulkan driver 26.11.2), through Vulkan and Direct3D 12, and equal
    /// to it on every value of BC1 to BC5, floats bit for bit.
    ///
    /// BC1 to BC3's colours widen by repeating their top bits and mix by
    /// 21, 43 and 32 in 64, rounded; BC3's alpha, BC4 and BC5 by sevenths
    /// and fifths of 64, rounded.
    ///
    /// BC4's and BC5's values are those sums over 16,320, or over 8,128
    /// signed, as floats, thirteen of them a unit in the last place below
    /// the quotient rounded, as the hardware gives them. They lie off the
    /// sixteen-bit grid, so [`PixelFormat::R32f`](crate::PixelFormat::R32f)
    /// and [`PixelFormat::Rg32f`](crate::PixelFormat::Rg32f) keep them
    /// exactly, where the narrower outputs round them. A signed value
    /// between the endpoints whose exact value is 0 can come out as
    /// 1/8128 or -1/8128, as the hardware gives it, since its weights are
    /// sevenths and fifths of 64 rounded: endpoints of 1 and -6 give 1/8128
    /// at a seventh of the way.
    Amd,
    /// As NVIDIA's graphics processors decode: checked on a GeForce RTX
    /// 4080 (Ada), driver 621.14, through Vulkan and Direct3D 12, and
    /// equal to it on every value of BC1 to BC5, floats bit for bit.
    ///
    /// BC1 to BC3's red and blue mix from their five-bit fields by 22 or
    /// 33 in 8; green widens to eight bits and mixes by about 80.25 in
    /// 256, the quarter of the difference truncated toward zero. BC3's
    /// alpha, BC4 and BC5 step from an endpoint by 36 or 48 parts of a
    /// 256th of the difference, the endpoints of BC4 and BC5 widened to
    /// sixteen bits.
    Nvidia,
}
