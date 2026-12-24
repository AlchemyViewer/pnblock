//! Instruction sets: [`Level`], as the crate's interface names them, and
//! finding the machine's. The decoder and the encoder both take them.
//!
//! The vector code's library and its tokens stay inside the crate.

/// An instruction set that pnblock has SIMD code for.
///
/// [`Decoder::new`](crate::Decoder::new) uses the best level the CPU
/// supports. [`Decoder::at`](crate::Decoder::at) pins a decoder to a
/// particular level, and [`Encoder::at`](crate::bc7::Encoder::at) does
/// the same for an encoder. A lower level is useful for measuring, and
/// for tests, since every level gives the same output. On a CPU with none
/// of these levels, BC1 to BC3 and BC7 decode with the reference
/// decoder's code, at its speed. BC4 to BC6H do too on a CPU without SIMD,
/// but on x86 they run their SIMD code with SSE2, which every x86-64 CPU
/// has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Level {
    /// x86 with AVX-512, including the extensions Ice Lake added, such as
    /// VBMI and VBMI2.
    Avx512,
    /// x86 with AVX2 and the rest of x86-64-v3: FMA, BMI1, BMI2, LZCNT and
    /// MOVBE.
    Avx2,
    /// x86 with SSE4.2 and the rest of x86-64-v2: SSSE3 and POPCNT.
    Sse4_2,
    /// AArch64 with NEON.
    Neon,
    /// WebAssembly with 128-bit SIMD.
    ///
    /// WebAssembly can't detect this at run time, so a build either has it
    /// or doesn't.
    WasmSimd128,
}

/// Every level, the better of an architecture's first.
const LEVELS: [Level; 5] = [
    Level::Avx512,
    Level::Avx2,
    Level::Sse4_2,
    Level::Neon,
    Level::WasmSimd128,
];

/// The most the machine has, or, where the build cannot ask it, the most
/// the build's target has.
pub(crate) fn best() -> fearless_simd::Level {
    fearless_simd::Level::try_detect().unwrap_or(fearless_simd::Level::baseline())
}

/// The level vector code made with `token` runs on, as the crate names it:
/// the better of `token` and what the build's target has, of [`Level`]'s.
pub(crate) fn named(token: fearless_simd::Level) -> Option<Level> {
    let target = fearless_simd::Level::baseline();
    LEVELS
        .into_iter()
        .find(|level| level.within(token).or(level.within(target)).is_some())
}

/// Every instruction set the vector code can run here, as it names them:
/// the scalar fallback, where the build has it, the build's baseline, and
/// each level the machine has. What the encoders' tests hold to the same
/// results.
#[cfg(all(test, feature = "encode"))]
pub(crate) fn every_level() -> impl Iterator<Item = fearless_simd::Level> {
    let best = best();
    crate::testing::fallback()
        .chain([fearless_simd::Level::baseline()])
        .chain(
            LEVELS
                .into_iter()
                .filter_map(move |level| level.within(best)),
        )
}

/// Whether `level` has the shuffle of bytes as an instruction: every level
/// but the scalar fallback and x86's below SSE4.2. BC1 to BC3's and BC7's
/// fast decoders run the reference decoders instead below that, where
/// their vector code gives the same pixels, a byte of each shuffle at a
/// time. BC1 to BC3's, mostly such shuffles, take 1.1 to 1.6 times the
/// reference's time there. BC7's takes about four fifths of it optimised,
/// but unoptimised its frame overflows half a main thread's stack.
pub(crate) fn shuffles(level: fearless_simd::Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    return level.as_sse4_2().is_some();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return !level.is_fallback();
}

/// Whether `level` has vectors at all: every level but the scalar
/// fallback, which runs the reference decoders instead. BC4 to BC6H's fast
/// decoders run at x86's SSE2, below SSE4.2, too, where each shuffle of
/// bytes takes a byte at a time: they still beat the references there, BC4
/// and BC5's in a seventeenth of the time and BC6H's in about nine
/// tenths.
pub(crate) fn vectors(level: fearless_simd::Level) -> bool {
    !level.is_fallback()
}

impl Level {
    /// Returns the levels this CPU supports, best first.
    ///
    /// These are the levels [`Decoder::at`](crate::Decoder::at) can create
    /// a decoder for. Without the `std` feature the crate can't ask the
    /// CPU, so these are the levels the build's target enables.
    pub fn available() -> impl Iterator<Item = Self> {
        let best = best();
        LEVELS
            .into_iter()
            .filter(move |level| level.within(best).is_some())
    }

    /// The level as the vector code names it, where `token`, a level of
    /// its naming, has it: itself or a better one.
    pub(crate) fn within(self, token: fearless_simd::Level) -> Option<fearless_simd::Level> {
        match self {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512 => token.as_avx512().map(fearless_simd::Level::Avx512),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => token.as_avx2().map(fearless_simd::Level::Avx2),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse4_2 => token.as_sse4_2().map(fearless_simd::Level::Sse4_2),
            #[cfg(target_arch = "aarch64")]
            Self::Neon => token.as_neon().map(fearless_simd::Level::Neon),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::WasmSimd128 => token
                .as_wasm_simd128()
                .map(fearless_simd::Level::WasmSimd128),
            // A level of another architecture, as some are on every one.
            _ => {
                let _ = token;
                None
            }
        }
    }
}
