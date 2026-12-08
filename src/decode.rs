//! Decoding an image: [`Decoder`] checks the sizes a caller gives and
//! hands the blocks to the fast decoder or to the reference.
//!
//! The crate's interface names instruction sets by [`Level`], a type of
//! its own. The vector code's library and its tokens stay inside.

use core::fmt;

use crate::error::Error;
use crate::pixels::PixelsMut;
use crate::{fast, reference};

/// An instruction set the fast decoder has vector code for, which
/// [`Decoder::at`] holds a decoder to.
///
/// [`Decoder::new`] takes the best the machine has. A lesser one is for
/// measuring, and for testing what does not need testing twice: every
/// level gives the same pixels. A machine with none of these decodes with
/// the reference decoder's code, at its speed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Level {
    /// x86 with AVX-512 and the extensions Ice Lake brought to it, VBMI
    /// and VBMI2 among them.
    Avx512,
    /// x86 with AVX2 and what x86-64-v3 has beside it: FMA, BMI1, BMI2,
    /// LZCNT and MOVBE.
    Avx2,
    /// x86 with SSE4.2 and what x86-64-v2 has beside it: SSSE3 and POPCNT.
    Sse4_2,
    /// AArch64 with NEON.
    Neon,
    /// WebAssembly with 128-bit SIMD, which a build has or has not.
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
/// the scalar fallback, the build's baseline, and each level the machine
/// has. What the tests hold to the same results.
#[cfg(test)]
pub(crate) fn every_level() -> impl Iterator<Item = fearless_simd::Level> {
    let best = best();
    [
        fearless_simd::Level::fallback(),
        fearless_simd::Level::baseline(),
    ]
    .into_iter()
    .chain(
        LEVELS
            .into_iter()
            .filter_map(move |level| level.within(best)),
    )
}

impl Level {
    /// The levels this machine has, the best first: those [`Decoder::at`]
    /// gives a decoder for. Without the `std` feature the crate cannot ask
    /// the machine, and these are the levels the build's target has.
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

/// A BC7 decoder: which code decodes, chosen once and used for any number
/// of images.
///
/// Every decoder gives the same pixels for the same blocks. A decode
/// starts no threads and allocates nothing, and decodes of separate rows
/// of blocks are independent, so a caller that wants threads can give
/// each a band of the image.
#[derive(Clone, Copy)]
pub struct Decoder {
    path: Path,
}

#[derive(Clone, Copy)]
enum Path {
    Reference,
    Fast(fearless_simd::Level),
}

impl Decoder {
    /// The fast decoder, with the best instruction set of the machine it
    /// runs on. Without the `std` feature it cannot ask the machine, and
    /// takes what the build's target has.
    #[must_use]
    pub fn new() -> Self {
        Self {
            path: Path::Fast(best()),
        }
    }

    /// The fast decoder held to `level`; none where the machine lacks it.
    /// [`Level::available`] gives the levels it has.
    ///
    /// A build whose target has a level already (one built for x86-64-v3
    /// has [`Level::Avx2`]) holds no code for a lesser one, and a decoder
    /// held to a lesser one there runs the target's.
    #[must_use]
    pub fn at(level: Level) -> Option<Self> {
        let path = Path::Fast(level.within(best())?);
        Some(Self { path })
    }

    /// The reference decoder: the specification's, a field at a time, and
    /// many times slower.
    #[must_use]
    pub fn reference() -> Self {
        Self {
            path: Path::Reference,
        }
    }

    /// The instruction set the decoder's vector code runs on. The
    /// reference decoder has none, and neither has the fast decoder on a
    /// machine with none of [`Level`]'s, where it runs the reference's
    /// code.
    #[must_use]
    pub fn level(&self) -> Option<Level> {
        let Path::Fast(token) = self.path else {
            return None;
        };
        named(token)
    }

    /// Decodes an image of `width` by `height` pixels from `blocks` into
    /// `out`.
    ///
    /// `blocks` holds the image's blocks in rows from the top, sixteen
    /// bytes each: one for every four pixels across and every four down,
    /// both rounded up. A block that reaches past the right or the bottom
    /// edge is cut to the image.
    ///
    /// # Errors
    ///
    /// An [`Error`] where `blocks` is not the image's size, `out`'s stride
    /// is less than a row of pixels, or `out` is too short; nothing has
    /// been written then.
    pub fn decode(
        &self,
        blocks: &[u8],
        width: u32,
        height: u32,
        out: PixelsMut<'_>,
    ) -> Result<(), Error> {
        let PixelsMut {
            data,
            stride,
            format,
        } = out;
        let too_large = Error::TooLarge { width, height };
        let (w, h) = (
            usize::try_from(width).map_err(|_| too_large)?,
            usize::try_from(height).map_err(|_| too_large)?,
        );
        let expected = w
            .div_ceil(4)
            .checked_mul(h.div_ceil(4))
            .and_then(|count| count.checked_mul(16))
            .ok_or(too_large)?;
        if blocks.len() != expected {
            return Err(Error::Blocks {
                width,
                height,
                expected,
                found: blocks.len(),
            });
        }
        if w == 0 || h == 0 {
            return Ok(());
        }
        let row = w.checked_mul(4).ok_or(too_large)?;
        if stride < row {
            return Err(Error::Stride { width, stride });
        }
        let expected = stride
            .checked_mul(h - 1)
            .and_then(|above| above.checked_add(row))
            .ok_or(too_large)?;
        if data.len() < expected {
            return Err(Error::Output {
                expected,
                found: data.len(),
            });
        }
        let (blocks, _) = blocks.as_chunks::<16>();
        match self.path {
            Path::Reference => reference::image(blocks, w, h, data, stride, format),
            Path::Fast(level) => fast::image(level, blocks, w, h, data, stride, format),
        }
        Ok(())
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut decoder = f.debug_struct("Decoder");
        match self.path {
            Path::Reference => decoder.field("reference", &true),
            Path::Fast(_) => decoder.field("level", &self.level()),
        };
        decoder.finish()
    }
}

/// Decodes an image of `width` by `height` pixels from `blocks` into `out`
/// with the fast decoder: [`Decoder::decode`] of [`Decoder::new`].
///
/// # Errors
///
/// As [`Decoder::decode`].
pub fn decode(blocks: &[u8], width: u32, height: u32, out: PixelsMut<'_>) -> Result<(), Error> {
    Decoder::new().decode(blocks, width, height, out)
}
