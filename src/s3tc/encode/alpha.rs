//! The alpha of BC2 and BC3, which their blocks hold apart from the colours,
//! in their first eight bytes.
//!
//! BC2's is each pixel's nearest value of sixteen, by rule. BC3's is a block of
//! BC4, and [BC4's encoder](crate::rgtc) makes it at the same effort.

#[cfg(test)]
mod tests;

use fearless_simd::Level;

use super::Settings;
use crate::encode::color::texels::Texels;
use crate::format::Format;
use crate::pixels::{PixelFormat, Pixels};
use crate::rgtc;
use crate::s3tc::block::Explicit;

/// Encodes the alpha of `pixels`, a row of blocks, into the first half of
/// each of `blocks`, in the settings' format; or does nothing of a format whose
/// blocks are all colour.
pub(super) fn encode<const BYTES: usize>(
    level: Level,
    settings: &Settings,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; BYTES]],
) {
    let effort = settings.effort();
    match settings.format() {
        Format::Bc2 => explicit(pixels, blocks),
        Format::Bc3 => {
            let exact = settings.exact_extremes();
            rgtc::encode::alpha(level, pixels, blocks, effort, exact);
        }
        _ => {}
    }
}

/// BC2's alpha of [`encode`].
fn explicit<const BYTES: usize>(pixels: &Pixels<'_>, blocks: &mut [[u8; BYTES]]) {
    for (n, block) in blocks.iter_mut().enumerate() {
        let half = &mut block.as_chunks_mut::<8>().0[0];
        *half = if pixels.format == PixelFormat::Rgb8 {
            [0xFF; 8]
        } else {
            let texels = Texels::cut(pixels, 4 * n, 0);
            Explicit(texels.rgba.map(|[.., alpha]| nearest(alpha))).pack()
        };
    }
}

/// The alpha of sixteen that decodes nearest to `alpha`, as 17 times itself.
const fn nearest(alpha: u8) -> u8 {
    ((alpha as u16 + 8) / 17) as u8
}

/// The blocks of BC3 whose alpha is in each mode, each at its place in a
/// [`Report`](super::Report).
pub(super) fn modes<const BYTES: usize>(blocks: &[[u8; BYTES]]) -> [u64; 2] {
    let six = blocks.iter().filter(|block| block[0] <= block[1]).count();
    let mut modes = [0; 2];
    modes[rgtc::Mode::Eight as usize] = (blocks.len() - six) as u64;
    modes[rgtc::Mode::Six as usize] = six as u64;
    modes
}
