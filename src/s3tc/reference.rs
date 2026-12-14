//! The reference decoder of BC1, BC2 and BC3: the S3TC chapter's, a block
//! and a field at a time, with no vector code. It is what the fast decoder
//! is held to, and what a target without SIMD runs.
//!
//! The colour block is two RGB565 endpoints and sixteen two-bit codes,
//! each of which picks one of four colours from the
//! [palette](super::palette) the endpoints make. BC2 and BC3 put an alpha
//! block before it: BC2's sixteen alphas of four bits, BC3's an RGTC
//! channel.

use super::palette;
use crate::decode::walk;
use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;
use crate::rgtc;

/// The sixteen pixels of the colour block `bytes`, RGBA, in rows from the
/// top left: three-colour where its first endpoint is not the greater and
/// `three` allows, its fourth colour then black, transparent where
/// `transparent`.
fn colour(profile: Profile, bytes: &[u8; 8], three: bool, transparent: bool) -> [[u8; 4]; 16] {
    let color0 = u16::from_le_bytes([bytes[0], bytes[1]]);
    let color1 = u16::from_le_bytes([bytes[2], bytes[3]]);
    let four = !three || color0 > color1;
    let mut colours = palette::colours(profile, color0, color1, four);
    if !four && !transparent {
        colours[3][3] = 255;
    }
    let codes = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    core::array::from_fn(|pixel| colours[(codes >> (2 * pixel)) as usize & 3])
}

/// The sixteen alphas of a BC2 block's first eight bytes: four bits each,
/// from the lowest, times 17.
fn explicit(bytes: &[u8; 8]) -> [u8; 16] {
    let bits = u64::from_le_bytes(*bytes);
    core::array::from_fn(|pixel| ((bits >> (4 * pixel)) & 15) as u8 * 17)
}

/// The sixteen alphas of a BC3 block's first eight bytes, an RGTC
/// channel, by `profile`'s palette of BC3's alpha.
fn interpolated(profile: Profile, bytes: &[u8; 8]) -> [u8; 16] {
    let palette = rgtc::palette::alpha(profile, bytes[0], bytes[1]);
    rgtc::reference::codes(bytes).map(|code| palette[code])
}

/// The sixteen pixels of a block of `format`, BC1 to BC3, RGBA.
pub(crate) fn texels(profile: Profile, format: Format, bytes: &[u8]) -> [[u8; 4]; 16] {
    let (alpha, colours) = bytes.split_at(bytes.len() - 8);
    let colours: &[u8; 8] = colours.try_into().expect("a colour block is eight bytes");
    match format {
        Format::Bc1Rgb => colour(profile, colours, true, false),
        Format::Bc1Rgba => colour(profile, colours, true, true),
        _ => {
            let alpha: &[u8; 8] = alpha.try_into().expect("an alpha block is eight bytes");
            let alpha = if format == Format::Bc2 {
                explicit(alpha)
            } else {
                interpolated(profile, alpha)
            };
            let mut pixels = colour(profile, colours, false, false);
            for (pixel, alpha) in pixels.iter_mut().zip(alpha) {
                pixel[3] = alpha;
            }
            pixels
        }
    }
}

/// Decodes `blocks` of `format`, BC1 to BC3, rows of them from the top,
/// into the `width` by `height` pixels of `out`, whose rows are `stride`
/// bytes apart, as `pixels`, RGBA8 or BGRA8, by `profile`'s palettes. The
/// caller has checked the sizes, and that `format` decodes to `pixels`.
#[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
pub(crate) fn image(
    profile: Profile,
    format: Format,
    pixels: PixelFormat,
    blocks: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
) {
    let bgra = pixels == PixelFormat::Bgra8;
    let order = |[r, g, b, a]: [u8; 4]| if bgra { [b, g, r, a] } else { [r, g, b, a] };
    if format.block_bytes() == 8 {
        let (blocks, _) = blocks.as_chunks::<8>();
        walk::reference(blocks, width, height, out, stride, |bytes| {
            texels(profile, format, bytes).map(order)
        });
    } else {
        let (blocks, _) = blocks.as_chunks::<16>();
        walk::reference(blocks, width, height, out, stride, |bytes| {
            texels(profile, format, bytes).map(order)
        });
    }
}
