//! S3TC, the chapter's formats of RGB565 colour blocks: BC1, with alpha
//! and without, BC2 with four bits of alpha a pixel, and BC3 with an RGTC
//! channel of alpha.

pub(crate) mod fast;
pub(crate) mod palette;
pub(crate) mod reference;

use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;

/// Decodes `blocks` of `format`, BC1 to BC3, rows of them from the top,
/// into the `width` by `height` pixels of `out`, whose rows are `stride`
/// bytes apart, as `pixels`, RGBA8 or BGRA8, by `profile`'s arithmetic:
/// with the fast decoder at `level`, or with the reference where there is
/// none. The caller has checked the sizes, and that `format` decodes to
/// `pixels`.
#[expect(clippy::too_many_arguments, reason = "an image, and how to read it")]
pub(crate) fn image(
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
        Some(level) if crate::fast::shuffles(level) => {
            fast::image(
                level, profile, format, pixels, blocks, width, height, out, stride,
            );
        }
        _ => reference::image(profile, format, pixels, blocks, width, height, out, stride),
    }
}
