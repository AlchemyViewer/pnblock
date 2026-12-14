//! RGTC, the chapter's formats of one and two channels: BC4 and BC5,
//! unsigned and signed, and the channel BC3's alpha shares. Each channel
//! is a block of two 8-bit endpoints and sixteen 3-bit codes.

pub(crate) mod fast;
pub(crate) mod palette;
pub(crate) mod reference;

use crate::format::Format;
use crate::pixels::PixelFormat;
use crate::profile::Profile;

/// Decodes `blocks` of `format`, BC4 or BC5, rows of them from the top,
/// into the `width` by `height` pixels of `out`, whose rows are `stride`
/// bytes apart, as `pixels`, by `profile`'s arithmetic: with the fast
/// decoder at `level`, or with the reference where there is none. The
/// caller has checked the sizes, and that `format` decodes to `pixels`.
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
