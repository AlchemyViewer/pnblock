//! What holds for every format: the sizes a decode checks, by the bytes a
//! block takes and the bytes a pixel takes, and the levels its fast decoder
//! runs at.

use super::size::Sizes;
use super::{Image, checked, runs};
use crate::error::Error;
use crate::format::Format;
use crate::pixels::{PixelFormat, Rows};
use crate::profile::Profile;
use crate::testing::fallback;

/// The image `width` by `height` pixels of `blocks`, to decode upright into
/// `out`, its rows `stride` bytes apart, by [`Profile::Exact`].
pub(crate) fn upright<'a>(
    format: Format,
    blocks: &'a [u8],
    (width, height): (usize, usize),
    pixels: PixelFormat,
    out: &'a mut [u8],
    stride: usize,
) -> Image<'a> {
    Image {
        format,
        profile: Profile::Exact,
        blocks,
        width,
        height,
        pixels,
        out,
        rows: Rows::upright(stride),
    }
}

const FORMATS: [Format; 11] = [
    Format::Bc1Rgb,
    Format::Bc1Rgba,
    Format::Bc2,
    Format::Bc3,
    Format::Bc4Unorm,
    Format::Bc4Snorm,
    Format::Bc5Unorm,
    Format::Bc5Snorm,
    Format::Bc6hUfloat,
    Format::Bc6hSfloat,
    Format::Bc7,
];

const PIXELS: [PixelFormat; 10] = [
    PixelFormat::Rgba8,
    PixelFormat::Bgra8,
    PixelFormat::R8,
    PixelFormat::Rg8,
    PixelFormat::R16,
    PixelFormat::Rg16,
    PixelFormat::Rgba16f,
    PixelFormat::Rgba32f,
    PixelFormat::R32f,
    PixelFormat::Rg32f,
];

#[test]
fn a_block_takes_eight_bytes_in_bc1_and_bc4_and_sixteen_in_the_others() {
    for format in FORMATS {
        let eight = matches!(
            format,
            Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc4Unorm | Format::Bc4Snorm
        );
        assert_eq!(
            format.block_bytes(),
            if eight { 8 } else { 16 },
            "{format:?}"
        );
    }
}

#[test]
fn a_pixel_takes_a_byte_or_two_bytes_or_four_bytes_a_channel() {
    let bytes = PIXELS.map(PixelFormat::bytes_per_pixel);
    assert_eq!(bytes, [4, 4, 1, 2, 2, 4, 8, 16, 4, 8]);
}

/// Whether blocks of `format` decode to `pixels`: the table of pairs,
/// written out again.
fn decodes(format: Format, pixels: PixelFormat) -> bool {
    use PixelFormat::{Bgra8, R8, R16, R32f, Rg8, Rg16, Rg32f, Rgba8, Rgba16f, Rgba32f};
    match format {
        Format::Bc4Unorm => matches!(pixels, Rgba8 | Bgra8 | R8 | R16 | R32f),
        Format::Bc4Snorm => matches!(pixels, R8 | R16 | R32f),
        Format::Bc5Unorm => matches!(pixels, Rgba8 | Bgra8 | Rg8 | Rg16 | Rg32f),
        Format::Bc5Snorm => matches!(pixels, Rg8 | Rg16 | Rg32f),
        Format::Bc6hUfloat | Format::Bc6hSfloat => matches!(pixels, Rgba16f | Rgba32f),
        Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 | Format::Bc7 => {
            matches!(pixels, Rgba8 | Bgra8)
        }
    }
}

#[test]
fn each_format_decodes_to_the_pixel_formats_of_the_table() {
    for format in FORMATS {
        for pixels in PIXELS {
            let decodes = decodes(format, pixels);
            assert_eq!(
                format.decodes_to(pixels),
                decodes,
                "{format:?} to {pixels:?}"
            );
            assert_eq!(format.pixel_formats().contains(&pixels), decodes);
        }
    }
}

/// BC4 to BC6H's fast decoders run at x86's SSE2, where BC1 to BC3's and
/// BC7's leave their blocks to the reference. Every one runs at the levels
/// above it, and none at the scalar fallback.
#[test]
fn a_fast_decoder_runs_at_the_levels_that_suit_its_format() {
    use fearless_simd::Level;
    let best = crate::level::best();
    let named = crate::level::Level::available().filter_map(|level| level.within(best));
    for level in fallback().chain([Level::baseline()]).chain(named) {
        for format in FORMATS {
            let expected = match level {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                Level::Sse2(_) => !matches!(
                    format,
                    Format::Bc1Rgb | Format::Bc1Rgba | Format::Bc2 | Format::Bc3 | Format::Bc7
                ),
                _ => !level.is_fallback(),
            };
            assert_eq!(runs(format, level), expected, "{format:?} at {level:?}");
        }
    }
}

/// Five pixels by nine, two blocks by three, at `stride`.
fn five_by_nine(pixels: PixelFormat, stride: usize) -> Sizes {
    Sizes {
        pixels,
        width: 5,
        height: 9,
        stride,
    }
}

#[test]
fn the_blocks_are_a_blocks_bytes_for_every_four_pixels_both_ways() {
    for format in FORMATS {
        for pixels in PIXELS {
            let row = 5 * pixels.bytes_per_pixel();
            let sizes = five_by_nine(pixels, row);
            let expected = 6 * format.block_bytes();
            let data = 8 * row + row;
            for found in [0, expected - 1, expected + 1, 2 * expected] {
                let error = Error::Blocks {
                    width: 5,
                    height: 9,
                    expected,
                    found,
                };
                assert_eq!(
                    checked(format, sizes, found, data),
                    Err(error),
                    "{format:?} {pixels:?}"
                );
            }
            assert_eq!(checked(format, sizes, expected, data), Ok(Some((5, 9))));
        }
    }
}

#[test]
fn a_row_of_the_stride_is_a_pixels_bytes_for_every_pixel_across() {
    for format in FORMATS {
        for pixels in PIXELS {
            let (row, blocks) = (5 * pixels.bytes_per_pixel(), 6 * format.block_bytes());
            let stride = row - 1;
            let error = Error::Stride {
                width: 5,
                stride,
                row,
            };
            let sizes = five_by_nine(pixels, stride);
            assert_eq!(
                checked(format, sizes, blocks, 9 * row),
                Err(error),
                "{format:?} {pixels:?}"
            );
            // Eight strides and the last row's pixels.
            for stride in [row, row + 3] {
                let sizes = five_by_nine(pixels, stride);
                let expected = 8 * stride + row;
                let error = Error::Pixels {
                    expected,
                    found: expected - 1,
                };
                assert_eq!(checked(format, sizes, blocks, expected - 1), Err(error));
                assert_eq!(checked(format, sizes, blocks, expected), Ok(Some((5, 9))));
            }
        }
    }
}

#[test]
fn an_image_of_no_pixels_takes_no_blocks_and_no_output() {
    for format in FORMATS {
        for pixels in PIXELS {
            for (width, height) in [(0, 0), (0, 7), (7, 0)] {
                let sizes = Sizes {
                    pixels,
                    width,
                    height,
                    stride: 0,
                };
                assert_eq!(checked(format, sizes, 0, 0), Ok(None));
                let error = Error::Blocks {
                    width,
                    height,
                    expected: 0,
                    found: format.block_bytes(),
                };
                assert_eq!(checked(format, sizes, format.block_bytes(), 0), Err(error));
            }
        }
    }
}

#[test]
fn an_image_past_what_can_be_addressed_is_refused() {
    for format in FORMATS {
        let sizes = Sizes {
            pixels: PixelFormat::Rgba32f,
            width: u32::MAX,
            height: u32::MAX,
            stride: usize::MAX,
        };
        let too_large = Error::TooLarge {
            width: u32::MAX,
            height: u32::MAX,
        };
        // The image is 2^30 blocks by 2^30. Eight bytes a block are 2^63
        // bytes, which a 64-bit `usize` holds, and then the pixels are
        // what cannot be addressed.
        let blocks = (1usize << 30)
            .checked_mul(1 << 30)
            .and_then(|count| count.checked_mul(format.block_bytes()));
        let found = blocks.unwrap_or(0);
        assert_eq!(
            checked(format, sizes, found, usize::MAX),
            Err(too_large),
            "{format:?}"
        );
    }
}
