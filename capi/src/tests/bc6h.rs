//! `pnblock_bc6h_encode` held to the Rust API's encoder of BC6H, and each
//! thing it refuses.

use pnblock::bc6h::{Encoder, Report, Settings};
use pnblock::{Effort, Pixels};

use super::encode::{Pool, padded, picture, source};
use super::rgtc::PARAMS;
use super::*;

const UFLOAT: u32 = pnblock_format::PNBLOCK_FORMAT_BC6H_UFLOAT as u32;
const SFLOAT: u32 = pnblock_format::PNBLOCK_FORMAT_BC6H_SFLOAT as u32;
const RGBA16F: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RGBA16F as u32;
const RGBA32F: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RGBA32F as u32;

const SETTINGS: pnblock_bc6h_settings = pnblock_bc6h_settings {
    struct_size: size_of::<pnblock_bc6h_settings>(),
    format: UFLOAT,
    effort: 1,
};

const REPORT: pnblock_bc6h_report = pnblock_bc6h_report {
    struct_size: size_of::<pnblock_bc6h_report>(),
    error: 0.0,
    worst: 0.0,
    psnr: 0.0,
    pixels: 0,
    blocks: 0,
};

/// `pnblock_bc6h_encode`, with a report.
fn run(
    settings: &pnblock_bc6h_settings,
    pixels: &pnblock_pixels,
    blocks: &mut [u8],
    params: &pnblock_encode_params,
) -> (pnblock_status, pnblock_bc6h_report) {
    run_over(REPORT, settings, pixels, blocks, params)
}

/// `pnblock_bc6h_encode`, its report written over `report`.
fn run_over(
    mut report: pnblock_bc6h_report,
    settings: &pnblock_bc6h_settings,
    pixels: &pnblock_pixels,
    blocks: &mut [u8],
    params: &pnblock_encode_params,
) -> (pnblock_status, pnblock_bc6h_report) {
    // SAFETY: every struct describes live buffers, or is refused before the
    // call uses them.
    let status = unsafe {
        pnblock_bc6h_encode(
            settings,
            pixels,
            blocks.as_mut_ptr(),
            blocks.len(),
            params,
            &raw mut report,
        )
    };
    (status, report)
}

/// The blocks and the report of an encode that is taken.
fn encoded(
    settings: &pnblock_bc6h_settings,
    pixels: &pnblock_pixels,
    params: &pnblock_encode_params,
) -> (Vec<u8>, pnblock_bc6h_report) {
    let format = FORMATS[settings.format as usize - 1];
    let len = format.blocks_len(pixels.width, pixels.height).unwrap();
    let mut blocks = vec![0; len];
    let (status, report) = run(settings, pixels, &mut blocks, params);
    assert_eq!(status, PNBLOCK_OK, "{settings:?} {pixels:?} {params:?}");
    (blocks, report)
}

/// `report` as the C API gives it.
fn expected(report: &Report) -> pnblock_bc6h_report {
    pnblock_bc6h_report {
        error: report.error(),
        worst: report.worst(),
        psnr: report.psnr(),
        pixels: report.pixels(),
        blocks: report.blocks(),
        ..REPORT
    }
}

/// Both formats at every effort give the Rust API's blocks and report from
/// each pixel format they are encoded from, and refuse the others.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn encodes_are_the_rust_apis() {
    let efforts = [
        (0, Effort::Default),
        (1, Effort::Fastest),
        (2, Effort::Faster),
        (3, Effort::Fast),
        (4, Effort::Default),
    ];
    let size = (70, 21);
    for format in [UFLOAT, SFLOAT] {
        let rust_format = FORMATS[format as usize - 1];
        for (value, pixel_format) in (1..).zip(PIXELS) {
            let data = picture(size, pixel_format);
            let image = source(&data, size, value);
            if !rust_format.encodes_from(pixel_format) {
                let settings = pnblock_bc6h_settings { format, ..SETTINGS };
                let mut blocks = vec![7; rust_format.blocks_len(size.0, size.1).unwrap()];
                let (status, report) = run(&settings, &image, &mut blocks, &PARAMS);
                assert_eq!(status, PNBLOCK_BAD_PIXEL_FORMAT, "{pixel_format:?}");
                assert_eq!(report, REPORT);
                assert!(blocks.iter().all(|&b| b == 7), "no block written");
                continue;
            }
            let pixels = Pixels::packed(&data, size.0, size.1, pixel_format);
            for (effort, rust_effort) in efforts {
                let settings = pnblock_bc6h_settings {
                    format,
                    effort,
                    ..SETTINGS
                };
                let rust = Settings::for_format(rust_format, rust_effort).unwrap();
                let (want, report) = Encoder::new(rust).encode_to_vec(pixels).unwrap();
                let (got, made) = encoded(&settings, &image, &PARAMS);
                assert!(got == want, "{settings:?} {pixel_format:?}: the blocks");
                assert_eq!(made, expected(&report), "{settings:?} {pixel_format:?}");
            }
        }
    }
}

/// Neither the params nor the report has to be given, and the settings do,
/// as they name the format.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn only_the_settings_are_needed() {
    let size = (8, 8);
    let data = picture(size, PixelFormat::Rgba16f);
    let image = source(&data, size, RGBA16F);
    let (want, _) = encoded(&SETTINGS, &image, &PARAMS);
    let mut got = vec![7; want.len()];
    let mut encode = |settings: *const pnblock_bc6h_settings| {
        // SAFETY: the pixels and the blocks are live, and the rest is NULL
        // or this test's own.
        let status = unsafe {
            pnblock_bc6h_encode(
                settings,
                &raw const image,
                got.as_mut_ptr(),
                got.len(),
                null(),
                null_mut(),
            )
        };
        (status, got.clone())
    };
    assert_eq!(encode(null()), (PNBLOCK_INVALID_ARGUMENT, vec![7; 64]));
    assert_eq!(encode(&SETTINGS), (PNBLOCK_OK, want));
}

/// A block of numbers that a format lacks decodes to exactly what the header
/// says it holds in their place, and nothing of it counts as error.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn numbers_a_format_lacks_are_changed_as_the_header_says() {
    // 65,504 and what lies below 0 as far.
    const MOST: [u16; 2] = [0x7BFF, 0xFBFF];
    // Each number, and what the unsigned format and the signed hold for it.
    let halves: [(u16, [u16; 2]); 8] = [
        (0x7E00, [0; 2]),
        (0xFE01, [0; 2]),
        (0x7C00, [MOST[0]; 2]),
        (0xFC00, [0, MOST[1]]),
        (0xBC00, [0, 0xBC00]),
        (0x8001, [0, 0x8001]),
        (0x3C01, [0x3C01; 2]),
        (MOST[0], [MOST[0]; 2]),
    ];
    let floats: [(f32, [u16; 2]); 9] = [
        (f32::NAN, [0; 2]),
        (f32::INFINITY, [MOST[0]; 2]),
        (f32::NEG_INFINITY, [0, MOST[1]]),
        (65_536.0, [MOST[0]; 2]),
        (-1e30, [0, MOST[1]]),
        (-1.0, [0, 0xBC00]),
        (0.1, [0x2E66; 2]),
        // A step is 1/1,024 from 1 on.
        (1.0 + 0.4 / 1024.0, [0x3C00; 2]),
        (1.0 + 0.6 / 1024.0, [0x3C01; 2]),
    ];
    // Green is 1, and alpha the number too, which is not read.
    let halves = halves.map(|(n, held)| {
        let pixel = [n, 0x3C00, n, n].map(u16::to_le_bytes).concat();
        (RGBA16F, pixel, held)
    });
    let floats = floats.map(|(n, held)| {
        let pixel = [n, 1.0, n, n].map(f32::to_le_bytes).concat();
        (RGBA32F, pixel, held)
    });
    for (from, pixel, held) in halves.into_iter().chain(floats) {
        let data = pixel.repeat(16);
        let image = source(&data, (4, 4), from);
        for (format, held) in [UFLOAT, SFLOAT].into_iter().zip(held) {
            for effort in 1..=4 {
                let settings = pnblock_bc6h_settings {
                    format,
                    effort,
                    ..SETTINGS
                };
                let (blocks, report) = encoded(&settings, &image, &PARAMS);
                let mut decoded = vec![0; 16 * 8];
                let out = target(&mut decoded, (4, 4), 0, RGBA16F);
                assert_eq!(decode(format, &blocks, &out, None), PNBLOCK_OK);
                let want = [held, 0x3C00, held, 0x3C00].map(u16::to_le_bytes).concat();
                assert_eq!(decoded, want.repeat(16), "{pixel:02x?} {settings:?}");
                let exact = pnblock_bc6h_report {
                    psnr: f64::INFINITY,
                    pixels: 16,
                    blocks: 1,
                    ..REPORT
                };
                assert_eq!(report, exact, "{pixel:02x?} {settings:?}");
            }
        }
    }
}

/// An encode writes every block into memory nobody has written, and reads
/// none of it first, as BC7's does.
#[test]
fn fresh_memory_is_written_and_never_read() {
    let signed = pnblock_bc6h_settings {
        format: SFLOAT,
        ..SETTINGS
    };
    // As few blocks as reach all of it: more takes Miri many minutes.
    for (size, settings, pixels, flags) in [
        ((5, 3), SETTINGS, RGBA16F, 0),
        ((4, 7), signed, RGBA32F, PNBLOCK_FLIP_ROWS),
    ] {
        let data = picture(size, PIXELS[pixels as usize - 1]);
        let image = source(&data, size, pixels);
        let len = Format::Bc6hUfloat.blocks_len(size.0, size.1).unwrap();
        let params = pnblock_encode_params { flags, ..PARAMS };
        let fresh = Fresh::new(len);
        // SAFETY: the pixels are live, and the blocks `len` writable bytes.
        let status = unsafe {
            pnblock_bc6h_encode(
                &raw const settings,
                &raw const image,
                fresh.0.as_ptr(),
                len,
                &raw const params,
                null_mut(),
            )
        };
        assert_eq!(status, PNBLOCK_OK);
        let got = fresh.read(0, len);
        if !cfg!(miri) {
            assert_eq!(got, encoded(&settings, &image, &params).0);
        }
    }
}

/// A flipped encode gives the blocks and the report of the flipped image, at
/// heights that end within a block and within a band, packed and not.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn a_flipped_encode_is_the_flipped_images() {
    let flipped = pnblock_encode_params {
        flags: PNBLOCK_FLIP_ROWS,
        ..PARAMS
    };
    for size in [(9, 1), (8, 4), (13, 16), (30, 17), (21, 50), (90, 33)] {
        for (format, value) in [(UFLOAT, RGBA16F), (SFLOAT, RGBA32F)] {
            let settings = pnblock_bc6h_settings { format, ..SETTINGS };
            let pixels = PIXELS[value as usize - 1];
            let row = pixels.row_bytes(size.0).unwrap();
            let data = picture(size, pixels);
            let turned: Vec<u8> = data.rchunks_exact(row).flatten().copied().collect();
            let want = encoded(&settings, &source(&turned, size, value), &PARAMS);
            for pad in [0, 11] {
                let data = padded(&data, row, pad);
                let image = pnblock_pixels {
                    stride: row + pad,
                    // The last row needs no padding.
                    size: data.len() - pad,
                    ..source(&data, size, value)
                };
                let got = encoded(&settings, &image, &flipped);
                assert!(got.0 == want.0, "{size:?} {pixels:?}: the blocks");
                assert_eq!(got.1, want.1, "{size:?} {pixels:?}");
            }
        }
    }
}

/// An encode on a pool gives the blocks and the report of one on the
/// caller's thread alone, flipped and not, where the image is large enough
/// to share and where it isn't.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn an_encode_on_a_pool_is_the_callers_alone() {
    let pool = Pool::new(3);
    for (size, effort) in [
        // More than 2,048 blocks, which is what is shared: in five bands, in
        // three, narrow; and few.
        ((260, 530), 1),
        ((260, 270), 4),
        ((5, 9000), 2),
        ((37, 21), 4),
    ] {
        for (format, value, pad) in [(UFLOAT, RGBA16F, 0), (SFLOAT, RGBA32F, 5)] {
            let settings = pnblock_bc6h_settings {
                format,
                effort,
                ..SETTINGS
            };
            let pixels = PIXELS[value as usize - 1];
            let row = pixels.row_bytes(size.0).unwrap();
            let data = padded(&picture(size, pixels), row, pad);
            let image = pnblock_pixels {
                stride: row + pad,
                ..source(&data, size, value)
            };
            for flags in [0, PNBLOCK_FLIP_ROWS] {
                let params = pnblock_encode_params { flags, ..PARAMS };
                let want = encoded(&settings, &image, &params);
                let params = pnblock_encode_params {
                    pool: pool.0,
                    ..params
                };
                let got = encoded(&settings, &image, &params);
                let what = format!("{size:?} {settings:?} flags {flags}");
                assert!(got.0 == want.0, "{what}: the blocks");
                assert_eq!(got.1, want.1, "{what}");
            }
        }
    }
}

/// Bands encoded in any order make the whole image's blocks. What they count
/// adds up to its counts, and their errors to its error but for rounding,
/// which gives its PSNR as the guide says.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn bands_make_the_whole_image() {
    let size = (46, 37);
    let data = picture(size, PixelFormat::Rgba16f);
    let (row, across) = (size.0 as usize * 8, size.0.div_ceil(4) as usize * 16);
    let settings = pnblock_bc6h_settings {
        effort: 3,
        ..SETTINGS
    };
    let (want, whole) = encoded(&settings, &source(&data, size, RGBA16F), &PARAMS);
    let mut got = vec![0; want.len()];
    let (mut pixels, mut count, mut error, mut worst) = (0, 0, 0.0, 0.0f64);
    let bands = data.chunks(8 * row).zip(got.chunks_mut(2 * across));
    for (rows, blocks) in bands.rev() {
        let band = source(rows, (size.0, (rows.len() / row) as u32), RGBA16F);
        let (status, report) = run(&settings, &band, blocks, &PARAMS);
        assert_eq!(status, PNBLOCK_OK);
        pixels += report.pixels;
        count += report.blocks;
        error += report.error;
        worst = worst.max(report.worst);
    }
    assert!(got == want, "the blocks");
    assert_eq!((pixels, count), (whole.pixels, whole.blocks));
    assert_eq!(worst.to_bits(), whole.worst.to_bits());
    assert!((error / whole.error - 1.0).abs() < 1e-12);
    let psnr = 10.0 * (65_535.0 * 65_535.0 * (3 * pixels) as f64 / error).log10();
    assert!((psnr - whole.psnr).abs() < 1e-9);
}

/// An image with no pixels encodes to no blocks, which match it exactly.
#[test]
fn an_empty_image_encodes() {
    let none = pnblock_bc6h_report {
        psnr: f64::INFINITY,
        ..REPORT
    };
    for size in [(0, 5), (5, 0), (0, 0)] {
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let params = pnblock_encode_params { flags, ..PARAMS };
            let image = source(&[], size, RGBA16F);
            let made = run(&SETTINGS, &image, &mut [], &params);
            assert_eq!(made, (PNBLOCK_OK, none), "{size:?}");
        }
    }
}

/// An image with several things wrong is refused for the same one whichever
/// way its rows go.
#[test]
fn a_flipped_image_is_refused_as_an_upright_one() {
    let size = (16, 24);
    let data = picture(size, PixelFormat::Rgba16f);
    let size_wrong = pnblock_pixels {
        size: 1,
        ..source(&data, size, RGBA16F)
    };
    let stride_too = pnblock_pixels {
        stride: 1,
        ..size_wrong
    };
    let format_too = pnblock_pixels {
        format: RGBA8,
        ..stride_too
    };
    let right = 4 * 6 * 16;
    for (want, pixels, len) in [
        (PNBLOCK_BAD_PIXEL_FORMAT, format_too, 16),
        (PNBLOCK_BAD_BLOCKS_SIZE, stride_too, 16),
        (PNBLOCK_BAD_STRIDE, stride_too, right),
        (PNBLOCK_BAD_PIXELS_SIZE, size_wrong, right),
    ] {
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let params = pnblock_encode_params { flags, ..PARAMS };
            let mut blocks = vec![7; len];
            let status = run(&SETTINGS, &pixels, &mut blocks, &params).0;
            assert_eq!(status, want, "{pixels:?} {len} {flags}");
        }
    }
}

/// Each refusal, flipped and not, with neither the blocks nor the report
/// touched.
#[test]
fn an_encode_refuses_what_is_wrong() {
    let size = (16, 24);
    let data = picture(size, PixelFormat::Rgba16f);
    let good = source(&data, size, RGBA16F);
    let bad = PNBLOCK_INVALID_ARGUMENT;
    let len = 4 * 6 * 16;
    for flags in [0, PNBLOCK_FLIP_ROWS] {
        let params = pnblock_encode_params { flags, ..PARAMS };
        let refused = |want, settings, pixels, len: usize, params| {
            let mut blocks = vec![7; len];
            let before = pnblock_bc6h_report {
                error: 1.0,
                worst: 2.0,
                psnr: 3.0,
                pixels: 4,
                blocks: 5,
                ..REPORT
            };
            let (status, after) = run_over(before, &settings, &pixels, &mut blocks, &params);
            assert_eq!(status, want, "{settings:?} {pixels:?} {params:?}");
            assert!(blocks.iter().all(|&b| b == 7), "no block written");
            assert_eq!(after, before, "no report written");
        };
        let of_format = |format| pnblock_bc6h_settings { format, ..SETTINGS };
        for (want, settings) in [
            // A zeroed struct names no format.
            (bad, of_format(0)),
            (bad, of_format(12)),
            (PNBLOCK_NO_ENCODER, of_format(UFLOAT - 1)),
            (PNBLOCK_NO_ENCODER, of_format(BC7)),
            // The yardstick of the Rust API's efforts is no effort here.
            (
                bad,
                pnblock_bc6h_settings {
                    effort: 5,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_bc6h_settings {
                    struct_size: 8,
                    ..SETTINGS
                },
            ),
        ] {
            refused(want, settings, good, len, params);
        }
        for (want, pixels) in [
            (bad, pnblock_pixels { format: 0, ..good }),
            (
                bad,
                pnblock_pixels {
                    reserved: 1,
                    ..good
                },
            ),
            (
                bad,
                pnblock_pixels {
                    data: null(),
                    ..good
                },
            ),
            (
                bad,
                pnblock_pixels {
                    struct_size: 8,
                    ..good
                },
            ),
            (
                PNBLOCK_BAD_STRIDE,
                pnblock_pixels {
                    stride: 127,
                    ..good
                },
            ),
            (
                PNBLOCK_BAD_PIXELS_SIZE,
                pnblock_pixels {
                    size: data.len() - 1,
                    ..good
                },
            ),
            (
                PNBLOCK_TOO_LARGE,
                pnblock_pixels {
                    stride: 1 << 62,
                    ..good
                },
            ),
            // Integers where BC6H takes floats.
            (
                PNBLOCK_BAD_PIXEL_FORMAT,
                pnblock_pixels {
                    format: RGBA8,
                    ..good
                },
            ),
        ] {
            refused(want, SETTINGS, pixels, len, params);
        }
        for len in [0, len - 16, len + 16] {
            refused(PNBLOCK_BAD_BLOCKS_SIZE, SETTINGS, good, len, params);
        }
        for params in [
            pnblock_encode_params {
                flags: flags | 2,
                ..params
            },
            pnblock_encode_params {
                reserved: 1,
                ..params
            },
            pnblock_encode_params {
                struct_size: 16,
                ..params
            },
            pnblock_encode_params {
                pool: std::ptr::without_provenance(3),
                ..params
            },
        ] {
            refused(bad, SETTINGS, good, len, params);
        }
        // A report that cannot be written fails the call before the encode.
        let mut blocks = vec![7; len];
        let report = pnblock_bc6h_report {
            struct_size: 40,
            ..REPORT
        };
        let (status, _) = run_over(report, &SETTINGS, &good, &mut blocks, &params);
        assert_eq!(status, bad);
        assert!(blocks.iter().all(|&b| b == 7), "no block written");
    }
    // Blocks that lie in the pixels.
    let mut shared = data.clone();
    let pixels = source(&shared, size, RGBA16F);
    // SAFETY: refused before either is read or written.
    let status = unsafe {
        pnblock_bc6h_encode(
            &SETTINGS,
            &raw const pixels,
            shared.as_mut_ptr(),
            len,
            null(),
            null_mut(),
        )
    };
    assert_eq!(status, bad);
    assert!(shared == data, "nothing written");
}
