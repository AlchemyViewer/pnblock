//! `pnblock_rgtc_encode` held to the Rust API's encoder of BC4 and BC5, and
//! each thing it refuses.

use pnblock::rgtc::{Channel, Encoder, Mode, Report, Settings};
use pnblock::{Effort, Pixels};

use super::encode::{Pool, padded, picture, source};
use super::*;

const BC4: u32 = pnblock_format::PNBLOCK_FORMAT_BC4_UNORM as u32;
const BC4_SNORM: u32 = pnblock_format::PNBLOCK_FORMAT_BC4_SNORM as u32;
const BC5: u32 = pnblock_format::PNBLOCK_FORMAT_BC5_UNORM as u32;
const BC5_SNORM: u32 = pnblock_format::PNBLOCK_FORMAT_BC5_SNORM as u32;
const R8: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_R8 as u32;
const RG8: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RG8 as u32;
const RG16: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RG16 as u32;

pub(super) const SETTINGS: pnblock_rgtc_settings = pnblock_rgtc_settings {
    struct_size: size_of::<pnblock_rgtc_settings>(),
    format: BC4,
    effort: 1,
    channel: 0,
    flags: 0,
};

pub(super) const PARAMS: pnblock_encode_params = pnblock_encode_params {
    struct_size: size_of::<pnblock_encode_params>(),
    pool: null(),
    flags: 0,
    reserved: 0,
};

const REPORT: pnblock_rgtc_report = pnblock_rgtc_report {
    struct_size: size_of::<pnblock_rgtc_report>(),
    error: 0.0,
    worst: 0.0,
    psnr: 0.0,
    pixels: 0,
    blocks: 0,
    blocks_eight: 0,
    blocks_six: 0,
};

/// `pnblock_rgtc_encode`, with a report.
pub(super) fn run(
    settings: &pnblock_rgtc_settings,
    pixels: &pnblock_pixels,
    blocks: &mut [u8],
    params: &pnblock_encode_params,
) -> (pnblock_status, pnblock_rgtc_report) {
    run_over(REPORT, settings, pixels, blocks, params)
}

/// `pnblock_rgtc_encode`, its report written over `report`.
fn run_over(
    mut report: pnblock_rgtc_report,
    settings: &pnblock_rgtc_settings,
    pixels: &pnblock_pixels,
    blocks: &mut [u8],
    params: &pnblock_encode_params,
) -> (pnblock_status, pnblock_rgtc_report) {
    // SAFETY: every struct describes live buffers, or is refused before the
    // call uses them.
    let status = unsafe {
        pnblock_rgtc_encode(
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
    settings: &pnblock_rgtc_settings,
    pixels: &pnblock_pixels,
    params: &pnblock_encode_params,
) -> (Vec<u8>, pnblock_rgtc_report) {
    let format = FORMATS[settings.format as usize - 1];
    let len = format.blocks_len(pixels.width, pixels.height).unwrap();
    let mut blocks = vec![0; len];
    let (status, report) = run(settings, pixels, &mut blocks, params);
    assert_eq!(status, PNBLOCK_OK, "{settings:?} {pixels:?} {params:?}");
    (blocks, report)
}

/// `report` as the C API gives it.
fn expected(report: &Report) -> pnblock_rgtc_report {
    pnblock_rgtc_report {
        error: report.error(),
        worst: report.worst(),
        psnr: report.psnr(),
        pixels: report.pixels(),
        blocks: report.blocks(),
        blocks_eight: report.blocks_of(Mode::Eight),
        blocks_six: report.blocks_of(Mode::Six),
        ..REPORT
    }
}

/// Every format of the two at every effort, of every channel, exact at the
/// extremes and not, gives the Rust API's blocks and report from each pixel
/// format it is encoded from, and refuses the others.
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
    let channels = [
        (0, Channel::Red),
        (1, Channel::Green),
        (2, Channel::Blue),
        (3, Channel::Alpha),
    ];
    let size = (70, 21);
    for format in [BC4, BC4_SNORM, BC5, BC5_SNORM] {
        let rust_format = FORMATS[format as usize - 1];
        for (value, pixel_format) in (1..).zip(PIXELS) {
            let data = picture(size, pixel_format);
            let image = source(&data, size, value);
            if !rust_format.encodes_from(pixel_format) {
                let settings = pnblock_rgtc_settings { format, ..SETTINGS };
                let mut blocks = vec![7; rust_format.blocks_len(size.0, size.1).unwrap()];
                let (status, report) = run(&settings, &image, &mut blocks, &PARAMS);
                assert_eq!(status, PNBLOCK_BAD_PIXEL_FORMAT, "{pixel_format:?}");
                assert_eq!(report, REPORT);
                assert!(blocks.iter().all(|&b| b == 7), "no block written");
                continue;
            }
            let pixels = Pixels::packed(&data, size.0, size.1, pixel_format);
            for (effort, rust_effort) in efforts {
                for (channel, rust_channel) in channels {
                    for flags in [0, PNBLOCK_RGTC_EXACT_EXTREMES] {
                        let settings = pnblock_rgtc_settings {
                            format,
                            effort,
                            channel,
                            flags,
                            ..SETTINGS
                        };
                        let rust = Settings::for_format(rust_format, rust_effort)
                            .unwrap()
                            .with_channel(rust_channel)
                            .with_exact_extremes(flags != 0);
                        let (want, report) = Encoder::new(rust).encode_to_vec(pixels).unwrap();
                        let (got, made) = encoded(&settings, &image, &PARAMS);
                        assert!(got == want, "{settings:?} {pixel_format:?}: the blocks");
                        assert_eq!(made, expected(&report), "{settings:?} {pixel_format:?}");
                    }
                }
            }
        }
    }
}

/// Neither the params nor the report has to be given, and the settings do,
/// as they name the format.
#[test]
fn only_the_settings_are_needed() {
    let size = (8, 8);
    let data = picture(size, PixelFormat::R8);
    let image = source(&data, size, R8);
    let (want, _) = encoded(&SETTINGS, &image, &PARAMS);
    let mut got = vec![7; want.len()];
    let mut encode = |settings: *const pnblock_rgtc_settings| {
        // SAFETY: the pixels and the blocks are live, and the rest is NULL
        // or this test's own.
        let status = unsafe {
            pnblock_rgtc_encode(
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
    assert_eq!(encode(null()), (PNBLOCK_INVALID_ARGUMENT, vec![7; 32]));
    assert_eq!(encode(&SETTINGS), (PNBLOCK_OK, want));
}

/// The digests the C program holds its encodes to, of the Rust API's.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn the_c_programs_blocks_are_the_rust_apis() {
    let picture = c_picture();
    let image = Pixels::packed(&picture, C_SIZE.0, C_SIZE.1, PixelFormat::Rgba8);
    let blocks = |settings: Settings| {
        let encoder = Encoder::new(settings.with_channel(Channel::Green));
        digest(&encoder.encode_to_vec(image).unwrap().0)
    };
    let digests = [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
    ]
    .map(|effort| [blocks(Settings::bc4(effort)), blocks(Settings::bc5(effort))]);
    let expected = [
        [0xde39_8bf3_47aa_473d, 0x020f_576b_88d2_227d],
        [0x2343_164b_b022_0516, 0xa755_73b0_d1ca_34aa],
        [0x0517_6dd8_da11_7026, 0xb581_0691_11b6_f223],
        [0x73cc_eb0b_fc04_ea2e, 0xfe48_b915_a0b7_2641],
    ];
    assert_eq!(digests, expected, "{digests:#018x?}");
}

/// An encode writes every block into memory nobody has written, and reads
/// none of it first, as BC7's does.
#[test]
fn fresh_memory_is_written_and_never_read() {
    let every = pnblock_rgtc_settings {
        format: BC5_SNORM,
        effort: 4,
        flags: PNBLOCK_RGTC_EXACT_EXTREMES,
        ..SETTINGS
    };
    // As few blocks as reach all of it: more takes Miri many minutes.
    for (size, settings, pixels, flags) in [
        ((5, 3), SETTINGS, R8, 0),
        ((4, 17), every, RG16, PNBLOCK_FLIP_ROWS),
    ] {
        let data = picture(size, PIXELS[pixels as usize - 1]);
        let image = source(&data, size, pixels);
        let format = FORMATS[settings.format as usize - 1];
        let len = format.blocks_len(size.0, size.1).unwrap();
        let params = pnblock_encode_params { flags, ..PARAMS };
        let fresh = Fresh::new(len);
        // SAFETY: the pixels are live, and the blocks `len` writable bytes.
        let status = unsafe {
            pnblock_rgtc_encode(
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
        for (format, value) in [(BC4, RGBA8), (BC5, RGBA8), (BC4, R8), (BC5_SNORM, RG16)] {
            let settings = pnblock_rgtc_settings {
                format,
                channel: 1,
                ..SETTINGS
            };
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
        // More than 32,768 blocks, which is what the quickest effort
        // shares; more than 4,096, for the slowest; narrow; and small.
        ((520, 1030), 1),
        ((260, 1030), 4),
        ((5, 9000), 4),
        ((37, 21), 4),
    ] {
        for (format, value, pad) in [(BC4, RGBA8, 0), (BC5, RG8, 5), (BC4_SNORM, R8, 3)] {
            let settings = pnblock_rgtc_settings {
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
    let data = picture(size, PixelFormat::Rg8);
    let (row, across) = (size.0 as usize * 2, size.0.div_ceil(4) as usize * 16);
    let settings = pnblock_rgtc_settings {
        format: BC5,
        effort: 3,
        ..SETTINGS
    };
    let (want, whole) = encoded(&settings, &source(&data, size, RG8), &PARAMS);
    let mut got = vec![0; want.len()];
    let (mut pixels, mut modes, mut error) = (0, [0; 2], 0.0);
    let bands = data.chunks(8 * row).zip(got.chunks_mut(2 * across));
    for (rows, blocks) in bands.rev() {
        let band = source(rows, (size.0, (rows.len() / row) as u32), RG8);
        let (status, report) = run(&settings, &band, blocks, &PARAMS);
        assert_eq!(status, PNBLOCK_OK);
        assert!(report.worst <= whole.worst);
        pixels += report.pixels;
        error += report.error;
        modes[0] += report.blocks_eight;
        modes[1] += report.blocks_six;
    }
    assert!(got == want, "the blocks");
    assert_eq!(pixels, whole.pixels);
    assert_eq!(modes, [whole.blocks_eight, whole.blocks_six]);
    assert_eq!(modes[0] + modes[1], 2 * whole.blocks);
    assert!((error / whole.error - 1.0).abs() < 1e-12);
    let psnr = 10.0 * (255.0 * 255.0 * (2 * pixels) as f64 / error).log10();
    assert!((psnr - whole.psnr).abs() < 1e-9);
}

/// An image with no pixels encodes to no blocks, which match it exactly.
#[test]
fn an_empty_image_encodes() {
    let none = pnblock_rgtc_report {
        psnr: f64::INFINITY,
        ..REPORT
    };
    for size in [(0, 5), (5, 0), (0, 0)] {
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let params = pnblock_encode_params { flags, ..PARAMS };
            let image = source(&[], size, R8);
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
    let data = picture(size, PixelFormat::R8);
    let size_wrong = pnblock_pixels {
        size: 1,
        ..source(&data, size, R8)
    };
    let stride_too = pnblock_pixels {
        stride: 1,
        ..size_wrong
    };
    let format_too = pnblock_pixels {
        format: RG16,
        ..stride_too
    };
    let right = 4 * 6 * 8;
    for (want, pixels, len) in [
        (PNBLOCK_BAD_PIXEL_FORMAT, format_too, 8),
        (PNBLOCK_BAD_BLOCKS_SIZE, stride_too, 8),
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
    let data = picture(size, PixelFormat::R8);
    let good = source(&data, size, R8);
    let bad = PNBLOCK_INVALID_ARGUMENT;
    let len = 4 * 6 * 8;
    for flags in [0, PNBLOCK_FLIP_ROWS] {
        let params = pnblock_encode_params { flags, ..PARAMS };
        let refused = |want, settings, pixels, len: usize, params| {
            let mut blocks = vec![7; len];
            let before = pnblock_rgtc_report {
                error: 1.0,
                worst: 2.0,
                psnr: 3.0,
                pixels: 4,
                blocks: 5,
                blocks_eight: 6,
                blocks_six: 7,
                ..REPORT
            };
            let (status, after) = run_over(before, &settings, &pixels, &mut blocks, &params);
            assert_eq!(status, want, "{settings:?} {pixels:?} {params:?}");
            assert!(blocks.iter().all(|&b| b == 7), "no block written");
            assert_eq!(after, before, "no report written");
        };
        for (want, settings) in [
            // A zeroed struct names no format.
            (
                bad,
                pnblock_rgtc_settings {
                    format: 0,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_rgtc_settings {
                    format: 12,
                    ..SETTINGS
                },
            ),
            (
                PNBLOCK_NO_ENCODER,
                pnblock_rgtc_settings {
                    format: BC7,
                    ..SETTINGS
                },
            ),
            (
                PNBLOCK_NO_ENCODER,
                pnblock_rgtc_settings {
                    format: 1,
                    ..SETTINGS
                },
            ),
            // The yardstick of the Rust API's efforts is no effort here.
            (
                bad,
                pnblock_rgtc_settings {
                    effort: 5,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_rgtc_settings {
                    channel: 4,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_rgtc_settings {
                    flags: 2,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_rgtc_settings {
                    struct_size: 16,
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
            (PNBLOCK_BAD_STRIDE, pnblock_pixels { stride: 15, ..good }),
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
        ] {
            refused(want, SETTINGS, pixels, len, params);
        }
        // Two channels where BC4 takes one.
        let pixels = pnblock_pixels {
            width: 8,
            format: RG8,
            ..good
        };
        refused(
            PNBLOCK_BAD_PIXEL_FORMAT,
            SETTINGS,
            pixels,
            2 * 6 * 8,
            params,
        );
        for len in [0, len - 8, len + 8] {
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
        let report = pnblock_rgtc_report {
            struct_size: 56,
            ..REPORT
        };
        let (status, _) = run_over(report, &SETTINGS, &good, &mut blocks, &params);
        assert_eq!(status, bad);
        assert!(blocks.iter().all(|&b| b == 7), "no block written");
    }
    // Blocks that lie in the pixels.
    let mut shared = data.clone();
    let pixels = source(&shared, size, R8);
    // SAFETY: refused before either is read or written.
    let status = unsafe {
        pnblock_rgtc_encode(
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
