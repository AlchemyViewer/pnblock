//! `pnblock_s3tc_encode` held to the Rust API's encoder of BC1, BC2 and BC3,
//! and each thing it refuses.

use pnblock::s3tc::{Encoder, Mode, Report, Settings};
use pnblock::{Effort, Metric, Pixels, rgtc};

use super::encode::{Pool, padded, picture, source};
use super::rgtc::PARAMS;
use super::*;

const RGB: u32 = pnblock_format::PNBLOCK_FORMAT_BC1_RGB as u32;
const RGBA: u32 = pnblock_format::PNBLOCK_FORMAT_BC1_RGBA as u32;
const BC2: u32 = pnblock_format::PNBLOCK_FORMAT_BC2 as u32;
const BC3: u32 = pnblock_format::PNBLOCK_FORMAT_BC3 as u32;
const BC4: u32 = pnblock_format::PNBLOCK_FORMAT_BC4_UNORM as u32;
const RGB8: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RGB8 as u32;
const BGRA8: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_BGRA8 as u32;
const RG8: u32 = pnblock_pixel_format::PNBLOCK_PIXELS_RG8 as u32;

const SETTINGS: pnblock_s3tc_settings = pnblock_s3tc_settings {
    struct_size: size_of::<pnblock_s3tc_settings>(),
    format: RGBA,
    effort: 1,
    metric: 0,
    weights: [0; 4],
    alpha_cutoff: 0,
    escalation: 0,
    threshold: 0,
    flags: 0,
    reserved: 0,
};

/// Every flag the settings have.
const EVERY_FLAG: u32 = PNBLOCK_S3TC_THRESHOLD
    | PNBLOCK_S3TC_ALPHA_CUTOFF
    | PNBLOCK_S3TC_BLACK
    | PNBLOCK_S3TC_EXACT_EXTREMES
    | PNBLOCK_S3TC_IGNORE_CLEAR_COLOR;

const REPORT: pnblock_s3tc_report = pnblock_s3tc_report {
    struct_size: size_of::<pnblock_s3tc_report>(),
    error: 0,
    worst: 0,
    psnr: 0.0,
    pixels: 0,
    transparent: 0,
    blocks: 0,
    blocks_four: 0,
    blocks_three: 0,
    alpha_blocks_eight: 0,
    alpha_blocks_six: 0,
    over: 0,
    counted: 0,
    reserved: 0,
};

/// `pnblock_s3tc_encode`, with a report.
fn run(
    settings: &pnblock_s3tc_settings,
    pixels: &pnblock_pixels,
    blocks: &mut [u8],
    params: &pnblock_encode_params,
) -> (pnblock_status, pnblock_s3tc_report) {
    run_over(REPORT, settings, pixels, blocks, params)
}

/// `pnblock_s3tc_encode`, its report written over `report`.
fn run_over(
    mut report: pnblock_s3tc_report,
    settings: &pnblock_s3tc_settings,
    pixels: &pnblock_pixels,
    blocks: &mut [u8],
    params: &pnblock_encode_params,
) -> (pnblock_status, pnblock_s3tc_report) {
    // SAFETY: every struct describes live buffers, or is refused before the
    // call uses them.
    let status = unsafe {
        pnblock_s3tc_encode(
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
    settings: &pnblock_s3tc_settings,
    pixels: &pnblock_pixels,
    params: &pnblock_encode_params,
) -> (Vec<u8>, pnblock_s3tc_report) {
    let format = FORMATS[settings.format as usize - 1];
    let len = format.blocks_len(pixels.width, pixels.height);
    let mut blocks = vec![0; len.unwrap()];
    let (status, report) = run(settings, pixels, &mut blocks, params);
    assert_eq!(status, PNBLOCK_OK, "{settings:?} {pixels:?} {params:?}");
    (blocks, report)
}

/// `report` as the C API gives it.
fn expected(report: &Report) -> pnblock_s3tc_report {
    pnblock_s3tc_report {
        error: report.error(),
        worst: report.worst(),
        psnr: report.psnr(),
        pixels: report.pixels(),
        transparent: report.transparent(),
        blocks: report.blocks(),
        blocks_four: report.blocks_of(Mode::Four),
        blocks_three: report.blocks_of(Mode::Three),
        alpha_blocks_eight: report.alpha_blocks_of(rgtc::Mode::Eight),
        alpha_blocks_six: report.alpha_blocks_of(rgtc::Mode::Six),
        over: report.over().unwrap_or(0),
        counted: if report.over().is_some() {
            PNBLOCK_COUNTED_OVER
        } else {
            0
        },
        ..REPORT
    }
}

/// Settings in C of `format` and `effort` beside the same in Rust: each
/// option alone and together, after none.
fn every_setting(
    (format, effort): (u32, u32),
    rust: Settings,
) -> Vec<(pnblock_s3tc_settings, Settings)> {
    let c = pnblock_s3tc_settings {
        format,
        effort,
        ..SETTINGS
    };
    let weights = [1, 4, 2, 9];
    // More than the fits count by: their ratios are rounded.
    let heavy = [60_000, 1, 700, 0];
    vec![
        (c, rust),
        (
            pnblock_s3tc_settings { metric: 1, ..c },
            rust.with_metric(Metric::Perceptual),
        ),
        (
            pnblock_s3tc_settings {
                metric: 2,
                weights,
                ..c
            },
            rust.with_metric(Metric::Weights(weights)),
        ),
        (
            pnblock_s3tc_settings {
                metric: 2,
                weights: heavy,
                ..c
            },
            rust.with_metric(Metric::Weights(heavy)),
        ),
        (
            pnblock_s3tc_settings {
                alpha_cutoff: 200,
                flags: PNBLOCK_S3TC_ALPHA_CUTOFF,
                ..c
            },
            rust.with_alpha_cutoff(200),
        ),
        // No pixel is transparent.
        (
            pnblock_s3tc_settings {
                flags: PNBLOCK_S3TC_ALPHA_CUTOFF,
                ..c
            },
            rust.with_alpha_cutoff(0),
        ),
        (
            pnblock_s3tc_settings {
                flags: PNBLOCK_S3TC_BLACK,
                ..c
            },
            rust.with_black(true),
        ),
        (
            pnblock_s3tc_settings {
                flags: PNBLOCK_S3TC_EXACT_EXTREMES,
                ..c
            },
            rust.with_exact_extremes(true),
        ),
        (
            pnblock_s3tc_settings {
                flags: PNBLOCK_S3TC_IGNORE_CLEAR_COLOR,
                ..c
            },
            rust.with_clear_color_ignored(true),
        ),
        (
            pnblock_s3tc_settings {
                threshold: 20,
                flags: PNBLOCK_S3TC_THRESHOLD,
                ..c
            },
            rust.with_threshold(20),
        ),
        (
            pnblock_s3tc_settings {
                escalation: 4,
                threshold: 20,
                flags: PNBLOCK_S3TC_THRESHOLD,
                ..c
            },
            rust.with_threshold(20).with_escalation(Effort::Default),
        ),
        // What no flag or metric asks for is not read.
        (
            pnblock_s3tc_settings {
                weights,
                alpha_cutoff: 999,
                escalation: 4,
                threshold: 999,
                ..c
            },
            rust,
        ),
        (
            pnblock_s3tc_settings {
                metric: 1,
                alpha_cutoff: 60,
                escalation: 3,
                threshold: 12,
                flags: EVERY_FLAG,
                ..c
            },
            rust.with_metric(Metric::Perceptual)
                .with_alpha_cutoff(60)
                .with_black(true)
                .with_exact_extremes(true)
                .with_clear_color_ignored(true)
                .with_threshold(12)
                .with_escalation(Effort::Fast),
        ),
    ]
}

/// Every format of the family at every effort, with every option, gives the
/// Rust API's blocks and report from each pixel format it is encoded from,
/// and refuses the others.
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
    for format in [RGB, RGBA, BC2, BC3] {
        let rust_format = FORMATS[format as usize - 1];
        for (value, pixel_format) in (1..).zip(PIXELS) {
            let data = picture(size, pixel_format);
            let image = source(&data, size, value);
            if !rust_format.encodes_from(pixel_format) {
                let settings = pnblock_s3tc_settings { format, ..SETTINGS };
                let mut blocks = vec![7; rust_format.blocks_len(size.0, size.1).unwrap()];
                let (status, report) = run(&settings, &image, &mut blocks, &PARAMS);
                assert_eq!(status, PNBLOCK_BAD_PIXEL_FORMAT, "{pixel_format:?}");
                assert_eq!(report, REPORT);
                assert!(blocks.iter().all(|&b| b == 7), "no block written");
                continue;
            }
            let pixels = Pixels::packed(&data, size.0, size.1, pixel_format);
            for (effort, rust_effort) in efforts {
                let rust = Settings::for_format(rust_format, rust_effort).unwrap();
                for (settings, rust) in every_setting((format, effort), rust) {
                    let (want, report) = Encoder::new(rust).encode_to_vec(pixels).unwrap();
                    let (got, made) = encoded(&settings, &image, &PARAMS);
                    assert!(got == want, "{settings:?} {pixel_format:?}: the blocks");
                    assert_eq!(made, expected(&report), "{settings:?} {pixel_format:?}");
                }
            }
        }
    }
}

/// Each option changes what an encode of this image gives, where it applies,
/// and nothing where it doesn't: so the test above would find one that was
/// lost.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn each_option_reaches_the_encoder() {
    let size = (70, 21);
    // Its first rows of blocks black but for a line of colour.
    let mut data = picture(size, PixelFormat::Rgba8);
    for (n, pixel) in data.chunks_mut(4).take(70 * 8).enumerate() {
        if n % 5 != 0 {
            pixel[..3].fill(0);
        }
    }
    // And its next of alphas at both extremes, near them and between, the
    // clear pixels of colours unlike their neighbours'.
    for (n, pixel) in data.chunks_mut(4).enumerate().skip(70 * 8).take(70 * 8) {
        pixel[3] = [0, 5, 128 + (n % 64) as u8, 255, 0, 247, 9][n * 5 % 7];
        if pixel[3] == 0 {
            pixel[..3].copy_from_slice(&[n * 97, n * 57 + 80, n * 31].map(|v| v as u8));
        }
    }
    let image = source(&data, size, RGBA8);
    let mut fell = 0;
    for format in [RGB, RGBA, BC2, BC3] {
        let with = |settings| encoded(&settings, &image, &PARAMS);
        let plain = pnblock_s3tc_settings { format, ..SETTINGS };
        let (blocks, report) = with(plain);
        let metric = with(pnblock_s3tc_settings { metric: 1, ..plain });
        assert!(metric.0 != blocks && metric.1.error != report.error);

        let black = pnblock_s3tc_settings {
            flags: PNBLOCK_S3TC_BLACK,
            ..plain
        };
        let better = with(black).1.error < report.error;
        assert_eq!(better, format == RGB, "black");

        let cutoff = |alpha_cutoff| {
            let flags = PNBLOCK_S3TC_ALPHA_CUTOFF;
            with(pnblock_s3tc_settings {
                alpha_cutoff,
                flags,
                ..plain
            })
        };
        let clear = [0, 128, 200].map(|limit| cutoff(limit).1.transparent);
        if format == RGBA {
            assert!(clear[0] == 0 && clear[1] > 0 && clear[2] > clear[1]);
        } else {
            assert_eq!(clear, [0; 3]);
        }
        assert!(cutoff(128) == (blocks.clone(), report), "the default");

        // An effort may keep the extremes of an image without being asked.
        let exact = (1..=4).any(|effort| {
            let of = |flags| {
                with(pnblock_s3tc_settings {
                    effort,
                    flags,
                    ..plain
                })
            };
            of(PNBLOCK_S3TC_EXACT_EXTREMES) != of(0)
        });
        assert_eq!(exact, format == BC3, "exact extremes");

        let apart = matches!(format, BC2 | BC3);
        let ignored = pnblock_s3tc_settings {
            flags: PNBLOCK_S3TC_IGNORE_CLEAR_COLOR,
            ..plain
        };
        let ignored = with(ignored);
        assert_eq!(ignored.0 != blocks, apart, "clear colour ignored");
        assert_eq!(ignored.1.error < report.error, apart, "and not counted");
        let over = |flags| {
            let threshold = pnblock_s3tc_settings {
                threshold: 40,
                flags: PNBLOCK_S3TC_THRESHOLD | flags,
                ..plain
            };
            with(threshold).1.over
        };
        let fewer = over(PNBLOCK_S3TC_IGNORE_CLEAR_COLOR) < over(0);
        assert_eq!(fewer, apart, "clear colour not held to the threshold");

        let threshold = pnblock_s3tc_settings {
            threshold: 20,
            flags: PNBLOCK_S3TC_THRESHOLD,
            ..plain
        };
        let counted = with(threshold).1;
        assert_eq!(counted.counted, PNBLOCK_COUNTED_OVER);
        assert_eq!((report.counted, report.over), (0, 0));
        assert_eq!(counted.error, report.error, "a count changes no block");
        let escalated = with(pnblock_s3tc_settings {
            escalation: 4,
            ..threshold
        });
        assert!(escalated.1.error < report.error && counted.over > 0);
        assert!(escalated.1.over <= counted.over);
        fell += u32::from(escalated.1.over < counted.over);
    }
    assert!(
        fell > 0,
        "an escalation brings no block under the threshold"
    );
}

/// The first half of each BC3 block is the BC4 that `pnblock_rgtc_encode`
/// writes of the alpha, exact at the extremes and not, and the report counts
/// its modes as that one's does.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn bc3s_alpha_is_the_bc4_of_the_channel() {
    let size = (70, 21);
    let mut seen = [0; 2];
    for (value, pixels) in [(RGBA8, PixelFormat::Rgba8), (BGRA8, PixelFormat::Bgra8)] {
        let mut data = picture(size, pixels);
        for (n, pixel) in data.chunks_mut(4).enumerate().step_by(3) {
            pixel[3] = [0, 255, (n % 251) as u8][n / 3 % 3];
        }
        let image = source(&data, size, value);
        for effort in 0..=4 {
            for (flags, own) in [
                (0, 0),
                (PNBLOCK_S3TC_EXACT_EXTREMES, PNBLOCK_RGTC_EXACT_EXTREMES),
            ] {
                let settings = pnblock_s3tc_settings {
                    format: BC3,
                    effort,
                    flags,
                    ..SETTINGS
                };
                let (blocks, report) = encoded(&settings, &image, &PARAMS);
                let settings = pnblock_rgtc_settings {
                    format: BC4,
                    effort,
                    channel: pnblock_channel::PNBLOCK_CHANNEL_ALPHA as u32,
                    flags: own,
                    ..super::rgtc::SETTINGS
                };
                let mut alpha = vec![0; blocks.len() / 2];
                let (status, of_alpha) = super::rgtc::run(&settings, &image, &mut alpha, &PARAMS);
                assert_eq!(status, PNBLOCK_OK);
                let halves = blocks.chunks(16).map(|block| &block[..8]);
                assert!(halves.eq(alpha.chunks(8)), "{settings:?}");
                let modes = [report.alpha_blocks_eight, report.alpha_blocks_six];
                assert_eq!(modes, [of_alpha.blocks_eight, of_alpha.blocks_six]);
                seen = [seen[0] + modes[0], seen[1] + modes[1]];
            }
        }
    }
    assert!(seen[0] > 0 && seen[1] > 0, "both modes: {seen:?}");
}

/// Neither the params nor the report has to be given, and the settings do,
/// as they name the format.
#[test]
fn only_the_settings_are_needed() {
    let size = (8, 4);
    let data = picture(size, PixelFormat::Rgba8);
    let image = source(&data, size, RGBA8);
    let (want, _) = encoded(&SETTINGS, &image, &PARAMS);
    let mut got = vec![7; want.len()];
    let mut encode = |settings: *const pnblock_s3tc_settings| {
        // SAFETY: the pixels and the blocks are live, and the rest is NULL
        // or this test's own.
        let status = unsafe {
            pnblock_s3tc_encode(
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
    assert_eq!(encode(null()), (PNBLOCK_INVALID_ARGUMENT, vec![7; 16]));
    assert_eq!(encode(&SETTINGS), (PNBLOCK_OK, want));
}

/// The digests the C program holds its encodes to, of the Rust API's.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn the_c_programs_blocks_are_the_rust_apis() {
    let picture = c_picture();
    let image = Pixels::packed(&picture, C_SIZE.0, C_SIZE.1, PixelFormat::Rgba8);
    let blocks = |settings| digest(&Encoder::new(settings).encode_to_vec(image).unwrap().0);
    let digests = [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
    ]
    .map(|effort| {
        [
            blocks(Settings::bc1(effort)),
            blocks(Settings::bc1_alpha(effort)),
            blocks(Settings::bc2(effort)),
            blocks(Settings::bc3(effort)),
        ]
    });
    let expected = [
        [
            0x4ec4_dce8_917d_3d6c,
            0x4b10_ba12_6456_db40,
            0x02e0_87e6_0272_51ec,
            0x5a77_a949_8d28_6632,
        ],
        [
            0xbde7_09fb_d6bc_6bdf,
            0x1186_639b_be95_d00e,
            0x2f40_8c91_2866_952f,
            0xc95f_b4f8_d2fb_0955,
        ],
        [
            0x7543_76e9_5696_c711,
            0xe5d6_dff3_4d53_f401,
            0x867e_c6f1_290a_db32,
            0xe723_6cb6_627f_e3dc,
        ],
        [
            0x6aa4_0ecd_dbeb_e976,
            0xb7d5_4937_7de7_0d4d,
            0xd55c_57a2_8079_2c76,
            0xa386_06b4_3b92_ab97,
        ],
    ];
    assert_eq!(digests, expected, "{digests:#018x?}");
}

/// An encode writes every block into memory nobody has written, and reads
/// none of it first, as BC7's does.
#[test]
fn fresh_memory_is_written_and_never_read() {
    // The threshold and the escalation read the blocks they have written.
    let every = pnblock_s3tc_settings {
        format: RGB,
        metric: 1,
        escalation: 2,
        flags: PNBLOCK_S3TC_BLACK | PNBLOCK_S3TC_THRESHOLD,
        ..SETTINGS
    };
    let bc2 = pnblock_s3tc_settings {
        format: BC2,
        ..SETTINGS
    };
    let bc3 = pnblock_s3tc_settings {
        format: BC3,
        escalation: 2,
        flags: PNBLOCK_S3TC_EXACT_EXTREMES
            | PNBLOCK_S3TC_IGNORE_CLEAR_COLOR
            | PNBLOCK_S3TC_THRESHOLD,
        ..SETTINGS
    };
    // As few blocks as reach all of it: more takes Miri many minutes.
    for (size, settings, pixels, flags) in [
        ((5, 3), SETTINGS, RGBA8, 0),
        ((4, 17), every, RGB8, PNBLOCK_FLIP_ROWS),
        ((5, 3), bc2, RGBA8, 0),
        ((4, 5), bc3, RGBA8, PNBLOCK_FLIP_ROWS),
    ] {
        let data = picture(size, PIXELS[pixels as usize - 1]);
        let image = source(&data, size, pixels);
        let format = FORMATS[settings.format as usize - 1];
        let len = format.blocks_len(size.0, size.1).unwrap();
        let params = pnblock_encode_params { flags, ..PARAMS };
        let fresh = Fresh::new(len);
        // SAFETY: the pixels are live, and the blocks `len` writable bytes.
        let status = unsafe {
            pnblock_s3tc_encode(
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
        for (format, value) in [
            (RGB, RGB8),
            (RGBA, RGBA8),
            (RGBA, BGRA8),
            (BC2, BGRA8),
            (BC3, RGBA8),
        ] {
            let settings = pnblock_s3tc_settings {
                format,
                threshold: 20,
                escalation: 3,
                flags: PNBLOCK_S3TC_THRESHOLD,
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
        // shares; more than 2,048, for the slowest; narrow; and small.
        ((520, 1030), 1),
        ((260, 530), 4),
        ((5, 4500), 4),
        ((37, 21), 4),
    ] {
        for (format, value, pad) in [
            (RGB, RGB8, 0),
            (RGBA, RGBA8, 5),
            (BC2, RGBA8, 0),
            (BC3, BGRA8, 5),
        ] {
            let settings = pnblock_s3tc_settings {
                format,
                effort,
                threshold: 20,
                flags: PNBLOCK_S3TC_THRESHOLD,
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

/// Bands encoded in any order make the whole image's blocks. Their reports
/// add up to its report field by field, and their PSNR gives its as the
/// guide says.
#[test]
#[cfg_attr(miri, ignore = "minutes under Miri")]
fn bands_make_the_whole_image() {
    let size = (46, 37);
    let data = picture(size, PixelFormat::Rgba8);
    let row = size.0 as usize * 4;
    for format in [RGBA, BC2, BC3] {
        let block = FORMATS[format as usize - 1].block_bytes();
        let across = size.0.div_ceil(4) as usize * block;
        let settings = pnblock_s3tc_settings {
            format,
            effort: 3,
            metric: 1,
            threshold: 20,
            flags: PNBLOCK_S3TC_THRESHOLD,
            ..SETTINGS
        };
        let (want, whole) = encoded(&settings, &source(&data, size, RGBA8), &PARAMS);
        let mut got = vec![0; want.len()];
        let mut total = pnblock_s3tc_report {
            counted: PNBLOCK_COUNTED_OVER,
            ..REPORT
        };
        let mut noise = 0.0;
        let bands = data.chunks(8 * row).zip(got.chunks_mut(2 * across));
        for (rows, blocks) in bands.rev() {
            let band = source(rows, (size.0, (rows.len() / row) as u32), RGBA8);
            let (status, report) = run(&settings, &band, blocks, &PARAMS);
            assert_eq!(status, PNBLOCK_OK);
            assert_eq!(report.counted, PNBLOCK_COUNTED_OVER);
            total.error += report.error;
            total.worst = total.worst.max(report.worst);
            total.pixels += report.pixels;
            total.transparent += report.transparent;
            total.blocks += report.blocks;
            total.blocks_four += report.blocks_four;
            total.blocks_three += report.blocks_three;
            total.alpha_blocks_eight += report.alpha_blocks_eight;
            total.alpha_blocks_six += report.alpha_blocks_six;
            total.over += report.over;
            let shown = (report.pixels - report.transparent) as f64;
            noise += shown * 10f64.powf(-report.psnr / 10.0);
        }
        assert!(got == want, "the blocks");
        assert_eq!(whole.transparent > 0, format == RGBA);
        assert!(whole.over > 0);
        let psnr = -10.0 * (noise / (total.pixels - total.transparent) as f64).log10();
        assert!((psnr - whole.psnr).abs() < 1e-9);
        total.psnr = whole.psnr;
        assert_eq!(total, whole);
        assert_eq!(whole.blocks_four + whole.blocks_three, whole.blocks);
        assert_eq!(whole.blocks_three > 0, format == RGBA);
        let of_alpha = if format == BC3 { whole.blocks } else { 0 };
        assert_eq!(whole.alpha_blocks_eight + whole.alpha_blocks_six, of_alpha);
    }
}

/// An image with no pixels encodes to no blocks, which match it exactly.
#[test]
fn an_empty_image_encodes() {
    let none = pnblock_s3tc_report {
        psnr: f64::INFINITY,
        ..REPORT
    };
    let counted = pnblock_s3tc_report {
        counted: PNBLOCK_COUNTED_OVER,
        ..none
    };
    let threshold = pnblock_s3tc_settings {
        flags: PNBLOCK_S3TC_THRESHOLD,
        ..SETTINGS
    };
    let bc3 = pnblock_s3tc_settings {
        format: BC3,
        ..threshold
    };
    for size in [(0, 5), (5, 0), (0, 0)] {
        for flags in [0, PNBLOCK_FLIP_ROWS] {
            let params = pnblock_encode_params { flags, ..PARAMS };
            let image = source(&[], size, RGBA8);
            for (settings, want) in [(SETTINGS, none), (threshold, counted), (bc3, counted)] {
                let made = run(&settings, &image, &mut [], &params);
                assert_eq!(made, (PNBLOCK_OK, want), "{size:?}");
            }
        }
    }
}

/// An image with several things wrong is refused for the same one whichever
/// way its rows go.
#[test]
fn a_flipped_image_is_refused_as_an_upright_one() {
    let size = (16, 24);
    let data = picture(size, PixelFormat::Rgba8);
    let size_wrong = pnblock_pixels {
        size: 1,
        ..source(&data, size, RGBA8)
    };
    let stride_too = pnblock_pixels {
        stride: 1,
        ..size_wrong
    };
    let format_too = pnblock_pixels {
        format: RG8,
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
    let data = picture(size, PixelFormat::Rgba8);
    let good = source(&data, size, RGBA8);
    let bad = PNBLOCK_INVALID_ARGUMENT;
    let len = 4 * 6 * 8;
    let format = |format| pnblock_s3tc_settings { format, ..SETTINGS };
    for flags in [0, PNBLOCK_FLIP_ROWS] {
        let params = pnblock_encode_params { flags, ..PARAMS };
        let refused = |want, settings, pixels, len: usize, params| {
            let mut blocks = vec![7; len];
            let before = pnblock_s3tc_report {
                error: 1,
                worst: 2,
                psnr: 3.0,
                pixels: 4,
                transparent: 5,
                blocks: 6,
                blocks_four: 7,
                blocks_three: 8,
                alpha_blocks_eight: 9,
                alpha_blocks_six: 10,
                over: 11,
                counted: 12,
                reserved: 13,
                ..REPORT
            };
            let (status, after) = run_over(before, &settings, &pixels, &mut blocks, &params);
            assert_eq!(status, want, "{settings:?} {pixels:?} {params:?}");
            assert!(blocks.iter().all(|&b| b == 7), "no block written");
            assert_eq!(after, before, "no report written");
        };
        for (want, settings) in [
            // Weights that count nothing, as a zeroed struct's are.
            (
                bad,
                pnblock_s3tc_settings {
                    metric: 2,
                    ..SETTINGS
                },
            ),
            // Nor does alpha's alone in BC1.
            (
                bad,
                pnblock_s3tc_settings {
                    metric: 2,
                    weights: [0, 0, 0, 1],
                    ..SETTINGS
                },
            ),
            // A zeroed struct names no format.
            (bad, format(0)),
            (bad, format(12)),
            (PNBLOCK_NO_ENCODER, format(BC4)),
            (PNBLOCK_NO_ENCODER, format(BC7)),
            // Their blocks are twice as long.
            (PNBLOCK_BAD_BLOCKS_SIZE, format(BC2)),
            (PNBLOCK_BAD_BLOCKS_SIZE, format(BC3)),
            // The yardstick of the Rust API's efforts is no effort here.
            (
                bad,
                pnblock_s3tc_settings {
                    effort: 5,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    metric: 3,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    escalation: 5,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    alpha_cutoff: 256,
                    flags: PNBLOCK_S3TC_ALPHA_CUTOFF,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    threshold: 256,
                    flags: PNBLOCK_S3TC_THRESHOLD,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    flags: EVERY_FLAG + 1,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    reserved: 1,
                    ..SETTINGS
                },
            ),
            (
                bad,
                pnblock_s3tc_settings {
                    struct_size: 40,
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
            (PNBLOCK_BAD_STRIDE, pnblock_pixels { stride: 63, ..good }),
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
            // Two channels where the family takes three or four.
            (
                PNBLOCK_BAD_PIXEL_FORMAT,
                pnblock_pixels {
                    format: RG8,
                    ..good
                },
            ),
        ] {
            refused(want, SETTINGS, pixels, len, params);
        }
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
        let report = pnblock_s3tc_report {
            struct_size: 96,
            ..REPORT
        };
        let (status, _) = run_over(report, &SETTINGS, &good, &mut blocks, &params);
        assert_eq!(status, bad);
        assert!(blocks.iter().all(|&b| b == 7), "no block written");
    }
    // Blocks that lie in the pixels.
    let mut shared = data.clone();
    let pixels = source(&shared, size, RGBA8);
    // SAFETY: refused before either is read or written.
    let status = unsafe {
        pnblock_s3tc_encode(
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
