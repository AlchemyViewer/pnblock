//! The measures as defined, and the reference encode under them against
//! the encoder's own and against the definition.

use std::vec;
use std::vec::Vec;

use super::*;
use crate::bc7::encode::{Encoder, Settings};
use crate::encode::color::weigh::Weigh;
use crate::{Decoder, PixelFormat, PixelsMut};

/// An image of `width` by `height` RGBA pixels: a disc of colour on clear
/// pixels whose own colour is noise, with a soft edge, so that some blocks
/// are opaque, some clear and some cut.
fn cut_out(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![0u8; 4 * (width * height) as usize];
    let (cx, cy) = (f64::from(width) / 2.0, f64::from(height) / 2.0);
    let radius = f64::from(width.min(height)) / 2.5;
    let mut state = 5u32;
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let at = 4 * (y * width + x) as usize;
            let distance = ((f64::from(x) - cx).powi(2) + (f64::from(y) - cy).powi(2)).sqrt();
            let alpha = ((radius - distance) * 96.0).clamp(0.0, 255.0) as u8;
            let color = if alpha == 0 {
                [(state >> 8) as u8, (state >> 16) as u8, (state >> 24) as u8]
            } else {
                [
                    (40 + 9 * x) as u8,
                    (200 - 7 * y) as u8,
                    (60 + 3 * (x + y)) as u8,
                ]
            };
            pixels[at..at + 4].copy_from_slice(&[color[0], color[1], color[2], alpha]);
        }
    }
    pixels
}

/// The RGBA8 decode of `blocks`, an image of `width` by `height`.
fn decoded(blocks: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0u8; 4 * (width * height) as usize];
    let pixels = PixelsMut::new(
        &mut out,
        width,
        height,
        4 * width as usize,
        PixelFormat::Rgba8,
    );
    Decoder::reference()
        .decode(Format::Bc7, blocks, pixels)
        .unwrap_or_else(|error| unreachable!("{error}"));
    out
}

fn blocks_of(width: u32, rows: u32) -> Vec<u8> {
    vec![0u8; 16 * (width.div_ceil(4) * rows.div_ceil(4)) as usize]
}

#[test]
fn luma_is_the_standards_and_a_grey_error_has_no_chroma() {
    assert_eq!(LUMA.iter().sum::<i32>(), 512);
    for (ours, theirs) in LUMA.iter().zip([0.2126, 0.7152, 0.0722]) {
        assert!((f64::from(*ours) / 512.0 - theirs).abs() < 0.0015 * theirs.max(0.1));
    }
    for weight in [1.0, 0.5, 0.25, 0.1, 0.02] {
        let rows = perceptual_rows(weight, weight);
        assert_eq!(rows[0], LUMA);
        for row in &rows[1..] {
            assert_eq!(row.iter().sum::<i32>(), 0, "{rows:?}");
        }
    }
}

#[test]
fn the_rows_are_the_standards_luma_and_color_differences() {
    // Against the definition in real numbers, over many differences: within
    // what rounding the rows to whole numbers leaves.
    let (blue, red) = (0.3, 0.6);
    let rows = perceptual_rows(blue, red);
    let mut state = 9u32;
    for _ in 0..1000 {
        let d: [f64; 3] = core::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from((state >> 24) as u8) - 128.0
        });
        let y = 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2];
        let (pb, pr) = ((d[2] - y) / 1.8556, (d[0] - y) / 1.5748);
        let real = y * y + blue * pb * pb + red * pr * pr;
        let ours: f64 = rows
            .iter()
            .map(|row| {
                let dot: f64 = row.iter().zip(&d).map(|(r, d)| f64::from(*r) * d).sum();
                dot * dot
            })
            .sum::<f64>()
            / (512.0 * 512.0);
        assert!(
            (ours - real).abs() <= 0.02 * real + 0.5,
            "{d:?}: {ours} against {real}"
        );
    }
}

#[test]
fn the_form_is_positive_definite_whatever_the_weights() {
    for weight in [1.0, 0.3, 0.05, 0.005] {
        let form = Measure::perceptual(weight, weight).form();
        let m = |c: usize, d: usize| i128::from(form[c][d]);
        let first = m(0, 0);
        let second = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
        let third = m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
            - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
            + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
        assert!(first > 0 && second > 0 && third > 0, "{form:?}");
        assert_eq!(form[3][3], i64::from(ALPHA));
    }
}

#[test]
fn the_tuned_measure_is_the_form_of_the_tuned_weights() {
    assert_eq!(
        Measure::PERCEPTUAL,
        Measure::perceptual(CHROMA[0], CHROMA[1])
    );
    assert_eq!(ALPHA, 512 * 512 / 3);
}

#[test]
fn visibility_is_the_largest_alpha_of_the_three_by_three_square() {
    // 5 by 4, every alpha 0 but one of 200 at (3, 1) and one of 9 at (0, 3).
    let mut pixels = vec![0u8; 4 * 20];
    pixels[4 * (5 + 3) + 3] = 200;
    pixels[4 * 15 + 3] = 9;
    let image = Pixels::rgba8(&pixels, 5, 4, 20);
    let expect = [
        [0, 0, 200, 200, 200],
        [0, 0, 200, 200, 200],
        [9, 9, 200, 200, 200],
        [9, 9, 0, 0, 0],
    ];
    for (y, row) in expect.iter().enumerate() {
        for (x, &shows) in row.iter().enumerate() {
            assert_eq!(visibility(&image, x as u32, y as u32), shows, "({x}, {y})");
        }
    }
    // An image of three bytes a pixel shows everywhere.
    let rgb = [0u8; 3 * 4];
    assert_eq!(visibility(&Pixels::rgb8(&rgb, 2, 2, 6), 1, 1), 255);
}

#[test]
fn the_uniform_measure_makes_the_reference_efforts_bytes() {
    let (width, height) = (10, 7);
    let pixels = cut_out(width, height);
    let image = Pixels::rgba8(&pixels, width, height, 4 * width as usize);
    let mut ours = blocks_of(width, height);
    let report = encode(image, 0..height, &mut ours, &Measure::UNIFORM)
        .unwrap_or_else(|error| unreachable!("{error}"));
    let mut theirs = blocks_of(width, height);
    let encoder = Encoder::new(Settings::new(Effort::Reference));
    let expected = encoder
        .encode(image, &mut theirs)
        .unwrap_or_else(|error| unreachable!("{error}"));
    assert_eq!(ours, theirs);
    assert_eq!(report, expected);
}

#[test]
fn an_encodes_error_is_its_decodes_by_the_definition() {
    let (width, height) = (10, 7);
    let pixels = cut_out(width, height);
    let image = Pixels::rgba8(&pixels, width, height, 4 * width as usize);
    for measure in [
        Measure::PERCEPTUAL,
        Measure::PERCEPTUAL.visible(),
        Measure::UNIFORM.visible(),
    ] {
        let mut blocks = blocks_of(width, height);
        let report = encode(image, 0..height, &mut blocks, &measure)
            .unwrap_or_else(|error| unreachable!("{error}"));
        let decoded = decoded(&blocks, width, height);
        assert_eq!(
            report.error(),
            error(image, &decoded, &measure),
            "{measure:?}"
        );
    }
}

#[test]
fn a_band_sees_the_rows_either_side() {
    // Rows 0 to 8 and 8 to 13 encoded apart, each reading its neighbours
    // in the other, are the whole image encoded at once.
    let (width, height) = (8, 13);
    let pixels = cut_out(width, height);
    let image = Pixels::rgba8(&pixels, width, height, 4 * width as usize);
    let measure = Measure::UNIFORM.visible();
    let mut whole = blocks_of(width, height);
    let report = encode(image, 0..height, &mut whole, &measure)
        .unwrap_or_else(|error| unreachable!("{error}"));
    let mut top = blocks_of(width, 8);
    let mut bottom = blocks_of(width, 5);
    let mut bands =
        encode(image, 0..8, &mut top, &measure).unwrap_or_else(|error| unreachable!("{error}"));
    let lower =
        encode(image, 8..13, &mut bottom, &measure).unwrap_or_else(|error| unreachable!("{error}"));
    bands.merge(&lower);
    top.extend_from_slice(&bottom);
    assert_eq!(top, whole);
    assert_eq!(bands, report);
}

/// Colour counted by what shows codes an opaque image as the default effort
/// does under its metric, every pixel showing in full, its error in 32nds.
#[test]
fn default_by_what_shows_is_the_metrics_where_all_of_it_shows() {
    let (width, height) = (40, 28);
    let mut rgba = cut_out(width, height);
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    for (metric, factor) in [(Metric::Uniform, 32), (Metric::Perceptual, 1)] {
        let mut expected = blocks_of(width, height);
        let settings = Settings::new(Effort::Default).with_metric(metric);
        let report = Encoder::new(settings)
            .encode(pixels, &mut expected)
            .unwrap_or_else(|error| unreachable!("{error}"));
        for visibility in [Visibility::Linear, Visibility::Root, Visibility::Floor(8)] {
            let mut blocks = blocks_of(width, height);
            let made = encode_default(pixels, &mut blocks, metric, visibility, None)
                .unwrap_or_else(|error| unreachable!("{error}"));
            assert!(blocks == expected, "{metric:?}, {visibility:?}");
            assert_eq!(
                made.error,
                factor * report.error,
                "{metric:?}, {visibility:?}"
            );
        }
    }
}

/// Colour counted by what shows makes the same blocks at every instruction
/// set, the fallback included, and its error is each block's decode's: a
/// Scaled block's by its pixels' scales, every other by the metric, in
/// 32nds. On a thread of a large stack, as the lanes' tests are.
#[test]
fn default_by_what_shows_is_alike_at_every_level_and_its_error_its_decodes() {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(every_level_alike)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn every_level_alike() {
    let (width, height) = (64, 28);
    let rgba = cut_out(width, height);
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
    for metric in [Metric::Uniform, Metric::Perceptual] {
        let weigh = perceptual::weigh(metric, Effort::Default);
        for visible in [Visible::Linear, Visible::Root, Visible::Floor(8)] {
            let (blocks, report) = alike_at_every_level(&pixels, &weigh, visible, false);
            let (error, scaled) = error_by_decode(&pixels, &blocks, &weigh, visible);
            assert!(scaled > 0, "some block is fitted with its scales");
            assert_eq!(report.error, error, "{metric:?}, {visible:?}");
        }
    }
}

/// Under exact extremes, colour counted by what shows keeps every pixel at
/// an alpha of 0 or 255 of cut-out images, soft and hard, at every
/// instruction set, the fallback included; it makes the same blocks at
/// every one, and its error is each block's decode's. On a thread of a
/// large stack, as the lanes' tests are.
#[test]
fn default_by_what_shows_keeps_exact_extremes_at_every_level() {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(exact_extremes_kept)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn exact_extremes_kept() {
    let (width, height) = (64, 28);
    for (name, rgba) in [
        ("soft", cut_out(width, height)),
        ("hard", cut_out_hard(width, height)),
    ] {
        let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);
        for metric in [Metric::Uniform, Metric::Perceptual] {
            let weigh = perceptual::weigh(metric, Effort::Default);
            for visible in [Visible::Linear, Visible::Root, Visible::Floor(8)] {
                let (blocks, report) = alike_at_every_level(&pixels, &weigh, visible, true);
                let (error, scaled) = error_by_decode(&pixels, &blocks, &weigh, visible);
                assert!(scaled > 0, "some block is fitted with its scales");
                assert_eq!(report.error, error, "{name}, {metric:?}, {visible:?}");
                let mut lost = Vec::new();
                for (n, bytes) in blocks.iter().enumerate() {
                    let across = width as usize / 4;
                    let (left, top) = (4 * (n % across), 4 * (n / across));
                    let texels = Texels::cut(&pixels, left, top);
                    let decoded = crate::bc7::reference::texels(bytes);
                    for (pixel, decoded) in decoded.iter().enumerate() {
                        let alpha = texels.rgba[pixel][3];
                        if matches!(alpha, 0 | 255) && decoded[3] != alpha {
                            lost.push((n, pixel, alpha, decoded[3]));
                        }
                    }
                }
                assert!(lost.is_empty(), "{name}, {metric:?}, {visible:?}: {lost:?}");
            }
        }
    }
}

/// An image of `width` by `height` RGBA pixels cut out hard: noise of
/// every colour, its alpha 0 or 255 in squares of three pixels that cross
/// the blocks' bounds, and one pixel in eight a little off its square's
/// end, so that many blocks hold pixels at both ends and beside them.
fn cut_out_hard(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = vec![0u8; 4 * (width * height) as usize];
    let mut state = 7u32;
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let at = 4 * (y * width + x) as usize;
            let square = (x / 3).wrapping_mul(0x9E37_79B9) ^ (y / 3).wrapping_mul(0x85EB_CA6B);
            let clear = square.wrapping_mul(0xC2B2_AE35) >> 31 == 0;
            let alpha = match (clear, state >> 29 == 0) {
                (true, false) => 0,
                (true, true) => 2,
                (false, false) => 255,
                (false, true) => 253,
            };
            let color = [(state >> 8) as u8, (state >> 16) as u8, (state >> 24) as u8];
            pixels[at..at + 4].copy_from_slice(&[color[0], color[1], color[2], alpha]);
        }
    }
    pixels
}

/// The blocks and report of the default effort with colour counted by
/// what shows as `visible` scales it, and with `exact`, exact extremes, of
/// the image `pixels`, whose width and height are multiples of four: the
/// same at every instruction set, the fallback included.
fn alike_at_every_level(
    pixels: &Pixels<'_>,
    weigh: &Weigh,
    visible: Visible,
    exact: bool,
) -> (Vec<[u8; 16]>, Report) {
    let across = pixels.width as usize / 4;
    let count = across * (pixels.height as usize / 4);
    let mut first: Option<(Vec<[u8; 16]>, Report)> = None;
    for level in crate::level::every_level() {
        let mut blocks = vec![[0u8; 16]; count];
        let report = analytic::predict::encode_listed_visible(
            level,
            pixels,
            &mut blocks,
            across,
            weigh,
            visible,
            exact,
        );
        match &first {
            None => first = Some((blocks, report)),
            Some(first) => assert!(
                first.0 == blocks && first.1 == report,
                "{visible:?}, exact {exact}, {level:?}"
            ),
        }
    }
    first.unwrap_or_else(|| unreachable!("some level"))
}

/// The error of `blocks`, the image `pixels` encoded with colour counted
/// by what shows as `visible` scales it, by each block's decode: by the
/// scales where some pixel shows less than in full, and by the metric of
/// `weigh` in 32nds otherwise; and how many blocks are counted by their
/// scales.
fn error_by_decode(
    pixels: &Pixels<'_>,
    blocks: &[[u8; 16]],
    weigh: &Weigh,
    visible: Visible,
) -> (u64, usize) {
    let across = pixels.width as usize / 4;
    let mut error = 0;
    let mut scaled = 0;
    for (n, bytes) in blocks.iter().enumerate() {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let texels = Texels::cut(pixels, left, top);
        let decoded = crate::bc7::reference::texels(bytes);
        let scales = visible.scales(pixels, left, top);
        let counted = !texels.opaque() && !scales.full();
        scaled += usize::from(counted);
        let weights = weigh.at(texels.opaque()).weights;
        for (pixel, decoded) in decoded.iter().enumerate() {
            let source = texels.rgba[pixel];
            for channel in 0..4 {
                let d = u64::from(decoded[channel].abs_diff(source[channel]));
                let scale = if !counted {
                    u64::from(weights[channel]) << (5 - weigh.shift.min(5))
                } else if channel == 3 {
                    u64::from(scales.alpha[pixel])
                } else {
                    u64::from(scales.color[pixel])
                };
                error += scale * d * d;
            }
        }
    }
    (error, scaled)
}

/// A block whose colour is one value but at one faint pixel, which shows
/// little and is a code off, is counted as it decodes at every level: its
/// colour plane is nearly flat, and its scatter's terms, far past 2^24
/// about nothing, once rounded its small trace away.
#[test]
fn a_nearly_flat_plane_is_counted_as_it_decodes() {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(faint_pixel)
        .expect("a thread")
        .join()
        .expect("no panic");
}

fn faint_pixel() {
    let weigh = perceptual::weigh(Metric::Uniform, Effort::Default);
    let mut wrong = Vec::new();
    for a in 0..=255u8 {
        let color = [a, 255 - a, a.wrapping_mul(7)];
        // Opaque but at the four pixels of the bottom right, whose alpha of
        // 5 leaves the corner's square seeing only 5: its colour shows by a
        // 32nd or so, and its red is a code off.
        let mut one = vec![0u8; 64];
        for y in 0..4usize {
            for x in 0..4usize {
                let at = 4 * (4 * y + x);
                one[at..at + 3].copy_from_slice(&color);
                one[at + 3] = if x <= 1 || y <= 1 { 255 } else { 5 };
                if x == 3 && y == 3 {
                    one[at] = if a < 255 { a + 1 } else { 254 };
                }
            }
        }
        let image = Pixels::rgba8(&one, 4, 4, 16);
        let texels = Texels::cut(&image, 0, 0);
        for visible in [Visible::Linear, Visible::Root] {
            let scales = visible.scales(&image, 0, 0);
            for level in crate::level::every_level() {
                let mut blocks = vec![[0u8; 16]; 1];
                let report = analytic::predict::encode_listed_visible(
                    level,
                    &image,
                    &mut blocks,
                    1,
                    &weigh,
                    visible,
                    false,
                );
                let decoded = crate::bc7::reference::texels(&blocks[0]);
                let mut error = 0u64;
                for (pixel, decoded) in decoded.iter().enumerate() {
                    for channel in 0..4 {
                        let d = u64::from(decoded[channel].abs_diff(texels.rgba[pixel][channel]));
                        let scale = if channel == 3 {
                            scales.alpha[pixel]
                        } else {
                            scales.color[pixel]
                        };
                        error += u64::from(scale) * d * d;
                    }
                }
                if report.error != error {
                    wrong.push((a, visible, level, report.error, error));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}
