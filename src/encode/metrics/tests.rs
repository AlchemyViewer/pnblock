//! The measures as defined, and the reference encode under them against
//! the encoder's own and against the definition.

use std::vec;
use std::vec::Vec;

use super::*;
use crate::{Decoder, Effort, Encoder, Format, PixelFormat, PixelsMut, Settings};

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
            let colour = if alpha == 0 {
                [(state >> 8) as u8, (state >> 16) as u8, (state >> 24) as u8]
            } else {
                [
                    (40 + 9 * x) as u8,
                    (200 - 7 * y) as u8,
                    (60 + 3 * (x + y)) as u8,
                ]
            };
            pixels[at..at + 4].copy_from_slice(&[colour[0], colour[1], colour[2], alpha]);
        }
    }
    pixels
}

/// The RGBA8 decode of `blocks`, an image of `width` by `height`.
fn decoded(blocks: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0u8; 4 * (width * height) as usize];
    let pixels = PixelsMut::new(&mut out, 4 * width as usize, PixelFormat::Rgba8);
    Decoder::reference()
        .decode(Format::Bc7, blocks, width, height, pixels)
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
fn the_rows_are_the_standards_luma_and_colour_differences() {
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
    let encoder = Encoder::new(&Settings::new(Effort::Reference));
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
