//! Hooks for measures of error that are not a weight a channel.
//!
//! They are behind the `unstable-measure` feature and outside semantic
//! versioning: they may change or go in any release. Only the reference
//! effort fits by them so far, here. Two are built: a form across the
//! colours that weighs luma above chroma ([`Measure::PERCEPTUAL`]), and
//! colour counted by how much of it can show ([`Measure::visible`]).
//!
//! # Luma above chroma
//!
//! Rec. 709 (ITU-R BT.709-6, items 3.2 and 3.3) defines luma and two colour
//! differences of a colour's values as stored, not of linear light:
//!
//! ```text
//! Y  = 0.2126 R + 0.7152 G + 0.0722 B
//! Pb = (B - Y) / 1.8556            Pr = (R - Y) / 1.5748
//! ```
//!
//! where the divisors scale each difference to the range of luma's half.
//! For a texel whose decode less its value is `dR, dG, dB, dA`, the form
//! counts
//!
//! ```text
//! dY^2 + c_b dPb^2 + c_r dPr^2 + dA^2 / 3
//! ```
//!
//! with chroma weighted down by `c_b` and `c_r`, under 1. Alpha counts a
//! third of a grey error of its size, as under the uniform metric, where a
//! grey error is one in each of three channels and alpha's is one in one.
//!
//! In whole numbers it is `|T d|^2 + a dA^2` for three rows `T`: luma's
//! coefficients in 512ths, rounded so that they sum to 512 ([`LUMA`], each
//! within 0.15% of the standard's), and the two differences `512 B - Y`
//! and `512 R - Y` of those, each times `sqrt(c) / 1.8556` or
//! `sqrt(c) / 1.5748` and rounded with their sum held at 0, so that a grey
//! error has no chroma. A grey error of one code value is `512^2` in luma,
//! and alpha's weight `a` is a third of that ([`ALPHA`]). `T` has full rank,
//! so the form is positive definite whatever the weights, and its matrix
//! over the colours is `T^T T`.
//!
//! The weights are tuned on SSIMULACRA 2 ([`CHROMA`]): with the reference
//! effort, on 256-pixel crops of 41 colour textures, blue 0.5 and red 0.25
//! gave SSIMULACRA 2 0.70 more than the uniform metric in the mean, 31
//! crops more and 8 less, and luma PSNR 3.9 dB more for 1.0 dB less of RGB
//! PSNR. Weights over 1 lost to the uniform metric there; more on red than
//! on blue lost at every weight tried.
//!
//! # Colour by what shows
//!
//! A texel's colour error is taken `A` times and its alpha error 255 times,
//! for `A` the largest alpha among the texel and its eight neighbours (the
//! 3x3 square, cut at the image's edge). With straight alpha, filtering
//! blends a clear texel's colour into the opaque texel beside it, so its
//! colour shows round a cut-out as a halo; only a texel that is clear with
//! every neighbour clear never shows. Its colour then counts nothing, and
//! it takes the colour, of those as good for its alpha, nearest the mean of
//! its subset's colours as much as each shows. The rows above and below
//! the rows encoded count where the image has them ([`encode`]).

#[cfg(test)]
mod tests;

use core::ops::Range;

use crate::bc7::encode::fit::{self, Measure as Form};
use crate::bc7::encode::perceptual;
use crate::bc7::encode::plane::weighed::float;
use crate::bc7::encode::visible::Visible;
use crate::bc7::encode::{Effort, Metric, Report, analytic, exhaustive};
use crate::encode::color::source::Order;
use crate::encode::color::texels::Texels;
use crate::encode::size::readable;
use crate::error::Error;
use crate::format::Format;
use crate::level::Level;
use crate::pixels::Pixels;

/// Rec. 709's luma coefficients for red, green and blue, in 512ths: 0.2126,
/// 0.7152 and 0.0722 rounded so that they sum to 512.
pub const LUMA: [i32; 3] = [109, 366, 37];

/// Rec. 709's divisors of the blue and the red colour difference.
const DIVISORS: [f64; 2] = [1.8556, 1.5748];

/// The weights on the blue and the red colour difference, luma's being 1,
/// as tuned on SSIMULACRA 2: see the module's account.
pub const CHROMA: [f64; 2] = [0.5, 0.25];

/// Alpha's weight in luma above chroma: a third of a grey error of one code
/// value, `512^2 / 3`, rounded.
pub const ALPHA: u32 = 87_381;

/// The most an entry of [`Color::Rows`]' rows may be either way.
///
/// It is over ten times what luma above chroma's take, and far enough under
/// what the fits' sums of 64 bits hold for any pixels, with colour counted
/// by what shows. [`Measure::perceptual`]'s rows are within it for weights
/// up to 256.
pub const MOST_ROW: u32 = 1 << 12;

/// How colour error is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// Each channel's squared error times its weight: red, green, blue and
    /// alpha, as [`Metric::Weights`](crate::Metric::Weights) counts it.
    Weights([u16; 4]),
    /// The sum of the squares of the dot products of `rows` with a texel's
    /// colour differences, and alpha's squared error times `alpha`.
    Rows {
        /// Three rows over red, green and blue, each entry within
        /// [`MOST_ROW`] either way.
        rows: [[i32; 3]; 3],
        /// Alpha's weight.
        alpha: u32,
    },
}

/// What a measured encode counts as error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measure {
    /// How colour error is counted.
    pub color: Color,
    /// Whether colour error is counted by how much of it can show: see the
    /// module's account.
    pub visible: bool,
}

impl Measure {
    /// Squared error, every channel alike.
    pub const UNIFORM: Self = Self {
        color: Color::Weights([1; 4]),
        visible: false,
    };

    /// Luma above chroma, with the weights [`CHROMA`] tuned on SSIMULACRA 2:
    /// [`Measure::perceptual`] of them.
    pub const PERCEPTUAL: Self = Self {
        color: Color::Rows {
            rows: [LUMA, [-42, -139, 181], [128, -116, -12]],
            alpha: ALPHA,
        },
        visible: false,
    };

    /// Luma above chroma, with the weights `blue` and `red` on Rec. 709's
    /// two colour differences as the standard scales them, luma's being 1:
    /// see the module's account. Weights up to 256 keep its rows within
    /// [`MOST_ROW`].
    #[must_use]
    pub fn perceptual(blue: f64, red: f64) -> Self {
        Self {
            color: Color::Rows {
                rows: perceptual_rows(blue, red),
                alpha: ALPHA,
            },
            visible: false,
        }
    }

    /// This measure with colour counted by how much of it can show: for
    /// alpha that is opacity. Where alpha is data, as a mask's is, colour
    /// under it counts all the same.
    #[must_use]
    pub const fn visible(mut self) -> Self {
        self.visible = true;
        self
    }

    /// The form over red, green, blue and alpha.
    ///
    /// # Panics
    ///
    /// Where an entry of [`Color::Rows`]' rows passes [`MOST_ROW`] either
    /// way.
    fn form(&self) -> [[i64; 4]; 4] {
        let mut form = [[0i64; 4]; 4];
        match self.color {
            Color::Weights(weights) => {
                for (c, weight) in weights.into_iter().enumerate() {
                    form[c][c] = i64::from(weight);
                }
            }
            Color::Rows { rows, alpha } => {
                assert!(
                    rows.as_flattened()
                        .iter()
                        .all(|entry| entry.unsigned_abs() <= MOST_ROW),
                    "rows whose entries are within {MOST_ROW} either way"
                );
                for (c, line) in form.iter_mut().enumerate().take(3) {
                    for (d, entry) in line.iter_mut().enumerate().take(3) {
                        *entry = rows
                            .iter()
                            .map(|row| i64::from(row[c]) * i64::from(row[d]))
                            .sum();
                    }
                }
                form[3][3] = i64::from(alpha);
            }
        }
        form
    }
}

/// The three rows of luma above chroma, with the weights `blue` and `red`
/// on the two colour differences: see the module's account.
#[must_use]
pub fn perceptual_rows(blue: f64, red: f64) -> [[i32; 3]; 3] {
    let total: i32 = LUMA.iter().sum();
    // The differences of the luma in whole numbers: 512 B - Y and 512 R - Y.
    let differences = [
        [-LUMA[0], -LUMA[1], total - LUMA[2]],
        [total - LUMA[0], -LUMA[1], -LUMA[2]],
    ];
    let mut rows = [LUMA, [0; 3], [0; 3]];
    for (side, (weight, divisor)) in [blue, red].into_iter().zip(DIVISORS).enumerate() {
        let scale = float::sqrt(weight) / divisor;
        let difference = differences[side];
        // The channel the difference is of takes what rounding leaves, so
        // that the row sums to 0.
        let own = if side == 0 { 2 } else { 0 };
        let mut row = [0i32; 3];
        for c in (0..3).filter(|&c| c != own) {
            row[c] = float::round(f64::from(difference[c]) * scale) as i32;
        }
        row[own] = -row.iter().sum::<i32>();
        rows[side + 1] = row;
    }
    rows
}

/// The alpha of the pixel `x` across and `y` down in `pixels`.
fn alpha_at(pixels: &Pixels<'_>, x: usize, y: usize) -> u8 {
    match Order::of(pixels) {
        Order::Rgba | Order::Bgra => pixels.data[y * pixels.stride + 4 * x + 3],
        Order::Rgb => 255,
    }
}

/// How much of the pixel `x` across and `y` down in `pixels` can show: the
/// largest alpha among it and its eight neighbours that the image has.
#[must_use]
pub fn visibility(pixels: &Pixels<'_>, x: u32, y: u32) -> u8 {
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let (x, y) = (x as usize, y as usize);
    let mut most = 0;
    for row in y.saturating_sub(1)..(y + 2).min(height) {
        for column in x.saturating_sub(1)..(x + 2).min(width) {
            most = most.max(alpha_at(pixels, column, row));
        }
    }
    most
}

/// The rows `rows` of the image `pixels`, as an image of their own.
fn band<'a>(pixels: &Pixels<'a>, rows: &Range<u32>) -> Pixels<'a> {
    let from = rows.start as usize * pixels.stride;
    Pixels {
        data: &pixels.data[from.min(pixels.data.len())..],
        height: rows.end - rows.start,
        ..*pixels
    }
}

/// Checks the sizes an encode of the rows `rows` of `pixels` into `blocks`
/// takes, as [`Encoder::encode`](crate::bc7::Encoder::encode) checks them, and
/// gives the blocks across.
fn check(pixels: &Pixels<'_>, rows: &Range<u32>, blocks: &[u8]) -> Result<usize, Error> {
    readable(Format::Bc7, pixels)?;
    let (width, height) = (pixels.width, pixels.height);
    assert!(
        rows.start <= rows.end && rows.end <= height,
        "the rows lie within the image"
    );
    let too_large = Error::TooLarge { width, height };
    let w = usize::try_from(width).or(Err(too_large))?;
    let h = usize::try_from(height).or(Err(too_large))?;
    let across = w.div_ceil(4);
    let down = (rows.end - rows.start).div_ceil(4) as usize;
    let expected = across
        .checked_mul(down)
        .and_then(|count| count.checked_mul(16))
        .ok_or(too_large)?;
    if blocks.len() != expected {
        return Err(Error::Blocks {
            width,
            height: rows.end - rows.start,
            expected,
            found: blocks.len(),
        });
    }
    let row = pixels.format.row_bytes(width).ok_or(too_large)?;
    if pixels.stride < row {
        return Err(Error::Stride {
            width,
            stride: pixels.stride,
            row,
        });
    }
    if pixels.packed {
        let expected = pixels.format.len(width, height, pixels.stride);
        let expected = expected.ok_or(too_large)?;
        if pixels.data.len() != expected {
            return Err(Error::Pixels {
                expected,
                found: pixels.data.len(),
            });
        }
    }
    if h != 0 {
        let expected = pixels
            .stride
            .checked_mul(h - 1)
            .and_then(|above| above.checked_add(row))
            .ok_or(too_large)?;
        if pixels.data.len() < expected {
            return Err(Error::Pixels {
                expected,
                found: pixels.data.len(),
            });
        }
    }
    Ok(across)
}

/// How each pixel of the block whose top left pixel is `left` across and
/// `top` down in `pixels` shows under `measure`, where it counts colour so.
fn shows(pixels: &Pixels<'_>, measure: &Measure, left: usize, top: usize) -> Option<[u8; 16]> {
    measure.visible.then(|| {
        let (width, height) = (pixels.width as usize, pixels.height as usize);
        core::array::from_fn(|pixel| {
            let (x, y) = (left + pixel % 4, top + pixel / 4);
            if x < width && y < height {
                visibility(pixels, x as u32, y as u32)
            } else {
                0
            }
        })
    })
}

/// Encodes the rows `rows` of the image `pixels` into `blocks` as the
/// reference effort does, counting the error by `measure`.
///
/// Every choice a block's alpha allows is fitted as well as the reference
/// fitter can under the measure, and the best kept.
///
/// `blocks` takes the blocks of those rows alone, cut from the first of
/// them. Where the measure counts colour by what shows, a pixel's
/// neighbours are read from the whole image, the rows either side of
/// `rows` too. The report's error is by the measure.
///
/// # Errors
///
/// As [`Encoder::encode`](crate::bc7::Encoder::encode).
///
/// # Panics
///
/// Where `rows` reaches past the image, or where the measure counts colour
/// by rows ([`Color::Rows`]) with an entry past [`MOST_ROW`] either way.
pub fn encode(
    pixels: Pixels<'_>,
    rows: Range<u32>,
    blocks: &mut [u8],
    measure: &Measure,
) -> Result<Report, Error> {
    let across = check(&pixels, &rows, blocks)?;
    let mut report = Report::default();
    if across == 0 || rows.is_empty() {
        return Ok(report);
    }
    let form = measure.form();
    let own = band(&pixels, &rows);
    let (blocks, _) = blocks.as_chunks_mut::<16>();
    for (n, bytes) in blocks.iter_mut().enumerate() {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let texels = Texels::cut(&own, left, top);
        let inner = Form {
            form,
            visible: shows(&pixels, measure, left, rows.start as usize + top),
        };
        let fitted = exhaustive::best_measured(&texels, &inner);
        let (packed, error) = fit::pack_measured(&texels, &fitted.block, &inner);
        debug_assert_eq!(error, fitted.error, "the fit's account against a decode");
        *bytes = packed;
        report.count(fitted.block.mode, texels.mask.count_ones(), error);
        report.weight = report.weight.saturating_add(weight(&texels, &inner));
    }
    Ok(report)
}

/// What the pixels of `texels` weigh under `measure`: their error with each
/// channel off by one, but for what the colours' errors do to one another.
fn weight(texels: &Texels, measure: &Form) -> u64 {
    let form = &measure.form;
    let color = form[0][0] + form[1][1] + form[2][2];
    let alpha = form[3][3];
    let weights = (0..16).filter(|&pixel| texels.has(pixel)).map(|pixel| {
        let (shows, whole) = measure
            .visible
            .map_or((1, 1), |visible| (i64::from(visible[pixel]), 255));
        (shows * color + whole * alpha).unsigned_abs()
    });
    weights.sum()
}

/// How [`encode_default`] counts colour by what shows.
///
/// Each pixel's colour error is taken by a scale from `v`, the largest
/// alpha among it and its eight neighbours, and its alpha error by a scale
/// of its own, both in 32nds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    /// Colour by `32 v / 255`, rounded, and alpha by 32.
    Linear,
    /// Colour by `32 sqrt(v / 255)`, rounded, a shallower slope, and alpha
    /// by 32.
    Root,
    /// Colour by `32 v / 255`, rounded, and alpha by as much, but by no
    /// less than the floor, a number of 32nds.
    Floor(u8),
}

/// Encodes the image `pixels` into `blocks` as [`Effort::Default`] does
/// under `metric`, colour counted by what shows as `visibility` says.
///
/// It runs at the instruction set `level` where it is given and the
/// machine has it, and at the machine's best otherwise.
///
/// A whole block with alpha whose pixels do not all show in full is fitted
/// with each pixel's scales: where none of its colour shows, only its alpha
/// counts. Every other block is fitted as under the metric, so an opaque
/// image is coded as under it. A
/// block's choices are predicted as under the metric. The report's error is
/// in 32nds of the metric's units, a block fitted as under the metric
/// counted so.
///
/// # Errors
///
/// As [`Encoder::encode`](crate::bc7::Encoder::encode).
///
/// # Panics
///
/// Under a metric other than [`Metric::Uniform`] and
/// [`Metric::Perceptual`]: a Scaled block's weights are its scales alone,
/// which stand for those both metrics give a block with alpha, every
/// channel alike.
pub fn encode_default(
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    metric: Metric,
    visibility: Visibility,
    level: Option<Level>,
) -> Result<Report, Error> {
    let across = check(&pixels, &(0..pixels.height), blocks)?;
    if across == 0 || pixels.height == 0 {
        return Ok(Report::default());
    }
    let weigh = perceptual::weigh(metric, Effort::Default);
    assert!(
        matches!(metric, Metric::Uniform | Metric::Perceptual),
        "a metric that counts a block with alpha every channel alike"
    );
    let best = crate::level::best();
    let level = level.and_then(|level| level.within(best)).unwrap_or(best);
    let visible = match visibility {
        Visibility::Linear => Visible::Linear,
        Visibility::Root => Visible::Root,
        Visibility::Floor(floor) => Visible::Floor(floor.min(32)),
    };
    let (blocks, _) = blocks.as_chunks_mut::<16>();
    let mut report = analytic::predict::encode_listed_visible(
        level, &pixels, blocks, across, &weigh, visible, false,
    );
    // Each channel's error in 32nds, at most.
    report.weight = report.pixels * 4 * 32;
    Ok(report)
}

/// The error under `measure` of `decoded`, the decode of the image
/// `pixels` as RGBA8 with rows `4 * width` bytes apart, by the definition:
/// the sum over its pixels, held at what a `u64` holds.
///
/// # Panics
///
/// Where `decoded` is shorter than the image, or where the measure counts
/// colour by rows ([`Color::Rows`]) with an entry past [`MOST_ROW`] either
/// way.
#[must_use]
pub fn error(pixels: Pixels<'_>, decoded: &[u8], measure: &Measure) -> u64 {
    let form = measure.form();
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let mut error = 0u64;
    for top in (0..height).step_by(4) {
        for left in (0..width).step_by(4) {
            let texels = Texels::cut(&pixels, left, top);
            let mut block = [[0u8; 4]; 16];
            for (pixel, value) in block.iter_mut().enumerate() {
                let (x, y) = (left + pixel % 4, top + pixel / 4);
                if x < width && y < height {
                    let at = 4 * (y * width + x);
                    value.copy_from_slice(&decoded[at..at + 4]);
                }
            }
            let inner = Form {
                form,
                visible: shows(&pixels, measure, left, top),
            };
            error = error.saturating_add(inner.error(&texels, &block));
        }
    }
    error
}
