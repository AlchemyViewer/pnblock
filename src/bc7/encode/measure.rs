//! Hooks into the analytical encoder for the repository's own tools,
//! behind the `unstable-measure` feature and outside semantic versioning:
//! they may change or go in any release.
//!
//! The regret tool (`tools/regret`) is what most are for. It needs
//! what an encode does not give: the whole list of choices the predictor
//! made for a block with the error it expected of each and what the
//! expectation was made of, the quick fit of any one choice, and both,
//! and whole encodes, under constants other than the encoder's own. The
//! hooks on one block take sixteen pixels as RGBA in rows from the top
//! left.
//!
//! [`rdo`] runs the pass for size ([`Settings::with_rdo`](crate::bc7::Settings::with_rdo))
//! under settings of the caller's, for the cache's measuring tool.

use crate::bc7::choice::Choice;
use crate::bc7::encode::analytic::predict::{Candidate, MOST};
use crate::bc7::encode::analytic::stats::Stats;
use crate::bc7::encode::analytic::{self, predict};
use crate::bc7::encode::texels::Texels;
use crate::bc7::encode::{Effort, Encoder, Metric, Report, Settings, fit};
use crate::error::Error;
use crate::pixels::Pixels;

mod planes;
pub use planes::{Cluster, MOST_KEPT, Polish, Shape, SubsetPlane, subset_planes};

pub use crate::bc7::encode::analytic::model::{Curve, KNOTS};
pub use crate::bc7::encode::analytic::predict::{Form, Shortlist};
pub use crate::bc7::encode::analytic::{Extremes, Tuning};
pub use crate::bc7::encode::rdo::{
    ABOVE, CANDIDATE_KINDS, Guard, KEPT, LEFT, MOST_BITS, MeanOf, OWN_ABOVE, OWN_LEFT, REFIT_ABOVE,
    REFIT_LEFT, Rdo, Tally, WHOLE_ABOVE, WHOLE_LEFT,
};

/// Mode 6 for an opaque block: three colours, seven bits, alpha held.
pub const M6_HELD: usize = analytic::model::M6_HELD;
/// Mode 6 with its alpha fitted: four channels, eight bits.
pub const M6: usize = analytic::model::M6;
/// A subset of mode 1: three colours, seven bits with the pair's P-bit,
/// three-bit indices.
pub const M1: usize = analytic::model::M1;
/// A subset of mode 3: three colours, eight bits, two-bit indices.
pub const M3: usize = analytic::model::M3;
/// A subset of mode 7: four channels, six bits, two-bit indices.
pub const M7: usize = analytic::model::M7;
/// Mode 5's colours: three channels of seven bits, two-bit indices.
pub const M5_COLOR: usize = analytic::model::M5_COLOR;
/// Mode 5's colours with alpha held among them: two channels.
pub const M5_PAIR: usize = analytic::model::M5_PAIR;
/// Mode 5's lone channel: eight bits, two-bit indices.
pub const M5_LONE: usize = analytic::model::M5_LONE;
/// Mode 4's colours, two-bit indices: three channels of five bits.
pub const M4_COLOR_2: usize = analytic::model::M4_COLOR_2;
/// Mode 4's colours, three-bit indices.
pub const M4_COLOR_3: usize = analytic::model::M4_COLOR_3;
/// Mode 4's colours with alpha held among them, two-bit indices.
pub const M4_PAIR_2: usize = analytic::model::M4_PAIR_2;
/// The same with three-bit indices.
pub const M4_PAIR_3: usize = analytic::model::M4_PAIR_3;
/// Mode 4's lone channel, three-bit indices: six bits.
pub const M4_LONE_3: usize = analytic::model::M4_LONE_3;
/// Mode 4's lone channel, two-bit indices.
pub const M4_LONE_2: usize = analytic::model::M4_LONE_2;
/// A subset of mode 0: three colours, four bits and a P-bit an end,
/// three-bit indices.
pub const M0: usize = analytic::model::M0;
/// A subset of mode 2: three colours, five bits, two-bit indices.
pub const M2: usize = analytic::model::M2;
/// How many kinds of plane the model has a curve for.
pub const KINDS: usize = analytic::model::KINDS;

/// The most choices [`rank`] gives for a block.
pub const CHOICES: usize = MOST;

/// One plane of one subset as the predictor saw it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Part {
    /// The kind of plane, which says which of [`Tuning::model`] was read:
    /// one of [`M6_HELD`] to [`M4_LONE_2`].
    pub kind: u8,
    /// The pixels; none where the part is not there.
    pub n: f32,
    /// The trace of the plane's scatter matrix, times the pixels' count.
    pub trace: f32,
    /// Its largest eigenvalue, times the pixels' count.
    pub l1: f32,
    /// The squared span the spans form reads, each channel's by its
    /// weight: taken only where the tuning's form is [`Form::Spans`].
    pub span: f32,
    /// The sum of the weights of the plane's channels.
    pub weight: f32,
}

impl Part {
    /// The error the spans form predicts for the part, as the encoder
    /// reads it under [`Form::Spans`].
    #[must_use]
    pub fn by_spans(&self) -> f32 {
        predict::Part {
            kind: self.kind,
            n: self.n as u8,
            trace: self.trace,
            l1: self.l1,
            span: self.span,
            weight: self.weight,
        }
        .by_spans()
    }
}

/// A choice as the predictor ranked it.
#[derive(Clone, Copy, Debug)]
pub struct Ranked {
    /// The choice.
    pub choice: Choice,
    /// The squared error the model predicts, each channel's by its weight.
    pub predicted: f32,
    /// The planes the prediction is the sum of: one for mode 6, the
    /// colours and the lone channel for modes 4 and 5, a subset each for
    /// modes of two or three subsets.
    pub parts: [Part; 3],
}

fn texels(rgba: &[[u8; 4]; 16]) -> Texels {
    Texels {
        rgba: *rgba,
        mask: u16::MAX,
    }
}

/// Fills `out` with the choices the predictor lists for the block `rgba`
/// under `metric` and `tuning`, the least predicted error first, and gives
/// how many there are: at most [`CHOICES`], and no more than `out` holds.
pub fn rank(rgba: &[[u8; 4]; 16], metric: Metric, tuning: &Tuning, out: &mut [Ranked]) -> usize {
    let texels = texels(rgba);
    let mut list = [Candidate::NONE; MOST];
    let size = out.len().min(MOST);
    let count = predict::rank_listed(
        &Stats::of(&texels),
        texels.opaque(),
        &weights_of(metric, &texels),
        tuning,
        &mut list[..size],
    );
    for (ranked, candidate) in out.iter_mut().zip(&list[..count]) {
        *ranked = Ranked {
            choice: candidate.choice,
            predicted: candidate.predicted,
            parts: candidate.parts.map(|part| Part {
                kind: part.kind,
                n: f32::from(part.n),
                trace: part.trace,
                l1: part.l1,
                span: part.span,
                weight: part.weight,
            }),
        };
    }
    count
}

/// Runs the predictor over `blocks` as an encode under `metric` and
/// `tuning` runs it, and gives a digest of every block's list.
///
/// The list is as long as [`Tuning::checked`], or [`Tuning::checked_alpha`]
/// for a block with alpha where that is set, and the digest is of its
/// choices and the bits of their predictions. Blocks of one colour, which
/// an encode codes without the predictor, are passed over. With `rank`
/// false only each block's statistics are made, and the digest is of
/// their counts: for timing the predictor apart from the rest of an
/// encode.
#[must_use]
pub fn predict_all(blocks: &[[[u8; 4]; 16]], metric: Metric, tuning: &Tuning, rank: bool) -> u64 {
    let mut stats = Stats::EMPTY;
    let families = analytic::model::Families::of(&tuning.model);
    let mut digest = 0xCBF2_9CE4_8422_2325u64;
    let mut add = |value: u64| digest = (digest ^ value).wrapping_mul(0x100_0000_01B3);
    for rgba in blocks {
        let texels = texels(rgba);
        if texels.solid().is_some() {
            continue;
        }
        stats.fill(&texels);
        if !rank {
            add(u64::from(stats.whole.n));
            continue;
        }
        let mut list = [Candidate::NONE; Tuning::MOST_CHECKED];
        let out = &mut list[..tuning.checked_for(texels.opaque())];
        let mut axes = predict::Axes::NONE;
        let count = predict::rank_with(
            &stats,
            texels.opaque(),
            &weights_of(metric, &texels),
            tuning,
            &families,
            out,
            &mut axes,
        );
        for candidate in &list[..count] {
            add(u64::from(candidate.choice.bits()));
            add(u64::from(candidate.predicted.to_bits()));
        }
        add(count as u64);
    }
    digest
}

/// The block `rgba` coded as `choice` by the quick fit under `metric` and
/// `tuning`.
///
/// Gives its sixteen bytes, and their squared error as they decode, each
/// channel's by its weight.
#[must_use]
pub fn fit(
    rgba: &[[u8; 4]; 16],
    metric: Metric,
    choice: Choice,
    tuning: &Tuning,
) -> ([u8; 16], u64) {
    let texels = texels(rgba);
    let weights = weights_of(metric, &texels);
    let fitted = analytic::fit(&texels, &Stats::of(&texels), choice, &weights, tuning);
    let (bytes, error) = fit::pack(&texels, &fitted.block, &weights);
    debug_assert_eq!(error, fitted.error, "the fit's account against a decode");
    (bytes, error)
}

/// The plainest encode of the block `rgba`, which no effort may do worse
/// than, and its squared error under `metric`.
///
/// It is mode 6 with each channel's least and greatest values cut to seven
/// bits as the endpoints, both P-bits set, and each pixel at its nearest
/// index.
#[must_use]
pub fn plain(rgba: &[[u8; 4]; 16], metric: Metric) -> ([u8; 16], u64) {
    let texels = texels(rgba);
    let weights = weights_of(metric, &texels);
    let Some(floor) = analytic::plain(&texels, &Stats::of(&texels), &weights, u64::MAX) else {
        unreachable!("no error reaches the greatest number");
    };
    fit::pack(&texels, &floor.block, &weights)
}

/// Encodes the image `pixels` into `blocks` with the analytical encoder
/// under `metric` and `tuning`, as [`Encoder::encode`] does with
/// [`Effort::Default`] or [`Effort::Fast`].
///
/// # Errors
///
/// As [`Encoder::encode`].
pub fn encode(
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    metric: Metric,
    tuning: &Tuning,
) -> Result<Report, Error> {
    encode_at(pixels, blocks, metric, Effort::Default, tuning)
}

/// [`encode`], each block counted as `effort` counts it under `metric`.
///
/// Under [`Metric::Perceptual`] each effort weighs an opaque block's
/// colours its own way. The encode is made a block at a time, the code the
/// vector lanes are held to. `effort` is [`Effort::Fast`] or
/// [`Effort::Default`]: the others do not run the analytical encoder's
/// predictor.
///
/// # Errors
///
/// As [`Encoder::encode`].
///
/// # Panics
///
/// Where `effort` is neither [`Effort::Fast`] nor [`Effort::Default`].
pub fn encode_at(
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    metric: Metric,
    effort: Effort,
    tuning: &Tuning,
) -> Result<Report, Error> {
    assert!(
        matches!(effort, Effort::Fast | Effort::Default),
        "the analytical encoder's predictor runs at Fast and Default"
    );
    let encoder = Encoder::new(Settings::new(effort).with_metric(metric));
    encoder.encode_tuned(&pixels, blocks, tuning)
}

/// The weights the block `texels` counts by under `metric`, as
/// [`Effort::Default`] counts them, which the hooks on a block read as they
/// are: each a unit of the uniform metric's error.
fn weights_of(metric: Metric, texels: &Texels) -> [u32; 4] {
    crate::bc7::encode::weigh::Weigh::of(metric, Effort::Default)
        .at(texels.opaque())
        .weights
}

/// Rewrites `blocks`, an encode of `pixels`, for a compressor that runs
/// after the encoder.
///
/// Each block, in rows from the top, is chosen among candidates made from
/// it and from the blocks before and above it, for the least error under
/// `metric` plus `rdo`'s lambda times a model of its size after the
/// compressor. Error counts as [`Effort::Default`] counts it under
/// `metric`.
///
/// # Errors
///
/// As [`Encoder::encode`], where `blocks` or `pixels` are not of the
/// image's sizes.
///
/// # Panics
///
/// Where `rdo` prices a byte or a stretch at more than [`MOST_BITS`].
pub fn rdo(
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    metric: Metric,
    rdo: &Rdo,
) -> Result<Tally, Error> {
    rewrite(crate::decode::best(), pixels, blocks, metric, rdo)
}

/// [`rdo`] held to `level`'s instruction set, which changes how fast it
/// runs and nothing it writes; none where the machine lacks the level.
///
/// # Errors
///
/// As [`rdo`].
///
/// # Panics
///
/// As [`rdo`].
pub fn rdo_at(
    level: crate::Level,
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    metric: Metric,
    rdo: &Rdo,
) -> Option<Result<Tally, Error>> {
    let level = level.within(crate::decode::best())?;
    Some(rewrite(level, pixels, blocks, metric, rdo))
}

/// [`rdo`] with `level`'s instruction set.
fn rewrite(
    level: fearless_simd::Level,
    pixels: Pixels<'_>,
    blocks: &mut [u8],
    metric: Metric,
    rdo: &Rdo,
) -> Result<Tally, Error> {
    assert!(
        rdo.literal_bits <= MOST_BITS && rdo.match_bits <= MOST_BITS,
        "a byte and a stretch priced at {MOST_BITS} bits at most"
    );
    pixels.read_by_bc7()?;
    let (width, height) = (pixels.width, pixels.height);
    let too_large = Error::TooLarge { width, height };
    let (w, h) = (
        usize::try_from(width).map_err(|_| too_large)?,
        usize::try_from(height).map_err(|_| too_large)?,
    );
    let count = w.div_ceil(4).checked_mul(h.div_ceil(4)).ok_or(too_large)?;
    let expected = count.checked_mul(16).ok_or(too_large)?;
    if blocks.len() != expected {
        return Err(Error::Blocks {
            width,
            height,
            expected,
            found: blocks.len(),
        });
    }
    if count == 0 {
        return Ok(Tally::default());
    }
    let row = w.checked_mul(pixels.order.bytes()).ok_or(too_large)?;
    if pixels.stride < row {
        return Err(Error::Stride {
            width,
            stride: pixels.stride,
            row,
        });
    }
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
    let (blocks, _) = blocks.as_chunks_mut::<16>();
    Ok(crate::bc7::encode::rdo::rewrite(
        level,
        &pixels,
        blocks,
        &crate::bc7::encode::weigh::Weigh::of(metric, Effort::Default),
        rdo,
    ))
}
