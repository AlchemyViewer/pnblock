//! Hooks into the analytical encoder for the repository's own tools,
//! behind the `unstable-measure` feature and outside semantic versioning:
//! they may change or go in any release.
//!
//! The regret tool (`examples/regret.rs`) is what they are for. It needs
//! what an encode does not give: the whole list of choices the predictor
//! made for a block with the error it expected of each, the quick fit of
//! any one choice, and both under constants other than the encoder's own.
//! Each takes one whole block, sixteen pixels as RGBA in rows from the top
//! left.

use crate::choice::Choice;
use crate::encode::Metric;
use crate::encode::analytic::predict::{Candidate, MOST};
use crate::encode::analytic::stats::Stats;
use crate::encode::analytic::{self, predict};
use crate::encode::fit;
use crate::encode::texels::Texels;

pub use crate::encode::analytic::Tuning;
pub use crate::encode::analytic::model::{Curve, KNOTS};

/// The most choices [`rank`] gives for a block.
pub const CHOICES: usize = MOST;

/// A choice as the predictor ranked it.
#[derive(Clone, Copy, Debug)]
pub struct Ranked {
    /// The choice.
    pub choice: Choice,
    /// The squared error the model predicts, each channel's by its weight.
    pub predicted: f32,
    /// Each subset's count of pixels, and the trace and the largest
    /// eigenvalue of its scatter matrix, both times that count; zeros for
    /// a subset the mode lacks.
    pub subsets: [[f32; 3]; 2],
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
    let none = Candidate {
        choice: crate::encode::solid::CHOICE,
        predicted: 0.0,
        subsets: [[0.0; 3]; 2],
    };
    let mut list = [none; MOST];
    let count = predict::rank(
        &Stats::of(&texels),
        texels.opaque(),
        &metric.weights(),
        tuning,
        &mut list,
    );
    let count = count.min(out.len());
    for (ranked, candidate) in out.iter_mut().zip(&list[..count]) {
        *ranked = Ranked {
            choice: candidate.choice,
            predicted: candidate.predicted,
            subsets: candidate.subsets,
        };
    }
    count
}

/// The block `rgba` coded as `choice` by the quick fit under `metric` and
/// `tuning`.
///
/// Gives its sixteen bytes, and their squared error as they decode, each
/// channel's by its weight; nothing for a choice of a mode the quick fit
/// does not have yet.
#[must_use]
pub fn fit(
    rgba: &[[u8; 4]; 16],
    metric: Metric,
    choice: Choice,
    tuning: &Tuning,
) -> Option<([u8; 16], u64)> {
    let texels = texels(rgba);
    let weights = metric.weights();
    let block = analytic::fit(&texels, &Stats::of(&texels), choice, &weights, tuning)?;
    Some(fit::pack(&texels, &block, &weights))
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
    let weights = metric.weights();
    fit::pack(&texels, &analytic::plain(&texels, &weights), &weights)
}
