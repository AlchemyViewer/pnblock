//! Prediction: the choices a block could be coded by, each with the error
//! [the model](super::model) expects of it, the least first.
//!
//! No block is fitted to make the list. Each choice costs the moments of
//! its subsets, which are sums under a mask, and the outline of each
//! subset's scatter matrix.
//!
//! Two families are predicted so far, which the plan builds first:
//!
//! - **Mode 6**, one subset with four-bit indices. An opaque block's alpha
//!   is held at 255 with the P-bits set, so its three colours are fitted
//!   in seven bits ([`MODE_6_OPAQUE`]); any other block's four channels
//!   are fitted in eight ([`MODE_6`]).
//! - **Mode 1**, two subsets with three-bit indices and seven bits a
//!   colour, for an opaque block alone, since the mode stores no alpha
//!   ([`MODE_1`]). Every one of its 64 partitions is scored from the full
//!   moments of both subsets.
//!
//! A curve is fitted to errors measured under the uniform metric. Under
//! other weights a subset's spread and its error both grow with the
//! weights, so the curve is read at the spread over the mean weight of
//! the plane's channels and its cost is multiplied by that mean, which
//! is exact where every weight is multiplied alike.

use crate::block::Mode;
use crate::choice::Choice;

use super::Tuning;
use super::model::{Curve, principal};
use super::stats::{Moments, SECOND, Stats};

/// The most choices a block is given a prediction for.
pub(crate) const MOST: usize = 65;

/// Which of [`Tuning::model`] is the curve of mode 6 for an opaque block,
/// its alpha and P-bits held.
pub(crate) const MODE_6_OPAQUE: usize = 0;
/// Which is the curve of mode 6 with its alpha fitted.
pub(crate) const MODE_6: usize = 1;
/// Which is the curve of mode 1.
pub(crate) const MODE_1: usize = 2;
/// How many curves there are.
pub(crate) const CURVES: usize = 3;

/// A choice and what the model expects of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    /// The choice.
    pub(crate) choice: Choice,
    /// The squared error predicted, each channel's by its weight.
    pub(crate) predicted: f32,
    /// Each subset's pixels, and the trace and the largest eigenvalue of
    /// its scatter matrix, both times that count; zeros for a subset the
    /// mode lacks.
    #[cfg_attr(
        not(feature = "unstable-measure"),
        expect(dead_code, reason = "read only by the measuring hooks")
    )]
    pub(crate) subsets: [[f32; 3]; 2],
}

/// The choice of `mode` with `partition`.
fn choice(mode: u8, partition: u8) -> Choice {
    let choice = Mode::new(mode).and_then(|mode| Choice::new(mode, partition, 0, false));
    let Some(choice) = choice else {
        unreachable!("a partition of a mode that has it");
    };
    choice
}

/// One kind of plane to predict: its channels, the mean of their weights
/// and its curve.
struct Kind<'a> {
    channels: &'a [usize],
    weight: &'a [f32; 4],
    mean: f32,
    curve: &'a Curve,
    turns: u8,
}

impl<'a> Kind<'a> {
    fn new(channels: &'a [usize], weight: &'a [f32; 4], curve: &'a Curve, turns: u8) -> Self {
        let mut sum = 0.0;
        for &channel in channels {
            sum += weight[channel];
        }
        Self {
            channels,
            weight,
            mean: sum / channels.len() as f32,
            curve,
            turns,
        }
    }

    /// The error predicted for the subset `moments` are of, and its
    /// outline as a [`Candidate`] keeps it.
    fn subset(&self, moments: &Moments) -> (f32, [f32; 3]) {
        let outline = principal(moments, self.channels, self.weight, self.turns);
        let kept = [moments.n as f32, outline.trace, outline.l1];
        if moments.n == 0 || self.mean <= 0.0 {
            return (0.0, kept);
        }
        let n = moments.n as f32;
        let line = (outline.trace - outline.l1) / n;
        let spread = outline.l1 / (n * n);
        let cost = self.mean * self.curve.at(spread / self.mean);
        (self.curve.line * line + n * cost, kept)
    }
}

/// Fills `out` with the choices for the block `stats` is of, the least
/// predicted error first, and gives how many there are. Of two predicted
/// alike, mode 6 comes before mode 1 and a lower partition before a
/// higher.
///
/// `opaque` says every pixel the image has in the block is opaque, and
/// `weights` what a unit of squared error counts for in each channel.
pub(crate) fn rank(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    out: &mut [Candidate; MOST],
) -> usize {
    let weight = weights.map(|weight| weight as f32);
    let turns = tuning.model_turns;
    let mut count = 0;
    let mut offer = |choice: Choice, predicted: f32, subsets: [[f32; 3]; 2]| {
        // After those predicted as well, so the first offered stays first.
        let mut at = count;
        while at > 0 && out[at - 1].predicted > predicted {
            out[at] = out[at - 1];
            at -= 1;
        }
        out[at] = Candidate {
            choice,
            predicted,
            subsets,
        };
        count += 1;
    };

    // Mode 6. An opaque block's alpha is held, where it counts, and with
    // it the P-bits: three channels in seven bits.
    let whole = &stats.whole;
    let kind = if opaque && weights[3] != 0 {
        Kind::new(&[0, 1, 2], &weight, &tuning.model[MODE_6_OPAQUE], turns)
    } else {
        Kind::new(&[0, 1, 2, 3], &weight, &tuning.model[MODE_6], turns)
    };
    let (predicted, outline) = kind.subset(whole);
    offer(choice(6, 0), predicted, [outline, [0.0; 3]]);

    // Mode 1, which decodes opaque.
    if opaque {
        let kind = Kind::new(&[0, 1, 2], &weight, &tuning.model[MODE_1], turns);
        for (partition, &mask) in SECOND.iter().enumerate() {
            let second = stats.subset(mask);
            let first = whole.less(&second);
            let (first, second) = (kind.subset(&first), kind.subset(&second));
            offer(
                choice(1, partition as u8),
                first.0 + second.0,
                [first.1, second.1],
            );
        }
    }
    count
}
