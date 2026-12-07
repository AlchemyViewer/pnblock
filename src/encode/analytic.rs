//! The analytical encoder: a block's coding predicted from its
//! statistics, then fitted in closed form.
//!
//! Where [the reference effort](super::exhaustive) fits every choice and
//! keeps the best, this one decides first. One pass over the block's
//! pixels makes its [statistics](stats); [the model](model) says from
//! them what each choice would cost; [the predictor](predict) lists the
//! choices by that; and [the quick fit](quick) codes the block as one of
//! them. It is scalar here, written in the order vector code will keep.
//!
//! Two families are built, modes 6 and 1: see [`predict`]. No effort
//! encodes with them yet. They are reached through the measuring hooks,
//! by which the regret tool (`examples/regret.rs`) holds the predictions
//! and the fits to the reference encoder's.

pub(crate) mod model;
pub(crate) mod predict;
pub(crate) mod quick;
pub(crate) mod stats;
#[cfg(test)]
mod tests;

use crate::block::{Block, Mode, PBits};
use crate::choice::Choice;
use crate::encode::texels::Texels;

use model::{Curve, step};
use predict::CURVES;
use quick::Plane;
use stats::{SECOND, Stats};

/// The constants of the analytical encoder: the model's, and how much
/// work the quick fit does.
///
/// With the `unstable-measure` feature this is public, for the
/// repository's tools to try other values; an encoder uses
/// [`Tuning::DEFAULT`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub struct Tuning {
    /// The model's curve for each kind of plane it predicts: mode 6 for
    /// an opaque block, mode 6 with its alpha fitted, and mode 1.
    pub model: [Curve; CURVES],
    /// How many times the model multiplies a vector by a scatter matrix
    /// to find its largest eigenvalue.
    pub model_turns: u8,
    /// How many times the fit does, to find the axis.
    pub fit_turns: u8,
    /// The first assignments the fit tries: for each, how far the span of
    /// the pixels along the axis is drawn in at its low and its high end,
    /// or pushed out where negative, as a part of its length.
    pub insets: [[f32; 2]; 4],
    /// How many of [`Tuning::insets`] are tried, 1 to 4.
    pub inset_count: u8,
    /// How many times, at most, the endpoints are solved again for the
    /// last indices.
    pub refits: u8,
    /// Whether the last indices are each pixel's nearest as it decodes,
    /// in place of its nearest along the line between the endpoints.
    pub exact_indices: bool,
    /// Whether, with [`Tuning::exact_indices`], the setting of the P-bits
    /// and the first assignment are picked by the error as it decodes, in
    /// place of the form.
    pub check_p: bool,
}

/// The squared steps of mode 6's and mode 1's colours, summed: three
/// channels of seven bits.
const SEVEN_BITS: f32 = 3.0 * step(7) * step(7);

#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
impl Tuning {
    /// What an encoder uses: the curves fitted, by least squares with the
    /// line's factor held at 1, to what the quick fit left on 65,589
    /// blocks of forty textures of a viewer's cache (`examples/regret.rs`,
    /// `calibrate`).
    pub const DEFAULT: Self = Self {
        model: [
            Curve {
                line: 1.0,
                cost: [
                    0.0583, 0.1500, 0.1692, 0.2049, 0.2049, 0.2197, 0.2586, 0.2586, 0.2852, 0.2852,
                    0.3841, 0.8888, 1.2691, 1.9304, 3.3751, 4.9549, 6.1986, 6.1986, 8.4882,
                ],
            },
            Curve {
                line: 1.0,
                cost: [
                    0.0137, 0.0503, 0.1152, 0.1393, 0.1393, 0.1437, 0.1437, 0.1437, 0.1437, 0.1819,
                    0.4019, 0.8429, 1.3840, 2.1565, 3.5366, 6.2814, 6.5826, 6.5826, 6.5826,
                ],
            },
            Curve {
                line: 1.0,
                cost: [
                    0.0, 0.5907, 0.5907, 0.5907, 0.5907, 0.6309, 0.6435, 1.2529, 1.2529, 1.3051,
                    1.7246, 2.3076, 3.5553, 6.0797, 9.5132, 13.1197, 13.6779, 16.5884, 16.5884,
                ],
            },
        ],
        ..Self::PLANNED
    };

    /// The same with the plan's curves in place of the fitted ones: what
    /// the model says before any measurement.
    pub const PLANNED: Self = Self {
        model: [
            Curve::planned(16, SEVEN_BITS),
            Curve::planned(16, 4.0 * step(8) * step(8)),
            Curve::planned(8, SEVEN_BITS),
        ],
        model_turns: 3,
        fit_turns: 4,
        insets: [[0.0, 0.0], [0.0625, 0.0625], [-0.0625, -0.0625], [0.0, 0.0]],
        inset_count: 3,
        refits: 2,
        exact_indices: true,
        check_p: true,
    };
}

impl Default for Tuning {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The mean of the pixels the image has, each channel rounded to the
/// nearest whole number.
fn mean(stats: &Stats) -> [u8; 4] {
    let n = stats.whole.n.max(1);
    stats.whole.sum.map(|sum| ((2 * sum + n) / (2 * n)) as u8)
}

/// The block for `texels` coded as `choice` says, by the quick fit;
/// nothing for a choice of a mode it does not fit yet.
///
/// `stats` are those of `texels`, and `weights` what a unit of squared
/// error counts for in each channel. An opaque block is held opaque where
/// alpha counts, as [the reference fit](crate::encode::fit) holds it.
pub(crate) fn fit(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> Option<Block> {
    let mode = choice.mode();
    let mut block = Block::new(mode);
    block.partition = choice.partition();
    let otherwise = mean(stats);
    let plane = Plane {
        stats,
        mask: u16::MAX,
        channels: [0, 1, 2, 3],
        count: 3,
        weight: *weights,
        bits: mode.color_bits(),
        p: mode.p_bits(),
        p_one: false,
        index_bits: mode.index_bits(),
    };
    match mode.number() {
        6 => {
            let held = texels.opaque() && weights[3] != 0;
            let plane = Plane {
                count: if held { 3 } else { 4 },
                p_one: held,
                ..plane
            };
            let fitted = plane.fit(tuning, &otherwise);
            block.endpoints[0] = fitted.stored;
            block.p_bits[0] = fitted.p;
            if held {
                block.endpoints[0][0][3] = 127;
                block.endpoints[0][1][3] = 127;
            }
            block.indices = fitted.indices;
        }
        1 => {
            let second = SECOND[usize::from(choice.partition())];
            for (subset, mask) in [!second, second].into_iter().enumerate() {
                let fitted = Plane { mask, ..plane }.fit(tuning, &otherwise);
                block.endpoints[subset] = fitted.stored;
                block.p_bits[subset] = fitted.p;
                for (pixel, index) in block.indices.iter_mut().enumerate() {
                    if mask >> pixel & 1 != 0 {
                        *index = fitted.indices[pixel];
                    }
                }
            }
        }
        _ => return None,
    }
    block.order_anchors();
    Some(block)
}

/// The plainest block there is for `texels`: mode 6, each channel's least
/// and greatest values cut to seven bits as the two endpoints, both
/// P-bits set, and each pixel at the index that decodes nearest it.
///
/// It is the floor under every effort: no block an encode writes has more
/// error than this one.
pub(crate) fn plain(texels: &Texels, weights: &[u32; 4]) -> Block {
    let Some(mode) = Mode::new(6) else {
        unreachable!("mode 6 is a mode");
    };
    debug_assert_eq!(mode.p_bits(), PBits::Endpoint);
    let mut block = Block::new(mode);
    for channel in 0..4 {
        let values = || texels.present().map(|texel| texel[channel]);
        block.endpoints[0][0][channel] = values().min().unwrap_or(0) >> 1;
        block.endpoints[0][1][channel] = values().max().unwrap_or(0) >> 1;
    }
    block.p_bits[0] = [1, 1];
    let mut palette = [[0; 4]; 16];
    for (index, entry) in palette.iter_mut().enumerate() {
        block.indices = [index as u8; 16];
        *entry = block.decode()[0];
    }
    block.indices = [0; 16];
    for (pixel, texel) in texels.rgba.iter().enumerate() {
        if !texels.has(pixel) {
            continue;
        }
        let mut least = u64::MAX;
        for (index, entry) in palette.iter().enumerate() {
            let mut error = 0;
            for channel in 0..4 {
                let difference = u64::from(entry[channel].abs_diff(texel[channel]));
                error += u64::from(weights[channel]) * difference * difference;
            }
            if error < least {
                least = error;
                block.indices[pixel] = index as u8;
            }
        }
    }
    block.order_anchors();
    block
}
