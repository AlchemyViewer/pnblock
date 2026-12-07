//! The analytical encoder: a block's coding predicted from its
//! statistics, then fitted in closed form. It is what
//! [`Effort::Fast`](super::Effort::Fast) and
//! [`Effort::Default`](super::Effort::Default) run.
//!
//! Where [the reference effort](super::exhaustive) fits every choice and
//! keeps the best, this one decides first. One pass over the block's
//! pixels makes its [statistics](stats); [the model](model) says from
//! them what each choice would cost; [the predictor](predict) lists the
//! best few choices by that; and [the quick fit](quick) codes the block as
//! each of them, knowing as it goes the error of the block as it decodes.
//! The best of those is kept. It is scalar here, written in the order
//! vector code will keep.
//!
//! # The floor
//!
//! No block is worse than the plainest there is ([`plain`]): mode 6, each
//! channel's least and greatest value as the endpoints. The quick fit of
//! mode 6 tries those endpoints first and keeps them unless it finds
//! better, so where mode 6 is on the list the floor holds already. Where
//! it is not, the plainest block's error is taken, and if the list's best
//! is worse, mode 6 is fitted in its place. So every block an encode
//! writes is the quick fit of its own choice, and an encode's choices
//! make its blocks again.
//!
//! The regret tool (`examples/regret.rs`) holds the predictions and the
//! fits to the reference encoder's through the measuring hooks.

pub(crate) mod model;
pub(crate) mod predict;
pub(crate) mod quick;
pub(crate) mod stats;
#[cfg(test)]
mod tests;

use crate::block::{Block, Mode, PBits};
use crate::choice::Choice;
use crate::encode::fit::Fitted;
use crate::encode::solid;
use crate::encode::texels::Texels;
use crate::tables;

use model::Curve;
use predict::{Candidate, KINDS, Shortlist};
use quick::Plane;
use stats::Stats;

/// The constants of the analytical encoder: the model's, which choices it
/// predicts and how many it fits, and how much work the quick fit does.
///
/// With the `unstable-measure` feature this is public, for the
/// repository's tools to try other values; an encoder uses
/// [`Tuning::FAST`] or [`Tuning::DEFAULT`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub struct Tuning {
    /// The model's curve for each kind of plane it predicts, in the order
    /// of the kinds in the predictor's module.
    pub model: [Curve; KINDS],
    /// The modes predicted, a bit each: bit 6 for mode 6. Modes 0 and 2
    /// are never predicted.
    pub modes: u8,
    /// Which partitions of two subsets are scored.
    pub shortlist: Shortlist,
    /// How many of the choices predicted best are fitted, the least error
    /// of them kept: 1 to [`Tuning::MOST_CHECKED`].
    pub checked: u8,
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
    /// place of the form, with the plainest endpoints among them.
    pub check_p: bool,
    /// The predicted error of mode 6 under which no partition is scored:
    /// such a block is coded in one subset. 0 scores partitions always.
    pub settle: f32,
}

#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
impl Tuning {
    /// The most choices an encode fits for a block.
    pub const MOST_CHECKED: usize = 8;

    /// What [`Effort::Default`](super::Effort::Default) uses: the four
    /// choices predicted best, every partition scored unless mode 6 is
    /// predicted under an error of 32.
    ///
    /// On 2,048 blocks of each of forty textures of a viewer's cache, at
    /// the median by texture, checking four choices was worth 0.37 dB
    /// over taking the first, and every partition 0.07 dB over the best
    /// sixteen by [`Shortlist::Proxy`], summed; by texture the two were
    /// alike (`examples/regret.rs`). On the forty whole textures, settling
    /// under 32 took a third off the time for 0.04 dB of colour PSNR at
    /// the median.
    pub const DEFAULT: Self = Self {
        model: predict::FITTED,
        modes: 0b1111_1010,
        shortlist: Shortlist::Every,
        checked: 4,
        model_turns: 3,
        fit_turns: 4,
        insets: [[0.0, 0.0], [0.0625, 0.0625], [-0.0625, -0.0625], [0.0, 0.0]],
        inset_count: 3,
        refits: 2,
        exact_indices: true,
        check_p: true,
        settle: 32.0,
    };

    /// What [`Effort::Fast`](super::Effort::Fast) uses: one choice, of
    /// the eight partitions [`Shortlist::Proxy`] ranks best, none scored
    /// where mode 6 is predicted under an error of 64. On the same
    /// textures the first choice by those was as good at the median by
    /// texture as by every partition, and 0.1 dB short summed; by
    /// [`Shortlist::Shape`] it was 0.03 to 0.05 dB worse summed at two to
    /// eight partitions, and alike at sixteen. On the whole textures,
    /// settling under 64 took 28% off the time for 0.01 dB at the median.
    pub const FAST: Self = Self {
        shortlist: Shortlist::Proxy(8),
        checked: 1,
        settle: 64.0,
        ..Self::DEFAULT
    };

    /// [`Tuning::DEFAULT`] with the plan's curves in place of the fitted
    /// ones: what the model says before any measurement.
    #[cfg_attr(
        not(any(feature = "unstable-measure", test)),
        expect(dead_code, reason = "for the repository's tools and tests")
    )]
    pub const PLANNED: Self = Self {
        model: predict::PLANNED,
        ..Self::DEFAULT
    };
}

/// What [`Effort::Fast`](super::Effort::Fast) uses.
pub(crate) static FAST: Tuning = Tuning::FAST;
/// What [`Effort::Default`](super::Effort::Default) uses.
pub(crate) static DEFAULT: Tuning = Tuning::DEFAULT;

/// The mean of the pixels the image has, each channel rounded to the
/// nearest whole number.
fn mean(stats: &Stats) -> [u8; 4] {
    let n = stats.whole.n.max(1);
    stats.whole.sum.map(|sum| ((2 * sum + n) / (2 * n)) as u8)
}

/// One set of indices and the channels it interpolates, as a mode lays
/// them out: the slots of the block's endpoints it fits.
#[derive(Clone, Copy)]
struct Layer {
    /// The slots, as the block stores them: under a rotation alpha's slot
    /// holds a colour.
    slots: [usize; 4],
    /// How many slots.
    count: usize,
    /// The bits stored of each of them.
    bits: u8,
    /// The bits of an index.
    index_bits: u8,
    /// Whether the indices are the block's secondary ones.
    secondary: bool,
}

/// The block for `texels` coded as `choice` says, by the quick fit, and
/// its squared error as it decodes.
///
/// `stats` are those of `texels`, and `weights` what a unit of squared
/// error counts for in each channel. An opaque block is held opaque where
/// alpha counts, as [the reference fit](crate::encode::fit) holds it:
/// alpha's endpoints at the greatest value stored, and the P-bits over
/// them set.
pub(crate) fn fit(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> Fitted {
    let mode = choice.mode();
    let m = mode.info();
    let mut block = Block::new(mode);
    block.partition = choice.partition();
    block.rotation = choice.rotation();
    block.index_selector = choice.index_selector();

    // The channel each slot of an endpoint holds: under a rotation, alpha
    // and a colour change places.
    let rotation = usize::from(choice.rotation());
    let mut source = [0usize, 1, 2, 3];
    if rotation != 0 {
        source.swap(3, rotation - 1);
    }
    let alpha = if rotation == 0 { 3 } else { rotation - 1 };
    let held = m.alpha_bits != 0 && texels.opaque() && weights[3] != 0;

    let mut error = 0;
    if m.alpha_bits == 0 {
        // A mode that stores no alpha decodes it to 255.
        for texel in texels.present() {
            let difference = u64::from(255 - texel[3]);
            error += u64::from(weights[3]) * difference * difference;
        }
    }

    let colours = Layer {
        slots: [0, 1, 2, 3],
        count: 3,
        bits: m.color_bits,
        index_bits: m.index_bits,
        secondary: false,
    };
    let (layers, count) = if m.index_bits2 == 0 {
        let count = if m.alpha_bits == 0 { 3 } else { 4 };
        ([Layer { count, ..colours }, colours], 1)
    } else {
        // The primary indices take the colours and the secondary the lone
        // channel, or the other way about under the index selector.
        let (narrow, wide) = (m.index_bits, m.index_bits2);
        let swapped = choice.index_selector();
        let lone = Layer {
            slots: [3, 0, 0, 0],
            count: 1,
            bits: m.alpha_bits,
            index_bits: if swapped { narrow } else { wide },
            secondary: !swapped,
        };
        let colours = Layer {
            index_bits: if swapped { wide } else { narrow },
            secondary: swapped,
            ..colours
        };
        ([colours, lone], 2)
    };

    let otherwise = mean(stats);
    let subset_of = tables::partition(m.subsets, choice.partition());
    for subset in 0..m.subsets {
        let mut mask = 0u16;
        for (pixel, &of) in subset_of.iter().enumerate() {
            mask |= u16::from(of == subset) << pixel;
        }
        let subset = usize::from(subset);
        for layer in &layers[..count] {
            let slots = &layer.slots[..layer.count];
            let holds = held && slots.contains(&alpha);
            if holds {
                // The greatest value stored widens to 255.
                let most = ((1u16 << layer.bits) - 1) as u8;
                block.endpoints[subset][0][alpha] = most;
                block.endpoints[subset][1][alpha] = most;
            }
            let mut plane = Plane {
                stats,
                mask,
                channels: [0; 4],
                count: 0,
                weight: *weights,
                bits: layer.bits,
                p: mode.p_bits(),
                p_one: holds && mode.p_bits() != PBits::None,
                index_bits: layer.index_bits,
            };
            let mut fitted_slots = [0; 4];
            for &slot in slots {
                if holds && slot == alpha {
                    continue;
                }
                plane.channels[plane.count] = source[slot];
                fitted_slots[plane.count] = slot;
                plane.count += 1;
            }
            if plane.count == 0 {
                continue;
            }
            let fitted = plane.fit(tuning, &otherwise);
            let ends = &mut block.endpoints[subset];
            for (channel, &slot) in fitted_slots[..plane.count].iter().enumerate() {
                ends[0][slot] = fitted.stored[0][channel];
                ends[1][slot] = fitted.stored[1][channel];
            }
            if mode.p_bits() != PBits::None {
                block.p_bits[subset] = fitted.p;
            }
            let indices = if layer.secondary {
                &mut block.indices2
            } else {
                &mut block.indices
            };
            for (pixel, index) in indices.iter_mut().enumerate() {
                if mask >> pixel & 1 != 0 {
                    *index = fitted.indices[pixel];
                }
            }
            error += fitted.error;
        }
    }
    block.order_anchors();
    Fitted { block, error }
}

/// The choice of mode 6, which has nothing to choose.
fn mode_6() -> Choice {
    let choice = Mode::new(6).and_then(|mode| Choice::new(mode, 0, 0, false));
    let Some(choice) = choice else {
        unreachable!("mode 6 is a mode");
    };
    choice
}

/// The plainest block there is for `texels`, and its squared error: mode
/// 6, each channel's least and greatest values cut to seven bits as the
/// two endpoints, both P-bits set, and each pixel at the index that
/// decodes nearest it; or nothing, as soon as its error reaches `bound`.
///
/// It is the floor under every effort: no block an encode writes has more
/// error than this one.
pub(crate) fn plain(texels: &Texels, weights: &[u32; 4], bound: u64) -> Option<Fitted> {
    let Some(mode) = Mode::new(6) else {
        unreachable!("mode 6 is a mode");
    };
    let mut block = Block::new(mode);
    for channel in 0..4 {
        let values = || texels.present().map(|texel| texel[channel]);
        block.endpoints[0][0][channel] = values().min().unwrap_or(0) >> 1;
        block.endpoints[0][1][channel] = values().max().unwrap_or(0) >> 1;
    }
    block.p_bits[0] = [1, 1];
    // Each end's channel widens from its seven bits over a P-bit of 1:
    // eight bits whose lowest is set. The palette is the format's
    // interpolation between them at each of the sixteen weights.
    let ends = block.endpoints[0].map(|end| end.map(|stored| u32::from(stored) << 1 | 1));
    let mut palette = [[0u8; 4]; 16];
    for (entry, &w) in palette.iter_mut().zip(tables::weights(4)) {
        let w = u32::from(w);
        for (channel, value) in entry.iter_mut().enumerate() {
            let (low, high) = (ends[0][channel], ends[1][channel]);
            *value = (((64 - w) * low + w * high + 32) >> 6) as u8;
        }
    }
    let weights = weights.map(u64::from);
    let mut error = 0;
    for (pixel, texel) in texels.rgba.iter().enumerate() {
        if !texels.has(pixel) {
            continue;
        }
        let mut least = u64::MAX;
        for (index, entry) in palette.iter().enumerate() {
            let mut sum = 0;
            for channel in 0..4 {
                let difference = u64::from(entry[channel].abs_diff(texel[channel]));
                sum += weights[channel] * difference * difference;
            }
            if sum < least {
                least = sum;
                block.indices[pixel] = index as u8;
            }
        }
        error += least;
        if error >= bound {
            return None;
        }
    }
    block.order_anchors();
    Some(Fitted { block, error })
}

/// The block for `texels` the analytical encoder makes under `tuning`:
/// the best by its error of the first [`Tuning::checked`] choices the
/// predictor lists, each fitted by the quick fit, held to the floor.
pub(crate) fn encode(texels: &Texels, weights: &[u32; 4], tuning: &Tuning) -> Fitted {
    if let Some(color) = texels.solid() {
        return Fitted {
            block: solid::block(color),
            error: 0,
        };
    }
    let stats = Stats::of(texels);
    let mut list = [Candidate::NONE; Tuning::MOST_CHECKED];
    let size = usize::from(tuning.checked).clamp(1, Tuning::MOST_CHECKED);
    let count = predict::rank(&stats, texels.opaque(), weights, tuning, &mut list[..size]);
    let six = mode_6();
    let mut best: Option<Fitted> = None;
    let mut has_six = false;
    for candidate in &list[..count] {
        has_six |= candidate.choice == six;
        let fitted = fit(texels, &stats, candidate.choice, weights, tuning);
        if best.is_none_or(|best| fitted.error < best.error) {
            best = Some(fitted);
        }
    }
    // The floor. Mode 6's quick fit starts from the plainest endpoints
    // where every pick is by the error, and so is never worse.
    let sure = has_six && tuning.exact_indices && tuning.check_p;
    if let Some(best) = best
        && sure
    {
        return best;
    }
    // The plainest block need only be known where it is better than the
    // list's best: it stops as soon as its error reaches that, and the
    // list's best is kept, as it is where the two are as good.
    let bound = best.map_or(u64::MAX, |best| best.error);
    let Some(floor) = plain(texels, weights, bound) else {
        let Some(best) = best else {
            unreachable!("no error reaches the greatest number");
        };
        return best;
    };
    let fitted = if has_six {
        None
    } else {
        Some(fit(texels, &stats, six, weights, tuning))
    };
    match fitted {
        Some(fitted) if fitted.error <= floor.error => fitted,
        _ => floor,
    }
}
