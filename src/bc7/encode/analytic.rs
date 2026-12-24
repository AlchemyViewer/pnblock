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
//! The best of those is kept. That is the scalar form, which encodes a
//! block at a time; [`predict`]'s lanes run the same steps on sixteen
//! blocks or planes at a time, and [`lean`] is
//! [`Effort::Fastest`](super::Effort::Fastest)'s and
//! [`Effort::Faster`](super::Effort::Faster)'s estimate and fit.
//!
//! # The floor
//!
//! Where a tuning asks for it ([`Tuning::floor`], which no effort's does
//! today), no block is worse than the plainest there is ([`plain`]):
//! mode 6, each channel's least and greatest value as the endpoints. The
//! quick fit of mode 6 tries those endpoints first and keeps them unless
//! it finds better, so where mode 6 is on the list the floor holds
//! already. Where
//! it is not, the plainest block's error is taken, and if the list's best
//! is worse, mode 6 is fitted in its place. Where alpha's ends are pinned
//! ([`Extremes`]) the quick fit of mode 6 may not start from the plainest
//! endpoints, and the plainest block is then taken where it is better. So
//! every block an encode writes is what [`fit_chosen_by`] makes of its own
//! choice, and an encode's choices make its blocks again.
//!
//! The regret tool (`tools/regret`) holds the predictions and the
//! fits to the reference encoder's through the measuring hooks.

pub(crate) mod bins;
pub(crate) mod cut;
pub(crate) mod kernel;
pub(crate) mod lean;
pub(crate) mod model;
pub(crate) mod predict;
pub(crate) mod quick;
pub(crate) mod stats;
#[cfg(test)]
mod tests;

use core::hint::select_unpredictable;

use crate::bc7::block::{Block, Mode, PBits};
use crate::bc7::choice::Choice;
use crate::bc7::encode::fit::Fitted;
use crate::bc7::encode::grey::{self, Grey};
use crate::bc7::encode::solid;
use crate::bptc;
use crate::encode::color::check::Limit;
use crate::encode::color::texels::Texels;
use crate::encode::color::weigh::Weigh;

use model::{Curve, KINDS};
use predict::{Axes, Candidate, Form, Shortlist};
use quick::{Keep, Plane};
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
    /// The modes predicted, a bit each: bit 6 for mode 6. Modes 0 and 2,
    /// of three subsets, are predicted for the partitions into three that
    /// [`Tuning::split`] says.
    pub modes: u8,
    /// Which partitions of two subsets are scored.
    pub shortlist: Shortlist,
    /// How many of the choices predicted best are fitted, the least error
    /// of them kept: 1 to [`Tuning::MOST_CHECKED`].
    pub checked: u8,
    /// How many are fitted for a block with alpha, where the model is less
    /// sure of its order: 0 for as many as [`Tuning::checked`].
    pub checked_alpha: u8,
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
    /// Whether partitions are scored only where the block's plane they
    /// are found in has a channel of variance at least 100 a pixel (500
    /// for three subsets), each channel's by its weight, and where what
    /// no line reaches of it is at least 16 and more than 1/250 of the
    /// whole.
    pub gates: bool,
    /// The variance a pixel under which every channel of an opaque
    /// block's colours must lie, or a tenth of it every channel of another
    /// block's, for it to be coded in mode 6 from its two extreme pixels
    /// by fixed weights, with no list, no axis and no least squares: 0
    /// for never.
    pub flat: f32,
    /// Whether the last indices, where they are not each pixel's nearest
    /// as it decodes ([`Tuning::exact_indices`]), are its nearest along
    /// the line and then whichever of that and the next level on the side
    /// of its projection decodes nearer.
    pub corrected: bool,
    /// Whether modes 4 and 5 are scored only where some channel moves
    /// apart from the others: alpha's correlation with a colour under
    /// 0.995, or two varying colours' under 0.85.
    pub correlation: bool,
    /// Whether the span of a plane's pixels along its axis is found from
    /// whole-number products with the pixel's number in their low bits,
    /// one least and one greatest of sixteen numbers, in place of the
    /// least and greatest of the places themselves.
    pub packed: bool,
    /// Whether the partitions into three are one a mode found by
    /// splitting the block twice, in place of every one. No effort's are:
    /// it is for the repository's tools and tests.
    pub split: bool,
    /// How the model predicts.
    pub form: Form,
    /// Whether every block is held to the floor: no worse than the
    /// plainest mode 6 block, each channel's least and greatest value as
    /// the endpoints, both P-bits set, and each pixel at its nearest
    /// index. Off, a block is the best of the choices fitted, whatever the
    /// plainest block would have been.
    pub floor: bool,
    /// What becomes of pixels whose alpha is exactly 0 or 255.
    pub extremes: Extremes,
    /// Whether the predictor finds the largest eigenvalue of a plane of one
    /// or two channels in closed form, the root of a square, in place of by
    /// [`Tuning::model_turns`] multiplications.
    pub closed: bool,
    /// The predicted error under which, for the best choice listed before
    /// them, partitions into three are not scored. 0 scores them always.
    pub settle_three: f32,
    /// The predicted error under which, for the last choice of a full list,
    /// partitions into three are not scored: every choice listed before
    /// them is predicted as low already, and they would better such a block
    /// by little. 0 scores them always.
    pub settle_last: f32,
    /// The predicted errors of the best choice under which fewer of the
    /// choices listed are fitted: under the first, three at most; under the
    /// second, two; under the third, one. 0 for never.
    pub narrow: [f32; 3],
    /// How many times the best choice's predicted error a later choice
    /// may be predicted at and still be fitted: 0 fits every one listed.
    pub margin: f32,
    /// [`Tuning::margin`] for a block with alpha, where the model is less
    /// sure of its order.
    pub margin_alpha: f32,
    /// A factor on alpha's weight in a block with alpha, where alpha has
    /// some: the block is predicted, fitted and chosen as though alpha
    /// counted that many times more, and its error is then measured under
    /// the metric. 1 for none.
    pub alpha_weight: u32,
    /// Where alpha's ends are pinned but its indices free
    /// ([`Extremes::Ends`]), how many times a plane's error with alpha free
    /// its error pinned may be and still be kept: past that, the plane is
    /// fitted free. 0 pins always; [`Extremes::Exact`] pins always.
    pub pin_margin: u32,
    /// What it costs, in squared error, for a pixel whose alpha is 0 or 255
    /// to decode to anything else. Where it is not 0, a plane whose alpha
    /// is pinned and fitted free as well ([`Tuning::pin_margin`] not 0)
    /// keeps the fit whose error and cost together are the less, the
    /// pinned of two alike, in place of the margin's test; and in either
    /// fit each such pixel is moved to the level nearest it of those that
    /// keep its alpha, where that costs no more than this.
    pub extreme_price: u32,
    /// Whether a block with alpha whose pixels take at most two colours,
    /// alpha apart, is fitted in mode 4 with no rotation and the index
    /// selector clear as well as the choices fitted for it, where they do
    /// not include that choice.
    pub two_colors: bool,
    /// How many choices more than the list's a block with alpha may be
    /// fitted as under exact extremes ([`Extremes::Exact`]), the one of two
    /// colours ([`Tuning::two_colors`]) among them.
    pub exact_more: u8,
    /// Whether a block with alpha takes a choice that an opaque block would
    /// not be fitted as, past [`Tuning::checked`] or [`Tuning::margin`], only
    /// where it lowers the block's error, and lowers the sum of that error
    /// and the error of the block's colours as they show (`shows_better`).
    /// The second of the two may grow by less than the first falls. It holds
    /// where alpha has some weight. Off, every choice is taken by the
    /// block's error alone.
    pub shown: bool,
}

/// What a block with alpha of at most two colours is fitted as beside its
/// choices ([`Tuning::two_colors`]): mode 4 with no rotation and the index
/// selector clear, which often holds such a block's colours exactly, as the
/// model, reading only spreads, does not foresee.
pub(crate) const TWO_COLORS: Choice = {
    let Some(mode) = Mode::new(4) else {
        unreachable!()
    };
    let Some(choice) = Choice::new(mode, 0, 0, false) else {
        unreachable!()
    };
    choice
};

/// What a block with alpha at 0 or 255 is offered beside its choices
/// under exact extremes ([`Extremes::Exact`]), where they are not listed:
/// mode 4 with the index selector set, which gives the colours three bits
/// of index; mode 5; and mode 4 with it clear, all with no rotation. Their
/// alpha has indices of its own, so keeping its 0s and 255s leaves the
/// colours' free, where in modes 6 and 7 the colours share alpha's indices
/// and a pixel at 255 takes the colour of the level that keeps it.
pub(crate) const EXACT_CHOICES: [Choice; 3] = {
    let (Some(four), Some(five)) = (Mode::new(4), Mode::new(5)) else {
        unreachable!()
    };
    let (Some(wide), Some(five)) = (
        Choice::new(four, 0, 0, true),
        Choice::new(five, 0, 0, false),
    ) else {
        unreachable!()
    };
    [wide, five, TWO_COLORS]
};

/// The choices of [`EXACT_CHOICES`] that `tuning` adds, in order, to the
/// choices `listed` of a block whose extremes it keeps: those not listed,
/// while the list holds fewer than the choices fitted for a block with
/// alpha and [`Tuning::exact_more`]. Nothing where the tuning does not keep
/// extremes exactly.
pub(crate) fn exact_offers(tuning: &Tuning, listed: &[u16]) -> ([Choice; 3], usize) {
    if tuning.extremes != Extremes::Exact {
        return (EXACT_CHOICES, 0);
    }
    let room = tuning.checked_for(false) + usize::from(tuning.exact_more);
    offers_within(room, listed)
}

/// The choices of [`EXACT_CHOICES`] not in `listed`, in order, while the
/// list with them holds fewer than `room`.
pub(crate) fn offers_within(room: usize, listed: &[u16]) -> ([Choice; 3], usize) {
    let mut offers = EXACT_CHOICES;
    let mut count = 0;
    for choice in EXACT_CHOICES {
        if listed.len() + count < room && !listed.contains(&choice.bits()) {
            offers[count] = choice;
            count += 1;
        }
    }
    (offers, count)
}

/// What the fit does for pixels whose alpha is exactly 0 or 255, in a
/// block with alpha where alpha has some weight: an opaque block's alpha
/// is held at 255 already, and alpha of no weight is free.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub enum Extremes {
    /// Nothing apart: they are fitted as any other.
    Free,
    /// An end of alpha is pinned to each extreme a subset holds, so that
    /// those pixels can reach it; each still takes the level nearest it.
    Ends,
    /// As [`Extremes::Ends`], pinned always and never fitted free, and
    /// those pixels take only the levels that decode to their alpha: every
    /// one decodes exactly, at some cost to the rest of the block. The
    /// quick fit moves each that decodes otherwise to the level nearest it
    /// of those that keep it, at any price.
    Exact,
}

/// A price on a pixel at 0 or 255 that decodes otherwise
/// ([`Tuning::extreme_price`]) that no error reaches: each such pixel is
/// moved to a level that keeps its alpha wherever one does. It is never
/// scaled by a unit ([`price_in`]).
pub(crate) const UNLIMITED: u32 = u32::MAX;

/// `price` in a unit of `2^shift`, as the fits read it: an unlimited one
/// as it is.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn price_in(price: u32, shift: u8) -> u32 {
    if price == UNLIMITED {
        UNLIMITED
    } else {
        price << shift
    }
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

    /// How many times a plane's error with alpha free its error pinned may
    /// be and still be kept ([`Tuning::pin_margin`]): none under
    /// [`Extremes::Exact`], which pins always.
    pub(crate) const fn margin_of(&self) -> u32 {
        if matches!(self.extremes, Extremes::Exact) {
            0
        } else {
            self.pin_margin
        }
    }

    /// The price of a pixel at 0 or 255 that decodes otherwise
    /// ([`Tuning::extreme_price`]): [`UNLIMITED`] under
    /// [`Extremes::Exact`], so that each moves to a level that keeps it.
    pub(crate) const fn price_of(&self) -> u32 {
        if matches!(self.extremes, Extremes::Exact) {
            UNLIMITED
        } else {
            self.extreme_price
        }
    }

    /// Of the `listed` choices of a block with alpha, predicted at `costs`,
    /// how many an opaque block would be fitted as: the rest are taken under
    /// [`Tuning::shown`]'s condition.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn plain_of(&self, costs: impl Fn(usize) -> f32, listed: usize) -> usize {
        let most = self.checked_for(true).min(listed);
        let bar = self.margin * costs(0);
        let mut count = most.min(1);
        while count < most && (self.margin <= 0.0 || costs(count) <= bar) {
            count += 1;
        }
        count
    }

    /// How many of the choices listed are fitted for a block whose every
    /// pixel is opaque or not: 1 to [`Tuning::MOST_CHECKED`].
    pub(crate) fn checked_for(&self, opaque: bool) -> usize {
        let checked = if opaque || self.checked_alpha == 0 {
            self.checked
        } else {
            self.checked_alpha
        };
        usize::from(checked).clamp(1, Self::MOST_CHECKED)
    }

    /// [`Tuning::margin`] for a block whose every pixel is opaque, or
    /// [`Tuning::margin_alpha`] for another.
    pub(crate) const fn margin_for(&self, opaque: bool) -> f32 {
        if opaque {
            self.margin
        } else {
            self.margin_alpha
        }
    }

    /// What [`Effort::Default`](super::Effort::Default) uses: the four
    /// choices predicted best, every partition scored unless mode 6 is
    /// predicted under an error of 32.
    ///
    /// On 2,048 blocks of each of forty textures of a viewer's cache, at
    /// the median by texture, checking four choices was worth 0.37 dB
    /// over taking the first, and every partition 0.07 dB over the best
    /// sixteen by [`Shortlist::Proxy`], summed; by texture the two were
    /// alike (`tools/regret`). On the forty whole textures, settling
    /// under 32 took a third off the time for 0.04 dB of colour PSNR at
    /// the median.
    ///
    /// Alpha's ends are pinned to the 0 and 255 a subset holds
    /// ([`Extremes::Ends`]). On the fourteen of those textures with alpha
    /// it lost about 70% fewer texels at 255 and 85% fewer at 0, for 0.05
    /// to 0.1 dB of colour PSNR and no time.
    ///
    /// The fit decodes nothing to choose: it starts from the span of the
    /// pixels along their axis, solves once, rounds the endpoints by the
    /// form and corrects each index by one level where that decodes
    /// nearer. Modes 0 and 2 are scored, and no block is held to the
    /// plainest mode 6 block. Against `Default` as it was, that took half
    /// the time, for RGB PSNR of 52.1 / 39.2 against 52.6 / 39.0.
    ///
    /// The small planes' eigenvalues are found in closed form, with one
    /// turn of the model's power method and two of the fit's.
    ///
    /// Every partition into three is predicted, not one a mode found by
    /// splitting the block twice, which left `Default` under `Fast` on
    /// opaque textures of fine detail, by up to 2.2 dB: where three subsets
    /// would code a block best, the partition splitting found was seldom the
    /// one. On 963 opaque textures, most of them hard ones, PSNR is at or
    /// above `Fast`'s on every one. It rose by more than 0.01 dB on 688, by
    /// up to 2.5 dB, and fell by as much on 58, one by 0.45. The encode took
    /// 7% longer over the sample, and 1% at the median texture.
    ///
    /// A block whose four choices before them are all predicted under 300
    /// is not offered partitions into three ([`Tuning::settle_last`]). None
    /// is ever predicted under 120, so where the last is under that nothing
    /// is lost. From there to 300 it moved PSNR by more than 0.01 dB on
    /// three of those textures, up on two and down 0.018 on one; without
    /// it, the encode took a quarter longer than before. At 500, PSNR fell
    /// on 13.
    ///
    /// Every block is fitted as its best four choices, by the curves
    /// searched for the first choice alone. Fitting fewer where the best is
    /// predicted under a set error ([`Tuning::narrow`]), passing over
    /// partitions into three likewise ([`Tuning::settle_three`]), or
    /// reading curves searched for the cost of the choices fitted, took up
    /// to a quarter off the time, but cost textures that score high, where
    /// nearly every block is under such an error, up to 1.4 dB, and over 60
    /// dB up to 13.
    ///
    /// Alpha's ends are pinned to the 0 and 255 a subset holds and fitted
    /// free as well, and the free fit kept only where it is better by more
    /// than one unit of squared error for each pixel at 0 or 255 it loses
    /// ([`Tuning::extreme_price`] of 1); a pixel at 0 or 255 is moved to a
    /// level that keeps it where that costs no more. On a cut-out of
    /// near-exact colour pinning always cost 6 dB of colour PSNR, and
    /// keeping whichever fit was the less lost two and a half times as many
    /// exact 0s and 255s over the forty textures; at a price of 1, 61,269
    /// 0s against 103,778, with alpha PSNR 0.1 dB higher at the median and
    /// colour PSNR level.
    ///
    /// A block with alpha whose pixels take two colours at most is fitted
    /// in mode 4 as well ([`Tuning::two_colors`]), as at `Fast`. On 444
    /// textures with alpha, most of them hard ones, the error fell on 85,
    /// by up to 3.6 dB, and rose on none; two of them had scored under
    /// `Fast` for the want of it.
    pub const DEFAULT: Self = Self {
        model: model::FITTED,
        modes: 0b1111_1111,
        shortlist: Shortlist::Every,
        checked: 4,
        checked_alpha: 4,
        model_turns: 1,
        fit_turns: 2,
        insets: [[0.0, 0.0], [0.0625, 0.0625], [-0.0625, -0.0625], [0.0, 0.0]],
        inset_count: 1,
        refits: 0,
        exact_indices: false,
        check_p: false,
        settle: 32.0,
        gates: false,
        flat: 0.0,
        corrected: true,
        correlation: false,
        packed: false,
        split: false,
        form: Form::Curves,
        floor: false,
        extremes: Extremes::Ends,
        closed: true,
        settle_three: 0.0,
        settle_last: 300.0,
        narrow: [0.0; 3],
        margin: 0.0,
        margin_alpha: 0.0,
        alpha_weight: 1,
        pin_margin: 1,
        extreme_price: 1,
        two_colors: true,
        exact_more: 3,
        shown: false,
    };

    /// What [`Effort::Fast`](super::Effort::Fast) uses: the two choices
    /// predicted best of an opaque block, the second fitted only where it is
    /// predicted within twice the first, and the three of a block with
    /// alpha, and the best kept; one partition into two,
    /// nearest the split of the block's places at their mean
    /// ([`Shortlist::Sign`]); none where mode 6 is predicted
    /// under an error of 64, and none into three where the best choice
    /// before them is predicted under 1,280; the small
    /// planes' eigenvalues in closed form, and no turn of the model's
    /// power method before the one its eigenvalue is read from, which is
    /// the fit's one turn.
    ///
    /// It took 706 ns a block over the sample, 3.3 times the speed of
    /// `Fast` as it was, for RGB PSNR of 50.96 / 38.57.
    ///
    /// No turn before the eigenvalue's, and one of the fit's in place of
    /// two, with partitions into three under 1,280 in place of 1,024, took
    /// 3.4% off the time; on the forty whole textures no PSNR figure fell
    /// by more than 0.016 dB.
    ///
    /// It reads the curves searched for the first choice alone
    /// (`model::FITTED`).
    ///
    /// The second choice within 1.1 times the first took 15 ns a block more
    /// over the sample at AVX-512, and 21 more held to AVX2, from 82 and 132;
    /// within 1.25 times, 20 and 30 more, and within 1.5 times, 24 and 36.
    /// Within twice the first, with partitions where mode 6 is predicted at
    /// 64 or more in place of 256, took 25 ns more at AVX-512 and 41 held to
    /// AVX2, from 108 and 175: on the forty textures the opaque colour median
    /// rose from 49.30 to 49.55 dB and luma's from 49.51 to 49.86, and RGB
    /// PSNR was higher on 39 and lower on none.
    ///
    /// Alpha's ends are pinned, and fitted free as well, the free fit kept
    /// only where it is better by more than 16 units of squared error for
    /// each pixel at 0 or 255 it loses ([`Tuning::extreme_price`]); a pixel
    /// at 0 or 255 is moved to a level that keeps it where that costs no
    /// more. Over the forty textures that keeps more exact 0s than pinning
    /// always (30,077 lost against 35,241), with alpha PSNR 0.8 dB higher
    /// at the median, and codes a near-exact cut-out 2.7 dB nearer.
    ///
    /// A block with alpha whose pixels take two colours at most is fitted
    /// in mode 4 as well ([`Tuning::two_colors`]), which the model, reading
    /// only spreads, rarely lists. On a texture of flat colours under soft
    /// alpha that took colour PSNR from 72.0 to 93.7 dB and alpha's from
    /// 61.0 to 63.8, and on another colour from 82.0 dB to exact; on the
    /// forty textures it changed 5, none for the worse. Such blocks are 2%
    /// of the sample's, and the encode took about 2% longer.
    ///
    /// A block with alpha is fitted as the three choices predicted best,
    /// however they are predicted: the model is less sure of their order.
    /// Fitted as an opaque block's two, such blocks left `Fast` under
    /// `Faster`, which fits three, on 112 of 444 textures with alpha, most
    /// of them hard ones, by up to 5.1 dB. PSNR rose on 442 of them, by 0.11
    /// dB at the median and by up to 7.1, and fell on none. Eight are left
    /// under `Faster`, by 0.15 dB at most: on a few blocks of each, rotations
    /// of modes 4 and 5 are predicted before the choice `Faster` fits, which
    /// has none. The encode took a third longer on a texture with alpha, and
    /// 3 to 6% over the sample.
    ///
    /// Of those three, the ones an opaque block would not be fitted as are
    /// taken only where the sum of the block's error and of its colours' as
    /// they show falls too ([`Tuning::shown`]). By the error alone, a few
    /// nearly clear pixels outweighed the one that showed: the colours as
    /// they show fell by more than 0.01 dB on 25 of those textures, one by
    /// 13.9, where they now do on nine, by 0.5 at most. Were they never to
    /// fall on any block, 19 textures would be left under `Faster`, not
    /// eight, and one of them by 5.0 dB.
    ///
    /// Partitions into three are offered in mode 0 as well as mode 2. On the
    /// forty textures RGB PSNR rose on 12 and fell on none; on a texture of
    /// fine detail it rose 0.18 dB, on a photograph's darkest 0.09; the
    /// encode took 1 to 2% longer.
    ///
    /// Every partition into three is predicted, not one a mode found by
    /// splitting the block twice: where three subsets would code a block
    /// best, the partition splitting found was another on nearly every
    /// block. On 66 colour textures under the perceptual metric RGB PSNR
    /// rose on 23 and fell on none, by up to 1.48 dB; luma rose on 19 and
    /// fell on four, one by 0.73; on 20 normal and occlusion maps RGB rose
    /// on 18 and fell on none.
    pub const FAST: Self = Self {
        model: model::FITTED,
        shortlist: Shortlist::Sign(1),
        checked: 2,
        checked_alpha: 3,
        margin: 2.0,
        model_turns: 0,
        fit_turns: 1,
        settle: 64.0,
        closed: true,
        settle_three: 1280.0,
        pin_margin: 1,
        extreme_price: 16,
        // Two, as the lean efforts add: with one, the third choice listed
        // took the place of one that keeps alpha.
        exact_more: 2,
        shown: true,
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

/// What an encode at `Fast` or `Default` holds its blocks to beside their
/// error.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Holds {
    /// Whether every pixel whose alpha is 0 or 255 decodes to it, where alpha
    /// counts: the effort's tuning is its own with [`Extremes::Exact`].
    pub(crate) exact: bool,
    /// Where a block as the effort keeps it is over this, the choice of least
    /// error that is not, of those fitted for the block, is kept in its place
    /// ([`encode_within`]). An encode has none unless it is an escalation's.
    pub(crate) limit: Option<Limit>,
}

/// What [`Effort::Fast`](super::Effort::Fast) uses.
pub(crate) static FAST: Tuning = Tuning::FAST;
/// What [`Effort::Default`](super::Effort::Default) uses.
pub(crate) static DEFAULT: Tuning = Tuning::DEFAULT;
/// What [`Effort::Fast`](super::Effort::Fast) uses with exact extremes
/// ([`Settings::with_exact_extremes`](super::Settings::with_exact_extremes)).
pub(crate) static FAST_EXACT: Tuning = Tuning {
    extremes: Extremes::Exact,
    ..Tuning::FAST
};
/// What [`Effort::Default`](super::Effort::Default) uses with exact
/// extremes.
pub(crate) static DEFAULT_EXACT: Tuning = Tuning {
    extremes: Extremes::Exact,
    ..Tuning::DEFAULT
};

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
/// alpha counts, as [the reference fit](crate::bc7::encode::fit) holds it:
/// alpha's endpoints at the greatest value stored, and the P-bits over
/// them set.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) fn fit(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> Fitted {
    fit_by(texels, stats, choice, &Weigh::weights(*weights), tuning)
}

/// [`fit`] with the error counted by `weigh`.
fn fit_by(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Fitted {
    fit_under(
        texels,
        stats,
        choice,
        weigh,
        tuning,
        u64::MAX,
        &Axes::NONE,
        IN_ORDER,
    )
}

/// The planes of a choice in the order the block holds them: its subsets
/// in turn, or the colours and then the lone channel.
const IN_ORDER: [u8; 3] = [0, 1, 2];

/// [`fit`], given up as soon as the error reaches `bound`: past the plane
/// that takes it there, nothing more is fitted, and what is returned is an
/// unfinished block with an error at or over `bound`. A choice is kept
/// only where its error is under the best so far, so one fitted under
/// that bound is kept where, and as, it would be fitted whole. A plane
/// whose axis the predictor kept in `axes` is fitted along it.
///
/// The planes are fitted in the order `order` gives them, a permutation of
/// the choice's planes as [`IN_ORDER`] numbers them, the rest of it
/// unread. Each plane is fitted alone, so a choice fitted whole is the
/// same block in any order, and one given up is given up in any order:
/// only how soon changes.
#[expect(
    clippy::too_many_arguments,
    reason = "the block, the choice, how it is fitted, and what it must beat and how"
)]
fn fit_under(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weigh: &Weigh,
    tuning: &Tuning,
    bound: u64,
    axes: &Axes,
    order: [u8; 3],
) -> Fitted {
    let weights = &weigh.weights;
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
    let held = m.alpha_bits != 0 && opaque(stats) && weights[3] != 0;

    let mut error = 0;
    if m.alpha_bits == 0 {
        // A mode that stores no alpha decodes it to 255.
        let below = stats.whole.below_opaque();
        error = u64::from(weights[3]) * below;
        debug_assert_eq!(
            below,
            texels
                .present()
                .map(|texel| u64::from(255 - texel[3]).pow(2))
                .sum::<u64>()
        );
        if error >= bound {
            return Fitted { block, error };
        }
    }

    let colors = Layer {
        slots: [0, 1, 2, 3],
        count: 3,
        bits: m.color_bits,
        index_bits: m.index_bits,
        secondary: false,
    };
    let (layers, count) = if m.index_bits2 == 0 {
        let count = if m.alpha_bits == 0 { 3 } else { 4 };
        ([Layer { count, ..colors }, colors], 1)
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
        let colors = Layer {
            index_bits: if swapped { wide } else { narrow },
            secondary: swapped,
            ..colors
        };
        ([colors, lone], 2)
    };

    // Each subset's pixels, a bit each, and its anchor.
    let subset_of = bptc::partition(m.subsets, choice.partition());
    let anchors = bptc::anchors(m.subsets, choice.partition());
    // A mode has several subsets or several layers, not both.
    let planes = usize::from(m.subsets) * count;
    debug_assert!(m.subsets == 1 || count == 1);
    debug_assert!((0..planes).all(|plane| order[..planes].contains(&(plane as u8))));
    for &plane_at in &order[..planes] {
        let (subset, layer) = if count == 1 {
            (plane_at, &layers[0])
        } else {
            (0, &layers[usize::from(plane_at & 1)])
        };
        let mask = if m.subsets == 1 {
            u16::MAX
        } else {
            let mut mask = 0u16;
            for (pixel, &of) in subset_of.iter().enumerate() {
                mask |= u16::from(of == subset) << pixel;
            }
            mask
        };
        // Under 3, which the bounds of the anchors and endpoints need not
        // check.
        let subset = usize::from(subset) % 3;
        let anchor = usize::from(anchors[subset] & 15);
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
            shift: weigh.shift,
            bits: layer.bits,
            p: mode.p_bits(),
            p_one: holds && mode.p_bits() != PBits::None,
            index_bits: layer.index_bits,
            keep: Keep::NONE,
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
        let channels = &plane.channels[..plane.count];
        let colors = count == 1 || plane_at & 1 == 0;
        let axis = axes.of(tuning, choice, subset, colors, channels);
        let fitted = plane.fit_along(tuning, axis);
        // The anchor's index is stored without its top bit, which must
        // be clear: where it is set, the plane's two ends change places
        // and every index of the subset turns about, which decodes the
        // same. By selects, since which way it goes is the block's own.
        let top = 1u8 << (layer.index_bits - 1);
        let turn = fitted.indices[anchor] & top != 0;
        let flip = select_unpredictable(turn, 2 * top - 1, 0);
        let [low, high] = fitted.stored.map(u32::from_le_bytes);
        let first = select_unpredictable(turn, high, low).to_le_bytes();
        let second = select_unpredictable(turn, low, high).to_le_bytes();
        let ends = &mut block.endpoints[subset];
        for (channel, &slot) in fitted_slots[..plane.count].iter().enumerate() {
            ends[0][slot] = first[channel];
            ends[1][slot] = second[channel];
        }
        if mode.p_bits() != PBits::None {
            let [p0, p1] = fitted.p;
            block.p_bits[subset] = select_unpredictable(turn, [p1, p0], [p0, p1]);
        }
        let indices = if layer.secondary {
            &mut block.indices2
        } else {
            &mut block.indices
        };
        // The subset's own indices, by a mask of bytes made from its
        // mask of bits rather than a branch a pixel, sixteen at once.
        let own = u128::from(bytes_of(mask as u8)) | u128::from(bytes_of((mask >> 8) as u8)) << 64;
        let turned = u128::from_le_bytes(fitted.indices) ^ u128::from_le_bytes([flip; 16]);
        *indices = ((u128::from_le_bytes(*indices) & !own) | (turned & own)).to_le_bytes();
        error += fitted.error;
        if error >= bound {
            return Fitted { block, error };
        }
    }
    debug_assert!(
        {
            let mut ordered = block;
            ordered.order_anchors();
            ordered == block
        },
        "every anchor's top bit is clear"
    );
    Fitted { block, error }
}

/// Each bit of `bits` widened to a byte of all ones or of none, the lowest
/// bit the lowest byte: the byte's own bit picked out of copies of `bits`,
/// carried into its top place by adding 127, and that place spread down.
fn bytes_of(bits: u8) -> u64 {
    let picked = (u64::from(bits) * 0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
    let tops = (picked + 0x7F7F_7F7F_7F7F_7F7F) & 0x8080_8080_8080_8080;
    (tops >> 7) * 0xFF
}

/// The square root of `x`, correctly rounded: the processor's where the
/// crate has `std`, and `libm`'s without it, which rounds alike, so that
/// both builds make the same bytes.
#[inline(always)]
pub(crate) fn sqrt(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        libm::sqrtf(x)
    }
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
/// It is the floor a tuning can hold an encode to ([`Tuning::floor`]): no
/// block such an encode writes has more error than this one. `stats` are
/// those of `texels`. Each pixel's index
/// is found as the quick fit finds its last ones, from the level nearest
/// its projection outward, which is the index trying every level gives.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) fn plain(
    texels: &Texels,
    stats: &Stats,
    weights: &[u32; 4],
    bound: u64,
) -> Option<Fitted> {
    plain_by(texels, stats, &Weigh::weights(*weights), bound)
}

/// [`plain`] with the error counted by `weigh`.
fn plain_by(texels: &Texels, stats: &Stats, weigh: &Weigh, bound: u64) -> Option<Fitted> {
    let weights = &weigh.weights;
    let six = mode_6();
    let mode = six.mode();
    let plane = Plane {
        stats,
        mask: stats.mask,
        channels: [0, 1, 2, 3],
        count: 4,
        weight: *weights,
        shift: weigh.shift,
        bits: mode.info().color_bits,
        p: mode.p_bits(),
        p_one: false,
        index_bits: mode.info().index_bits,
        keep: Keep::NONE,
    };
    debug_assert_eq!(stats.mask, texels.mask);
    let fitted = plane.plainest(bound)?;
    let mut block = Block::new(mode);
    block.endpoints[0] = fitted.stored;
    block.p_bits[0] = fitted.p;
    block.indices = fitted.indices;
    block.order_anchors();
    Some(Fitted {
        block,
        error: fitted.error,
    })
}

/// [`plain`] by trying every level for every pixel: what it is held to.
#[cfg(test)]
pub(crate) fn plain_every(texels: &Texels, weights: &[u32; 4], bound: u64) -> Option<Fitted> {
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
    for (entry, &w) in palette.iter_mut().zip(bptc::weights(4)) {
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

/// The block for `texels` in mode 6 straight from its two extreme pixels
/// ([`Tuning::flat`]), or nothing where a channel varies too much for it.
///
/// The extremes are by fixed weights, two of red, four of green, one of
/// blue and four of alpha where alpha is fitted: one least and one
/// greatest of whole numbers with each pixel's number in their low bits,
/// the lower-numbered pixel of the least alike and the higher of the
/// greatest.
fn flat(stats: &Stats, weigh: &Weigh, tuning: &Tuning) -> Option<Fitted> {
    let weights = &weigh.weights;
    let opaque = opaque(stats);
    let (channels, limit): (&[usize], f32) = if opaque {
        (&[0, 1, 2], tuning.flat)
    } else {
        (&[0, 1, 2, 3], tuning.flat / 10.0)
    };
    let whole = &stats.whole;
    let n = whole.n as f32;
    if n == 0.0 {
        return None;
    }
    for &channel in channels {
        if whole.scatter(channel, channel) as f32 >= limit * n * n {
            return None;
        }
    }
    let held = opaque && weights[3] != 0;
    if tuning.extremes == Extremes::Exact && kept(stats, weights) {
        return None;
    }
    let fixed = [2i32, 4, 1, if held { 0 } else { 4 }];
    let (mut least, mut greatest) = (i32::MAX, i32::MIN);
    for pixel in 0..16 {
        if stats.mask >> pixel & 1 == 0 {
            continue;
        }
        let mut dot = 0;
        for (channel, &by) in fixed.iter().enumerate() {
            dot += by * i32::from(stats.x[channel][pixel]);
        }
        let key = dot * 16 + pixel as i32;
        least = least.min(key);
        greatest = greatest.max(key);
    }
    let (low, high) = ((least & 15) as usize, (greatest & 15) as usize);
    let six = mode_6();
    let mode = six.mode();
    let plane = Plane {
        stats,
        mask: u16::MAX,
        channels: [0, 1, 2, 3],
        count: if held { 3 } else { 4 },
        weight: *weights,
        shift: weigh.shift,
        bits: mode.info().color_bits,
        p: mode.p_bits(),
        p_one: held,
        index_bits: mode.info().index_bits,
        keep: Keep::NONE,
    };
    let fitted = plane.between(tuning, low, high);
    let mut block = Block::new(mode);
    for channel in 0..plane.count {
        block.endpoints[0][0][channel] = fitted.stored[0][channel];
        block.endpoints[0][1][channel] = fitted.stored[1][channel];
    }
    if held {
        let most = ((1u16 << mode.info().alpha_bits) - 1) as u8;
        block.endpoints[0][0][3] = most;
        block.endpoints[0][1][3] = most;
    }
    block.p_bits[0] = fitted.p;
    block.indices = fitted.indices;
    block.order_anchors();
    Some(Fitted {
        block,
        error: fitted.error,
    })
}

/// Whether the floor holds for `texels` under `tuning`: where it is asked
/// for, and not where every alpha of 0 must be kept, which the plainest
/// block cannot.
fn floors(stats: &Stats, weights: &[u32; 4], tuning: &Tuning) -> bool {
    tuning.floor && !(tuning.extremes == Extremes::Exact && kept(stats, weights))
}

/// Whether [`Tuning::extremes`] has anything to keep in the block: alpha
/// that counts, in a block with alpha, at 0 or 255 somewhere.
fn kept(stats: &Stats, weights: &[u32; 4]) -> bool {
    weights[3] != 0 && !opaque(stats) && extreme(stats)
}

/// The block for `texels` coded as `choice` as an encode under `tuning`
/// codes it where it keeps that choice: the quick fit, and for mode 6 the
/// plainest block where the floor holds and that is better. The error is
/// counted by `weigh`, by its opaque blocks' weights where the block is.
pub(crate) fn fit_chosen_by(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Fitted {
    let weigh = &weigh.at(opaque(stats));
    match heavier(stats, weigh, tuning) {
        Some(heavier) => measured(
            texels,
            weigh,
            fit_chosen_under(texels, stats, choice, &heavier, tuning),
        ),
        None => fit_chosen_under(texels, stats, choice, weigh, tuning),
    }
}

/// [`fit_chosen_by`] under the weights the encode chose by.
fn fit_chosen_under(
    texels: &Texels,
    stats: &Stats,
    choice: Choice,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Fitted {
    let fitted = fit_by(texels, stats, choice, weigh, tuning);
    if choice != mode_6() || !floors(stats, &weigh.weights, tuning) {
        return fitted;
    }
    plain_by(texels, stats, weigh, fitted.error).unwrap_or(fitted)
}

/// Whether every pixel the image has in the block is opaque: its alpha
/// sums to 255 a pixel, which no alpha under 255 lets it reach. What
/// [`Texels::opaque`] says, from the sums made already.
fn opaque(stats: &Stats) -> bool {
    stats.whole.sum[3] == 255 * stats.whole.n
}

/// Whether `texels`, whose statistics are `stats`, are fitted as
/// [`TWO_COLORS`] after the choices `listed` ([`Tuning::two_colors`]): a
/// block with alpha of at most two colours whose list lacks it.
pub(crate) fn also_two_colors(
    texels: &Texels,
    stats: &Stats,
    tuning: &Tuning,
    mut listed: impl Iterator<Item = Choice>,
) -> bool {
    tuning.two_colors
        && !opaque(stats)
        && texels.two_colors()
        && listed.all(|choice| choice != TWO_COLORS)
}

/// Whether some pixel the image has in the block has an alpha of 0 or
/// 255.
fn extreme(stats: &Stats) -> bool {
    stats.x[3]
        .iter()
        .enumerate()
        .any(|(pixel, &alpha)| stats.mask >> pixel & 1 != 0 && (alpha == 0 || alpha == 255))
}

/// The order in which to fit the planes of `choice` for the block `stats`
/// is of where it must beat a best so far ([`fit_under`]): the plane
/// likely to have most error for the time it takes first, so that a
/// choice that loses is given up after fewer.
///
/// A partition's subsets go by their count of pixels in a whole block,
/// the greatest first ([`BY_SIZE`]). Mode 4's lone channel goes first
/// where its scatter's trace, by its weight, is over a third of the
/// colours': a plane of one channel takes about a third of the time of
/// three. Mode 5's lone channel, of eight bits stored, goes last.
///
/// On the forty textures' sample, the planes of `Default`'s choices that
/// lose took 0.92 of the time they took in the block's order, against
/// 0.84 in the best order there is (by the planes' own errors, which are
/// not known beforehand).
fn order(choice: Choice, stats: &Stats, weights: &[u32; 4]) -> [u8; 3] {
    let mode = choice.mode();
    let m = mode.info();
    if m.subsets > 1 {
        let partition = usize::from(choice.partition() & 63);
        return BY_SIZE[usize::from(m.subsets == 3)][partition];
    }
    if mode.number() != 4 {
        return IN_ORDER;
    }
    // The lone channel, and the colours with it under a rotation; alpha
    // apart where it is held.
    let lone = usize::from(choice.rotation()).wrapping_sub(1) & 3;
    let held = opaque(stats) && weights[3] != 0;
    let trace = |channel: usize| {
        let scatter = u64::from(stats.whole.scatter(channel, channel).unsigned_abs());
        u64::from(weights[channel]) * scatter
    };
    let mut colors = 0;
    for channel in 0..4 {
        if channel != lone && !(held && channel == 3) {
            colors += trace(channel);
        }
    }
    if 3 * trace(lone) > colors {
        [1, 0, 2]
    } else {
        IN_ORDER
    }
}

/// For each partition into two, and each into three, its subsets in order
/// of their count of pixels, the greatest first, and of two as many the
/// earlier: what [`order`] gives a partition.
static BY_SIZE: [[[u8; 3]; 64]; 2] = {
    let mut orders = [[[0; 3]; 64]; 2];
    let mut partition = 0;
    while partition < 64 {
        let (mut two, mut three) = ([0u8; 3], [0u8; 3]);
        let mut pixel = 0;
        while pixel < 16 {
            two[bptc::PARTITIONS2[partition][pixel] as usize] += 1;
            three[bptc::PARTITIONS3[partition][pixel] as usize] += 1;
            pixel += 1;
        }
        orders[0][partition] = by_size(two);
        orders[1][partition] = by_size(three);
        partition += 1;
    }
    orders
};

/// The numbers of three subsets of `sizes` pixels, the greatest first, of
/// two alike the earlier: an insertion sort.
const fn by_size(sizes: [u8; 3]) -> [u8; 3] {
    let mut order = [0, 1, 2];
    let mut at = 1;
    while at < 3 {
        let mut back = at;
        while back > 0 && sizes[order[back] as usize] > sizes[order[back - 1] as usize] {
            order.swap(back - 1, back);
            back -= 1;
        }
        at += 1;
    }
    order
}

/// The block for `texels` the analytical encoder makes under `tuning`:
/// the best by its error of the first [`Tuning::checked`] choices the
/// predictor lists, each fitted by the quick fit, held to the floor where
/// [`Tuning::floor`] asks.
#[cfg(test)]
pub(crate) fn encode(texels: &Texels, weights: &[u32; 4], tuning: &Tuning) -> Fitted {
    let mut stats = Stats::EMPTY;
    let families = model::Families::of(&tuning.model);
    encode_with(&mut stats, texels, weights, tuning, &families)
}

/// [`encode`], its block's statistics made in `stats`, a place the caller
/// keeps from block to block, and the tuning's curves read as `families`
/// lays them out, which the caller makes once.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "the tests encode a block at a time")
)]
pub(crate) fn encode_with(
    stats: &mut Stats,
    texels: &Texels,
    weights: &[u32; 4],
    tuning: &Tuning,
    families: &model::Families,
) -> Fitted {
    let (level, weigh) = (crate::level::best(), &Weigh::weights(*weights));
    encode_by(level, stats, texels, weigh, tuning, families)
}

/// [`encode_with`] with the error counted by `weigh`, by its opaque
/// blocks' weights where the block is, and the grey rule's search at
/// `level`, the encoder's.
pub(crate) fn encode_by(
    level: fearless_simd::Level,
    stats: &mut Stats,
    texels: &Texels,
    weigh: &Weigh,
    tuning: &Tuning,
    families: &model::Families,
) -> Fitted {
    let texels = &texels.weighed(&weigh.weights);
    let weigh = &weigh.at(texels.opaque());
    if let Some(color) = texels.solid() {
        return Fitted {
            block: solid::block(color),
            error: 0,
        };
    }
    // A block of one channel coded exactly as one is settled, and so is a
    // grey one of two values.
    let one = Grey::of(texels);
    let grey = one.map(|grey| grey::fitted(level, &grey, &weigh.weights));
    if let Some((grey, _)) = grey
        && grey.error == 0
    {
        return grey;
    }
    if let Some(block) = one.as_ref().and_then(grey::two) {
        return Fitted { block, error: 0 };
    }
    stats.fill(texels);
    let stats = &*stats;
    let own = match heavier(stats, weigh, tuning) {
        Some(heavier) => measured(
            texels,
            weigh,
            encode_filled(texels, stats, &heavier, tuning, families),
        ),
        None => encode_filled(texels, stats, weigh, tuning, families),
    };
    match grey {
        Some((grey, _)) if grey_kept(own.block.mode.number(), own.error, grey.error) => grey,
        _ => own,
    }
}

/// [`encode_by`], and where the block it makes is over `limit`, the block of
/// least error that is not, of the choices fitted for it and the grey rule's:
/// the block `encode_by` makes where they are all over.
///
/// A grey block's mode 6 is always the rule's, as in [`grey_kept`]. The
/// tuning is an effort's, which weighs alpha as the metric does and holds no
/// block to the floor.
pub(crate) fn encode_within(
    level: fearless_simd::Level,
    stats: &mut Stats,
    texels: &Texels,
    weigh: &Weigh,
    tuning: &Tuning,
    families: &model::Families,
    limit: Option<Limit>,
) -> Fitted {
    let kept = encode_by(level, stats, texels, weigh, tuning, families);
    let Some(limit) = limit else {
        return kept;
    };
    debug_assert!(
        tuning.alpha_weight <= 1 && !tuning.floor && tuning.flat <= 0.0,
        "an effort's own tuning"
    );
    let weigh = &weigh.at(texels.opaque());
    let over = |fitted: &Fitted| {
        let decoded = crate::bc7::reference::texels(&fitted.block.bytes());
        limit.over(texels, &decoded, &weigh.weights)
    };
    if !over(&kept) {
        return kept;
    }
    let texels = &texels.weighed(&weigh.weights);
    // A block over has some error, and so is no rule's but the grey one's,
    // and its statistics are made.
    let grey = Grey::of(texels).map(|grey| grey::fitted(level, &grey, &weigh.weights).0);
    let is_grey = grey.is_some();
    let mut best = grey.filter(|grey| !over(grey));
    let mut out = [Candidate::NONE; Tuning::MOST_CHECKED + 3];
    let mut axes = Axes::NONE;
    let (count, _) = listed(texels, stats, weigh, tuning, families, &mut out, &mut axes);
    for candidate in &out[..count] {
        if is_grey && candidate.choice == mode_6() {
            continue;
        }
        let fitted = fit_by(texels, stats, candidate.choice, weigh, tuning);
        if best.is_none_or(|best| fitted.error < best.error) && !over(&fitted) {
            best = Some(fitted);
        }
    }
    best.unwrap_or(kept)
}

/// Whether a grey block is kept as the rule codes it, at an error of
/// `grey`, against the effort's own block of mode `mode` and error `own`:
/// unless its own is better and of another mode. A grey block's mode 6 is
/// the rule's, so that a block's choice always makes it again. A `grey` of
/// `u64::MAX` is no grey block, never kept.
pub(crate) const fn grey_kept(mode: u8, own: u64, grey: u64) -> bool {
    grey != u64::MAX && (mode == 6 || grey <= own)
}

/// The weights a block with alpha is predicted, fitted and chosen under
/// where [`Tuning::alpha_weight`] asks for alpha to count more, and alpha
/// counts at all.
fn heavier(stats: &Stats, weigh: &Weigh, tuning: &Tuning) -> Option<Weigh> {
    let weights = &weigh.weights;
    if tuning.alpha_weight <= 1 || weights[3] == 0 || opaque(stats) {
        return None;
    }
    let [r, g, b, a] = *weights;
    Some(Weigh {
        weights: [r, g, b, a.saturating_mul(tuning.alpha_weight)],
        ..*weigh
    })
}

/// Whether a block of `texels` is better as `new` than as `old`, each its
/// pixels as they decode and its error, by the sum of that error and the
/// error of its colours as they show ([`Tuning::shown`]): a pixel nearly
/// clear may move the first far and show nothing of it. The sum is what
/// falls, so the second may grow by less than the first falls.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn shows_better(
    texels: &Texels,
    weights: &[u32; 4],
    old: (&[[u8; 4]; 16], u64),
    new: (&[[u8; 4]; 16], u64),
) -> bool {
    let of = |(decoded, error): (&[[u8; 4]; 16], u64)| {
        255 * error + texels.shown_error(decoded, weights)
    };
    of(new) < of(old)
}

/// `fitted` with its error measured again under `weigh`: what the block
/// decodes to against the pixels the image has.
fn measured(texels: &Texels, weigh: &Weigh, fitted: Fitted) -> Fitted {
    let bytes = fitted.block.bytes();
    Fitted {
        block: fitted.block,
        error: texels.error(&crate::bc7::reference::texels(&bytes), &weigh.weights),
    }
}

/// The choices fitted for the block `texels`, whose statistics are `stats`,
/// put in `out`, which holds three more than the tuning's list: those the
/// predictor lists, its axes kept in `axes`, and those offered beside them.
/// How many there are, and the places of those taken only where the sum of
/// both errors falls too ([`Tuning::shown`]).
fn listed(
    texels: &Texels,
    stats: &Stats,
    weigh: &Weigh,
    tuning: &Tuning,
    families: &model::Families,
    out: &mut [Candidate],
    axes: &mut Axes,
) -> (usize, core::ops::Range<usize>) {
    let weights = &weigh.weights;
    let size = tuning.checked_for(opaque(stats));
    let mut count = predict::rank_by(
        stats,
        opaque(stats),
        (weights, &weigh.floats()),
        tuning,
        families,
        &mut out[..size],
        axes,
    );
    // The choices taken only where the sum of both errors falls too: of
    // those listed.
    let past = if tuning.shown && !opaque(stats) && weights[3] != 0 {
        tuning.plain_of(|place| out[place].predicted, count)..count
    } else {
        0..0
    };
    if also_two_colors(texels, stats, tuning, out[..count].iter().map(|c| c.choice)) {
        out[count].choice = TWO_COLORS;
        count += 1;
    }
    // Under exact extremes, a block with alpha at 0 or 255 is offered
    // modes 5 and 4 with alpha alone.
    if tuning.extremes == Extremes::Exact && kept(stats, weights) {
        let mut listed = [0u16; Tuning::MOST_CHECKED + 3];
        for (bits, candidate) in listed.iter_mut().zip(&out[..count]) {
            *bits = candidate.choice.bits();
        }
        let (offers, offered) = exact_offers(tuning, &listed[..count]);
        for &choice in &offers[..offered] {
            out[count].choice = choice;
            count += 1;
        }
    }
    (count, past)
}

/// [`encode_with`] for a block whose statistics are made and which is not
/// of one colour.
fn encode_filled(
    texels: &Texels,
    stats: &Stats,
    weigh: &Weigh,
    tuning: &Tuning,
    families: &model::Families,
) -> Fitted {
    let weights = &weigh.weights;
    let floor = floors(stats, weights, tuning);
    if tuning.flat > 0.0
        && let Some(fitted) = flat(stats, weigh, tuning)
    {
        // The floor, where it is asked for and better.
        if !floor {
            return fitted;
        }
        return plain_by(texels, stats, weigh, fitted.error).unwrap_or(fitted);
    }
    let size = tuning.checked_for(opaque(stats));
    // A list of one, or as many as are fitted and three more, filled only
    // where it is.
    let mut one = [Candidate::NONE];
    let mut many;
    let out: &mut [Candidate] =
        if size == 1 && !tuning.two_colors && tuning.extremes != Extremes::Exact {
            &mut one
        } else {
            many = [Candidate::NONE; Tuning::MOST_CHECKED + 3];
            &mut many[..size + 3]
        };
    // The axes the predictor finds on the way, for the fit not to find
    // them again.
    let mut axes = Axes::NONE;
    let (count, past) = listed(texels, stats, weigh, tuning, families, out, &mut axes);
    if count == 1 && !floor {
        // One choice and no floor: its fit is the block, made where it is
        // returned.
        let choice = out[0].choice;
        return fit_under(
            texels,
            stats,
            choice,
            weigh,
            tuning,
            u64::MAX,
            &axes,
            IN_ORDER,
        );
    }
    let six = mode_6();
    let mut best: Option<Fitted> = None;
    let mut other: Option<Fitted> = None;
    let mut has_six = false;
    for (place, candidate) in out[..count].iter().enumerate() {
        has_six |= candidate.choice == six;
        // A choice need only be fitted while it may still beat the best:
        // it is given up as soon as its error reaches that, the sooner for
        // its planes of most error first.
        let past = past.contains(&place);
        let least = match other {
            Some(other) if past && best.is_none_or(|best| other.error < best.error) => Some(other),
            _ => best,
        };
        let (bound, order) = match least {
            Some(best) => (best.error, order(candidate.choice, stats, weights)),
            None => (u64::MAX, IN_ORDER),
        };
        let fitted = fit_under(
            texels,
            stats,
            candidate.choice,
            weigh,
            tuning,
            bound,
            &axes,
            order,
        );
        if past {
            if least.is_none_or(|least| fitted.error < least.error) {
                other = Some(fitted);
            }
        } else if best.is_none_or(|best| fitted.error < best.error) {
            best = Some(fitted);
        }
    }
    if let (Some(old), Some(new)) = (best, other)
        && new.error < old.error
    {
        let [was, is] =
            [old, new].map(|fitted| crate::bc7::reference::texels(&fitted.block.bytes()));
        if shows_better(texels, weights, (&was, old.error), (&is, new.error)) {
            best = Some(new);
        }
    }
    if !floor {
        return match best {
            Some(best) => best,
            // No choice listed: mode 6 by the quick fit.
            None => fit_by(texels, stats, six, weigh, tuning),
        };
    }
    // The floor. Mode 6's quick fit starts from the plainest endpoints
    // where every pick is by the error, and so is never worse; unless
    // alpha's ends are pinned, which the plainest endpoints, both P-bits
    // set, may not reach.
    let pinned = tuning.extremes != Extremes::Free && kept(stats, weights);
    let sure = has_six && tuning.exact_indices && tuning.check_p && !pinned;
    if let Some(best) = best
        && sure
    {
        return best;
    }
    // The plainest block need only be known where it is better than the
    // list's best: it stops as soon as its error reaches that, and the
    // list's best is kept, as it is where the two are as good.
    let bound = best.map_or(u64::MAX, |best| best.error);
    let Some(floor) = plain_by(texels, stats, weigh, bound) else {
        let Some(best) = best else {
            unreachable!("no error reaches the greatest number");
        };
        return best;
    };
    let fitted = if has_six {
        None
    } else {
        Some(fit_by(texels, stats, six, weigh, tuning))
    };
    match fitted {
        Some(fitted) if fitted.error <= floor.error => fitted,
        _ => floor,
    }
}
