//! Prediction: the choices a block could be coded by, each with the error
//! [the model](super::model) expects of it, the least first.
//!
//! No block is fitted to make the list. Each choice costs the moments of
//! its subsets, which are sums under a mask, and the outline of the
//! scatter matrix of each plane of each subset.
//!
//! # Families
//!
//! Every mode is predicted; the two of three subsets, 0 and 2, for every
//! partition into three, or, where a tuning asks for it
//! ([`Tuning::split`](super::Tuning::split)), for one each, found by
//! splitting the block twice. Modes 0 to 3 store no alpha and decode it as
//! 255, so they are only for opaque blocks; mode 7 is only for blocks with
//! alpha, since on an opaque one it holds alpha with half its colour bits.
//!
//! - **Mode 6**: one subset, four-bit indices. An opaque block's alpha is
//!   held at 255 with the P-bits set, so its three colours have seven
//!   bits; any other block's four channels have eight.
//! - **Modes 5 and 4**: one subset, a plane for the colours and one for
//!   the channel the rotation puts alone. Rotation 0 leaves alpha alone,
//!   and in an opaque block alpha is held, so the colours are all there
//!   is. Each other rotation takes a colour out to be coded alone, with
//!   indices of its own, and puts alpha with the other two; in an opaque
//!   block alpha is held there, so two colours share a line and the third
//!   has its own. The four rotations are four parts of the one scatter
//!   matrix, and mode 4's index selector only says which plane has three
//!   bits of index, so all twelve choices take four outlines of the
//!   colour planes and four sums of squares.
//! - **Modes 1 and 3** (opaque) or **mode 7** (with alpha): two subsets.
//!   The moments of a partition's second subset are sums under its mask,
//!   and the first's are the block's less those. Modes 1 and 3 share
//!   their subsets' outlines, and differ in their curves.
//!
//! # Partitions
//!
//! Which partitions are scored is the shortlist ([`Shortlist`]): every
//! one of the 64, or a few found from the block's projections on its
//! principal axis. Both short ways start from the same projections: the
//! axis of the whole block (in the colours, or in all four channels where
//! there is alpha), and each pixel's place along it.
//!
//! - [`Shortlist::Shape`] splits the places in two where the sum of
//!   squares within the two parts is least, which makes a mask of sixteen
//!   bits, and takes the partitions nearest that mask by the count of
//!   pixels they put on the other side, either way round.
//! - [`Shortlist::Proxy`] ranks every partition by the sum of squares of
//!   the places within its two subsets, from two sums under its mask, and
//!   takes the least.
//!
//! The partitions taken are then scored in full, as above.
//!
//! A partition the list could not take is passed over before its subsets
//! are outlined, which is most of the work. A subset's predicted cost is
//! `n` times `line * (whole - s) + cost(s)`, where `whole` is its trace
//! over its squared count and `s` its spread, at most `whole`; the cost is
//! straight between the curve's entries, so its least over every spread up
//! to some top is at the top or at an entry below it. The top comes from
//! the trace and the sum of the squared entries of the scatter matrix,
//! which bound its largest eigenvalue. Where the least of a partition's
//! two subsets is at or over what the list holds last, the list is full
//! and the partition would not be taken. Where many partitions are scored,
//! all 64 bounds are found at once, a lane each.
//!
//! # Weights
//!
//! A curve is fitted to errors measured under the uniform metric. Under
//! other weights a plane's spread and its error both grow with the
//! weights, so the curve is read at the spread over the mean weight of
//! the plane's channels and its cost is multiplied by that mean, which is
//! exact where every weight is multiplied alike.
//!
//! A channel of weight 0 counts for nothing, and is left out of every
//! plane the predictor reads, as held alpha is: a colour plane of modes 4
//! and 5 with one such channel is read as a plane of two. (Counted in, it
//! read the curve of three channels at two thirds of the weight, and on
//! flat opaque blocks with alpha given no weight put modes 4 and 5, which
//! fit them exactly, off the list.)

use core::hint::select_unpredictable;

use crate::bc7::choice::Choice;

use super::model::{Families, M1, M3, M7, Principal, pick, something};
use super::stats::Stats;
use super::{Holds, Tuning};
use crate::bc7::block::Mode;
use crate::bc7::encode::Report;
use crate::encode::color::weigh::Weigh;
use crate::pixels::Pixels;

mod bounds;
mod curves;
mod lanes;
#[cfg(test)]
mod oracle;
mod shortlists;
mod subsets;
mod whole;

#[cfg(any(feature = "unstable-measure", test))]
use super::quick::lanes::SHOWN;
pub(crate) use super::quick::lanes::Work;
use bounds::MARGIN;
#[cfg(test)]
pub(crate) use bounds::count4;
pub(crate) use curves::PLANNED;
use curves::{Model, SPANS, counted, same};
pub(crate) use lanes::KeptRooms;
pub(crate) use lanes::tells_in_lanes;
#[cfg(test)]
pub(crate) use oracle::{
    axes_of, in_order, leasts_both, list_of, partitions_both, rank_in_order, rotations_both,
};
use shortlists::{gated, moves_apart, shortlist};
use subsets::{partition_alone, partition_lean, partitions_of, threes};
use whole::{whole_general, whole_lean};

/// Encodes the image `pixels` into `blocks`, `across` a row, as
/// [`Effort::Fast`](crate::Effort::Fast) encodes a block at a time, with
/// the predictor's blocks and the fit's planes in the lanes of `level`'s
/// vectors: see [`lanes`]. Its blocks are held to what `holds` says: with
/// exact extremes, under the tuning of [`FAST_EXACT`](super::FAST_EXACT).
///
/// Never inlined, nor is any function here or in [`lean`](super::lean) that
/// sets up working memory on the stack: inlined where the encoder chooses
/// its path, one path's working memory, about 150 KB, took a place in that
/// frame on every path, under the working memory of the path taken.
#[inline(never)]
pub(crate) fn encode_image(
    level: fearless_simd::Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    holds: Holds,
) -> Report {
    let mut work = Work::new();
    work.hold(holds);
    fearless_simd::dispatch!(level, simd => lanes::stacked(simd, &mut work, pixels, blocks, across, weigh))
}

/// [`encode_image`] in `work` and `rooms`, a scratch's, which an earlier
/// encode may have left as it will: each batch of blocks writes what it
/// reads of them.
pub(crate) fn encode_image_in(
    level: fearless_simd::Level,
    (work, rooms): (&mut Work, &mut KeptRooms),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    holds: Holds,
) -> Report {
    work.hold(holds);
    fearless_simd::dispatch!(level, simd => match rooms.at(simd) {
        Some(rooms) => lanes::encode_at(simd, (work, rooms), pixels, blocks, across, weigh),
        None => lanes::stacked(simd, work, pixels, blocks, across, weigh),
    })
}

/// Encodes the image `pixels` into `blocks`, `across` a row, each block as
/// its choice in `told` says, as an encode told its choices does a block
/// at a time, under `tuning`, the quick fit's, with planes in vector lanes
/// at `level`. Under weights the lanes hold only ([`tells_in_lanes`]).
/// Never inlined, for the reason [`encode_image`] gives.
#[inline(never)]
pub(crate) fn encode_told(
    level: fearless_simd::Level,
    pixels: &Pixels<'_>,
    (told, blocks): (&[Choice], &mut [[u8; 16]]),
    across: usize,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Report {
    let mut work = Work::new();
    let blocks = (told, blocks);
    fearless_simd::dispatch!(level, simd => told_at(simd, &mut work, pixels, blocks, across, (weigh, tuning)))
}

/// [`lanes::told_in`] as a function of its own, made for `simd`'s
/// instruction set: inlined where [`encode_told`] dispatches, a level's
/// arrays of lanes ([`Room`](super::kernel::Room)) were held in the frame
/// that holds `work`, beside those of the level the encode runs at.
#[inline(never)]
fn told_at<S: fearless_simd::Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: (&[Choice], &mut [[u8; 16]]),
    across: usize,
    (weigh, tuning): (&Weigh, &Tuning),
) -> Report {
    simd.vectorize(
        #[inline(always)]
        || lanes::told_in(simd, work, pixels, blocks, across, weigh, tuning),
    )
}

/// Encodes the image `pixels` into `blocks`, `across` a row, as
/// [`Effort::Default`](crate::Effort::Default) encodes a block at a time,
/// with the predictor's blocks and the planes of the choices it checks in
/// the lanes of `level`'s vectors: see [`lanes::listed`]. Its blocks are
/// held to what `holds` says: with exact extremes, under the tuning of
/// [`DEFAULT_EXACT`](super::DEFAULT_EXACT).
/// Never inlined, for the reason [`encode_image`] gives.
#[inline(never)]
pub(crate) fn encode_listed(
    level: fearless_simd::Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    holds: Holds,
) -> Report {
    let mut work = Work::new();
    work.hold(holds);
    fearless_simd::dispatch!(level, simd => lanes::listed::stacked(
        simd,
        &mut work,
        pixels,
        blocks,
        across,
        weigh,
        #[cfg(any(feature = "unstable-measure", test))]
        None,
    ))
}

/// [`encode_listed`] in a scratch's `work` and `rooms`, as
/// [`encode_image_in`].
pub(crate) fn encode_listed_in(
    level: fearless_simd::Level,
    (work, rooms): (&mut Work, &mut KeptRooms),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    holds: Holds,
) -> Report {
    work.hold(holds);
    fearless_simd::dispatch!(level, simd => match rooms.at(simd) {
        Some(rooms) => lanes::listed::encode_at(
            simd,
            (work, rooms),
            pixels,
            blocks,
            across,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            None,
        ),
        None => lanes::listed::stacked(
            simd,
            work,
            pixels,
            blocks,
            across,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            None,
        ),
    })
}

/// [`encode_listed`] with colour counted by how much of it can show, as
/// `visible` scales it, and with `exact`, every pixel at 0 or 255 kept
/// where alpha counts: for the measuring hooks. Never inlined, for the
/// reason [`encode_image`] gives.
#[cfg(any(feature = "unstable-measure", test))]
#[inline(never)]
pub(crate) fn encode_listed_visible(
    level: fearless_simd::Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
    visible: crate::bc7::encode::visible::Visible,
    exact: bool,
) -> Report {
    let mut work = Work::new();
    work.exact = exact;
    work.visible = Some(visible);
    // Each batch's scales, held here and not in the work every encode
    // holds.
    let mut shown = SHOWN;
    let shown = Some(&mut shown);
    fearless_simd::dispatch!(level, simd => lanes::listed::stacked(simd, &mut work, pixels, blocks, across, weigh, shown))
}

/// The most choices a block is given a prediction for: mode 6, mode 5's
/// four rotations, mode 4's eight, two modes of 64 partitions into two,
/// and mode 0's 16 and mode 2's 64 partitions into three.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) const MOST: usize = 1 + 4 + 8 + 2 * 64 + 16 + 64;

/// How the model predicts a plane's error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub enum Form {
    /// The line, and a cost a pixel read from the kind's curve of the
    /// spread ([`Tuning::model`]).
    Curves,
    /// The line, and a cost a pixel in two terms with nothing fitted: the
    /// squared distance between the plane's two pixels that lie farthest
    /// apart along its axis (for mode 6 and a lone channel, the squared
    /// range of each channel) over twelve times the squared count of gaps
    /// between levels; and each endpoint's channel off by a uniform error
    /// of a step between its values, seen by a pixel at weight `w` as
    /// `(1 - w)^2 + w^2` of it, which over evenly spaced levels has the
    /// mean `(2K - 1) / (3 (K - 1))`.
    Spans,
}

/// Which partitions of two subsets the predictor scores. A count of 0
/// scores none, so that no choice of two subsets is listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    not(feature = "unstable-measure"),
    expect(
        unreachable_pub,
        reason = "exported only with the `unstable-measure` feature"
    )
)]
pub enum Shortlist {
    /// All 64.
    Every,
    /// The given count of those nearest the split of the block's
    /// projections on its axis.
    #[cfg_attr(
        not(any(feature = "unstable-measure", test)),
        expect(dead_code, reason = "measured against the others, and not used")
    )]
    Shape(u8),
    /// The given count of those that leave the least spread of the
    /// projections within their subsets.
    #[cfg_attr(
        not(any(feature = "unstable-measure", test)),
        expect(dead_code, reason = "measured against the others, and not used")
    )]
    Proxy(u8),
    /// The given count of those nearest the split of the block's
    /// projections at their mean: each pixel by which side of the mean it
    /// lies on.
    Sign(u8),
}

/// One plane of one subset as the predictor saw it: what the model's
/// curve was read for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Part {
    /// The kind of plane, one of the constants above; nothing where the
    /// part is not there.
    pub(crate) kind: u8,
    /// The pixels.
    pub(crate) n: u8,
    /// The trace of the plane's scatter matrix, times the pixels' count.
    pub(crate) trace: f32,
    /// Its largest eigenvalue, times the pixels' count.
    pub(crate) l1: f32,
    /// The squared span the spans form reads ([`Form::Spans`]), each
    /// channel's by its weight; nothing under the curves.
    pub(crate) span: f32,
    /// The sum of the weights of the plane's channels.
    pub(crate) weight: f32,
}

impl Part {
    /// The error the spans form predicts for the part: see [`Form::Spans`].
    pub(crate) fn by_spans(&self) -> f32 {
        if self.n == 0 {
            return 0.0;
        }
        let n = f32::from(self.n);
        let (levels, values, discount) = SPANS[usize::from(self.kind)];
        let gaps = (levels - 1) as f32;
        let mean = (2 * levels - 1) as f32 / (3.0 * gaps);
        let ends = if values >= 256 {
            0.0
        } else {
            let step = 255.0 / (values - 1) as f32;
            step * step / 12.0 * mean * self.weight * discount
        };
        let index = self.span / (12.0 * gaps * gaps);
        (self.trace - self.l1) / n + n * (ends + index)
    }
}

/// A choice and what the model expects of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    /// The choice.
    pub(crate) choice: Choice,
    /// The squared error predicted, each channel's by its weight.
    pub(crate) predicted: f32,
    /// The planes the prediction is the sum of: one for mode 6, the
    /// colours and the lone channel for modes 4 and 5, a subset each for
    /// the others. A part of no pixels is not there.
    #[cfg_attr(
        not(any(feature = "unstable-measure", test)),
        expect(dead_code, reason = "read only by the measuring hooks and the tests")
    )]
    pub(crate) parts: [Part; 3],
}

/// A part that is not there.
const NO_PART: Part = Part {
    kind: 0,
    n: 0,
    trace: 0.0,
    l1: 0.0,
    span: 0.0,
    weight: 0.0,
};

impl Candidate {
    /// A candidate to fill a list with before it is ranked.
    pub(crate) const NONE: Self = Self {
        choice: choice(6, 0, 0, false),
        predicted: f32::INFINITY,
        parts: [NO_PART; 3],
    };
}

/// The choice of `mode` with these fields.
const fn choice(mode: u8, partition: u8, rotation: u8, selector: bool) -> Choice {
    let Some(mode) = Mode::new(mode) else {
        unreachable!();
    };
    match Choice::new(mode, partition, rotation, selector) {
        Some(choice) => choice,
        None => unreachable!(),
    }
}

/// Where the predictor puts the choices it costs, in the order it costs
/// them.
trait Sink {
    /// Whether of two choices predicted alike the sink keeps first the one
    /// that comes first in the predictor's order ([`order`]), whatever
    /// order they are offered in: then choices may be offered out of
    /// their order.
    const ORDERED: bool;

    /// Whether the sink keeps only the first of the least it is offered,
    /// as a list of one does: then of a run of choices offered at once it
    /// need only be offered that one.
    const LEAST: bool;

    /// Takes `choice`, predicted at `predicted`, if it is among the best
    /// so far, after those predicted as well, so the first offered of two
    /// stays first. `parts` gives the planes the prediction was read of,
    /// for a sink that keeps them.
    fn offer(&mut self, choice: Choice, predicted: f32, parts: impl FnOnce() -> [Part; 3]);

    /// The least error predicted of the choices taken, or infinity where
    /// none is.
    fn least(&self) -> f32;

    /// What an offer must be predicted under to be taken: infinity until
    /// the sink is full, and then the prediction of the last it holds.
    fn bar(&self) -> f32;
}

/// Where `choice` comes in the order the predictor offers its choices:
/// mode 6, mode 5's rotations, mode 4's with its index selector clear and
/// then set, each partition into two in modes 1 and 3, or 7, and each into
/// three in modes 0 and 2.
fn order(choice: Choice) -> u16 {
    let partition = u16::from(choice.partition());
    let rotation = u16::from(choice.rotation());
    match choice.mode().number() {
        6 => 0,
        5 => 1 + rotation,
        4 => 5 + 4 * u16::from(choice.index_selector()) + rotation,
        1 | 7 => 13 + 2 * partition,
        3 => 14 + 2 * partition,
        0 => 141 + 2 * partition,
        _ => 142 + 2 * partition,
    }
}

/// The list a block's candidates are kept in: the best so far, as many
/// as it holds, the least predicted error first.
struct List<'a> {
    out: &'a mut [Candidate],
    count: usize,
}

impl Sink for List<'_> {
    const ORDERED: bool = true;
    const LEAST: bool = false;

    fn offer(&mut self, choice: Choice, predicted: f32, parts: impl FnOnce() -> [Part; 3]) {
        // Whether the candidate `other` comes after this choice: predicted
        // over it, or alike and later in the predictor's order. Choices
        // offered in that order are never alike and earlier.
        #[expect(
            clippy::float_cmp,
            reason = "choices predicted alike are kept in the predictor's order"
        )]
        let after = |other: &Candidate| {
            other.predicted > predicted
                || other.predicted == predicted && order(other.choice) > order(choice)
        };
        let size = self.out.len();
        if size == 0 || self.count == size && !after(&self.out[size - 1]) {
            return;
        }
        let candidate = Candidate {
            choice,
            predicted,
            parts: parts(),
        };
        let mut at = self.count.min(size - 1);
        while at > 0 && after(&self.out[at - 1]) {
            self.out[at] = self.out[at - 1];
            at -= 1;
        }
        self.out[at] = candidate;
        self.count = (self.count + 1).min(size);
    }

    fn least(&self) -> f32 {
        if self.count == 0 {
            f32::INFINITY
        } else {
            self.out[0].predicted
        }
    }

    fn bar(&self) -> f32 {
        let size = self.out.len();
        if size == 0 || self.count < size {
            f32::INFINITY
        } else {
            self.out[size - 1].predicted
        }
    }
}

/// The best choice alone: what a list of one holds, without the parts,
/// kept by selecting in place of branching.
#[derive(Clone, Copy)]
struct Best {
    choice: Choice,
    /// The prediction of `choice`; no number before any choice is
    /// offered, which every offer is taken over.
    predicted: f32,
    /// Whether a choice has been offered.
    any: bool,
}

impl Best {
    /// Before any choice is offered.
    const NONE: Self = Self {
        choice: choice(6, 0, 0, false),
        predicted: f32::NAN,
        any: false,
    };
}

impl Sink for Best {
    const ORDERED: bool = false;
    const LEAST: bool = true;

    #[inline(always)]
    fn offer(&mut self, choice: Choice, predicted: f32, _: impl FnOnce() -> [Part; 3]) {
        // A list of one takes the first choice offered, and then any not
        // predicted at or over the one it holds: also any after one
        // predicted as no number.
        #[expect(
            clippy::neg_cmp_op_on_partial_ord,
            reason = "the list's test, which takes any offer over no number"
        )]
        let take = !(predicted >= self.predicted);
        // Which way it goes is the block's own: selects, which the
        // compiler otherwise makes branches of.
        self.choice = select_unpredictable(take, choice, self.choice);
        self.predicted = pick(take, predicted, self.predicted);
        self.any = true;
    }

    fn least(&self) -> f32 {
        if self.any {
            self.predicted
        } else {
            f32::INFINITY
        }
    }

    fn bar(&self) -> f32 {
        // An offer predicted as no number is taken over any: none is
        // passed over by a bar.
        self.least()
    }
}

/// The axes the quick fit would find again for planes the predictor
/// outlined by multiplications, as the predictor found them: for each, the
/// vector it multiplied taken one turn more, which is the fit's axis, to
/// the bit, where the fit takes one turn more than the model and the
/// plane's trace is above nothing ([`principal_turned`]).
///
/// Kept for the planes whose channels the predictor knew: the whole block
/// in mode 6's channels, each rotation's colours, and the two subsets of a
/// partition into two scored alone. Each is kept with the channels it is
/// of, which the fit's plane must have for it to be read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Axes {
    /// The whole block's, then each rotation's colours', then each subset's.
    planes: [[f32; 4]; 7],
    /// The channels of each, one more than each channel's number in a
    /// nibble, the first lowest: 0 where nothing is kept.
    keys: [u16; 7],
    /// The partition the subsets are of.
    partition: u8,
}

impl Axes {
    /// Nothing kept.
    pub(crate) const NONE: Self = Self {
        planes: [[0.0; 4]; 7],
        keys: [0; 7],
        partition: 0,
    };

    /// Where the whole block's is kept.
    const WHOLE: usize = 0;
    /// Where rotation 0's colours' is, the others' after it.
    const ROTATION: usize = 1;
    /// Where the first subset's is, the second's after it.
    const SUBSET: usize = 5;

    /// The key of `channels`.
    #[inline(always)]
    const fn key(channels: &[usize]) -> u16 {
        let mut key = 0;
        let mut at = 0;
        while at < channels.len() {
            key |= (channels[at] as u16 + 1) << (4 * at);
            at += 1;
        }
        key
    }

    /// Keeps at `at` the axis `next` of the plane of `channels` whose
    /// outline is `outline`: where its trace is above nothing, and nowhere
    /// otherwise, the fit then finding none.
    #[inline(always)]
    fn keep<const N: usize>(
        &mut self,
        at: usize,
        channels: &[usize; N],
        outline: &Principal,
        next: &[f32; N],
    ) {
        let mut wide = [0f32; 4];
        wide[..N].copy_from_slice(next);
        self.planes[at] = wide;
        self.keys[at] = select_unpredictable(something(outline.trace), Self::key(channels), 0);
    }

    /// The axis kept for the plane of `channels` that the fit of `choice`
    /// makes of its subset `subset`, the colours where `colors` (or every
    /// channel the mode fits as one), under `tuning`; nothing where none
    /// is kept for it, or the fit's turns are not the model's and one.
    pub(crate) fn of(
        &self,
        tuning: &Tuning,
        choice: Choice,
        subset: usize,
        colors: bool,
        channels: &[usize],
    ) -> Option<[f32; 4]> {
        if u16::from(tuning.fit_turns) != u16::from(tuning.model_turns) + 1 {
            return None;
        }
        let at = match choice.mode().number() {
            6 => Self::WHOLE,
            4 | 5 if colors => Self::ROTATION + usize::from(choice.rotation() & 3),
            1 | 3 | 7 if choice.partition() == self.partition => Self::SUBSET + (subset & 1),
            _ => return None,
        };
        let key = self.keys[at];
        (key != 0 && key == Self::key(channels)).then_some(self.planes[at])
    }
}

/// Fills `out` with the best of the choices for the block `stats` is
/// of, the least predicted error first, as many as `out` holds, and gives
/// how many of them are to be fitted: all there are, or fewer where the
/// best is predicted under one of [`Tuning::narrow`]. Of two predicted
/// alike, the one offered first comes first: mode 6, mode 5, mode 4, then
/// each partition in order, mode 1 before mode 3.
///
/// `opaque` says every pixel the image has in the block is opaque, and
/// `weights` what a unit of squared error counts for in each channel.
///
/// A list of one is given the best choice without its parts: see
/// [`rank_listed`] for them.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "for the tests: an encode and the tools rank by `rank_with`"
    )
)]
pub(crate) fn rank(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    out: &mut [Candidate],
) -> usize {
    let mut axes = Axes::NONE;
    let families = Families::of(&tuning.model);
    rank_with(stats, opaque, weights, tuning, &families, out, &mut axes)
}

/// [`rank`], reading the curves laid out as `families` lays out the
/// tuning's, and keeping in `axes` the axes of the planes outlined on the
/// way that the fit would find again.
pub(crate) fn rank_with(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    families: &Families,
    out: &mut [Candidate],
    axes: &mut Axes,
) -> usize {
    let weight = weights.map(|weight| weight as f32);
    rank_by(
        stats,
        opaque,
        (weights, &weight),
        tuning,
        families,
        out,
        axes,
    )
}

/// [`rank_with`], the predictions made with each channel's weight as
/// `weight` has it: `weights` in the units the tuning's thresholds are in.
pub(crate) fn rank_by(
    stats: &Stats,
    opaque: bool,
    (weights, weight): (&[u32; 4], &[f32; 4]),
    tuning: &Tuning,
    families: &Families,
    out: &mut [Candidate],
    axes: &mut Axes,
) -> usize {
    let [first] = out else {
        let count = rank_listed_by(
            stats,
            opaque,
            (weights, weight),
            tuning,
            families,
            out,
            axes,
        );
        if count == 0 {
            return 0;
        }
        // Three at most under the first, two under the second, one under
        // the third.
        let best = out[0].predicted;
        let mut most = count;
        for (fewer, &under) in tuning.narrow.iter().enumerate() {
            if best < under {
                most = most.min(3 - fewer);
            }
        }
        let margin = tuning.margin_for(opaque);
        if margin > 0.0 {
            let bar = margin * best;
            let mut within = 1;
            while within < most && out[within].predicted <= bar {
                within += 1;
            }
            most = within;
        }
        return most;
    };
    let mut best = Best::NONE;
    rank_into(
        stats,
        opaque,
        (weights, weight),
        tuning,
        families,
        &mut best,
        axes,
    );
    if !best.any {
        return 0;
    }
    *first = Candidate {
        choice: best.choice,
        predicted: best.predicted,
        parts: [NO_PART; 3],
    };
    1
}

/// [`rank`], each candidate with its parts however long the list.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) fn rank_listed(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    out: &mut [Candidate],
) -> usize {
    let mut axes = Axes::NONE;
    let families = Families::of(&tuning.model);
    let weight = weights.map(|weight| weight as f32);
    rank_listed_by(
        stats,
        opaque,
        (weights, &weight),
        tuning,
        &families,
        out,
        &mut axes,
    )
}

/// [`rank_listed`], reading and keeping what [`rank_by`] reads and keeps.
fn rank_listed_by(
    stats: &Stats,
    opaque: bool,
    weights: (&[u32; 4], &[f32; 4]),
    tuning: &Tuning,
    families: &Families,
    out: &mut [Candidate],
    axes: &mut Axes,
) -> usize {
    let mut list = List { out, count: 0 };
    rank_into(stats, opaque, weights, tuning, families, &mut list, axes);
    list.count
}

/// [`rank`] into `sink`, reading and keeping what [`rank_by`] reads and
/// keeps.
fn rank_into(
    stats: &Stats,
    opaque: bool,
    (weights, weight): (&[u32; 4], &[f32; 4]),
    tuning: &Tuning,
    families: &Families,
    sink: &mut impl Sink,
    axes: &mut Axes,
) {
    let model = Model {
        tuning,
        families,
        weight: *weight,
        // Every weight exactly 1, to the bit.
        unit: weight.map(f32::to_bits) == [1f32.to_bits(); 4],
    };
    let list = sink;
    let has = |mode: u8| tuning.modes >> mode & 1 != 0;
    let whole = &stats.whole;
    let n = whole.n;
    // Alpha is held where every pixel is opaque and alpha counts.
    let held = opaque && weights[3] != 0;

    // Every channel counts, as under most metrics: then no plane leaves
    // one out.
    let every = !weights.contains(&0);
    // The whole block's outline in the channels mode 6 fits, which are
    // those the shortlist of partitions projects on too.
    let kept;
    let whole_channels: &[usize] = match (every, held) {
        (true, true) => &[0, 1, 2],
        (true, false) => &[0, 1, 2, 3],
        (false, _) => {
            kept = counted(if held { &[0, 1, 2] } else { &[0, 1, 2, 3] }, weights);
            &kept.0[..kept.1]
        }
    };
    let rotated = (has(5) || has(4)) && (!tuning.correlation || moves_apart(whole, opaque));
    let modes = if rotated {
        [has(5), has(4)]
    } else {
        [false; 2]
    };

    // Where every channel has some weight and the curves are read, mode 6
    // and the rotations in channels known at once.
    let (whole_outline, settled) = if n != 0 && !model.spans() && every {
        let (six, list) = (has(6), &mut *list);
        match (held, model.unit, n == 16) {
            (false, false, false) => {
                whole_lean::<false, false, false>(&model, whole, six, modes, list, axes)
            }
            (false, false, true) => {
                whole_lean::<false, false, true>(&model, whole, six, modes, list, axes)
            }
            (false, true, false) => {
                whole_lean::<false, true, false>(&model, whole, six, modes, list, axes)
            }
            (false, true, true) => {
                whole_lean::<false, true, true>(&model, whole, six, modes, list, axes)
            }
            (true, false, false) => {
                whole_lean::<true, false, false>(&model, whole, six, modes, list, axes)
            }
            (true, false, true) => {
                whole_lean::<true, false, true>(&model, whole, six, modes, list, axes)
            }
            (true, true, false) => {
                whole_lean::<true, true, false>(&model, whole, six, modes, list, axes)
            }
            (true, true, true) => {
                whole_lean::<true, true, true>(&model, whole, six, modes, list, axes)
            }
        }
    } else {
        whole_general(stats, &model, held, weights, whole_channels, modes, list)
    };

    let modes: &[(u8, usize)] = if opaque {
        &[(1, M1), (3, M3)]
    } else {
        &[(7, M7)]
    };
    let two = modes.iter().any(|&(mode, _)| has(mode));
    let three = opaque && (has(0) || has(2));
    if settled || !(two || three) {
        return;
    }
    let channels: &[usize] = if opaque { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let counted_channels;
    let channels = if every {
        channels
    } else {
        counted_channels = counted(channels, weights);
        &counted_channels.0[..counted_channels.1]
    };
    // Where every channel counts, alpha is held just where the block is
    // opaque, and these are the channels of the whole block's outline.
    let outline = if every || same(channels, whole_channels) {
        whole_outline
    } else {
        model.outline(whole, channels)
    };
    let gate =
        |variance: f32| !tuning.gates || gated(whole, channels, &model.weight, &outline, variance);
    if two && gate(100.0) {
        let chosen = shortlist(stats, channels, &model, &outline);
        // A partition alone has a way of its own.
        let alone = chosen.is_power_of_two();
        if alone {
            let partition = chosen.trailing_zeros() as usize;
            let modes = if opaque {
                [(has(1), 1, M1), (has(3), 3, M3)]
            } else {
                [(has(7), 7, M7), (false, 7, M7)]
            };
            // Where every channel counts, the subsets' channels are the
            // block's first three or four, known at once.
            match (every && !model.spans(), opaque, model.unit) {
                (true, true, false) => {
                    partition_lean::<3, false>(stats, &model, modes, partition, list, axes);
                }
                (true, true, true) => {
                    partition_lean::<3, true>(stats, &model, modes, partition, list, axes);
                }
                (true, false, false) => {
                    partition_lean::<4, false>(stats, &model, modes, partition, list, axes);
                }
                (true, false, true) => {
                    partition_lean::<4, true>(stats, &model, modes, partition, list, axes);
                }
                (false, ..) => partition_alone(stats, &model, channels, modes, partition, list),
            }
        }
        if !alone {
            partitions_of(stats, &model, channels, modes, chosen, list);
        }
    }
    // Partitions into three only where nothing listed yet is predicted
    // under the setting: they are for the blocks two subsets do not code.
    // Nor where the list is full of choices predicted under another.
    let (best, last) = (list.least(), list.bar());
    if three && gate(500.0) && best >= tuning.settle_three && last >= tuning.settle_last {
        threes(stats, &model, channels, &outline, list);
    }
}
