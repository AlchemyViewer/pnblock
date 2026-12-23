//! [`Effort::Fast`](crate::Effort::Fast)'s encode with the predictor's
//! blocks and the fit's planes in vector lanes: what
//! [`super::encode_image`] runs.
//!
//! The predictor ([`super::rank_with`]) takes a block at a time, and most
//! of its steps are short chains of scalar arithmetic, each waiting on the
//! last. Here a lane is a block instead, sixteen at a time, and the steps
//! the predictor takes under [`Tuning::FAST`] are taken for all of them at
//! once:
//!
//! 1. **The batch.** Up to [`BATCH`] blocks are cut from the image, their
//!    channels laid out as planes. A block of one colour is coded by rule
//!    and goes no further; the rest are put in two bins, the opaque blocks,
//!    whose alpha is held, and the others.
//! 2. **The whole block.** For sixteen blocks of a bin at a time, each
//!    channel's sixteen pixels are turned so that a vector holds one pixel
//!    of every block, and each block's sums, scatter matrix and outlines are
//!    made lane by lane: mode 6's prediction, then each rotation's of modes
//!    5 and 4, offered after mode 6 to a list of as many choices as the
//!    tuning checks ([`Tuning::checked`]), a lane a block.
//! 3. **The partition.** The blocks mode 6 does not settle go into a second
//!    bin. Each one's partition into two nearest the split of its pixels by
//!    which side of their mean they lie on along its axis is found, and
//!    predicted in modes 1 and 3, or 7, sixteen at a time again.
//! 4. **The choices.** An opaque block that nothing so far predicts low is
//!    offered every partition into three, sixteen whole blocks at a time
//!    and a partition each, all sixteen blocks at once, and a block the
//!    image has only some pixels of a block at a time. An opaque block's
//!    second choice is fitted where it is predicted within
//!    [`Tuning::margin`] of the first, and every choice listed for a block
//!    with alpha.
//! 5. **The fit.** Each choice is cut into its planes, and the planes are
//!    binned by how they are stored and fitted sixteen at a time, a plane a
//!    lane, by the quick fit's steps ([`fit`]). A block is the first of its
//!    choices of least error: its planes' shares of its bits and its
//!    choice's own.
//!
//! Every lane takes the operations the predictor and the quick fit take for
//! its block, on the same numbers in the same order, so each block's
//! list is the predictor's, and its bytes those of the encode a block at a time,
//! at every instruction set: the tests hold them so. The predictor leaves a
//! channel of no weight out of its planes. Alpha of none is left out of
//! them in the lanes too, every block's planes then in its colours as an
//! opaque block's are, with alpha not held; under a metric that gives some
//! colour no weight, the encode is made a block at a time. Under one whose
//! weights sum to more than the fit's lanes hold, the choices are fitted a
//! block at a time. A block the image has only some pixels of is offered
//! its partitions into three a block at a time, but its planes are fitted
//! in the lanes with the rest, over the pixels it has.
//!
//! The larger functions here are inlined into the instruction set's code,
//! save in builds with debug assertions: unoptimised, one frame would hold
//! every value of every function inlined into it.

use fearless_simd::prelude::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::u8x64;

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::Report;
use crate::bc7::encode::fit::blockwise;
use crate::bc7::encode::solid;
use crate::bc7::encode::told;
use crate::pixels::Pixels;

use super::super::bins::{self, Bin, Bins, Estimates};
use super::super::cut;
use super::super::kernel::assign::{
    Outline, column_of, greatest_row, nearest, part, scatter, sums, times, weighed,
};
use super::super::kernel::layout::LANE_WEIGHT;
use super::super::kernel::load::{gather_in, vector};
use super::super::kernel::{BATCH, F, LANES, M, Room, U, bit, channels, pick, repeated};
use super::super::model::Principal;
use super::super::model::lanes::{CURVES, Reading, costs};
use super::super::quick::lanes::within::held_to;
use super::super::quick::lanes::{
    Binned, PLANES, Work, assembled, extremes, fit_planes, shown, shows_better_as, texels_of,
};
#[cfg(any(feature = "unstable-measure", test))]
use super::super::quick::lanes::{Shown, scaled};
use super::super::stats::{Moments, PAIR, SECOND, Stats};
use super::super::{
    FAST, IN_ORDER, TWO_COLORS, Tuning, encode_within, exact_offers, fit_under, grey_kept,
};
use super::{Axes, Best, Candidate, Families, List, Model, threes};
use crate::encode::color::weigh::Weigh;

/// The most choices the tuning fits an opaque block: the first, and a
/// second where it is predicted within [`Tuning::margin`] of the first.
const KEPT: usize = Tuning::FAST.checked as usize;

/// The choices it fits a block with alpha, every one of them.
const KEPT_ALPHA: usize = Tuning::FAST.checked_alpha as usize;

// One choice or two for an opaque block, and as many as are listed for one
// with alpha, the best of them kept as it is fitted: no fewer for a low
// prediction, no weight on alpha's error apart from the metric's, no floor,
// and no block coded from its extreme pixels.
const _: () = assert!(
    (KEPT == 1 || KEPT == 2)
        && KEPT_ALPHA >= 1
        && Tuning::FAST.margin_alpha <= 0.0
        && Tuning::FAST.narrow[0] <= 0.0
        && Tuning::FAST.narrow[1] <= 0.0
        && Tuning::FAST.narrow[2] <= 0.0
        && Tuning::FAST.alpha_weight <= 1
        && !Tuning::FAST.floor
        && Tuning::FAST.flat <= 0.0,
    "the best of the choices fitted is the block"
);

// Both efforts' partitions into three are every one ([`threes::every`]).
const _: () = assert!(
    !Tuning::FAST.split && !Tuning::DEFAULT.split,
    "every partition into three predicted"
);

// Fast asks for partitions into three by its first choice alone
// ([`partition_of`]): its last is predicted no lower.
const _: () = assert!(
    Tuning::FAST.settle_three >= Tuning::FAST.settle_last,
    "the setting for the last choice met by the first"
);

// Both efforts fit a block with alpha of two colours as one more choice
// ([`offer_two_colors`]).
const _: () = assert!(
    Tuning::FAST.two_colors && Tuning::DEFAULT.two_colors,
    "a block of two colours in mode 4 as well"
);

/// The most planes a block's choices can have: three each of an opaque
/// block's, and two each of one's with alpha, those offered beside its list
/// among them ([`Tuning::two_colors`], [`Tuning::exact_more`]).
const MOST_PLANES: usize = {
    let more = Tuning::FAST.exact_more as usize;
    let alpha = 2 * (KEPT_ALPHA + if more > 1 { more } else { 1 });
    if alpha > 3 * KEPT { alpha } else { 3 * KEPT }
};

const _: () = assert!(
    MOST_PLANES <= PLANES - LANES && MOST_PLANES <= 2 * Tuning::MOST_CHECKED,
    "a block's planes and a group past them"
);

pub(super) mod listed;
mod threes;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::super::kernel::load::entries;

/// The tuning's curves, laid out once.
static FAMILIES: Families = Families::of(&Tuning::FAST.model);

/// The predictor's room, set up once an encode or kept in a scratch
/// ([`KeptRooms`]): the lanes' arrays ([`Room`]); for Default's ranking the
/// least each partition into two could be predicted at (`listed::rank`);
/// and for the partitions into three each different subset's cost in mode
/// 2, the first of them in mode 0 written in `leasts`, which the ranking
/// has read by then ([`threes::Costs`]).
pub(crate) struct Rooms<S: Simd> {
    pub(in crate::bc7::encode::analytic) lanes: Room<S>,
    pub(super) leasts: [F<S>; 64],
    pub(super) threes: [F<S>; threes::SUBSETS],
}

impl<S: Simd> Rooms<S> {
    /// Room for an encode's groups at `simd`'s instruction set. Out of
    /// line, as [`Room::new`] is, so that it is written where its caller
    /// keeps it.
    #[inline(never)]
    pub(super) fn new(simd: S) -> Self {
        let zero = simd.vectorize(
            #[inline(always)]
            || F::splat(simd, 0.0),
        );
        Self {
            lanes: Room::new(simd),
            leasts: repeated(zero),
            threes: repeated(zero),
        }
    }
}

/// The predictor's room ([`Rooms`]) as a [`Scratch`](crate::bc7::Scratch)
/// keeps it from one encode to the next, for the lean efforts' encodes
/// (which use its [`Room`]) as well as the predictor's. Each instruction
/// set's vectors are a type of their own, so the room is kept at the one it
/// was last set up for, or at none yet; an encode at another sets it up
/// again. An encode at an instruction set with no variant here makes its
/// room on the stack, as an encode without a scratch does.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    expect(
        clippy::large_enum_variant,
        reason = "a scratch is on the heap, and boxing the room would allocate"
    )
)]
pub(crate) enum KeptRooms {
    /// No room set up yet.
    None,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512(Rooms<fearless_simd::x86::Avx512>),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2(Rooms<fearless_simd::x86::Avx2>),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse4_2(Rooms<fearless_simd::x86::Sse4_2>),
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Sse2(Rooms<fearless_simd::x86::Sse2>),
    #[cfg(target_arch = "aarch64")]
    Neon(Rooms<fearless_simd::aarch64::Neon>),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    WasmSimd128(Rooms<fearless_simd::wasm32::WasmSimd128>),
    /// On a target with none of the instruction sets above, where
    /// fearless_simd always has its fallback.
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2",
            target_feature = "fxsr"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    Fallback(Rooms<fearless_simd::Fallback>),
}

impl KeptRooms {
    /// The room at `simd`'s instruction set, set up there if it was kept at
    /// another or at none; none where no variant keeps it.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::bc7::encode::analytic) fn at<S: Simd>(
        &mut self,
        simd: S,
    ) -> Option<&mut Rooms<S>> {
        if self.held::<S>().is_none() {
            self.set_up(simd);
        }
        self.held::<S>()
    }

    /// The room, where it is kept at `S`'s instruction set.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn held<S: Simd>(&mut self) -> Option<&mut Rooms<S>> {
        let rooms: &mut dyn core::any::Any = match self {
            Self::None => return None,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512(rooms) => rooms,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2(rooms) => rooms,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse4_2(rooms) => rooms,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2(rooms) => rooms,
            #[cfg(target_arch = "aarch64")]
            Self::Neon(rooms) => rooms,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::WasmSimd128(rooms) => rooms,
            #[cfg(not(any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(
                    any(target_arch = "x86", target_arch = "x86_64"),
                    target_feature = "sse2",
                    target_feature = "fxsr"
                ),
                all(target_arch = "wasm32", target_feature = "simd128")
            )))]
            Self::Fallback(rooms) => rooms,
        };
        rooms.downcast_mut()
    }

    /// Sets the room up at `simd`'s instruction set. Out of line, so that
    /// its frame is no part of an encode's.
    ///
    /// The room is made on the stack, in this frame, and copied in: the
    /// compiler writes a call's value through a reference only once the
    /// call has returned. Made here as `Self::Avx2(Rooms::new(token))` and
    /// the like, it was made on the stack twice over.
    #[inline(never)]
    fn set_up<S: Simd>(&mut self, simd: S) {
        *self = Self::of(simd);
    }

    /// The room set up at `simd`'s instruction set, where a variant keeps
    /// it there; none otherwise. Out of line, so that the room is written
    /// in place of its value, where [`KeptRooms::set_up`] keeps it.
    #[inline(never)]
    fn of<S: Simd>(simd: S) -> Self {
        let token: &dyn core::any::Any = &simd;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            use fearless_simd::x86::{Avx2, Avx512, Sse2, Sse4_2};
            if let Some(&token) = token.downcast_ref::<Avx512>() {
                return Self::Avx512(Rooms::new(token));
            }
            if let Some(&token) = token.downcast_ref::<Avx2>() {
                return Self::Avx2(Rooms::new(token));
            }
            if let Some(&token) = token.downcast_ref::<Sse4_2>() {
                return Self::Sse4_2(Rooms::new(token));
            }
            if let Some(&token) = token.downcast_ref::<Sse2>() {
                return Self::Sse2(Rooms::new(token));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(&token) = token.downcast_ref::<fearless_simd::aarch64::Neon>() {
            return Self::Neon(Rooms::new(token));
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(&token) = token.downcast_ref::<fearless_simd::wasm32::WasmSimd128>() {
            return Self::WasmSimd128(Rooms::new(token));
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "sse2",
                target_feature = "fxsr"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        if let Some(&token) = token.downcast_ref::<fearless_simd::Fallback>() {
            return Self::Fallback(Rooms::new(token));
        }
        Self::None
    }
}

/// The colours of each rotation of a block with alpha, and the channel it
/// puts alone.
const COLORS: [[usize; 3]; 4] = [[0, 1, 2], [3, 1, 2], [0, 3, 2], [0, 1, 3]];
const ALONE: [usize; 4] = [3, 0, 1, 2];

/// The keys the axes are kept with ([`Axes`]): of the channels of a block
/// with alpha and of an opaque one, and of each rotation's colours.
const WHOLE_KEYS: [u16; 2] = [Axes::key(&[0, 1, 2, 3]), Axes::key(&[0, 1, 2])];
const COLOR_KEYS: [u16; 4] = [
    Axes::key(&COLORS[0]),
    Axes::key(&COLORS[1]),
    Axes::key(&COLORS[2]),
    Axes::key(&COLORS[3]),
];

/// Each kind a family of modes 5 and 4 is read as: mode 5's, and mode 4's
/// with its index selector clear and set.
const FAMILY_KINDS: [bool; 4] = [true, true, true, false];

/// The choices of modes 5 and 4 in the order their predictions are kept,
/// four rotations a family, each as its bits.
const ROTATED: [u16; 12] = {
    let families = [(5, false), (4, false), (4, true)];
    let mut bits = [0; 12];
    let mut at = 0;
    while at < 12 {
        let (mode, selector) = families[at / 4];
        bits[at] = super::choice(mode, 0, (at % 4) as u8, selector).bits();
        at += 1;
    }
    bits
};

/// [`encode_in`] made for `simd`'s instruction set as a function of its
/// own, which an encode in a scratch's room and one with its room on the
/// stack ([`stacked`]) share: inlined into each, every level's batches
/// would be built twice.
#[inline(never)]
pub(super) fn encode_at<S: Simd>(
    simd: S,
    room: (&mut Work, &mut Rooms<S>),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
) -> Report {
    simd.vectorize(
        #[inline(always)]
        || encode_in(simd, room, pixels, blocks, across, weigh),
    )
}

/// [`encode_at`] with the room on the stack: for an encode without a
/// scratch, and one in a scratch that keeps no room at `simd`'s
/// instruction set ([`KeptRooms`]). Out of line, so that a room made here
/// is no part of the frame of an encode that keeps its room elsewhere.
#[inline(never)]
pub(super) fn stacked<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
) -> Report {
    let mut rooms = Rooms::new(simd);
    encode_at(simd, (work, &mut rooms), pixels, blocks, across, weigh)
}

/// Encodes the image `pixels` into `blocks`, `across` a row, as
/// [`Effort::Fast`](crate::Effort::Fast) does a block at a time, with the
/// predictor's blocks and the fit's planes in the lanes of `simd`'s
/// vectors, the groups' arrays of lanes in `rooms`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn encode_in<S: Simd>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    across: usize,
    weigh: &Weigh,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    // The fit's lanes hold its numbers where the weights sum to little.
    let in_lanes = weigh.sum() <= LANE_WEIGHT;
    let limit = work.limit;
    if !predicts_in_lanes(weigh) || (limit.is_some() && !in_lanes) {
        let (level, tuning) = (simd.level(), work.fast());
        return blockwise(pixels, blocks, (across, weigh, false), |_, texels| {
            encode_within(level, &mut stats, texels, weigh, tuning, &FAMILIES, limit)
        });
    }
    let mut start = 0;
    for chunk in blocks.chunks_mut(BATCH) {
        let place = Place {
            start,
            across,
            in_lanes,
        };
        batch::<S, false>(
            simd,
            (work, rooms),
            &mut stats,
            pixels,
            chunk,
            place,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            None,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Where a batch is in its image: the number of its first block, and how
/// many blocks a row has; and whether its blocks are fitted in lanes.
#[derive(Clone, Copy)]
struct Place {
    start: usize,
    across: usize,
    in_lanes: bool,
}

/// Encodes the blocks `out` of the image at `place` in `work`, each
/// block's statistics made in `stats`, under `weigh` and where colour
/// counts by what shows, with each block's scales in `shown`: as Fast does
/// or, where `LISTED`, as Default does. Each block is cut and coded by rule where a rule
/// codes it; the rest are binned, the opaque and the others, and
/// estimated, then fitted by the effort's own fit.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn batch<S: Simd, const LISTED: bool>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    out: &mut [[u8; 16]],
    place: Place,
    weigh: &Weigh,
    #[cfg(any(feature = "unstable-measure", test))] mut shown: Option<&mut Shown>,
    report: &mut Report,
) {
    let mut bins = Bins::NONE;
    for (at, bytes) in out.iter_mut().enumerate() {
        let n = place.start + at;
        let (left, top) = (4 * (n % place.across), 4 * (n / place.across));
        work.three[at] = false;
        if LISTED {
            work.alone[at] = false;
        }
        let block = cut::block(simd, pixels, left, top, &mut work.x[at]);
        let (mask, planes) = (block.mask, block.planes);
        work.mask[at] = mask;
        work.ruled[at] = true;
        work.grey[at] = u64::MAX;
        if let Some(color) = block.solid {
            *bytes = solid::bytes(color);
            report.count(Mode::ALL[5], mask.count_ones(), 0);
            continue;
        }
        let Some(open) = cut::rules(simd, (&planes, mask), (weigh, false), bytes, report) else {
            continue;
        };
        work.ruled[at] = false;
        work.grey[at] = open.grey;
        // Opaque, every pixel the image has at an alpha of 255; where alpha
        // counts, it is held.
        let opaque = open.opaque;
        work.held[at] = opaque && alpha_counts(weigh);
        // Under colour by what shows, a whole block with alpha whose pixels
        // do not all show in full is fitted with its pixels' scales, one
        // whose colour never shows included; the rest as under the metric.
        #[cfg(any(feature = "unstable-measure", test))]
        {
            work.scaled[at] = false;
            if let Some(visible) = work.visible
                && let Some(shown) = shown.as_deref_mut()
                && !opaque
                && mask == u16::MAX
            {
                let scales = visible.scales(pixels, left, top);
                if !scales.full() {
                    shown[at] = scales;
                    work.scaled[at] = true;
                    // A grey block's bytes as one channel, written already,
                    // are counted by the scales too.
                    if open.grey != u64::MAX {
                        work.grey[at] = scaled::error_of(bytes, &work.x[at], &scales);
                    }
                }
            }
        }
        work.tied[at] = cut::tied_of(&planes, mask);
        work.two[at] = !opaque && cut::two_colors(simd, &work.x[at], &planes, mask);
        if LISTED && mask != u16::MAX {
            // A block the image has only some pixels of is predicted a
            // block at a time, over those pixels, and its planes fitted in
            // the lanes with the rest.
            let texels = cut::texels_of(&work.x[at], mask);
            listed::listed_alone(stats, work, at, &texels, weigh);
            continue;
        }
        bins.add(if opaque { Bin::Held } else { Bin::Free }, at);
    }
    // In the uniform metric's units, which the estimates' thresholds are
    // in: of the opaque blocks, and of the others.
    let (held_wf, wf) = (weigh.at(true).floats(), weigh.at(false).floats());
    if LISTED {
        bins::estimate(simd, &listed::Listed, (work, rooms), &bins, (&held_wf, &wf));
        listed::rank::threes_apart(simd, (work, rooms), out.len(), &held_wf);
        listed::blocks(
            simd,
            (work, &mut rooms.lanes),
            stats,
            out,
            (place.in_lanes, weigh),
            #[cfg(any(feature = "unstable-measure", test))]
            shown.as_deref(),
            report,
        );
    } else {
        bins::estimate(simd, &Quick, (work, rooms), &bins, (&held_wf, &wf));
        blocks(
            simd,
            (work, rooms),
            stats,
            out,
            (place.in_lanes, held_wf),
            weigh,
            report,
        );
    }
}

/// Fast's estimates: of the whole block, mode 6's and those of modes 5
/// and 4 offered after it; then the partitions of the blocks mode 6 leaves
/// open.
struct Quick;

impl Estimates for Quick {
    type Work = Work;
    type Room<S: Simd> = Rooms<S>;
    const CLEARS: bool = false;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn whole<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, rooms): (&mut Work, &mut Rooms<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) -> u64 {
        let room = (work, &mut rooms.lanes);
        if HELD {
            whole::<S, HELD, KEPT, true>(simd, room, group, wf, &FAST)
        } else {
            whole::<S, HELD, KEPT_ALPHA, true>(simd, room, group, wf, &FAST)
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn partitions<S: Simd, const HELD: bool, const CLEAR: bool>(
        &self,
        simd: S,
        (work, rooms): (&mut Work, &mut Rooms<S>),
        group: &[u8],
        wf: &[f32; 4],
    ) {
        partition::<S, HELD>(simd, (work, &mut rooms.lanes), group, wf);
    }
}

/// Fast's fit of the blocks `out` of a batch, estimated: in the lanes
/// where `lanes.0`, and the opaque blocks' weights `lanes.1` in the
/// uniform metric's units.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn blocks<S: Simd>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    stats: &mut Stats,
    out: &mut [[u8; 16]],
    (in_lanes, held_wf): (bool, [f32; 4]),
    weigh: &Weigh,
    report: &mut Report,
) {
    let count = out.len();
    // The choices: partitions into three where they are asked for, and
    // the planes of each choice fitted, counted by kind. Only opaque blocks
    // are given partitions into three.
    let model = Model {
        tuning: &FAST,
        families: &FAMILIES,
        weight: held_wf,
        unit: held_wf.map(f32::to_bits) == [1f32.to_bits(); 4],
    };
    // Partitions into three, sixteen whole blocks at a time; of a block the
    // image has only some pixels of, a block at a time.
    offer_threes::<S, KEPT>(simd, (work, rooms), count, &held_wf, FAST.model_turns);
    let room = &mut rooms.lanes;
    // The axes given a fit alone, one place changed block by block: the
    // fit reads an entry at a time, never the whole.
    let mut axes = Axes::NONE;
    // As many blocks at a time as their planes' places hold: a batch, but
    // where nearly every block has alpha and as many planes as it can.
    let mut from = 0;
    while from < count {
        let mut binned = Binned::NONE;
        let mut to = from;
        while to < count && binned.jobs + MOST_PLANES <= PLANES - LANES {
            let at = to;
            to += 1;
            if work.ruled[at] {
                continue;
            }
            let partial = work.mask[at] != u16::MAX;
            if (work.three[at] && partial) || cfg!(debug_assertions) {
                settle(stats, work, at, work.listed[at][0]);
                if work.three[at] && partial {
                    threes_of(stats, &model, work, at);
                }
            }
            work.listed_count[at] = fitted_of(work, at);
            #[cfg(debug_assertions)]
            check(stats, weigh, work, at);
            offer_two_colors(work, at);
            // Under exact extremes, a block with alpha at 0 or 255 offered
            // modes 5 and 4 with alpha alone, likewise.
            offer_exact(simd, work, at, (weigh, work.fast()));
            // A block whose weights the lanes cannot hold is fitted alone; one
            // the image has only some pixels of has its planes fitted over
            // those, in the lanes with the rest.
            let alone = !in_lanes;
            work.alone[at] = alone;
            if alone {
                continue;
            }
            let extremes = extremes(simd, work, at, weigh);
            for place in 0..usize::from(work.listed_count[at]) {
                binned.add(work, at, work.listed[at][place], extremes);
            }
        }
        let tuning = work.fast();
        fit_planes(
            simd,
            (work, room),
            stats,
            &binned,
            weigh,
            #[cfg(any(feature = "unstable-measure", test))]
            None,
            tuning,
        );

        // The blocks: of each one's choices the first of the least error, its
        // planes' shares and its choice's own bits, or its choices fitted
        // alone.
        let mut job = 0;
        for (at, bytes) in out.iter_mut().enumerate().take(to).skip(from) {
            let mask = work.mask[at];
            if work.ruled[at] {
                continue;
            }
            let first = job;
            let (bits, packed, error) = if work.alone[at] {
                fitted_alone(simd, stats, work, at, weigh, &mut axes)
            } else {
                let (mut bits, mut packed, mut error, planes) = assembled(work, at, weigh, job);
                if !work.held[at] {
                    let past = past_of(work, at, weigh);
                    if work.listed[at][past.0..past.1].contains(&bits) {
                        let made = (bits, packed, error);
                        (bits, packed, error) = shown(simd, work, at, weigh, job, past, made);
                    }
                }
                job += planes;
                (bits, packed, error)
            };
            // A grey block's bytes as one channel are written already.
            let grey = work.grey[at];
            let (bits, error) = if let Some(limit) = work.limit {
                let made = ((bits, packed, error), *bytes);
                let (bits, packed, error) = held_to(simd, work, at, weigh, limit, first, made);
                *bytes = packed;
                (bits, error)
            } else if grey_kept((bits & 7) as u8, error, grey) {
                (6, grey)
            } else {
                *bytes = packed;
                (bits, error)
            };
            #[cfg(debug_assertions)]
            check_block(simd.level(), work, at, weigh, (*bytes, error));
            report.count(Mode::ALL[usize::from(bits & 7)], mask.count_ones(), error);
        }
        debug_assert_eq!(job, binned.jobs, "every plane of a block's");
        from = to;
    }
}

/// Every partition into three of the whole blocks that ask for them
/// ([`Work::three`]), of the first `count` of a batch, predicted sixteen
/// blocks at a time ([`threes::every`]) and offered to their lists of
/// `KEPT` choices: the opaque blocks' weights `wf`, and `turns` the power
/// method's turns before the one each eigenvalue is read from.
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_threes<S: Simd, const KEPT: usize>(
    simd: S,
    (work, rooms): (&mut Work, &mut Rooms<S>),
    count: usize,
    wf: &[f32; 4],
    turns: u8,
) {
    let mut asking = [0u8; BATCH];
    let mut asked = 0;
    for at in 0..count {
        if !work.ruled[at] && work.three[at] && work.mask[at] == u16::MAX {
            asking[asked] = at as u8;
            asked += 1;
        }
    }
    // Each group's predictions of the partitions' subsets, in room set up
    // once an encode.
    let mut costs = threes::Costs::in_room(&mut rooms.threes, &mut rooms.leasts);
    for group in asking[..asked].chunks(LANES) {
        let x = channels::<_, 3>(&mut rooms.lanes.x);
        gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let mut ranked = Ranked::<S, KEPT>::load(simd, work, group);
        threes::every(simd, (wf, &*x), turns, &mut ranked, &mut costs);
        ranked.store(work, group);
    }
}

/// [`encode_in`] for blocks told their choices, `told` a block: each
/// block coded as its choice says, as an encode told its choices codes it a
/// block at a time. Where the choice is a rule's, the rule's block: one
/// colour as the solid block's choice, one channel as mode 6, and two greys
/// as mode 3's first partition. Otherwise the choice's quick fit under
/// `tuning`, its planes fitted in the lanes with the rest, which hold the
/// weights `weigh` ([`tells_in_lanes`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn told_in<S: Simd>(
    simd: S,
    work: &mut Work,
    pixels: &Pixels<'_>,
    (told, blocks): (&[Choice], &mut [[u8; 16]]),
    across: usize,
    weigh: &Weigh,
    tuning: &Tuning,
) -> Report {
    let mut report = Report::default();
    let mut stats = Stats::EMPTY;
    // The groups' arrays of lanes, set up once.
    let mut room = Room::new(simd);
    let mut start = 0;
    for (chunk, told) in blocks.chunks_mut(BATCH).zip(told.chunks(BATCH)) {
        let place = (start, across);
        told_batch(
            simd,
            (work, &mut room),
            &mut stats,
            pixels,
            (chunk, told),
            place,
            weigh,
            tuning,
            &mut report,
        );
        start += chunk.len();
    }
    report
}

/// Whether the predictor's lanes take the weights `weigh`: where every
/// colour has some weight. Alpha of none is left out of every plane in the
/// lanes, as the predictor leaves it out a block at a time; a colour of
/// none is not.
pub(super) fn predicts_in_lanes(weigh: &Weigh) -> bool {
    !weigh.weights[..3].contains(&0) && !weigh.opaque[..3].contains(&0)
}

/// Whether alpha counts under the weights `weigh`: where it has some
/// weight. Where it has none, no block's alpha is held, and no pixel at 0
/// or 255 is kept.
#[cfg_attr(not(debug_assertions), inline(always))]
fn alpha_counts(weigh: &Weigh) -> bool {
    weigh.weights[3] != 0
}

/// Whether a quick effort's blocks told their choices are fitted in the
/// lanes under the weights `weigh`: where every colour counts and they sum
/// to as much as the lanes hold.
pub(crate) fn tells_in_lanes(weigh: &Weigh) -> bool {
    predicts_in_lanes(weigh) && weigh.sum() <= LANE_WEIGHT
}

/// [`told_in`]'s batch: the blocks `out` of the image at `place`, its first
/// and how many a row, told the choices `told`.
#[expect(
    clippy::too_many_arguments,
    reason = "a batch, where it is in the image, what it is told, and how it is coded"
)]
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn told_batch<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    stats: &mut Stats,
    pixels: &Pixels<'_>,
    (out, told): (&mut [[u8; 16]], &[Choice]),
    (start, across): (usize, usize),
    weigh: &Weigh,
    tuning: &Tuning,
    report: &mut Report,
) {
    let mut binned = Binned::NONE;
    for (at, (bytes, &choice)) in out.iter_mut().zip(told).enumerate() {
        let n = start + at;
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let block = cut::block(simd, pixels, left, top, &mut work.x[at]);
        let (mask, solid) = (block.mask, block.solid);
        work.mask[at] = mask;
        work.ruled[at] = true;
        // A block of one colour leaves its planes unwritten: they are
        // written here, for the rules and for its told choice to be fitted.
        if let Some(color) = solid {
            cut::of_one_color(&mut work.x[at], mask, color);
        }
        let texels = cut::texels_of(&work.x[at], mask);
        // The rules, where the choice is theirs.
        if let Some(fitted) = told::ruled(simd.level(), &texels, choice, weigh, true) {
            *bytes = fitted.block.bytes();
            report.count(fitted.block.mode, mask.count_ones(), fitted.error);
            continue;
        }
        let opaque = texels.opaque();
        // The choice's planes, to be fitted in the lanes.
        stats.fill(&texels);
        work.moments[at] = stats.whole;
        work.held[at] = opaque && alpha_counts(weigh);
        work.ruled[at] = false;
        work.listed[at][0] = choice.bits();
        work.listed_count[at] = 1;
        let extremes = extremes(simd, work, at, weigh);
        binned.add(work, at, choice.bits(), extremes);
    }
    debug_assert!(binned.jobs <= PLANES, "at most six planes a block");
    fit_planes(
        simd,
        (work, room),
        stats,
        &binned,
        weigh,
        #[cfg(any(feature = "unstable-measure", test))]
        None,
        tuning,
    );
    let mut job = 0;
    for (at, bytes) in out.iter_mut().enumerate() {
        if work.ruled[at] {
            continue;
        }
        let (bits, packed, error, planes) = assembled(work, at, weigh, job);
        job += planes;
        *bytes = packed;
        #[cfg(debug_assertions)]
        check_told(work, at, (weigh, tuning), (choice_of(bits), packed, error));
        report.count(
            Mode::ALL[usize::from(bits & 7)],
            work.mask[at].count_ones(),
            error,
        );
    }
}

/// Holds the block made of the `at`th block told its choice, its bytes and
/// error, to the fit of that choice a block at a time.
#[cfg(debug_assertions)]
fn check_told(
    work: &Work,
    at: usize,
    (weigh, tuning): (&Weigh, &Tuning),
    (choice, packed, error): (Choice, [u8; 16], u64),
) {
    let texels = texels_of(work, at);
    let stats = Stats::of(&texels);
    let fitted = super::super::fit_chosen_by(&texels, &stats, choice, weigh, tuning);
    assert_eq!(
        (packed, error),
        (fitted.block.bytes(), fitted.error),
        "the block a block at a time, told its choice"
    );
}

/// The partitions into three of the `at`th block, whose statistics are
/// `stats`, offered to its list as the predictor offers them: to the best
/// choice alone, or to a list of two.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn threes_of(stats: &Stats, model: &Model<'_>, work: &mut Work, at: usize) {
    let whole = &work.whole[at];
    if KEPT == 1 {
        let mut best = Best {
            choice: choice_of(work.listed[at][0]),
            predicted: work.listed_cost[at][0],
            any: true,
        };
        threes(stats, model, &[0, 1, 2], whole, &mut best);
        work.listed[at][0] = best.choice.bits();
        work.listed_cost[at][0] = best.predicted;
        return;
    }
    let mut out = [Candidate::NONE; KEPT];
    for (place, out) in out.iter_mut().enumerate() {
        out.choice = choice_of(work.listed[at][place]);
        out.predicted = work.listed_cost[at][place];
    }
    let mut list = List {
        out: &mut out,
        count: KEPT,
    };
    threes(stats, model, &[0, 1, 2], whole, &mut list);
    for (place, out) in out.iter().enumerate() {
        work.listed[at][place] = out.choice.bits();
        work.listed_cost[at][place] = out.predicted;
    }
}

/// Adds [`TWO_COLORS`] to the `at`th block's choices where it has alpha and
/// two colours at most and they lack it, as the encode a block at a time
/// adds it ([`Tuning::two_colors`]).
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_two_colors(work: &mut Work, at: usize) {
    let count = usize::from(work.listed_count[at]);
    if work.two[at] && !work.listed[at][..count].contains(&TWO_COLORS.bits()) {
        work.listed[at][count % Tuning::MOST_CHECKED] = TWO_COLORS.bits();
        work.listed_count[at] += 1;
    }
}

/// Adds to the `at`th block's choices those [`exact_offers`] gives under
/// `tuning` where its alpha, not all opaque, is 0 or 255 somewhere and
/// counts under `weigh`: as the encode a block at a time adds them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_exact<S: Simd>(simd: S, work: &mut Work, at: usize, (weigh, tuning): (&Weigh, &Tuning)) {
    if !work.exact || work.held[at] || extremes(simd, work, at, weigh) == (0, 0) {
        return;
    }
    let count = usize::from(work.listed_count[at]);
    let (offers, offered) = exact_offers(tuning, &work.listed[at][..count]);
    for (place, choice) in offers[..offered].iter().enumerate() {
        work.listed[at][(count + place) % Tuning::MOST_CHECKED] = choice.bits();
    }
    work.listed_count[at] += offered as u8;
}

/// The choice whose bits are `bits`, which the predictor offered.
#[cfg_attr(not(debug_assertions), inline(always))]
fn choice_of(bits: u16) -> Choice {
    let Some(choice) = Choice::from_bits(bits) else {
        unreachable!("the predictor offers only choices");
    };
    choice
}

/// How many of the `at`th block's choices are fitted, as
/// [`rank_with`](super::rank_with) counts them: every one listed for a block
/// with alpha; for an opaque one the first, and each after it while it is
/// predicted within [`Tuning::margin`] times the first's, every one where
/// there is no margin.
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_of(work: &Work, at: usize) -> u8 {
    let moments = &work.moments[at];
    if moments.sum[3] != 255 * moments.n {
        return KEPT_ALPHA as u8;
    }
    let cost = &work.listed_cost[at];
    let bar = FAST.margin * cost[0];
    let mut count = 1;
    while count < KEPT && (FAST.margin <= 0.0 || cost[count] <= bar) {
        count += 1;
    }
    count as u8
}

/// The places, from the first to the second, of the `at`th block's choices
/// taken only where the sum of both errors falls too: those of a block with
/// alpha that an opaque block would not be fitted as ([`Tuning::shown`]),
/// none where alpha has no weight under `weigh`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn past_of(work: &Work, at: usize, weigh: &Weigh) -> (usize, usize) {
    let moments = &work.moments[at];
    let held = work.held[at] || !alpha_counts(weigh);
    if !FAST.shown || held || moments.sum[3] == 255 * moments.n {
        return (0, 0);
    }
    let cost = &work.listed_cost[at];
    (FAST.plain_of(|place| cost[place], KEPT_ALPHA), KEPT_ALPHA)
}

/// The `at`th block's choices fitted alone, a block at a time, each after
/// the first only while it may still beat the best so far, and the first
/// of the least error kept, as the encode a block at a time keeps it
/// ([`past_of`]): its bits, bytes and error.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn fitted_alone<S: Simd>(
    simd: S,
    stats: &mut Stats,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    axes: &mut Axes,
) -> (u16, [u8; 16], u64) {
    let past = past_of(work, at, weigh);
    let weigh = &weigh.at(work.held[at]);
    let mut best = (0, [0; 16], u64::MAX);
    let mut other = best;
    for place in 0..usize::from(work.listed_count[at]) {
        let past = past.0 <= place && place < past.1;
        let bits = work.listed[at][place];
        let choice = settle(stats, work, at, bits);
        // A fit given up at the bound is not kept: the same block as the
        // whole fit's, in any order of its planes.
        let bound = match place {
            0 => u64::MAX,
            _ if past => best.2.min(other.2),
            _ => best.2,
        };
        let fitted = fit_under(
            &texels_of(work, at),
            stats,
            choice,
            weigh,
            work.fast(),
            bound,
            axes_of(axes, work, at, choice),
            IN_ORDER,
        );
        if past {
            if fitted.error < bound {
                other = (bits, fitted.block.bytes(), fitted.error);
            }
        } else if place == 0 || fitted.error < best.2 {
            best = (bits, fitted.block.bytes(), fitted.error);
        }
    }
    if shows_better_as(simd, &work.x[at], &weigh.weights, &best, &other) {
        other
    } else {
        best
    }
}

/// Holds the bytes and error made of the `at`th block, `made`, to those of
/// the encode a block at a time, and to the decoder.
#[cfg(debug_assertions)]
fn check_block(
    level: fearless_simd::Level,
    work: &Work,
    at: usize,
    weigh: &Weigh,
    made: ([u8; 16], u64),
) {
    let texels = &texels_of(work, at);
    let mut stats = Stats::EMPTY;
    let (tuning, limit) = (work.fast(), work.limit);
    let fitted = encode_within(level, &mut stats, texels, weigh, tuning, &FAMILIES, limit);
    assert_eq!(
        made,
        (fitted.block.bytes(), fitted.error),
        "the block encoded alone"
    );
    assert_eq!(
        crate::bc7::encode::fit::pack(texels, &fitted.block, &weigh.at(texels.opaque()).weights),
        made,
        "the fit's account against the decoder's"
    );
}

/// Makes `stats` the statistics of the `at`th block, with the moments of
/// the second subset of its partition into two known where the choice
/// `bits` is of that partition; the choice.
#[cfg_attr(not(debug_assertions), inline(always))]
fn settle(stats: &mut Stats, work: &Work, at: usize, bits: u16) -> Choice {
    stats.set(&work.x[at], work.mask[at], &work.moments[at]);
    let choice = choice_of(bits);
    // A choice of the partition into two predicted has its second
    // subset's moments made already.
    if choice.mode().info().subsets == 2 && choice.partition() == work.partition[at] {
        let second = SECOND[usize::from(work.partition[at] & 63)];
        stats.know(second, &work.second[at]);
    }
    choice
}

/// Makes `axes` the axes the predictor keeps for the `at`th block that the
/// fit of `choice` would find again: none for any other choice, and none
/// for a plane of no trace.
#[cfg_attr(not(debug_assertions), inline(always))]
fn axes_of<'a>(axes: &'a mut Axes, work: &Work, at: usize, choice: Choice) -> &'a Axes {
    axes.keys = [0; 7];
    let held = work.held[at];
    let whole = WHOLE_KEYS[usize::from(held)];
    match choice.mode().number() {
        6 => keep_for_fit(axes, work, at, (Axes::WHOLE, 0), whole),
        4 | 5 => {
            let rotation = usize::from(choice.rotation() & 3);
            if held && rotation == 0 {
                // Rotation 0's colours are the whole block's channels.
                keep_for_fit(axes, work, at, (Axes::ROTATION, 0), whole);
            } else if !held && rotation == usize::from(work.rotation[at]) {
                let place = (Axes::ROTATION + rotation, 1);
                keep_for_fit(axes, work, at, place, COLOR_KEYS[rotation]);
            }
        }
        1 | 3 | 7 if choice.partition() == work.partition[at] => {
            keep_for_fit(axes, work, at, (Axes::SUBSET, 2), whole);
            keep_for_fit(axes, work, at, (Axes::SUBSET + 1, 3), whole);
            axes.partition = work.partition[at];
        }
        _ => {}
    }
    axes
}

/// Puts in `axes` at `place.0`, with `key`, the `place.1`th axis kept for
/// the `at`th block, where one is kept.
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_for_fit(axes: &mut Axes, work: &Work, at: usize, place: (usize, usize), key: u16) {
    let (to, plane) = place;
    if work.kept[at] >> plane & 1 != 0 {
        axes.planes[to] = work.axes[at][plane];
        axes.keys[to] = key;
    }
}

/// Holds the statistics `stats` made of the `at`th block, the choices
/// listed for it, how many are fitted, and the outline found of it to
/// those made a block at a time, to the bit.
#[cfg(debug_assertions)]
fn check(stats: &Stats, weigh: &Weigh, work: &Work, at: usize) {
    let weigh = &weigh.at(super::super::opaque(stats));
    let weights = &weigh.weights;
    let made = Stats::of(&texels_of(work, at));
    assert_eq!(
        (made.x, made.whole, made.mask),
        (stats.x, stats.whole, stats.mask),
        "the statistics a block at a time"
    );
    let opaque = super::super::opaque(stats);
    let mut out = [Candidate::NONE; Tuning::MOST_CHECKED];
    let mut axes = Axes::NONE;
    let size = FAST.checked_for(opaque);
    let wf = weigh.floats();
    let count = super::rank_by(
        stats,
        opaque,
        (weights, &wf),
        &FAST,
        &FAMILIES,
        &mut out[..size],
        &mut axes,
    );
    // The whole list, and how many of it are fitted.
    let mut expected = [(0u16, 0u32); Tuning::MOST_CHECKED];
    for (expected, candidate) in expected.iter_mut().zip(&out[..size]) {
        *expected = (candidate.choice.bits(), candidate.predicted.to_bits());
    }
    let mut listed = [(0u16, 0u32); Tuning::MOST_CHECKED];
    for (place, listed) in listed.iter_mut().enumerate().take(size) {
        *listed = (
            work.listed[at][place],
            work.listed_cost[at][place].to_bits(),
        );
    }
    let fitted = usize::from(work.listed_count[at]);
    assert_eq!((fitted, listed), (count, expected), "the predictor's list");
    let whole = &work.whole[at];
    // Mode 6's channels as the predictor reads them: alpha left out where
    // the block is opaque or alpha has no weight.
    let channels: &[usize] = if opaque || !alpha_counts(weigh) {
        &[0, 1, 2]
    } else {
        &[0, 1, 2, 3]
    };
    let outline = super::super::model::principal(&stats.whole, channels, &wf, FAST.model_turns);
    let bits = |outline: &Principal| {
        [
            outline.trace.to_bits(),
            outline.l1.to_bits(),
            outline.axis[0].to_bits(),
            outline.axis[1].to_bits(),
            outline.axis[2].to_bits(),
            outline.axis[3].to_bits(),
        ]
    };
    assert_eq!(bits(whole), bits(&outline), "the predictor's outline");
}

/// Whether each lane is not at or under nothing: [`super::something`],
/// which takes no number as some.
#[cfg_attr(not(debug_assertions), inline(always))]
fn something<S: Simd>(x: F<S>) -> M<S> {
    !x.simd_le(F::splat(x.simd, 0.0))
}

/// The mean weight of `channels`, as the predictor reads it: their
/// weights summed in their order, over their count.
#[cfg_attr(not(debug_assertions), inline(always))]
fn mean_of(wf: &[f32; 4], channels: &[usize]) -> f32 {
    let mut sum = 0.0;
    for &channel in channels {
        sum += wf[channel & 3];
    }
    sum / channels.len() as f32
}

/// [`super::principal_turned`] of the matrix `s` of `N` channels, three
/// or four, weighed by `w`, by `turns` multiplications before the one the
/// eigenvalue is read from, a lane a plane: the outline, whose axis is the
/// vector after those turns, and that vector one multiplication on.
///
/// Each step is a function of its own in a debug build, whose frames hold
/// every value a function names: one after another, their frames are never
/// on the stack together.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn turned<S: Simd, const N: usize>(
    s: &[[F<S>; N]; N],
    w: &[F<S>; N],
    turns: u8,
) -> (Outline<S>, [F<S>; N]) {
    let (trace, first) = greatest_row(s, w);
    let some = something(trace);
    let (m, mut column) = column_of(s, trace, &first);
    for _ in 0..turns {
        column = times(&m, w, &column);
    }
    let next = times(&m, w, &column);
    (outline_of(w, (trace, some), (&column, &next)), next)
}

/// The outline of planes whose matrices' trace is `trace`, from the vector
/// `column` after the turns and `next` one multiplication on, by the
/// channels' weights `w`, nothing in the lanes `some` leaves out, for
/// [`turned`]: the eigenvalue read from the two, within the trace.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn outline_of<S: Simd, const N: usize>(
    w: &[F<S>; N],
    (trace, some): (F<S>, M<S>),
    (column, next): (&[F<S>; N], &[F<S>; N]),
) -> Outline<S> {
    let zero = F::splat(trace.simd, 0.0);
    let mut over = w[0] * column[0] * next[0];
    let mut under = w[0] * column[0] * column[0];
    for k in 1..N {
        over += w[k] * column[k] * next[k];
        under += w[k] * column[k] * column[k];
    }
    let estimate = trace * (over / under);
    let l1 = pick(
        under.simd_gt(zero),
        pick(estimate.simd_lt(trace), estimate, trace),
        zero,
    );
    let mut axis = [zero; 4];
    for k in 0..N {
        axis[k] = pick(some, column[k], zero);
    }
    Outline {
        trace: pick(some, trace, zero),
        l1: pick(some, l1, zero),
        axis,
    }
}

/// The outline of a plane of one channel whose entry of the scatter
/// matrix is `s`, of weight `w`, in closed form, a lane a plane: what
/// [`super::closed_of`] gives of it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn alone<S: Simd>(s: F<S>, w: F<S>) -> Outline<S> {
    let zero = F::splat(s.simd, 0.0);
    let trace = w * s;
    let some = something(trace);
    let trace = pick(some, trace, zero);
    Outline {
        trace,
        l1: trace,
        axis: [pick(some, F::splat(s.simd, 1.0), zero), zero, zero, zero],
    }
}

/// The outline of a plane of two channels whose part of the scatter
/// matrix is `s`, weighed by `w`, in closed form, a lane a plane: what
/// [`super::closed_of`] gives of it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn paired<S: Simd>(s: &[[F<S>; 2]; 2], w: &[F<S>; 2]) -> Outline<S> {
    let simd = s[0][0].simd;
    let zero = F::splat(simd, 0.0);
    let (a, e) = (w[0] * s[0][0], w[1] * s[1][1]);
    let trace = a + e;
    let some = something(trace);
    let half = F::splat(simd, 0.5) * (a - e);
    let root = (half * half + w[0] * w[1] * s[0][1] * s[0][1]).sqrt();
    let sum = F::splat(simd, 0.5) * trace + root;
    let l1 = pick(sum.simd_lt(trace), sum, trace);
    Outline {
        trace: pick(some, trace, zero),
        l1: pick(some, l1, zero),
        axis: [zero; 4],
    }
}

/// What the model reads of a plane of `n` pixels with the outline
/// `outline`, its channels' mean weight `mean`: [`super::read_at`], its
/// quotients by the count and its square, and the place found as
/// [`Place::of`](super::Place::of) finds it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn read<S: Simd>(outline: &Outline<S>, n: F<S>, mean: f32) -> Reading<S> {
    let simd = n.simd;
    let line = (outline.trace - outline.l1) / n;
    let spread = outline.l1 / (n * n);
    // A quotient by 1 is the number itself, to the bit.
    let spread = if mean.to_bits() == 1f32.to_bits() {
        spread
    } else {
        spread / F::splat(simd, mean)
    };
    let small = spread.simd_lt(F::splat(simd, 0.125));
    let bits: U<S> = spread.bitcast();
    let knot = ((bits >> 23) - U::splat(simd, 127 - 3 - 1)).min(U::splat(simd, 18));
    let fraction: F<S> =
        ((bits & U::splat(simd, 0x007F_FFFF)) | U::splat(simd, 0x3F80_0000)).bitcast();
    Reading {
        line,
        knot: small.select(U::splat(simd, 0), knot),
        along: pick(
            small,
            spread * F::splat(simd, 8.0),
            fraction - F::splat(simd, 1.0),
        ),
    }
}

/// Each lane's entry at its place `knot`, under 32, of each of three
/// columns: picked out by one shuffle of each column's bytes where AVX-512
/// has it, and read a lane at a time elsewhere, where the shuffle takes many
/// instructions. The same numbers either way.
#[cfg_attr(not(debug_assertions), inline(always))]
fn entries_at<S: Simd>(
    simd: S,
    columns: (&[f32; 32], &[f32; 32], &[f32; 32]),
    knot: U<S>,
) -> (F<S>, F<S>, F<S>) {
    let (first_column, second_column, third_column) = columns;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if simd.level().as_avx512().is_some() {
        // The bytes of each lane's entry: four from four times its place.
        let first = (knot & U::splat(simd, 31)) << 2;
        let bytes = first | (first << 8) | (first << 16) | (first << 24);
        let indices: u8x64<S> = (bytes + U::splat(simd, 0x0302_0100)).bitcast();
        return (
            entries(simd, first_column, indices),
            entries(simd, second_column, indices),
            entries(simd, third_column, indices),
        );
    }
    let knots: [u32; LANES] = knot.into();
    let (mut first, mut second, mut third) = ([0f32; LANES], [0f32; LANES], [0f32; LANES]);
    for (lane, &knot) in knots.iter().enumerate() {
        let knot = (knot & 31) as usize;
        first[lane] = first_column[knot];
        second[lane] = second_column[knot];
        third[lane] = third_column[knot];
    }
    (
        F::from_slice(simd, &first),
        F::from_slice(simd, &second),
        F::from_slice(simd, &third),
    )
}

/// A list of choices in lanes, a lane a block, that takes a choice offered
/// after every one offered before it, as the predictor's list does.
trait Offered<S: Simd> {
    /// Offers `choice`, predicted at `cost`, in every lane.
    fn offer(&mut self, choice: U<S>, cost: F<S>);
}

/// The `KEPT` choices predicted best so far for sixteen blocks, a lane a
/// block, the least first: each place's choice as its bits, and its
/// prediction, infinity where none is yet. Fast's lists and Default's.
///
/// A choice offered is taken at the place of the first held choice
/// predicted over it, the rest moved down, so that of two predicted alike
/// the one offered first stays first: the predictor's list as it takes a
/// choice offered after those it holds. A prediction of no number is over
/// nothing and under nothing, and is never taken. (The predictor's list of
/// one takes one over any, and its longer lists put one after all they
/// hold; no estimate in the lanes is no number, every plane having pixels
/// and every cost being read off finite curves.)
#[derive(Clone, Copy)]
struct Ranked<S: Simd, const KEPT: usize> {
    choice: [U<S>; KEPT],
    cost: [F<S>; KEPT],
}

impl<S: Simd, const KEPT: usize> Ranked<S, KEPT> {
    /// No choice yet.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S) -> Self {
        Self {
            choice: [U::splat(simd, 0); KEPT],
            cost: [F::splat(simd, f32::INFINITY); KEPT],
        }
    }

    /// Offers `choice`, predicted at `cost`, in every lane, after every
    /// choice offered before it: see the type's account.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        for at in (1..KEPT).rev() {
            let before = cost.simd_lt(self.cost[at - 1]);
            let here = cost.simd_lt(self.cost[at]);
            self.cost[at] = pick(before, self.cost[at - 1], pick(here, cost, self.cost[at]));
            self.choice[at] =
                before.select(self.choice[at - 1], here.select(choice, self.choice[at]));
        }
        let here = cost.simd_lt(self.cost[0]);
        self.cost[0] = pick(here, cost, self.cost[0]);
        self.choice[0] = here.select(choice, self.choice[0]);
    }

    /// The lists of the blocks of `group` as kept in `work`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load(simd: S, work: &Work, group: &[u8]) -> Self {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[f32::INFINITY; LANES]; KEPT];
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                choices[place][lane] = u32::from(work.listed[at][place]);
                costs[place][lane] = work.listed_cost[at][place];
            }
        }
        let mut list = Self::new(simd);
        for place in 0..KEPT {
            list.choice[place] = U::from_slice(simd, &choices[place]);
            list.cost[place] = F::from_slice(simd, &costs[place]);
        }
        list
    }

    /// Keeps the lists of the blocks of `group` in `work`, each of `KEPT`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn store(&self, work: &mut Work, group: &[u8]) {
        let mut choices = [[0u32; LANES]; KEPT];
        let mut costs = [[0f32; LANES]; KEPT];
        for place in 0..KEPT {
            choices[place] = self.choice[place].into();
            costs[place] = self.cost[place].into();
        }
        for (lane, &at) in group.iter().enumerate() {
            let at = usize::from(at);
            for place in 0..KEPT {
                work.listed[at][place] = choices[place][lane] as u16;
                work.listed_cost[at][place] = costs[place][lane];
            }
            work.listed_count[at] = KEPT as u8;
        }
    }
}

impl<S: Simd, const KEPT: usize> Offered<S> for Ranked<S, KEPT> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn offer(&mut self, choice: U<S>, cost: F<S>) {
        Ranked::offer(self, choice, cost);
    }
}

/// Of the predictions of modes 5 and 4, `predicted`, four rotations a
/// family and infinity past the twelfth, the least and its choice, a lane
/// a block: found by neighbours, of two alike the earlier, as the
/// predictor finds it.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn least<S: Simd>(simd: S, predicted: &[F<S>; 16]) -> (U<S>, F<S>) {
    let mut values = *predicted;
    let mut choices = [U::splat(simd, u32::from(ROTATED[0])); 16];
    for (choice, &bits) in choices.iter_mut().zip(&ROTATED) {
        *choice = U::splat(simd, u32::from(bits));
    }
    for width in [8, 4, 2, 1] {
        for at in 0..width {
            let (low, high) = (values[2 * at], values[2 * at + 1]);
            let take = high.simd_lt(low);
            values[at] = pick(take, high, low);
            choices[at] = take.select(choices[2 * at + 1], choices[2 * at]);
        }
    }
    (choices[0], values[0])
}

/// Mode 6's prediction for the blocks of `group`, then that of modes 5 and
/// 4 offered after it, four rotations a family, to a list of `KEPT` for
/// each block, kept in `work` with each block's moments and its outline in
/// mode 6's channels: what `whole_lean` offers a list, opaque blocks'
/// where `HELD` and others' otherwise, by the model's turns and the
/// prediction that settles a block of `tuning`, Fast's or Default's. Where
/// `AXES`, as for Fast's fit, the axes the fit would find again are kept
/// too, and of a block with alpha the rotation predicted least. Whether
/// mode 6 settles each block, a bit a lane.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole<S: Simd, const HELD: bool, const KEPT: usize, const AXES: bool>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
    tuning: &Tuning,
) -> u64 {
    // Alpha of no weight: every block's planes in its colours alone, made
    // apart, so that every other metric's code is as it was.
    if wf[3].to_bits() == 0 {
        return colors_whole::<S, KEPT>(simd, (work, room), group, (wf, tuning), HELD);
    }
    if HELD {
        let x = channels::<_, 3>(&mut room.x);
        let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 3>(x);
        keep_moments::<S, 3>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 3>(n, &sum, &products);
        held_whole::<S, KEPT, AXES, true>(simd, work, group, (wf, tuning), n, &s)
    } else {
        let x = channels::<_, 4>(&mut room.x);
        let (_, n) = gather_in::<S, 4>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 4>(x);
        keep_moments::<S, 4>(&mut work.moments, group, n, &sum, &products);
        let s = scatter::<S, 4>(n, &sum, &products);
        free_whole::<S, KEPT, AXES>(simd, work, group, (wf, tuning), n, &s)
    }
}

/// [`whole`] where alpha has no weight, of opaque blocks where `opaque`
/// and others otherwise: [`colors_whole_in`] as a function of its own, made
/// for `simd`'s instruction set, so that the code of the encodes that weigh
/// alpha is not made larger by it.
#[inline(never)]
fn colors_whole<S: Simd, const KEPT: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
    opaque: bool,
) -> u64 {
    simd.vectorize(
        #[inline(always)]
        || colors_whole_in::<S, KEPT>(simd, (work, room), group, (wf, tuning), opaque),
    )
}

/// [`whole`] where alpha has no weight, of opaque blocks where `opaque` and
/// others otherwise: each block's planes in its colours alone, as the
/// predictor leaves a channel of no weight out of them, and so the planes
/// of an opaque block's, but with alpha not held in mode 6. Every channel's
/// moments are kept, those of a block with alpha too. No axis is kept: the
/// fit finds its own, as a block at a time.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn colors_whole_in<S: Simd, const KEPT: usize>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
    opaque: bool,
) -> u64 {
    for &at in group {
        work.kept[usize::from(at)] = 0;
    }
    let (n, s) = if opaque {
        let x = channels::<_, 3>(&mut room.x);
        let (_, n) = gather_in::<S, 3>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 3>(x);
        keep_moments::<S, 3>(&mut work.moments, group, n, &sum, &products);
        (n, scatter::<S, 3>(n, &sum, &products))
    } else {
        let x = channels::<_, 4>(&mut room.x);
        let (_, n) = gather_in::<S, 4>(simd, (&work.x, &work.mask), group, x);
        let (sum, products) = sums::<S, 4>(x);
        keep_moments::<S, 4>(&mut work.moments, group, n, &sum, &products);
        (n, part(&scatter::<S, 4>(n, &sum, &products), [0, 1, 2]))
    };
    held_whole::<S, KEPT, false, false>(simd, work, group, (wf, tuning), n, &s)
}

/// [`whole`] for opaque blocks, of the scatter matrix `s` of their colours
/// and their counts of pixels `n`, with alpha held in mode 6 where
/// `HELD_SIX`: of blocks whose colours alone count otherwise
/// ([`colors_whole`]).
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_whole<S: Simd, const KEPT: usize, const AXES: bool, const HELD_SIX: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
    n: F<S>,
    s: &[[F<S>; 3]; 3],
) -> u64 {
    let colors = [0, 1, 2];
    let mean = mean_of(wf, &colors);
    let (six, six_next) = turned::<S, 3>(s, &weighed(simd, wf, colors), tuning.model_turns);
    if AXES {
        keep_axis(work, group, 0, &six_next, something(six.trace));
    }
    let reading = read(&six, n, mean);
    let laid = &CURVES;
    // Mode 6's kind, alpha held or not: the first of the family or the
    // second.
    let six_cost = if HELD_SIX {
        costs(&laid.six, n, &reading, mean, [true, false, false, false])[0]
    } else {
        costs(&laid.six, n, &reading, mean, [false, true, false, false])[1]
    };
    let settled = six_cost.simd_lt(F::splat(simd, tuning.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 12];
    // Rotation 0's colours are mode 6's, and its lone channel the alpha
    // held, which is not fitted.
    let color = costs(&laid.color, n, &reading, mean, FAMILY_KINDS);
    for family in 0..3 {
        predicted[4 * family] = color[family];
    }
    for rotation in 1..4 {
        let alone_at = rotation - 1;
        let pair = [[1, 2], [0, 2], [0, 1]][alone_at];
        let two = paired(&part(s, pair), &weighed(simd, wf, pair));
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_two = mean_of(wf, &pair);
        let colors = costs(
            &laid.paired,
            n,
            &read(&two, n, mean_two),
            mean_two,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = colors[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    offer_whole::<S, KEPT>(simd, work, group, (six_cost, &predicted), &six);
    settled.to_bitmask()
}

/// [`whole`] for blocks with alpha, of the scatter matrix `s` of their
/// four channels and their counts of pixels `n`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn free_whole<S: Simd, const KEPT: usize, const AXES: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (wf, tuning): (&[f32; 4], &Tuning),
    n: F<S>,
    s: &[[F<S>; 4]; 4],
) -> u64 {
    let every = [0, 1, 2, 3];
    let mean = mean_of(wf, &every);
    let turns = tuning.model_turns;
    let (six, six_next) = turned::<S, 4>(s, &weighed(simd, wf, every), turns);
    if AXES {
        keep_axis(work, group, 0, &six_next, something(six.trace));
    }
    let zero = F::splat(simd, 0.0);
    let no = M::from_bitmask(simd, 0);
    let mut nexts = [([zero; 3], no); 4];
    let laid = &CURVES;
    let six_cost = costs(
        &laid.six,
        n,
        &read(&six, n, mean),
        mean,
        [false, true, false, false],
    )[1];
    let settled = six_cost.simd_lt(F::splat(simd, tuning.settle));
    let mut predicted = [F::splat(simd, f32::INFINITY); 12];
    for rotation in 0..4 {
        let colors = COLORS[rotation];
        let alone_at = ALONE[rotation];
        let w = weighed(simd, wf, colors);
        let (three, next) = turned::<S, 3>(&part(s, colors), &w, turns);
        if AXES {
            nexts[rotation] = (next, something(three.trace));
        }
        let one = alone(s[alone_at][alone_at], F::splat(simd, wf[alone_at]));
        let mean_three = mean_of(wf, &colors);
        let color = costs(
            &laid.color,
            n,
            &read(&three, n, mean_three),
            mean_three,
            FAMILY_KINDS,
        );
        let lone = costs(
            &laid.lone,
            n,
            &read(&one, n, wf[alone_at]),
            wf[alone_at],
            FAMILY_KINDS,
        );
        for family in 0..3 {
            predicted[4 * family + rotation] = color[family] + lone[family];
        }
    }
    untie(simd, work, group, &mut predicted);
    offer_whole::<S, KEPT>(simd, work, group, (six_cost, &predicted), &six);
    if AXES {
        // The axis of the colours of the rotation predicted least.
        let mut padded = [F::splat(simd, f32::INFINITY); 16];
        padded[..12].copy_from_slice(&predicted);
        let (choice, _) = least(simd, &padded);
        let rotation = (choice >> 3) & U::splat(simd, 3);
        let (mut next, mut some) = nexts[0];
        for (at, &(other, other_some)) in nexts.iter().enumerate().skip(1) {
            let here = rotation.simd_eq(U::splat(simd, at as u32));
            for (next, &other) in next.iter_mut().zip(&other) {
                *next = pick(here, other, *next);
            }
            some = (here & other_some) | (!here & some);
        }
        keep_axis(work, group, 1, &next, some);
        let rotations: [u32; LANES] = rotation.into();
        for (lane, &at) in group.iter().enumerate() {
            work.rotation[usize::from(at)] = rotations[lane] as u8;
        }
    }
    settled.to_bitmask()
}

/// Offers each block of `group` mode 6 at `six_cost`, then modes 5 and 4 at
/// `predicted`, four rotations a family, in that order, to a new list of
/// `KEPT`; keeps the lists, and the outline `six` of each block in mode 6's
/// channels.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn offer_whole<S: Simd, const KEPT: usize>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    (six_cost, predicted): (F<S>, &[F<S>; 12]),
    six: &Outline<S>,
) {
    let mut list = Ranked::<S, KEPT>::new(simd);
    let six_bits = U::splat(simd, u32::from(super::choice(6, 0, 0, false).bits()));
    list.offer(six_bits, six_cost);
    for (&bits, &cost) in ROTATED.iter().zip(predicted) {
        list.offer(U::splat(simd, u32::from(bits)), cost);
    }
    list.store(work, group);
    let trace: [f32; LANES] = six.trace.into();
    let l1: [f32; LANES] = six.l1.into();
    let axes: [[f32; LANES]; 4] = [
        six.axis[0].into(),
        six.axis[1].into(),
        six.axis[2].into(),
        six.axis[3].into(),
    ];
    for (lane, &at) in group.iter().enumerate() {
        let mut axis = [0f32; 4];
        for (axis, axes) in axis.iter_mut().zip(&axes) {
            *axis = axes[lane];
        }
        work.whole[usize::from(at)] = Principal {
            trace: trace[lane],
            l1: l1[lane],
            axis,
        };
    }
}

/// Keeps in `kept` the moments of some pixels of each of the blocks of
/// `group`, their counts `n` and their sums `sum` and `products` in the
/// blocks' first `C` channels: all four, or the colours of opaque blocks,
/// whose alpha's sums are those of 255 at every pixel. Every number is a
/// whole number under 2^24, exact.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_moments<S: Simd, const C: usize>(
    kept: &mut [Moments; BATCH],
    group: &[u8],
    n: F<S>,
    sum: &[F<S>; C],
    products: &[[F<S>; C]; C],
) {
    let simd = n.simd;
    let counts = whole_numbers(n);
    let mut sums = [[0u32; LANES]; 4];
    let mut pairs = [[0u32; LANES]; 10];
    for c in 0..4 {
        sums[c] = if c < C {
            whole_numbers(sum[c])
        } else {
            whole_numbers(F::splat(simd, 255.0) * n)
        };
        for d in c..4 {
            pairs[PAIR[c][d]] = if d < C {
                whole_numbers(products[c % C][d % C])
            } else if c < C {
                whole_numbers(F::splat(simd, 255.0) * sum[c])
            } else {
                whole_numbers(F::splat(simd, 65_025.0) * n)
            };
        }
    }
    for (lane, &at) in group.iter().enumerate() {
        let moments = &mut kept[usize::from(at)];
        moments.n = counts[lane];
        for (sum, sums) in moments.sum.iter_mut().zip(&sums) {
            *sum = sums[lane];
        }
        for (product, pairs) in moments.products.iter_mut().zip(&pairs) {
            *product = pairs[lane];
        }
    }
}

/// `predicted`, four rotations of modes 5 and 4 a family, at infinity, and
/// so never taken, where the rotation would part colours that the block of
/// that lane of `group` has tied ([`Moments::tied`]).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn untie<S: Simd, const N: usize>(
    simd: S,
    work: &Work,
    group: &[u8],
    predicted: &mut [F<S>; N],
) {
    let mut tied = [0u32; LANES];
    let mut any = 0;
    for (tied, &at) in tied.iter_mut().zip(group) {
        *tied = u32::from(work.tied[usize::from(at)]);
        any |= *tied;
    }
    if any == 0 {
        return;
    }
    let tied = U::from_slice(simd, &tied);
    let infinity = F::splat(simd, f32::INFINITY);
    for rotation in 1..4 {
        let bit = U::splat(simd, 1 << (rotation - 1));
        let parts = (tied & bit).simd_eq(bit);
        for family in 0..3 {
            let at = 4 * family + rotation;
            predicted[at] = pick(parts, infinity, predicted[at]);
        }
    }
}

/// Each lane of `x`, a whole number under 2^24, as one.
#[cfg_attr(not(debug_assertions), inline(always))]
fn whole_numbers<S: Simd>(x: F<S>) -> [u32; LANES] {
    x.to_int::<U<S>>().into()
}

/// Keeps the `plane`th axis of each block of `group`, `next`, where `some`,
/// and none otherwise. The first, mode 6's, is kept before the others, and
/// clears them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn keep_axis<S: Simd, const N: usize>(
    work: &mut Work,
    group: &[u8],
    plane: usize,
    next: &[F<S>; N],
    some: M<S>,
) {
    let mut axes = [[0f32; LANES]; N];
    for (axes, next) in axes.iter_mut().zip(next) {
        *axes = (*next).into();
    }
    let some = some.to_bitmask();
    for (lane, &at) in group.iter().enumerate() {
        let at = usize::from(at);
        for (k, axes) in axes.iter().enumerate() {
            work.axes[at][plane][k] = axes[lane];
        }
        let bit = u8::from(some >> lane & 1 != 0) << plane;
        work.kept[at] = if plane == 0 { bit } else { work.kept[at] | bit };
    }
}

/// The partitions into two of the blocks of `group`, which mode 6 did not
/// settle, predicted and offered: the rest of what the predictor does for
/// them before partitions into three, opaque blocks' where `HELD`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition<S: Simd, const HELD: bool>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
) {
    // Where alpha has no weight, every block's subsets in its colours alone,
    // made apart.
    if wf[3].to_bits() == 0 {
        colors_partition(simd, (work, room), group, wf, HELD);
    } else if HELD {
        partition_in::<S, 3, 3, KEPT, true>(simd, (work, room), group, wf);
    } else {
        partition_in::<S, 4, 4, KEPT_ALPHA, true>(simd, (work, room), group, wf);
    }
}

/// [`partition_of`] of the blocks of `group` in their first `C` channels,
/// loaded into `room` and their second subsets' pixels kept there.
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_in<S: Simd, const C: usize, const P: usize, const K: usize, const AXES: bool>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
) {
    let x = channels::<_, C>(&mut room.x);
    let (masks, n) = gather_in::<S, C>(simd, (&work.x, &work.mask), group, x);
    let kept = channels::<_, C>(&mut room.fit.kept);
    partition_of::<S, C, P, K, AXES>(simd, work, group, wf, x, kept, (masks, n));
}

/// [`partition`] where alpha has no weight, of opaque blocks where `opaque`
/// and others otherwise: [`colors_partition_in`] as a function of its own,
/// made for `simd`'s instruction set, as [`colors_whole`] is.
#[inline(never)]
fn colors_partition<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
    opaque: bool,
) {
    simd.vectorize(
        #[inline(always)]
        || colors_partition_in(simd, (work, room), group, wf, opaque),
    );
}

/// [`partition`] where alpha has no weight, of opaque blocks where `opaque`
/// and others otherwise: every block's subsets in its colours alone, a
/// block with alpha's moments still kept in all four channels, and no axis
/// kept for the fit, which finds its own.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn colors_partition_in<S: Simd>(
    simd: S,
    (work, room): (&mut Work, &mut Room<S>),
    group: &[u8],
    wf: &[f32; 4],
    opaque: bool,
) {
    if opaque {
        partition_in::<S, 3, 3, KEPT, false>(simd, (work, room), group, wf);
    } else {
        partition_in::<S, 4, 3, KEPT_ALPHA, false>(simd, (work, room), group, wf);
    }
}

/// [`partition`] of the blocks of `group` in `C` channels, three where
/// they are opaque: their pixels `x`, which of them the image has,
/// `masks`, and how many, `n`; those of a partition's second subset written
/// in `kept`. The subsets' planes are in the first `P` of those channels:
/// the colours alone where alpha has no weight; and their lists hold `K`
/// choices. Their axes are kept for the fit where `AXES`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn partition_of<S: Simd, const C: usize, const P: usize, const K: usize, const AXES: bool>(
    simd: S,
    work: &mut Work,
    group: &[u8],
    wf: &[f32; 4],
    x: &[[F<S>; 16]; C],
    kept: &mut [[F<S>; 16]; C],
    (masks, n): (U<S>, F<S>),
) {
    let held = C == 3;
    let zero = F::splat(simd, 0.0);
    let (sum, products) = sums::<S, C>(x);
    let mut ranked = Ranked::<S, K>::load(simd, work, group);
    let mut channels = [0usize; P];
    for (k, channel) in channels.iter_mut().enumerate() {
        *channel = k;
    }
    let w = weighed(simd, wf, channels);
    // Each pixel's place along the whole block's axis, nothing where the
    // image lacks it, and its side of their mean: the shortlist's.
    let mut axis = [[0f32; LANES]; 4];
    for (lane, &at) in group.iter().enumerate() {
        for (k, axis) in axis.iter_mut().enumerate() {
            axis[lane] = work.whole[usize::from(at)].axis[k];
        }
    }
    let mut scale = [zero; P];
    for k in 0..P {
        scale[k] = w[k] * vector(simd, &axis[k]);
    }
    let mut at = [zero; 16];
    let mut total = zero;
    for (p, at) in at.iter_mut().enumerate() {
        let mut place = scale[0] * x[0][p];
        for k in 1..P {
            place += scale[k] * x[k][p];
        }
        *at = pick(bit(simd, masks, p), place, zero);
        total += *at;
    }
    let mut upper = U::splat(simd, 0);
    for (p, &at) in at.iter().enumerate() {
        let over = (n * at).simd_gt(total);
        upper |= over.select(U::splat(simd, 1 << p), U::splat(simd, 0));
    }
    upper &= masks;
    let partition = nearest(simd, upper, masks);
    // The partition's second subset, and its sums under its mask; the
    // first's are the block's less those.
    let parts: [u32; LANES] = partition.into();
    let mut seconds = [0u32; LANES];
    for lane in 0..LANES {
        seconds[lane] = u32::from(SECOND[(parts[lane] & 63) as usize]);
    }
    let second_mask = U::from_slice(simd, &seconds) & masks;
    for p in 0..16 {
        let has = bit(simd, second_mask, p);
        for (kept, x) in kept.iter_mut().zip(x) {
            kept[p] = pick(has, x[p], zero);
        }
    }
    let (second_sum, second_products) = sums::<S, C>(kept);
    let second_n = second_mask.count_ones().to_float::<F<S>>();
    let mut first_sum = sum;
    let mut first_products = products;
    for c in 0..C {
        first_sum[c] = sum[c] - second_sum[c];
        for d in 0..C {
            first_products[c][d] = products[c][d] - second_products[c][d];
        }
    }
    let first_n = n - second_n;
    keep_moments::<S, C>(
        &mut work.second,
        group,
        second_n,
        &second_sum,
        &second_products,
    );
    for (lane, &at) in group.iter().enumerate() {
        work.partition[usize::from(at)] = parts[lane] as u8;
    }
    let mean = mean_of(wf, &channels);
    let kinds = if held {
        [true, true, false, false]
    } else {
        [false, false, true, false]
    };
    let mut cost = [[zero; 4]; 2];
    for (subset, (cost, (count, sum, products))) in cost
        .iter_mut()
        .zip([
            (first_n, &first_sum, &first_products),
            (second_n, &second_sum, &second_products),
        ])
        .enumerate()
    {
        let s = part(&scatter::<S, C>(count, sum, products), channels);
        let (outline, next) = turned::<S, P>(&s, &w, Tuning::FAST.model_turns);
        if AXES {
            keep_axis(work, group, 2 + subset, &next, something(outline.trace));
        }
        let parts = costs(
            &CURVES.two,
            count,
            &read(&outline, count, mean),
            mean,
            kinds,
        );
        // A subset of no pixel costs nothing.
        let some = count.simd_ne(zero);
        for (cost, part) in cost.iter_mut().zip(parts) {
            *cost = pick(some, part, zero);
        }
    }
    let partition_bits = partition << 3;
    if held {
        ranked.offer(partition_bits | U::splat(simd, 1), cost[0][0] + cost[1][0]);
        ranked.offer(partition_bits | U::splat(simd, 3), cost[0][1] + cost[1][1]);
    } else {
        ranked.offer(partition_bits | U::splat(simd, 7), cost[0][2] + cost[1][2]);
    }
    ranked.store(work, group);
    // Partitions into three for opaque blocks nothing listed yet predicts
    // under the setting.
    if held {
        let three = ranked.cost[0]
            .simd_ge(F::splat(simd, FAST.settle_three))
            .to_bitmask();
        for (lane, &at) in group.iter().enumerate() {
            work.three[usize::from(at)] = three >> lane & 1 != 0;
        }
    }
}

#[cfg(test)]
mod tests;
