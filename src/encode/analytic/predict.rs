//! Prediction: the choices a block could be coded by, each with the error
//! [the model](super::model) expects of it, the least first.
//!
//! No block is fitted to make the list. Each choice costs the moments of
//! its subsets, which are sums under a mask, and the outline of the
//! scatter matrix of each plane of each subset.
//!
//! # Families
//!
//! Six of the eight modes are predicted; the two of three subsets, 0 and
//! 2, are for slower efforts. Modes 0 to 3 store no alpha and decode it as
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

use crate::choice::Choice;

use super::Tuning;
use super::model::{Curve, Principal, principal, step};
use super::stats::{Moments, SECOND, Stats};
use crate::block::Mode;

/// The most choices a block is given a prediction for: mode 6, mode 5's
/// four rotations, mode 4's eight, and two modes of 64 partitions.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) const MOST: usize = 1 + 4 + 8 + 2 * 64;

/// Mode 6 for an opaque block: three colours, seven bits, alpha held.
pub(crate) const M6_HELD: usize = 0;
/// Mode 6 with its alpha fitted: four channels, eight bits.
pub(crate) const M6: usize = 1;
/// A subset of mode 1: three colours, seven bits with the pair's P-bit,
/// three-bit indices.
pub(crate) const M1: usize = 2;
/// A subset of mode 3: three colours, eight bits, two-bit indices.
pub(crate) const M3: usize = 3;
/// A subset of mode 7: four channels, six bits, two-bit indices.
pub(crate) const M7: usize = 4;
/// Mode 5's colours: three channels of seven bits, two-bit indices.
pub(crate) const M5_COLOR: usize = 5;
/// Mode 5's colours with alpha held among them: two channels.
pub(crate) const M5_PAIR: usize = 6;
/// Mode 5's lone channel: eight bits, two-bit indices.
pub(crate) const M5_LONE: usize = 7;
/// Mode 4's colours, two-bit indices: three channels of five bits.
pub(crate) const M4_COLOR_2: usize = 8;
/// Mode 4's colours, three-bit indices.
pub(crate) const M4_COLOR_3: usize = 9;
/// Mode 4's colours with alpha held among them, two-bit indices: two
/// channels.
pub(crate) const M4_PAIR_2: usize = 10;
/// The same with three-bit indices.
pub(crate) const M4_PAIR_3: usize = 11;
/// Mode 4's lone channel, three-bit indices: six bits.
pub(crate) const M4_LONE_3: usize = 12;
/// Mode 4's lone channel, two-bit indices.
pub(crate) const M4_LONE_2: usize = 13;
/// How many kinds of plane the model has a curve for.
pub(crate) const KINDS: usize = 14;

/// The plan's curve for each kind of plane, before any measurement: see
/// [`Curve::planned`].
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) const PLANNED: [Curve; KINDS] = {
    /// `channels` channels whose endpoints have `bits` to choose.
    const fn steps(channels: f32, bits: u8) -> f32 {
        channels * step(bits) * step(bits)
    }
    [
        Curve::planned(16, steps(3.0, 7)),
        Curve::planned(16, steps(4.0, 8)),
        Curve::planned(8, steps(3.0, 7)),
        Curve::planned(4, steps(3.0, 8)),
        Curve::planned(4, steps(4.0, 6)),
        Curve::planned(4, steps(3.0, 7)),
        Curve::planned(4, steps(2.0, 7)),
        Curve::planned(4, steps(1.0, 8)),
        Curve::planned(4, steps(3.0, 5)),
        Curve::planned(8, steps(3.0, 5)),
        Curve::planned(4, steps(2.0, 5)),
        Curve::planned(8, steps(2.0, 5)),
        Curve::planned(8, steps(1.0, 6)),
        Curve::planned(4, steps(1.0, 6)),
    ]
};

/// The curves the encoder uses, found by `examples/regret.rs` (its
/// `calibrate`): from the plan's, a search for the least prediction
/// regret, each curve as a whole, its line's factor and each of its costs
/// multiplied or divided by a factor that narrowed from 1.5 to 1.03, over
/// the 65,589 blocks not of one colour of 2,048 drawn from each of forty
/// textures of a viewer's cache. Searched on half the textures, it cut
/// the regret on the other half by a quarter and by two fifths; these are
/// searched on all of them, and halve it there. A cost no block read
/// moved only with its curve, and means nothing.
#[expect(
    clippy::unreadable_literal,
    reason = "the shortest digits that make each float, as the search wrote them"
)]
pub(crate) const FITTED: [Curve; KINDS] = [
    // Mode 6, alpha held.
    Curve {
        line: 1.2874999,
        cost: [
            0.6719264, 0.6724819, 0.6730374, 0.67414856, 0.6763708, 0.6808152, 1.7069263,
            0.4716546, 0.6604778, 0.8132053, 0.88241386, 1.6544204, 2.7602265, 4.4212236, 7.914118,
            13.0322, 28.314558, 40.047287, 73.48971,
        ],
    },
    // Mode 6.
    Curve {
        line: 2.25,
        cost: [
            0.48000005, 0.7087145, 1.6280999, 1.3482288, 0.3565049, 0.17832647, 0.17280002,
            0.14917696, 0.13037038, 0.7961165, 0.3377778, 1.2816001, 2.6265004, 2.0814815,
            3.818667, 9.324446, 27.640001, 59.342403, 109.56,
        ],
    },
    // Mode 1.
    Curve {
        line: 1.08,
        cost: [
            0.51846164, 3.4145415, 2.4677684, 3.5568836, 2.1635454, 3.712201, 1.0780079, 1.6129637,
            1.8699378, 2.7603908, 4.120935, 5.279339, 7.58284, 11.570854, 19.972116, 35.389866,
            46.8132, 167.85559, 160.81888,
        ],
    },
    // Mode 3.
    Curve {
        line: 1.08,
        cost: [
            0.11907483, 0.17529668, 0.25200003, 0.308642, 0.37500003, 0.4806667, 0.8487654,
            1.1728396, 1.545353, 2.7572017, 4.6796403, 16.653807, 28.61111, 57.055557, 113.94444,
            227.72223, 455.27777, 910.3889, 1820.6111,
        ],
    },
    // Mode 7.
    Curve {
        line: 1.5,
        cost: [
            26.54082, 14.801148, 12.381165, 6.4171376, 18.233881, 2.5752919, 5.8826313, 16.51041,
            14.203819, 16.19161, 26.879566, 32.15329, 57.75329, 130.74397, 176.12775, 231.19627,
            305.83456, 609.242, 1125.9786,
        ],
    },
    // Mode 5, colours.
    Curve {
        line: 1.5,
        cost: [
            0.43490383, 0.9247778, 1.0189866, 1.0103916, 0.96783423, 1.1176856, 1.5970305,
            2.8094673, 4.281037, 6.5314593, 10.02066, 43.43134, 43.674557, 86.34122, 171.67456,
            342.34122, 683.67456, 1366.3413, 2731.6746,
        ],
    },
    // Mode 5, two colours.
    Curve {
        line: 1.08,
        cost: [
            0.27964494, 0.1835243, 0.21143499, 0.31080648, 0.521672, 0.51131725, 0.71391636,
            1.0694718, 1.7689046, 3.1817992, 6.299218, 47.53136, 28.892395, 57.33684, 114.22573,
            228.00351, 455.55905, 910.67017, 1820.8925,
        ],
    },
    // Mode 5, lone channel.
    Curve {
        line: 1.0,
        cost: [
            0.03703704,
            0.07281554,
            0.032000005,
            0.0190299,
            0.06622942,
            0.35722452,
            0.625725,
            0.9444445,
            1.4239484,
            2.921611,
            7.1666665,
            14.277778,
            28.5,
            56.944447,
            113.833336,
            227.61111,
            455.16666,
            910.2778,
            1820.5,
        ],
    },
    // Mode 4, colours, two-bit indices.
    Curve {
        line: 1.08,
        cost: [
            16.915972, 16.936806, 16.957638, 16.999304, 17.082638, 17.249306, 11.721759, 8.110804,
            13.055092, 22.249306, 17.53711, 27.539501, 47.66612, 75.74024, 187.58264, 191.06631,
            466.38843, 2073.374, 2747.5828,
        ],
    },
    // Mode 4, colours, three-bit indices.
    Curve {
        line: 1.5,
        cost: [
            11.277314, 11.279865, 11.282416, 11.2875185, 11.297723, 11.3181305, 11.358947,
            11.440579, 11.603845, 6.818916, 6.472961, 9.5374975, 14.257561, 26.071554, 32.175274,
            66.34154, 266.8195, 267.69147, 213.3609,
        ],
    },
    // Mode 4, two colours, two-bit indices.
    Curve {
        line: 1.0,
        cost: [
            7.5182095, 7.5320983, 7.545987, 7.573765, 7.6293206, 7.740432, 14.332778, 4.8368783,
            9.295987, 10.253486, 14.62932, 19.566391, 35.962654, 42.938065, 77.12029, 201.53786,
            285.57367, 1734.133, 1827.9626,
        ],
    },
    // Mode 4, two colours, three-bit indices.
    Curve {
        line: 1.0,
        cost: [
            7.5182095, 7.5207605, 7.5233116, 7.528414, 7.5386176, 7.559026, 7.599842, 7.6814747,
            7.84474, 19.833183, 3.2682712, 5.6280303, 7.079277, 11.62925, 17.561192, 45.661224,
            65.599236, 116.46792, 341.88556,
        ],
    },
    // Mode 4, lone channel, three-bit indices.
    Curve {
        line: 1.0,
        cost: [
            0.6067859, 0.6084866, 0.6101873, 0.61358863, 0.62039137, 0.6339968, 0.6612077,
            0.71562946, 0.824473, 0.6947734, 1.0957394, 1.8786261, 3.1556935, 6.0582185, 12.4791,
            25.59397, 52.16174, 112.06256, 260.71185,
        ],
    },
    // Mode 4, lone channel, two-bit indices.
    Curve {
        line: 1.0,
        cost: [
            0.91017884, 0.92406774, 0.93795663, 0.9657344, 1.02129, 2.0383222, 0.63128084,
            3.7480578, 5.2253876, 6.6986017, 9.625548, 15.132401, 29.354624, 38.532715, 50.972427,
            211.54234, 456.0213, 607.42163, 809.49097,
        ],
    },
];

/// Which partitions of two subsets the predictor scores.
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
    Proxy(u8),
}

/// One plane of one subset as the predictor saw it: what the model's
/// curve was read for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Part {
    /// The kind of plane, one of the constants above; nothing where the
    /// part is not there.
    pub(crate) kind: u8,
    /// The pixels.
    pub(crate) n: f32,
    /// The trace of the plane's scatter matrix, times the pixels' count.
    pub(crate) trace: f32,
    /// Its largest eigenvalue, times the pixels' count.
    pub(crate) l1: f32,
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
        not(feature = "unstable-measure"),
        expect(dead_code, reason = "read only by the measuring hooks")
    )]
    pub(crate) parts: [Part; 2],
}

impl Candidate {
    /// A candidate to fill a list with before it is ranked.
    pub(crate) const NONE: Self = Self {
        choice: choice(6, 0, 0, false),
        predicted: f32::INFINITY,
        parts: [Part {
            kind: 0,
            n: 0.0,
            trace: 0.0,
            l1: 0.0,
        }; 2],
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

/// What reads the model's curves for the planes of a block.
struct Model<'a> {
    tuning: &'a Tuning,
    weight: [f32; 4],
}

impl Model<'_> {
    /// The outline of the scatter matrix of `moments` in `channels`.
    fn outline(&self, moments: &Moments, channels: &[usize]) -> Principal {
        principal(moments, channels, &self.weight, self.tuning.model_turns)
    }

    /// The error the curve of `kind` predicts for a plane of `n` pixels in
    /// `channels` with the outline `outline`, and the part it was read
    /// for.
    fn cost(&self, kind: usize, n: u32, channels: &[usize], outline: &Principal) -> (f32, Part) {
        let part = Part {
            kind: kind as u8,
            n: n as f32,
            trace: outline.trace,
            l1: outline.l1,
        };
        if n == 0 || channels.is_empty() {
            return (0.0, part);
        }
        let mut sum = 0.0;
        for &channel in channels {
            sum += self.weight[channel];
        }
        let mean = sum / channels.len() as f32;
        let curve = &self.tuning.model[kind];
        let n = n as f32;
        let line = (outline.trace - outline.l1) / n;
        let spread = outline.l1 / (n * n);
        let cost = mean * curve.at(spread / mean);
        (curve.line * line + n * cost, part)
    }
}

/// Of `channels`, those whose error counts: a channel of weight 0 is free,
/// and no plane the predictor reads has it.
fn counted(channels: &[usize], weights: &[u32; 4]) -> ([usize; 4], usize) {
    let mut kept = [0; 4];
    let mut count = 0;
    for &channel in channels {
        if weights[channel] != 0 {
            kept[count] = channel;
            count += 1;
        }
    }
    (kept, count)
}

/// The list a block's candidates are kept in: the best so far, as many
/// as it holds, the least predicted error first.
struct List<'a> {
    out: &'a mut [Candidate],
    count: usize,
}

impl List<'_> {
    /// Keeps `candidate` if it is among the best so far, after those
    /// predicted as well, so the first offered of two stays first.
    fn offer(&mut self, candidate: Candidate) {
        let size = self.out.len();
        if size == 0 || self.count == size && candidate.predicted >= self.out[size - 1].predicted {
            return;
        }
        let mut at = self.count.min(size - 1);
        while at > 0 && self.out[at - 1].predicted > candidate.predicted {
            self.out[at] = self.out[at - 1];
            at -= 1;
        }
        self.out[at] = candidate;
        self.count = (self.count + 1).min(size);
    }
}

/// Each pixel's place along `outline`'s axis, the principal axis of the
/// block in `channels`, the pixels the image lacks at nothing.
fn places(stats: &Stats, channels: &[usize], model: &Model<'_>, outline: &Principal) -> [f32; 16] {
    let mut at = [0f32; 16];
    for (index, &channel) in channels.iter().enumerate() {
        let scale = model.weight[channel] * outline.axis[index];
        for (pixel, at) in at.iter_mut().enumerate() {
            if stats.mask >> pixel & 1 != 0 {
                *at += scale * f32::from(stats.x[channel][pixel]);
            }
        }
    }
    at
}

/// The sum of squares about their mean of the places of the pixels of
/// `mask`, of which there are `n`: the sum of the squares less the square
/// of the sum over the count.
fn within(at: &[f32; 16], mask: u16) -> f32 {
    // The mask's pixels in order, as a loop over all sixteen that passed
    // the others over would add them: the same sums.
    let n = mask.count_ones() as f32;
    let (mut sum, mut squares) = (0.0, 0.0);
    let mut bits = mask;
    while bits != 0 {
        let at = at[bits.trailing_zeros() as usize];
        bits &= bits - 1;
        sum += at;
        squares += at * at;
    }
    if n == 0.0 {
        0.0
    } else {
        squares - sum * sum / n
    }
}

/// The partitions to score, a bit each. `outline` is that of the whole
/// block in `channels`.
fn shortlist(stats: &Stats, channels: &[usize], model: &Model<'_>, outline: &Principal) -> u64 {
    let (by_shape, count) = match model.tuning.shortlist {
        Shortlist::Every => return u64::MAX,
        Shortlist::Shape(count) => (true, count),
        Shortlist::Proxy(count) => (false, count),
    };
    let count = usize::from(count).min(64);
    let present = stats.mask;
    let at = places(stats, channels, model, outline);
    let mut score = [0f32; 64];
    if by_shape {
        // The split of the places in two with the least spread within
        // the parts: each pixel's place as the last of the lower part.
        let mut upper = 0u16;
        let mut least = f32::INFINITY;
        for (pixel, &bound) in at.iter().enumerate() {
            if present >> pixel & 1 == 0 {
                continue;
            }
            let mut lower = 0u16;
            for (other, &place) in at.iter().enumerate() {
                lower |= u16::from(place <= bound) << other;
            }
            lower &= present;
            if lower == present {
                continue;
            }
            let spread = within(&at, lower) + within(&at, present & !lower);
            if spread < least {
                least = spread;
                upper = present & !lower;
            }
        }
        for (score, &mask) in score.iter_mut().zip(&SECOND) {
            let apart = ((upper ^ mask) & present).count_ones();
            let across = ((!upper ^ mask) & present).count_ones();
            *score = apart.min(across) as f32;
        }
    } else {
        for (score, &mask) in score.iter_mut().zip(&SECOND) {
            *score = within(&at, present & !mask) + within(&at, present & mask);
        }
    }
    if count >= 64 {
        return u64::MAX;
    }
    // The `count` least by score, of two alike the lower partition: kept
    // in order as the partitions are met in theirs.
    let mut kept = [(0f32, 0u8); 64];
    let mut held = 0;
    for (partition, &score) in score.iter().enumerate() {
        if held == count && score.total_cmp(&kept[count - 1].0).is_ge() {
            continue;
        }
        let mut at = held.min(count - 1);
        while at > 0 && kept[at - 1].0.total_cmp(&score).is_gt() {
            kept[at] = kept[at - 1];
            at -= 1;
        }
        kept[at] = (score, partition as u8);
        held = (held + 1).min(count);
    }
    let mut chosen = 0;
    for &(_, partition) in &kept[..held] {
        chosen |= 1 << partition;
    }
    chosen
}

/// Fills `out` with the best of the choices for the block `stats` is
/// of, the least predicted error first, as many as `out` holds, and gives
/// how many there are. Of two predicted alike, the one offered first comes
/// first: mode 6, mode 5, mode 4, then each partition in order, mode 1
/// before mode 3.
///
/// `opaque` says every pixel the image has in the block is opaque, and
/// `weights` what a unit of squared error counts for in each channel.
pub(crate) fn rank(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    out: &mut [Candidate],
) -> usize {
    let model = Model {
        tuning,
        weight: weights.map(|weight| weight as f32),
    };
    let mut list = List { out, count: 0 };
    let has = |mode: u8| tuning.modes >> mode & 1 != 0;
    let whole = &stats.whole;
    let n = whole.n;
    // Alpha is held where every pixel is opaque and alpha counts.
    let held = opaque && weights[3] != 0;
    let none = Part::default();

    // The whole block's outline in the channels mode 6 fits, which are
    // those the shortlist of partitions projects on too.
    let (whole_channels, whole_count) = if held {
        counted(&[0, 1, 2], weights)
    } else {
        counted(&[0, 1, 2, 3], weights)
    };
    let whole_channels = &whole_channels[..whole_count];
    let whole_outline = model.outline(whole, whole_channels);

    let mut settled = false;
    if has(6) {
        let kind = if held { M6_HELD } else { M6 };
        let (predicted, part) = model.cost(kind, n, whole_channels, &whole_outline);
        settled = predicted < tuning.settle;
        list.offer(Candidate {
            choice: choice(6, 0, 0, false),
            predicted,
            parts: [part, none],
        });
    }

    if has(5) || has(4) {
        // For each rotation, the channels the colour plane fits and the
        // one the lone plane does, if it fits one.
        let mut colours = [([0usize; 3], 0usize, Principal::default()); 4];
        let mut lone = [(0usize, false, Principal::default()); 4];
        for rotation in 0..4 {
            let mut source = [0usize, 1, 2, 3];
            if rotation != 0 {
                source.swap(3, rotation - 1);
            }
            // Held alpha and any channel of weight 0 are left out.
            let mut channels = [0; 3];
            let mut count = 0;
            for &channel in &source[..3] {
                if !(held && channel == 3) && weights[channel] != 0 {
                    channels[count] = channel;
                    count += 1;
                }
            }
            let outline = if channels[..count] == *whole_channels {
                whole_outline
            } else {
                model.outline(whole, &channels[..count])
            };
            colours[rotation] = (channels, count, outline);
            let alone = source[3];
            let fitted = !(held && alone == 3) && weights[alone] != 0;
            let outline = if fitted {
                model.outline(whole, &[alone])
            } else {
                Principal::default()
            };
            lone[rotation] = (alone, fitted, outline);
        }
        let plane = |colour: usize, alone: usize, rotation: usize| -> (f32, [Part; 2]) {
            let (channels, count, outline) = &colours[rotation];
            let colour = if *count == 3 { colour } else { pair_of(colour) };
            let (a, first) = model.cost(colour, n, &channels[..*count], outline);
            let (channel, fitted, outline) = &lone[rotation];
            if !fitted {
                return (a, [first, none]);
            }
            let (b, second) = model.cost(alone, n, &[*channel], outline);
            (a + b, [first, second])
        };
        if has(5) {
            for rotation in 0..4u8 {
                let (predicted, parts) = plane(M5_COLOR, M5_LONE, usize::from(rotation));
                list.offer(Candidate {
                    choice: choice(5, 0, rotation, false),
                    predicted,
                    parts,
                });
            }
        }
        if has(4) {
            for selector in [false, true] {
                for rotation in 0..4u8 {
                    // The selector gives the colours three bits of index
                    // and the lone channel two.
                    let (colour, alone) = if selector {
                        (M4_COLOR_3, M4_LONE_2)
                    } else {
                        (M4_COLOR_2, M4_LONE_3)
                    };
                    let (predicted, parts) = plane(colour, alone, usize::from(rotation));
                    list.offer(Candidate {
                        choice: choice(4, 0, rotation, selector),
                        predicted,
                        parts,
                    });
                }
            }
        }
    }

    let modes: &[(u8, usize)] = if opaque {
        &[(1, M1), (3, M3)]
    } else {
        &[(7, M7)]
    };
    if !settled && modes.iter().any(|&(mode, _)| has(mode)) {
        let channels: &[usize] = if opaque { &[0, 1, 2] } else { &[0, 1, 2, 3] };
        let (channels, count) = counted(channels, weights);
        let channels = &channels[..count];
        let outline = if channels == whole_channels {
            whole_outline
        } else {
            model.outline(whole, channels)
        };
        let chosen = shortlist(stats, channels, &model, &outline);
        for (partition, &mask) in SECOND.iter().enumerate() {
            if chosen >> partition & 1 == 0 {
                continue;
            }
            let second = stats.subset(mask);
            let first = whole.less(&second);
            let outlines = [
                model.outline(&first, channels),
                model.outline(&second, channels),
            ];
            for &(mode, kind) in modes {
                if !has(mode) {
                    continue;
                }
                let (a, one) = model.cost(kind, first.n, channels, &outlines[0]);
                let (b, two) = model.cost(kind, second.n, channels, &outlines[1]);
                list.offer(Candidate {
                    choice: choice(mode, partition as u8, 0, false),
                    predicted: a + b,
                    parts: [one, two],
                });
            }
        }
    }
    list.count
}

/// The kind of a colour plane of two channels, alpha held among them, for
/// the kind of the same plane of three.
const fn pair_of(colour: usize) -> usize {
    match colour {
        M5_COLOR => M5_PAIR,
        M4_COLOR_2 => M4_PAIR_2,
        _ => M4_PAIR_3,
    }
}
