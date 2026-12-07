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
use crate::tables::PARTITIONS3;

use super::Tuning;
use super::model::{
    Curve, LANES, Place, Principal, Scatter, at_most, principal, principal_in, principal_of,
    principals, scatter, step,
};
use super::stats::{Moments, PAIR, SECOND, Stats};
use crate::block::Mode;

/// The most choices a block is given a prediction for: mode 6, mode 5's
/// four rotations, mode 4's eight, two modes of 64 partitions into two,
/// and mode 0's 16 and mode 2's 64 partitions into three.
#[cfg_attr(
    not(any(feature = "unstable-measure", test)),
    expect(dead_code, reason = "for the repository's tools and tests")
)]
pub(crate) const MOST: usize = 1 + 4 + 8 + 2 * 64 + 16 + 64;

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
/// A subset of mode 0: three colours, four bits and a P-bit an end,
/// three-bit indices.
pub(crate) const M0: usize = 14;
/// A subset of mode 2: three colours, five bits, two-bit indices.
pub(crate) const M2: usize = 15;
/// How many kinds of plane the model has a curve for.
pub(crate) const KINDS: usize = 16;

/// For each kind of plane, what the spans form of the model reads
/// ([`Form::Spans`]): the index levels, the values an endpoint's channel
/// has before any P-bit (256 where it is exact), and what the rounding of
/// the endpoints is taken to cost against that many values, for what a
/// choice of P-bits wins back.
const SPANS: [(u32, u32, f32); KINDS] = [
    (16, 128, 1.0),
    (16, 128, 1.0),
    (8, 64, 0.85),
    (4, 128, 0.95),
    (4, 32, 0.85),
    (4, 128, 1.0),
    (4, 128, 1.0),
    (4, 256, 1.0),
    (4, 32, 1.0),
    (8, 32, 1.0),
    (4, 32, 1.0),
    (8, 32, 1.0),
    (8, 64, 1.0),
    (4, 64, 1.0),
    (8, 16, 0.85),
    (4, 32, 1.0),
];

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

/// The plan's curve for each kind of plane, before any measurement: see
/// [`Curve::planned`].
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
        Curve::planned(8, steps(3.0, 5)),
        Curve::planned(4, steps(3.0, 5)),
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
    // Mode 0, which no effort predicts yet: searched alone, every other kind held.
    Curve {
        line: 1.0,
        cost: [
            11.602177, 61.601204, 18.277517, 16.76107, 7.531816, 9.431775, 12.704378, 13.17955,
            11.951961, 14.316452, 15.711072, 21.45937, 24.752707, 35.196594, 35.791775, 53.073235,
            79.057625, 142.7688, 155.3599,
        ],
    },
    // Mode 2, the same.
    Curve {
        line: 1.0,
        cost: [
            25.373959, 9.409336, 16.957638, 24.479, 30.748749, 11.4995365, 21.099167, 18.249306,
            14.41052, 16.480968, 15.323689, 25.499537, 26.481174, 33.701374, 55.580044, 82.54066,
            207.28375, 176.72295, 1831.7219,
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

/// What the model reads of a plane before it knows the plane's kind, made
/// once for a plane that several kinds cost: modes 1 and 3 read a subset
/// alike, and modes 5 and 4 a rotation's planes.
#[derive(Clone, Copy, Debug, Default)]
struct Reading {
    /// The part, its kind still to be set.
    part: Part,
    /// Whether the plane has no pixel or no channel, and costs nothing.
    empty: bool,
    /// The mean weight of the plane's channels.
    mean: f32,
    /// The pixels.
    n: f32,
    /// What no line reaches of the plane: its outline's trace less its
    /// largest eigenvalue, over the pixels' count.
    line: f32,
    /// Where the curves are read: at the spread over the mean weight.
    place: Place,
}

impl Reading {
    /// A plane that is not there: no pixel and no channel, and so no cost.
    const NONE: Self = Self {
        part: NO_PART,
        empty: true,
        mean: 0.0,
        n: 0.0,
        line: 0.0,
        place: Place::NOWHERE,
    };
}

/// What reads the model's curves for the planes of a block.
struct Model<'a> {
    tuning: &'a Tuning,
    weight: [f32; 4],
    /// Whether every weight is 1, as under the uniform metric: then every
    /// plane's mean weight is 1, and dividing or multiplying by it gives
    /// the other number to the bit, so it is left out.
    unit: bool,
}

impl Model<'_> {
    /// The outline of the scatter matrix of `moments` in `channels`.
    fn outline(&self, moments: &Moments, channels: &[usize]) -> Principal {
        if self.tuning.closed && channels.len() <= 2 {
            return closed(moments, channels, &self.weight);
        }
        principal(moments, channels, &self.weight, self.tuning.model_turns)
    }

    /// [`Model::outline`] of the pixels whose scatter matrix is `scatter`:
    /// the same outline, from the same entries.
    #[inline(always)]
    fn outline_in(&self, scatter: &Scatter, channels: &[usize]) -> Principal {
        if self.tuning.closed && channels.len() <= 2 {
            return closed_of(|c, d| scatter[PAIR[c][d]], channels, &self.weight);
        }
        principal_in(scatter, channels, &self.weight, self.tuning.model_turns)
    }

    /// [`Model::outline`] of each of `moments`.
    fn outlines(&self, moments: &[Moments; LANES], channels: &[usize]) -> [Principal; LANES] {
        if self.tuning.closed && channels.len() <= 2 {
            return moments
                .each_ref()
                .map(|moments| closed(moments, channels, &self.weight));
        }
        principals(moments, channels, &self.weight, self.tuning.model_turns)
    }

    /// Whether the spans form is read, and so the spans wanted.
    fn spans(&self) -> bool {
        self.tuning.form == Form::Spans
    }

    /// What the model reads of a plane of `n` pixels in `channels` with the
    /// outline `outline` whatever its kind, for a plane costed as several
    /// kinds. `span` is what the spans form reads, and nothing under the
    /// curves.
    fn read(&self, n: u32, channels: &[usize], outline: &Principal, span: f32) -> Reading {
        self.read_in(n, channels, outline, span)
    }

    /// [`Model::read`], made in the place it is called.
    #[inline(always)]
    fn read_in(&self, n: u32, channels: &[usize], outline: &Principal, span: f32) -> Reading {
        let mut sum = 0.0;
        for &channel in channels {
            sum += self.weight[channel];
        }
        let part = Part {
            kind: 0,
            n: n as u8,
            trace: outline.trace,
            l1: outline.l1,
            span,
            weight: sum,
        };
        let empty = n == 0 || channels.is_empty();
        if empty || self.spans() {
            return Reading {
                part,
                empty,
                ..Reading::default()
            };
        }
        let n = n as f32;
        let line = (outline.trace - outline.l1) / n;
        let spread = outline.l1 / (n * n);
        let (mean, at) = if self.unit {
            (1.0, spread)
        } else {
            let mean = sum / channels.len() as f32;
            (mean, spread / mean)
        };
        Reading {
            part,
            empty,
            mean,
            n,
            line,
            place: Place::of(at),
        }
    }

    /// The error the model predicts for the plane `reading` was read of,
    /// as the kind `kind`, and the part it was read for.
    fn cost_of(&self, kind: usize, reading: &Reading) -> (f32, Part) {
        self.cost_in(kind, reading)
    }

    /// [`Model::cost_of`], made in the place it is called.
    #[inline(always)]
    fn cost_in(&self, kind: usize, reading: &Reading) -> (f32, Part) {
        let part = Part {
            kind: kind as u8,
            ..reading.part
        };
        if reading.empty {
            return (0.0, part);
        }
        if self.spans() {
            return (part.by_spans(), part);
        }
        let curve = &self.tuning.model[kind];
        let read = curve.read(reading.place);
        let cost = if self.unit { read } else { reading.mean * read };
        (curve.line * reading.line + reading.n * cost, part)
    }

    /// The squared distance, each channel's by its weight, between the
    /// two pixels of `mask` that lie farthest apart along `outline`'s
    /// axis in `channels`: the first lowest and the last highest. Nothing
    /// unless the spans form is read.
    fn apart(&self, stats: &Stats, mask: u16, channels: &[usize], outline: &Principal) -> f32 {
        if !self.spans() {
            return 0.0;
        }
        let present = mask & stats.mask;
        if present == 0 {
            return 0.0;
        }
        let at = places(stats, channels, self, outline);
        let (mut low, mut high) = (16, 16);
        for pixel in 0..16 {
            if present >> pixel & 1 == 0 {
                continue;
            }
            if low == 16 || at[pixel] < at[low] {
                low = pixel;
            }
            if high == 16 || at[pixel] >= at[high] {
                high = pixel;
            }
        }
        let mut total = 0.0;
        for &channel in channels {
            let d = f32::from(stats.x[channel][high]) - f32::from(stats.x[channel][low]);
            total += self.weight[channel] * d * d;
        }
        total
    }

    /// The sum over `channels` of each one's squared range over the pixels
    /// of `mask`, by its weight. Nothing unless the spans form is read.
    fn ranges(&self, stats: &Stats, mask: u16, channels: &[usize]) -> f32 {
        if !self.spans() {
            return 0.0;
        }
        let present = mask & stats.mask;
        let mut total = 0.0;
        for &channel in channels {
            let (mut least, mut most) = (255u8, 0u8);
            for (pixel, &value) in stats.x[channel].iter().enumerate() {
                if present >> pixel & 1 != 0 {
                    least = least.min(value);
                    most = most.max(value);
                }
            }
            let d = f32::from(most.saturating_sub(least));
            total += self.weight[channel] * d * d;
        }
        total
    }
}

/// The count of set bits of each of four masks.
///
/// Where the target counts bits in one instruction that is four of them;
/// where it does not, the four counts are made at once in the lanes of one
/// 64-bit number, each step halving the lanes' bits, which is fewer steps
/// than four counts made apart.
#[inline]
pub(crate) fn count4(masks: [u16; 4]) -> [u32; 4] {
    #[cfg(target_feature = "popcnt")]
    {
        masks.map(u16::count_ones)
    }
    #[cfg(not(target_feature = "popcnt"))]
    {
        let mut x = masks
            .iter()
            .rev()
            .fold(0u64, |lanes, &mask| lanes << 16 | u64::from(mask));
        x -= (x >> 1) & 0x5555_5555_5555_5555;
        x = (x & 0x3333_3333_3333_3333) + ((x >> 2) & 0x3333_3333_3333_3333);
        x = (x + (x >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x + (x >> 8)) & 0x00FF_00FF_00FF_00FF;
        core::array::from_fn(|lane| (x >> (16 * lane)) as u32 & 0xFF)
    }
}

/// Whether partitions are worth scoring for a plane of the block's in
/// `channels` with the outline `outline`, by the gates
/// ([`Tuning::gates`]): a channel's variance of at least `variance` a
/// pixel, each channel's by its weight, and what no line reaches at least
/// 16 in all and more than 1/250 of the whole.
fn gated(
    whole: &Moments,
    channels: &[usize],
    weight: &[f32; 4],
    outline: &Principal,
    variance: f32,
) -> bool {
    let n = whole.n as f32;
    if n == 0.0 {
        return false;
    }
    let mut most = 0.0f32;
    for &channel in channels {
        most = most.max(weight[channel] * whole.scatter(channel, channel) as f32);
    }
    let line = outline.trace - outline.l1;
    most >= variance * n * n && line >= 16.0 * n && line > 0.004 * outline.trace
}

/// Whether some channel of the block moves apart from the others, which
/// is what a lone plane of modes 4 and 5 is for ([`Tuning::correlation`]):
/// on a block with alpha, alpha's correlation with a colour under 0.995;
/// otherwise, or failing that, the least correlation of two colours that
/// vary under 0.85. A block that varies little has none.
fn moves_apart(whole: &Moments, opaque: bool) -> bool {
    let n = whole.n as f32;
    if n == 0.0 {
        return false;
    }
    // Sums of products about the mean.
    let c = |i: usize, j: usize| whole.scatter(i, j) as f32 / n;
    let correlation = |i: usize, j: usize| {
        let (a, b) = (c(i, i), c(j, j));
        if a == 0.0 || b == 0.0 {
            1.0
        } else {
            c(i, j).abs() / super::sqrt(a * b)
        }
    };
    let channels = if opaque { 3 } else { 4 };
    let most = (0..channels).map(|k| c(k, k)).fold(0.0f32, f32::max);
    if opaque {
        if most < 32.0 {
            return false;
        }
    } else {
        if most < 16.0 {
            return false;
        }
        if c(3, 3) != 0.0 && (0..3).map(|k| correlation(3, k)).fold(1.0f32, f32::min) < 0.995 {
            return true;
        }
    }
    let varies = |k: usize| c(k, k) > 16.0;
    if (0..3).filter(|&k| varies(k)).count() < 2 {
        return false;
    }
    let mut least = 1.0f32;
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        if varies(i) && varies(j) {
            least = least.min(correlation(i, j));
        }
    }
    least < 0.85
}

/// For each partition into three, the pixels of its second subset and of
/// its third: a bit a pixel, the lowest the first.
static THIRD: [[u16; 2]; 64] = {
    let mut masks = [[0; 2]; 64];
    let mut partition = 0;
    while partition < 64 {
        let mut pixel = 0;
        while pixel < 16 {
            let subset = PARTITIONS3[partition][pixel];
            if subset != 0 {
                masks[partition][subset as usize - 1] |= 1 << pixel;
            }
            pixel += 1;
        }
        partition += 1;
    }
    masks
};

/// The partition into three for mode 0, of the first sixteen, and for mode
/// 2, of all of them, found by splitting the block twice
/// ([`Tuning::split`]), or nothing where it cannot be split so.
///
/// The block splits first at the mean of its pixels' places along its
/// axis. The part whose pixels lie farther from their mean, summed, splits
/// again between its darkest and its brightest pixel by the sum of the
/// channels, each of its pixels going with the nearer. Each partition is
/// then scored by how many pixels it puts with the same others, under the
/// best of the six ways to match its subsets to the three parts.
fn split(
    stats: &Stats,
    channels: &[usize],
    model: &Model<'_>,
    outline: &Principal,
) -> Option<(u8, u8)> {
    let present = stats.mask;
    let at = places(stats, channels, model, outline);
    let n = present.count_ones() as f32;
    let mut total = 0.0;
    for (pixel, &at) in at.iter().enumerate() {
        if present >> pixel & 1 != 0 {
            total += at;
        }
    }
    let mut upper = 0u16;
    for (pixel, &at) in at.iter().enumerate() {
        upper |= u16::from(n * at > total) << pixel;
    }
    upper &= present;
    let lower = present & !upper;
    if upper == 0 || lower == 0 {
        return None;
    }
    let spread = |mask: u16| {
        let moments = stats.subset(mask);
        let mut sum = 0.0;
        for &channel in channels {
            sum += model.weight[channel] * moments.scatter(channel, channel) as f32;
        }
        sum / moments.n as f32
    };
    let half = if spread(upper) > spread(lower) {
        upper
    } else {
        lower
    };
    if half.count_ones() < 2 {
        return None;
    }
    let bright =
        |pixel: usize| -> u32 { channels.iter().map(|&c| u32::from(stats.x[c][pixel])).sum() };
    let (mut dark, mut light) = (16, 16);
    for pixel in 0..16 {
        if half >> pixel & 1 == 0 {
            continue;
        }
        if dark == 16 || bright(pixel) < bright(dark) {
            dark = pixel;
        }
        if light == 16 || bright(pixel) >= bright(light) {
            light = pixel;
        }
    }
    if dark == light {
        return None;
    }
    let distance = |a: usize, b: usize| -> f32 {
        let mut sum = 0.0;
        for &channel in channels {
            let d = f32::from(stats.x[channel][a]) - f32::from(stats.x[channel][b]);
            sum += model.weight[channel] * d * d;
        }
        sum
    };
    let mut near_light = 0u16;
    for pixel in 0..16 {
        if half >> pixel & 1 != 0 && distance(pixel, light) <= distance(pixel, dark) {
            near_light |= 1 << pixel;
        }
    }
    let parts = [present & !half, half & !near_light, near_light];
    Some(matched(parts, present))
}

/// The partitions into three that best match `parts`, three masks of the
/// pixels of `present`: of the first sixteen, and of all. A partition is
/// scored by how many pixels it puts with the same others, under the best
/// of the six ways to match its subsets to the parts, and of two alike the
/// lower is taken.
pub(crate) fn matched(parts: [u16; 3], present: u16) -> (u8, u8) {
    let rows = parts.map(|part| part.count_ones() as u16);
    // Each partition's score over the count of those after it, as one key:
    // the greatest key is of the first partition of the best score.
    let keys: [u16; 64] = core::array::from_fn(|partition| {
        // How many pixels of each part each subset holds: six counts, and
        // the other three by what is left of a part's or a subset's own
        // count, every part lying within the pixels the image has.
        let masks = THIRD[partition];
        let (one, two) = (masks[0] & present, masks[1] & present);
        let count = |mask: u16| mask.count_ones() as u16;
        let (c01, c02) = (count(parts[0] & one), count(parts[0] & two));
        let (c11, c12) = (count(parts[1] & one), count(parts[1] & two));
        let c00 = rows[0] - c01 - c02;
        let c10 = rows[1] - c11 - c12;
        let c21 = count(one) - c01 - c11;
        let c22 = count(two) - c02 - c12;
        let c20 = rows[2] - c21 - c22;
        // The best of the six ways to match parts to subsets.
        let score = (c00 + c11 + c22)
            .max(c00 + c12 + c21)
            .max(c01 + c10 + c22)
            .max(c01 + c12 + c20)
            .max(c02 + c10 + c21)
            .max(c02 + c11 + c20);
        score << 6 | (63 - partition as u16)
    });
    let first = |keys: &[u16]| 63 - (keys.iter().fold(0, |most, &key| most.max(key)) & 63) as u8;
    (first(&keys[..16]), first(&keys))
}

/// The outline of the scatter matrix of `moments` in one or two
/// `channels`, each by its `weight`, in closed form ([`Tuning::closed`]):
/// for one channel its own term, and for two the larger root of the
/// matrix's characteristic equation, with the axis that goes with it.
fn closed(moments: &Moments, channels: &[usize], weight: &[f32; 4]) -> Principal {
    closed_of(|c, d| moments.scatter(c, d) as f32, channels, weight)
}

/// [`closed`] of the matrix whose entries `entry` gives.
#[inline(always)]
fn closed_of(
    entry: impl Fn(usize, usize) -> f32,
    channels: &[usize],
    weight: &[f32; 4],
) -> Principal {
    match *channels {
        [c] => {
            let trace = weight[c] * entry(c, c);
            if trace <= 0.0 {
                return Principal::default();
            }
            Principal {
                trace,
                l1: trace,
                axis: [1.0, 0.0, 0.0, 0.0],
            }
        }
        [c, d] => {
            let (w0, w1) = (weight[c], weight[d]);
            let (s00, s01, s11) = (entry(c, c), entry(c, d), entry(d, d));
            let (a, e) = (w0 * s00, w1 * s11);
            let trace = a + e;
            if trace <= 0.0 {
                return Principal::default();
            }
            // The matrix the axis is of is the scatter times the weights:
            // its eigenvalues are those of the weighted scatter.
            let half = 0.5 * (a - e);
            let l1 = at_most(
                0.5 * trace + super::sqrt(half * half + w0 * w1 * s01 * s01),
                trace,
            );
            // From the first row, or the first channel alone where the
            // row says nothing.
            let (x, y) = (s01 * w1, l1 - a);
            let axis = if x == 0.0 && y <= 0.0 {
                [1.0, 0.0]
            } else {
                [x, y]
            };
            Principal {
                trace,
                l1,
                axis: [axis[0], axis[1], 0.0, 0.0],
            }
        }
        _ => Principal::default(),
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

/// Where the predictor puts the choices it costs, in the order it costs
/// them.
trait Sink {
    /// Takes `choice`, predicted at `predicted`, if it is among the best
    /// so far, after those predicted as well, so the first offered of two
    /// stays first. `parts` gives the planes the prediction was read of,
    /// for a sink that keeps them.
    fn offer(&mut self, choice: Choice, predicted: f32, parts: impl FnOnce() -> [Part; 3]);

    /// The least error predicted of the choices taken, or infinity where
    /// none is.
    fn least(&self) -> f32;
}

/// The list a block's candidates are kept in: the best so far, as many
/// as it holds, the least predicted error first.
struct List<'a> {
    out: &'a mut [Candidate],
    count: usize,
}

impl Sink for List<'_> {
    fn offer(&mut self, choice: Choice, predicted: f32, parts: impl FnOnce() -> [Part; 3]) {
        let size = self.out.len();
        if size == 0 || self.count == size && predicted >= self.out[size - 1].predicted {
            return;
        }
        let candidate = Candidate {
            choice,
            predicted,
            parts: parts(),
        };
        let mut at = self.count.min(size - 1);
        while at > 0 && self.out[at - 1].predicted > candidate.predicted {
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
        self.choice = if take { choice } else { self.choice };
        self.predicted = if take { predicted } else { self.predicted };
        self.any = true;
    }

    fn least(&self) -> f32 {
        if self.any {
            self.predicted
        } else {
            f32::INFINITY
        }
    }
}

/// Each pixel's place along `outline`'s axis, the principal axis of the
/// block in `channels`, the pixels the image lacks at nothing.
fn places(stats: &Stats, channels: &[usize], model: &Model<'_>, outline: &Principal) -> [f32; 16] {
    // Every pixel's, as a pixel the image lacks has nothing in any
    // channel, and then those at nothing.
    let mut at = [0f32; 16];
    for (index, &channel) in channels.iter().enumerate() {
        let scale = model.weight[channel] * outline.axis[index];
        for (at, &x) in at.iter_mut().zip(&stats.x[channel]) {
            *at += scale * f32::from(x);
        }
    }
    for (pixel, at) in at.iter_mut().enumerate() {
        if stats.mask >> pixel & 1 == 0 {
            *at = 0.0;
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

/// The first partition into two nearest the split of the pixels of
/// `present` into those of `upper` and the rest: the one that, either way
/// round, puts the fewest of them on the other side, of two alike the
/// lower. What the shortlist keeps, by the score, when it keeps one.
pub(crate) fn nearest(upper: u16, present: u16) -> u8 {
    let n = present.count_ones() as u16;
    // Each partition's score over its number, as one key: the least key
    // is of the first partition of the least score.
    let keys: [u16; 64] = core::array::from_fn(|partition| {
        let apart = ((upper ^ SECOND[partition]) & present).count_ones() as u16;
        apart.min(n - apart) << 6 | partition as u16
    });
    (keys.iter().fold(u16::MAX, |least, &key| least.min(key)) & 63) as u8
}

/// The partitions to score, a bit each. `outline` is that of the whole
/// block in `channels`.
fn shortlist(stats: &Stats, channels: &[usize], model: &Model<'_>, outline: &Principal) -> u64 {
    let (by_shape, by_sign, count) = match model.tuning.shortlist {
        Shortlist::Every => return u64::MAX,
        Shortlist::Shape(count) => (true, false, count),
        Shortlist::Proxy(count) => (false, false, count),
        Shortlist::Sign(count) => (true, true, count),
    };
    let count = usize::from(count).min(64);
    let present = stats.mask;
    let at = places(stats, channels, model, outline);
    let mut score = [0f32; 64];
    if by_shape {
        let mut upper = 0u16;
        if by_sign {
            // Each pixel by its side of the mean place.
            let n = present.count_ones() as f32;
            let mut total = 0.0;
            for (pixel, &at) in at.iter().enumerate() {
                if present >> pixel & 1 != 0 {
                    total += at;
                }
            }
            for (pixel, &at) in at.iter().enumerate() {
                upper |= u16::from(n * at > total) << pixel;
            }
            upper &= present;
        } else {
            // The split of the places in two with the least spread within
            // the parts: each pixel's place as the last of the lower part.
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
        }
        // The pixels a partition puts on the other side either way round:
        // those it does not, of the pixels there are.
        let n = present.count_ones();
        if count == 1 {
            return 1 << nearest(upper, present);
        }
        for (scores, masks) in score
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(SECOND.as_chunks::<4>().0)
        {
            let apart = count4(core::array::from_fn(|at| (upper ^ masks[at]) & present));
            for (score, apart) in scores.iter_mut().zip(apart) {
                *score = apart.min(n - apart) as f32;
            }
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
///
/// A list of one is given the best choice without its parts: see
/// [`rank_listed`] for them.
pub(crate) fn rank(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    out: &mut [Candidate],
) -> usize {
    let [first] = out else {
        return rank_listed(stats, opaque, weights, tuning, out);
    };
    let mut best = Best::NONE;
    rank_into(stats, opaque, weights, tuning, &mut best);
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
pub(crate) fn rank_listed(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    out: &mut [Candidate],
) -> usize {
    let mut list = List { out, count: 0 };
    rank_into(stats, opaque, weights, tuning, &mut list);
    list.count
}

/// [`rank`] into `sink`.
fn rank_into(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    sink: &mut impl Sink,
) {
    let model = Model {
        tuning,
        weight: weights.map(|weight| weight as f32),
        unit: *weights == [1; 4],
    };
    let list = sink;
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
    // The block's scatter matrix, made once for the planes of all its
    // pixels.
    let scatter = scatter(whole);
    let whole_outline = model.outline_in(&scatter, whole_channels);

    let mut settled = false;
    if has(6) {
        let kind = if held { M6_HELD } else { M6 };
        let span = model.ranges(stats, u16::MAX, whole_channels);
        let reading = model.read_in(n, whole_channels, &whole_outline, span);
        let (predicted, part) = model.cost_in(kind, &reading);
        settled = predicted < tuning.settle;
        list.offer(choice(6, 0, 0, false), predicted, || [part, none, none]);
    }

    if (has(5) || has(4)) && (!tuning.correlation || moves_apart(whole, opaque)) {
        let modes = [has(5), has(4)];
        if n == 0 || model.spans() || weights.contains(&0) {
            let whole = (whole_channels, &whole_outline);
            rotations(stats, &model, held, weights, whole, modes, list);
        } else {
            let (whole, list) = (&whole_outline, &mut *list);
            match (held, model.unit) {
                (false, false) => lean::<false, false>(&model, n, &scatter, whole, modes, list),
                (false, true) => lean::<false, true>(&model, n, &scatter, whole, modes, list),
                (true, false) => lean::<true, false>(&model, n, &scatter, whole, modes, list),
                (true, true) => lean::<true, true>(&model, n, &scatter, whole, modes, list),
            }
        }
    }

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
    let (channels, count) = counted(channels, weights);
    let channels = &channels[..count];
    let outline = if channels == whole_channels {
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
            partition_alone(stats, &model, channels, modes, partition, list);
        }
        // The partitions chosen in order, a lane for each subset: the
        // outlines of as many as the lanes hold found together.
        let mut rest = if alone { 0 } else { chosen };
        while rest != 0 {
            let mut batch = [0usize; LANES / 2];
            let mut moments = [Moments::default(); LANES];
            let mut count = 0;
            while rest != 0 && count < LANES / 2 {
                let partition = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                let second = stats.subset(SECOND[partition]);
                moments[2 * count] = whole.less(&second);
                moments[2 * count + 1] = second;
                batch[count] = partition;
                count += 1;
            }
            // A partition alone is outlined a subset at a time: the same
            // outlines, without the lanes of nothing.
            let outlines = if count == 1 {
                let mut outlines = [Principal::default(); LANES];
                outlines[0] = model.outline(&moments[0], channels);
                outlines[1] = model.outline(&moments[1], channels);
                outlines
            } else {
                model.outlines(&moments, channels)
            };
            for (at, &partition) in batch[..count].iter().enumerate() {
                let mask = SECOND[partition];
                let (first, second) = (&moments[2 * at], &moments[2 * at + 1]);
                let outlines = [outlines[2 * at], outlines[2 * at + 1]];
                let spans = [
                    model.apart(stats, !mask, channels, &outlines[0]),
                    model.apart(stats, mask, channels, &outlines[1]),
                ];
                let readings = [
                    model.read(first.n, channels, &outlines[0], spans[0]),
                    model.read(second.n, channels, &outlines[1], spans[1]),
                ];
                for &(mode, kind) in modes {
                    if !has(mode) {
                        continue;
                    }
                    let (a, one) = model.cost_of(kind, &readings[0]);
                    let (b, two) = model.cost_of(kind, &readings[1]);
                    list.offer(choice(mode, partition as u8, 0, false), a + b, || {
                        [one, two, none]
                    });
                }
            }
        }
    }
    // Partitions into three only where nothing listed yet is predicted
    // under the setting: they are for the blocks two subsets do not code.
    let best = list.least();
    if three && gate(500.0) && best >= tuning.settle_three {
        // Every partition, or one a mode by splitting twice: mode 0's of
        // the first sixteen and mode 2's of all.
        let (zero, every) = if tuning.split {
            match split(stats, channels, &model, &outline) {
                Some((zero, two)) => ((1u64 << zero) & 0xFFFF, 1u64 << two),
                None => (0, 0),
            }
        } else {
            (0xFFFF, u64::MAX)
        };
        for (partition, masks) in THIRD.iter().enumerate() {
            let wanted = [
                has(0) && zero >> partition & 1 != 0,
                has(2) && every >> partition & 1 != 0,
            ];
            if wanted == [false, false] {
                continue;
            }
            let [second, third] = masks.map(|mask| stats.subset(mask));
            let first = whole.less(&second).less(&third);
            let subsets = [first, second, third];
            let masks = [!(masks[0] | masks[1]), masks[0], masks[1]];
            let outlines = subsets.map(|moments| model.outline(&moments, channels));
            let readings: [Reading; 3] = core::array::from_fn(|at| {
                let span = model.apart(stats, masks[at], channels, &outlines[at]);
                model.read(subsets[at].n, channels, &outlines[at], span)
            });
            for ((mode, kind), wanted) in [(0, M0), (2, M2)].into_iter().zip(wanted) {
                if !wanted {
                    continue;
                }
                let mut predicted = 0.0;
                let mut parts = [none; 3];
                for (at, reading) in readings.iter().enumerate() {
                    let (cost, part) = model.cost_of(kind, reading);
                    predicted += cost;
                    parts[at] = part;
                }
                list.offer(choice(mode, partition as u8, 0, false), predicted, || parts);
            }
        }
    }
}

/// Modes 5 and 4 offered to `sink`: mode 5's four rotations, then mode 4's
/// with its index selector clear and then set. `whole` is the block's
/// outline in the channels mode 6 fits, and `modes` says whether modes 5
/// and 4 are predicted.
#[inline(never)]
fn rotations(
    stats: &Stats,
    model: &Model<'_>,
    held: bool,
    weights: &[u32; 4],
    whole: (&[usize], &Principal),
    modes: [bool; 2],
    sink: &mut impl Sink,
) {
    let (whole_channels, whole_outline) = whole;
    let n = stats.whole.n;
    let spans = model.spans();
    // For each rotation, what the model reads of the colour plane and
    // whether it has three channels, and of the lone plane, which costs
    // nothing where it is not fitted: each read once for the kinds of both
    // modes.
    let mut colours = [Reading::default(); 4];
    let mut three = [false; 4];
    let mut lone = [Reading::NONE; 4];
    let mut fitted = [false; 4];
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
        let channels = &channels[..count];
        let outline = if same(channels, whole_channels) {
            *whole_outline
        } else {
            model.outline(&stats.whole, channels)
        };
        let span = if spans {
            model.apart(stats, u16::MAX, channels, &outline)
        } else {
            0.0
        };
        colours[rotation] = model.read(n, channels, &outline, span);
        three[rotation] = count == 3;
        let alone = source[3];
        if !(held && alone == 3) && weights[alone] != 0 {
            let outline = model.outline(&stats.whole, &[alone]);
            let span = if spans {
                model.ranges(stats, u16::MAX, &[alone])
            } else {
                0.0
            };
            lone[rotation] = model.read(n, &[alone], &outline, span);
            fitted[rotation] = true;
        }
    }
    let none = Part::default();
    let families = [
        (modes[0], 5, false, M5_COLOR, M5_LONE),
        // The selector gives the colours three bits of index and the lone
        // channel two.
        (modes[1], 4, false, M4_COLOR_2, M4_LONE_3),
        (modes[1], 4, true, M4_COLOR_3, M4_LONE_2),
    ];
    for (wanted, mode, selector, colour, alone) in families {
        if !wanted {
            continue;
        }
        for rotation in 0..4 {
            let kind = if three[rotation] {
                colour
            } else {
                pair_of(colour)
            };
            let (a, first) = model.cost_of(kind, &colours[rotation]);
            let (b, second) = model.cost_of(alone, &lone[rotation]);
            let predicted = if fitted[rotation] { a + b } else { a };
            let second = if fitted[rotation] { second } else { none };
            sink.offer(choice(mode, 0, rotation as u8, selector), predicted, || {
                [first, second, none]
            });
        }
    }
}

/// Modes 1 and 3, or mode 7, of the one partition into two `partition`
/// offered to `sink`: `modes` holds whether each is predicted, its number
/// and its kind, in order. `channels` are those the subsets are outlined
/// in.
#[inline(never)]
fn partition_alone(
    stats: &Stats,
    model: &Model<'_>,
    channels: &[usize],
    modes: [(bool, u8, usize); 2],
    partition: usize,
    sink: &mut impl Sink,
) {
    let mask = SECOND[partition];
    let second = stats.subset(mask);
    let first = stats.whole.less(&second);
    let outlines = [
        model.outline(&first, channels),
        model.outline(&second, channels),
    ];
    let spans = [
        model.apart(stats, !mask, channels, &outlines[0]),
        model.apart(stats, mask, channels, &outlines[1]),
    ];
    let readings = [
        model.read_in(first.n, channels, &outlines[0], spans[0]),
        model.read_in(second.n, channels, &outlines[1], spans[1]),
    ];
    let none = Part::default();
    for (wanted, mode, kind) in modes {
        if !wanted {
            continue;
        }
        let (a, one) = model.cost_in(kind, &readings[0]);
        let (b, two) = model.cost_in(kind, &readings[1]);
        sink.offer(choice(mode, partition as u8, 0, false), a + b, || {
            [one, two, none]
        });
    }
}

/// [`rotations`] where every channel has some weight and the model reads
/// its curves: each rotation's planes in channels known here, outlined
/// from the block's scatter matrix `scatter`, and each kind's cost read
/// in place. `n` is the block's count of pixels, which is not 0, and
/// `whole` its outline in the channels mode 6 fits. `HELD` says alpha is
/// held, and `UNIT` that every weight is 1.
#[inline(never)]
fn lean<const HELD: bool, const UNIT: bool>(
    model: &Model<'_>,
    n: u32,
    scatter: &Scatter,
    whole: &Principal,
    modes: [bool; 2],
    sink: &mut impl Sink,
) {
    // The colours of each rotation, and the channel it puts alone. Held
    // alpha is left out of the colours, and is never alone: rotation 0
    // has no lone plane.
    const COLOURS: [&[usize]; 4] = [&[0, 1, 2], &[3, 1, 2], &[0, 3, 2], &[0, 1, 3]];
    const HELD_COLOURS: [&[usize]; 4] = [&[0, 1, 2], &[1, 2], &[0, 2], &[0, 1]];
    const ALONE: [usize; 4] = [3, 0, 1, 2];
    let (tuning, weight) = (model.tuning, &model.weight);
    let nf = n as f32;
    let nn = nf * nf;
    // What `Model::read` makes of a plane: what no line reaches over the
    // pixels' count, the mean weight, and where the curves are read.
    let read = |channels: &[usize], outline: &Principal| -> (f32, f32, Place) {
        let line = (outline.trace - outline.l1) / nf;
        let spread = outline.l1 / nn;
        if UNIT {
            return (line, 1.0, Place::of(spread));
        }
        let mut sum = 0.0;
        for &channel in channels {
            sum += weight[channel];
        }
        let mean = sum / channels.len() as f32;
        (line, mean, Place::of(spread / mean))
    };
    // What `Model::cost_of` makes of it as the kind `kind`.
    let cost = |kind: usize, (line, mean, place): (f32, f32, Place)| -> f32 {
        let curve = &tuning.model[kind];
        let read = curve.read(place);
        let cost = if UNIT { read } else { mean * read };
        curve.line * line + nf * cost
    };
    let colours: [&[usize]; 4] = if HELD { HELD_COLOURS } else { COLOURS };
    // Each plane's outline, from the matrix's entries, the channels known.
    let outline_1 = |c: usize| fixed::<1, UNIT>(model, scatter, [c]);
    let outline_2 = |c: usize, d: usize| fixed::<2, UNIT>(model, scatter, [c, d]);
    let outline_3 = |channels: [usize; 3]| fixed::<3, UNIT>(model, scatter, channels);
    let outlines: [Principal; 8] = if HELD {
        [
            *whole,
            outline_2(1, 2),
            outline_2(0, 2),
            outline_2(0, 1),
            Principal::default(),
            outline_1(0),
            outline_1(1),
            outline_1(2),
        ]
    } else {
        [
            outline_3([0, 1, 2]),
            outline_3([3, 1, 2]),
            outline_3([0, 3, 2]),
            outline_3([0, 1, 3]),
            outline_1(3),
            outline_1(0),
            outline_1(1),
            outline_1(2),
        ]
    };
    let readings: [(f32, f32, Place); 8] = core::array::from_fn(|plane| {
        if plane < 4 {
            read(colours[plane], &outlines[plane])
        } else {
            read(&[ALONE[plane - 4]], &outlines[plane])
        }
    });
    let part = |kind: usize, plane: usize, channels: &[usize]| {
        let mut sum = 0.0;
        for &channel in channels {
            sum += weight[channel];
        }
        Part {
            kind: kind as u8,
            n: n as u8,
            trace: outlines[plane].trace,
            l1: outlines[plane].l1,
            span: 0.0,
            weight: sum,
        }
    };
    let none = Part::default();
    let families = [
        (modes[0], 5, false, M5_COLOR, M5_LONE),
        // The selector gives the colours three bits of index and the lone
        // channel two.
        (modes[1], 4, false, M4_COLOR_2, M4_LONE_3),
        (modes[1], 4, true, M4_COLOR_3, M4_LONE_2),
    ];
    for (wanted, mode, selector, colour, alone) in families {
        if !wanted {
            continue;
        }
        for rotation in 0..4 {
            let kind = if HELD && rotation != 0 {
                pair_of(colour)
            } else {
                colour
            };
            let a = cost(kind, readings[rotation]);
            let fitted = !HELD || rotation != 0;
            let predicted = if fitted {
                a + cost(alone, readings[4 + rotation])
            } else {
                a
            };
            sink.offer(choice(mode, 0, rotation as u8, selector), predicted, || {
                let first = part(kind, rotation, colours[rotation]);
                let second = if fitted {
                    part(alone, 4 + rotation, &[ALONE[rotation]])
                } else {
                    none
                };
                [first, second, none]
            });
        }
    }
}

/// Modes 5 and 4 for the block `stats` is of, each with its parts, the
/// general way and then the way taken where every channel has some weight
/// and the curves are read: for the tests to hold the two alike. The
/// second is empty where its way is not taken.
#[cfg(test)]
pub(crate) fn rotations_both(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> [std::vec::Vec<Candidate>; 2] {
    let model = Model {
        tuning,
        weight: weights.map(|weight| weight as f32),
        unit: *weights == [1; 4],
    };
    let held = opaque && weights[3] != 0;
    let (whole_channels, whole_count) = if held {
        counted(&[0, 1, 2], weights)
    } else {
        counted(&[0, 1, 2, 3], weights)
    };
    let whole_channels = &whole_channels[..whole_count];
    let scatter = scatter(&stats.whole);
    let whole_outline = model.outline_in(&scatter, whole_channels);
    let n = stats.whole.n;
    let modes = [tuning.modes >> 5 & 1 != 0, tuning.modes >> 4 & 1 != 0];
    let mut lists = [[Candidate::NONE; 12]; 2];
    let mut counts = [0; 2];
    let mut list = List {
        out: &mut lists[0],
        count: 0,
    };
    let whole = (whole_channels, &whole_outline);
    rotations(stats, &model, held, weights, whole, modes, &mut list);
    counts[0] = list.count;
    if !(n == 0 || model.spans() || weights.contains(&0)) {
        let mut list = List {
            out: &mut lists[1],
            count: 0,
        };
        let whole = &whole_outline;
        match (held, model.unit) {
            (false, false) => lean::<false, false>(&model, n, &scatter, whole, modes, &mut list),
            (false, true) => lean::<false, true>(&model, n, &scatter, whole, modes, &mut list),
            (true, false) => lean::<true, false>(&model, n, &scatter, whole, modes, &mut list),
            (true, true) => lean::<true, true>(&model, n, &scatter, whole, modes, &mut list),
        }
        counts[1] = list.count;
    }
    [0, 1].map(|at| lists[at][..counts[at]].to_vec())
}

/// [`Model::outline_in`] of `N` channels known where it is called, made
/// in that place. `UNIT` says every weight is 1.
#[inline(always)]
fn fixed<const N: usize, const UNIT: bool>(
    model: &Model<'_>,
    scatter: &Scatter,
    channels: [usize; N],
) -> Principal {
    let entry = |c: usize, d: usize| scatter[PAIR[c][d]];
    if N <= 2 && model.tuning.closed {
        closed_of(entry, &channels, &model.weight)
    } else {
        principal_of::<N, UNIT>(entry, &channels, &model.weight, model.tuning.model_turns)
    }
}

/// Whether two lists of channels are the same.
#[inline(always)]
fn same(a: &[usize], b: &[usize]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a == b)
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
