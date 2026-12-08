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

use crate::choice::Choice;
use crate::tables::PARTITIONS3;

use super::Tuning;
use super::model::{
    Curve, KNOTS, LANES, Laid, Place, Principal, Scatter, at_most, pick, principal, principal_in,
    principal_of, principal_turned, principals, root_above, scatter, something, step,
};
use super::stats::{Moments, PAIR, SECOND, Seconds, Stats};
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

/// The curves [`Tuning::DEFAULT`] reads, found by `examples/regret.rs` (its
/// `lists`) from [`FITTED`]: as `calibrate` searches, each curve as a
/// whole, its line's factor and each of its costs multiplied or divided by
/// a factor that narrowed from 1.5 to 1.03, a change kept where it lowered
/// a rough cost of fitting what `Default`'s rules list, with a penalty on
/// any texture whose colour or alpha PSNR fell further than a tolerance
/// under `Default`'s with [`FITTED`] and four choices checked. Searched
/// over every block of the forty textures of a viewer's cache, first with
/// a tolerance of 0.005 dB and then of 0.015, with three choices checked
/// for an opaque block and four for one with alpha, and `Default`'s margin
/// and narrowing searched beside them. Two textures stayed past it, by
/// 0.023 and 0.030 dB, and none sets a figure. Mode 6's curves are
/// [`FITTED`]'s, so a block settles where it did. [`Tuning::FAST`] reads
/// [`FITTED`].
///
/// [`Tuning::DEFAULT`]: super::Tuning::DEFAULT
/// [`Tuning::FAST`]: super::Tuning::FAST
#[expect(
    clippy::unreadable_literal,
    reason = "the shortest digits that make each float, as the search wrote them"
)]
pub(crate) const LISTED: [Curve; KINDS] = [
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
        line: 1.1124,
        cost: [
            79.75809, 260.99173, 95.64964, 85.66264, 15.894797, 3.6533635, 2.5853102, 1.6236128,
            2.4508896, 3.0163531, 3.5330374, 4.8882766, 8.189468, 14.135008, 23.966541, 38.221058,
            64.26108, 108.64441, 165.64343,
        ],
    },
    // Mode 3.
    Curve {
        line: 1.1124,
        cost: [
            0.015159182,
            0.32438403,
            2.6628616,
            2.096993,
            2.971944,
            2.1639786,
            1.6151191,
            1.6888895,
            2.2107134,
            3.0128684,
            4.87683,
            13.087426,
            42.436005,
            53.427612,
            96.551254,
            250.77168,
            462.38016,
            275.57056,
            2604.4854,
        ],
    },
    // Mode 7.
    Curve {
        line: 2.25,
        cost: [
            278.93817, 261.89426, 309.88818, 8.500066, 12.404066, 91.34693, 107.788864, 31.565184,
            47.656494, 47.324345, 68.598564, 35.641525, 233.9008, 99.21351, 201.56844, 168.42293,
            237.54143, 705.1412, 1093.1832,
        ],
    },
    // Mode 5, colours.
    Curve {
        line: 2.1726563,
        cost: [
            0.02838195, 0.435341, 0.42789602, 0.33200875, 0.73756623, 0.78440726, 17.066822,
            10.742479, 6.8047376, 10.102812, 15.225765, 11.289155, 32.71798, 121.50702, 87.32091,
            33.369415, 211.91191, 613.4297, 752.0762,
        ],
    },
    // Mode 5, two colours.
    Curve {
        line: 1.2960002,
        cost: [
            0.002012112,
            0.012235515,
            0.17475837,
            0.21282995,
            0.38236612,
            1.242501,
            1.114202,
            1.0682329,
            2.5760748,
            4.479595,
            8.246692,
            25.757532,
            19.700418,
            31.929207,
            50.647854,
            106.83325,
            53.86715,
            163.54103,
            539.5238,
        ],
    },
    // Mode 5, lone channel.
    Curve {
        line: 1.0,
        cost: [
            0.08930207,
            0.054997075,
            0.010478027,
            0.0057466654,
            0.21895367,
            1.0838126,
            0.8843092,
            0.12065975,
            0.488102,
            2.1026099,
            0.8385175,
            15.987461,
            27.315956,
            27.825445,
            109.66576,
            249.95578,
            158.90308,
            411.37454,
            57.244743,
        ],
    },
    // Mode 4, colours, two-bit indices.
    Curve {
        line: 3.3957477,
        cost: [
            9.812366, 185.41884, 56.591034, 91.902756, 71.730705, 276.2966, 58.839622, 20.395823,
            39.303528, 44.530106, 44.77618, 10.567367, 54.91141, 94.233025, 181.42667, 35.466404,
            391.223, 433.79776, 2155.7166,
        ],
    },
    // Mode 4, colours, three-bit indices.
    Curve {
        line: 2.802608,
        cost: [
            6.2651744, 11.279865, 19.36815, 0.4198417, 0.3974971, 1.2181147, 1.6319005, 2.1252098,
            0.6852481, 2.6731248, 0.89590096, 1.659735, 36.344143, 72.249985, 89.58323, 60.338253,
            142.07462, 204.38318, 213.3609,
        ],
    },
    // Mode 4, two colours, two-bit indices.
    Curve {
        line: 1.5,
        cost: [
            7.9760675, 5.1081915, 2.993007, 1.0758766, 1.5577166, 1.7758924, 2.1667202, 2.0153666,
            4.051948, 4.948428, 8.51206, 12.07802, 23.975103, 38.211445, 86.760345, 95.992355,
            142.78687, 81.041916, 182.45538,
        ],
    },
    // Mode 4, two colours, three-bit indices.
    Curve {
        line: 1.08,
        cost: [
            5.01214, 5.0138407, 6.318138, 0.43947446, 0.7117655, 1.593811, 1.443914, 1.3033545,
            1.2649686, 1.8442492, 3.3271127, 3.834786, 7.0792785, 13.532944, 25.574553, 33.823128,
            54.578026, 36.95626, 83.52979,
        ],
    },
    // Mode 4, lone channel, three-bit indices.
    Curve {
        line: 1.0,
        cost: [
            0.29663503,
            0.3380481,
            0.07299899,
            0.011483858,
            0.032123838,
            0.16357177,
            0.010757805,
            0.0033430196,
            0.544533,
            0.33674106,
            0.52045596,
            1.770786,
            4.7225785,
            2.6141186,
            21.773027,
            24.49522,
            43.805855,
            76.44494,
            167.39665,
        ],
    },
    // Mode 4, lone channel, two-bit indices.
    Curve {
        line: 1.0,
        cost: [
            23.391281, 0.2465296, 0.07562301, 0.41640648, 0.3275864, 0.79437566, 1.2044173,
            2.1172867, 1.8427588, 4.3356647, 7.7786384, 13.074397, 27.180208, 42.58266, 74.23169,
            249.24872, 329.49432, 819.06903, 380.62802,
        ],
    },
    // Mode 0, which no effort predicts yet.
    Curve {
        line: 0.97087383,
        cost: [
            231.65947, 15891.23, 934.65356, 111.13135, 698.66174, 225.12866, 120.96157, 103.28048,
            44.129414, 37.168102, 29.73503, 33.412334, 40.052925, 41.537086, 47.77773, 54.665432,
            61.47522, 121.17074, 124.4321,
        ],
    },
    // Mode 2, the same.
    Curve {
        line: 1.0485438,
        cost: [
            3355.4421, 87.86253, 70.57178, 231.8106, 95.48695, 92.423935, 204.4487, 95.269104,
            39.811005, 33.13962, 14.8661785, 24.261576, 42.189697, 33.701374, 61.036343, 184.06279,
            335.79968, 158.68234, 209.38753,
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
    /// The tuning's curves laid out for the lean ways.
    families: &'a Families,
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

    /// How far the spread of the plane of `moments` in `channels` can
    /// reach, whatever its outline: what [`Model::least`] reads.
    ///
    /// The largest eigenvalue of a matrix of `k` rows whose trace is `t`
    /// and the sum of whose squared entries is `f` is at most
    /// `(t + sqrt((k - 1) (k f - t^2))) / k`, which it is where the other
    /// eigenvalues are all alike. The matrix is the scatter matrix with each
    /// entry by the roots of its two channels' weights, as the outline's
    /// is. The numbers are taken a little wide for their rounding.
    #[inline(always)]
    fn reach(&self, moments: &Moments, channels: &[usize]) -> Reach {
        let k = channels.len();
        if moments.n == 0 || k == 0 {
            return Reach::NONE;
        }
        let (mut trace, mut squares, mut sum) = (0.0f32, 0.0f32, 0.0f32);
        for (at, &c) in channels.iter().enumerate() {
            let w = self.weight[c];
            sum += w;
            let entry = w * moments.scatter(c, c) as f32;
            trace += entry;
            squares += entry * entry;
            for &d in &channels[at + 1..] {
                let entry = moments.scatter(c, d) as f32;
                squares += 2.0 * w * self.weight[d] * entry * entry;
            }
        }
        // Products by reciprocals in place of quotients: a bound is taken
        // wide enough for their rounding.
        let (k, over_k) = (k as f32, RECIPROCALS[k]);
        let wide = k * squares;
        let inner = (k - 1.0) * ((wide - trace * trace) + wide * (1.0 / 65_536.0));
        let top = (trace + root_above(inner)) * (over_k * (1.0 + 1.0 / 65_536.0));
        let top = if top < trace { top } else { trace };
        let n = moments.n as f32;
        let (mean, over) = if self.unit {
            (1.0, SQUARED_RECIPROCALS[moments.n as usize & 15])
        } else {
            let mean = sum * over_k;
            (mean, SQUARED_RECIPROCALS[moments.n as usize & 15] / mean)
        };
        let top = top * over;
        Reach {
            scale: n * mean,
            whole: trace * over,
            top,
            place: Place::of(top),
        }
    }

    /// The least error the model can predict as the kind `kind` for a
    /// plane that reaches `reach`, whatever its outline, short of the
    /// rounding of a few operations: see [`Curve::least`]. `floors` are
    /// the kind's curve's.
    #[inline(always)]
    fn least(&self, kind: usize, floors: &[f32; KNOTS], reach: &Reach) -> f32 {
        let curve = &self.tuning.model[kind];
        reach.scale * curve.least(floors, reach.whole, reach.top, reach.place)
    }
}

/// For each partition into two, a lane each, the least error the model can
/// predict for it in any of `kinds`, whatever its subsets' outlines, and
/// held under by [`MARGIN`]: what [`Model::least`] gives its two subsets,
/// summed, found for every partition at once from the second subsets'
/// moments `seconds` and the block's `whole`. The planes are the block's
/// first `N` channels, each of some weight, and `UNIT` says each weight is
/// 1. The model reads its curves.
fn leasts<const N: usize, const UNIT: bool>(
    seconds: &Seconds<N>,
    whole: &Moments,
    model: &Model<'_>,
    kinds: &[usize],
) -> [f32; 64] {
    let mut reaches = [Reaches::NONE; 2];
    let [first, second] = &mut reaches;
    reach_lanes::<N, UNIT, true>(seconds, whole, model, first);
    reach_lanes::<N, UNIT, false>(seconds, whole, model, second);
    // The kinds' curves as one, which is under each of them: at each
    // entry the least of their costs, and the least of their lines' factors.
    // Straight between entries, it is under each curve between them too.
    let mut curve = model.tuning.model[kinds[0]];
    for &kind in &kinds[1..] {
        let other = &model.tuning.model[kind];
        curve.line = if other.line < curve.line {
            other.line
        } else {
            curve.line
        };
        for (cost, &other) in curve.cost.iter_mut().zip(&other.cost) {
            *cost = if other < *cost { other } else { *cost };
        }
    }
    // Its entries as the bound reads them: the cost at the entry, the step
    // to the next and the floor, padded to 32 rows.
    let mut rows = [[0f32; 3]; 32];
    let floors = curve.floors();
    let line = curve.line;
    for (knot, row) in rows[..KNOTS - 1].iter_mut().enumerate() {
        *row = [
            curve.cost[knot],
            curve.cost[knot + 1] - curve.cost[knot],
            floors[knot],
        ];
    }
    // Four lanes at a time: each lane's row looked up alone, and the rest
    // made in the four lanes together.
    let mut out = [0f32; 64];
    for (chunk, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let mut gathered = [[[0f32; 4]; 3]; 2];
        for (reach, gathered) in reaches.iter().zip(&mut gathered) {
            for j in 0..4 {
                let row = rows[reach.knot[4 * chunk + j] as usize & 31];
                for (gathered, value) in gathered.iter_mut().zip(row) {
                    gathered[j] = value;
                }
            }
        }
        let mut least = [0f32; 4];
        for (reach, [at, step, floor]) in reaches.iter().zip(&gathered) {
            for j in 0..4 {
                let lane = 4 * chunk + j;
                let (whole, top) = (reach.whole[lane], reach.top[lane]);
                let at_top = line * (whole - top) + (at[j] + reach.along[lane] * step[j]);
                let below = line * whole + floor[j];
                least[j] += reach.scale[lane] * if below < at_top { below } else { at_top };
            }
        }
        for (out, least) in out.iter_mut().zip(least) {
            *out = least * MARGIN;
        }
    }
    out
}

/// What [`Model::reach`] finds of a subset of each partition into two, a
/// lane a partition: see [`Reach`]. Where the spread is past the last
/// entry, it is read at the end of the one before, which is the last
/// entry's cost short of a rounding.
struct Reaches {
    scale: [f32; 64],
    whole: [f32; 64],
    top: [f32; 64],
    along: [f32; 64],
    knot: [u32; 64],
}

impl Reaches {
    /// To be filled.
    const NONE: Self = Self {
        scale: [0.0; 64],
        whole: [0.0; 64],
        top: [0.0; 64],
        along: [0.0; 64],
        knot: [0; 64],
    };
}

/// [`Model::reach`] of the first subset of each partition into two in the
/// block's first `N` channels where `FIRST`, and of the second otherwise:
/// the same numbers, short of their rounding, with the second subsets'
/// moments `seconds` and the block's `whole`. `UNIT` says every weight is
/// 1.
#[inline(always)]
fn reach_lanes<const N: usize, const UNIT: bool, const FIRST: bool>(
    seconds: &Seconds<N>,
    whole: &Moments,
    model: &Model<'_>,
    reaches: &mut Reaches,
) {
    let w: [f32; N] = core::array::from_fn(|c| model.weight[c]);
    let mut sum = 0.0;
    for &w in &w {
        sum += w;
    }
    let mean = if UNIT { 1.0 } else { sum * RECIPROCALS[N] };
    let over_mean = if UNIT { 1.0 } else { 1.0 / mean };
    let k = N as f32;
    // The block's own sums, in the order of the seconds' columns.
    let whole_n = whole.n as i32;
    let whole_sums: [i32; N] = core::array::from_fn(|c| whole.sum[c] as i32);
    let mut whole_products = [0i32; 10];
    let mut pair = 0;
    for c in 0..N {
        for d in c..N {
            whole_products[pair] = whole.products[PAIR[c][d]] as i32;
            pair += 1;
        }
    }
    let of = |whole: i32, second: i32| (if FIRST { whole - second } else { second }) as f32;
    let mut traces = [0f32; 64];
    let mut squares = [0f32; 64];
    for lane in 0..64 {
        let n = of(whole_n, seconds.n[lane]);
        let s: [f32; N] = core::array::from_fn(|c| of(whole_sums[c], seconds.sums[c][lane]));
        let (mut trace, mut square) = (0.0f32, 0.0f32);
        let mut pair = 0;
        for c in 0..N {
            for d in c..N {
                let product = of(whole_products[pair], seconds.products[pair][lane]);
                let entry = n * product - s[c] * s[d];
                if c == d {
                    let entry = if UNIT { entry } else { w[c] * entry };
                    trace += entry;
                    square += entry * entry;
                } else {
                    let twice = if UNIT { 2.0 } else { 2.0 * w[c] * w[d] };
                    square += twice * (entry * entry);
                }
                pair += 1;
            }
        }
        traces[lane] = trace;
        squares[lane] = square;
    }
    for lane in 0..64 {
        let (trace, n) = (traces[lane], of(whole_n, seconds.n[lane]));
        let wide = k * squares[lane];
        let inner = (k - 1.0) * ((wide - trace * trace) + wide * (1.0 / 65_536.0));
        let top = (trace + root_above(inner)) * (RECIPROCALS[N] * (1.0 + 1.0 / 65_536.0));
        let top = if top < trace { top } else { trace };
        let over = if n > 0.0 { over_mean / (n * n) } else { 0.0 };
        reaches.whole[lane] = trace * over;
        reaches.top[lane] = top * over;
        reaches.scale[lane] = n * mean;
    }
    // Where `Place::of` reads the curves at the most: the exponent says
    // between which two entries, under the second at 0 or less, and the
    // fraction how far along.
    let Reaches {
        top, knot, along, ..
    } = reaches;
    for ((&top, knot), along) in top.iter().zip(knot.iter_mut()).zip(along.iter_mut()) {
        let bits = top.to_bits();
        let at = (bits >> 23) as i32 - (127 - 3) + 1;
        let fraction = f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000) - 1.0;
        let last = KNOTS as i32 - 2;
        let inside = if at > last { 1.0 } else { fraction };
        *along = if at <= 0 { top * 8.0 } else { inside };
        *knot = at.clamp(0, last) as u32;
    }
}

/// The reciprocal of each count of channels to four.
const RECIPROCALS: [f32; 5] = [0.0, 1.0, 0.5, 1.0 / 3.0, 0.25];

/// For each count of pixels to sixteen, the reciprocal of its square, at
/// the count's place less sixteen: 16 at 0.
const SQUARED_RECIPROCALS: [f32; 16] = {
    let mut table = [0.0; 16];
    let mut n = 1;
    while n <= 16 {
        table[n & 15] = 1.0 / (n * n) as f32;
        n += 1;
    }
    table
};

/// How far a plane's spread can reach, whatever its outline: what the
/// least error the model can predict for it is read from.
#[derive(Clone, Copy, Debug)]
struct Reach {
    /// The pixels' count times the mean weight of the channels.
    scale: f32,
    /// The trace over the pixels' squared count and the mean weight: the
    /// spread where every pixel lies on the line.
    whole: f32,
    /// The most the spread can be, at most `whole`.
    top: f32,
    /// Where the curves are read at `top`.
    place: Place,
}

impl Reach {
    /// A plane of no pixel or no channel, which costs nothing.
    const NONE: Self = Self {
        scale: 0.0,
        whole: 0.0,
        top: 0.0,
        place: Place::NOWHERE,
    };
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
    // The darkest pixel of the half by the sum of the channels, the first
    // of the least alike, and the brightest, the last of the greatest: one
    // least and one greatest of whole numbers with each pixel's number in
    // their low bits, a lane a pixel.
    let mut bright = [0u32; 16];
    for &channel in channels {
        for (bright, &x) in bright.iter_mut().zip(&stats.x[channel]) {
            *bright += u32::from(x);
        }
    }
    let (mut least, mut most) = (u32::MAX, 0);
    for (pixel, &bright) in bright.iter().enumerate() {
        let key = bright << 4 | pixel as u32;
        let inside = half >> pixel & 1 != 0;
        least = least.min(if inside { key } else { u32::MAX });
        most = most.max(if inside { key } else { 0 });
    }
    let (dark, light) = ((least & 15) as usize, (most & 15) as usize);
    if dark == light {
        return None;
    }
    // Each pixel's squared distance to the two, each channel's by its
    // weight, summed in the channels' order: a lane a pixel.
    let (mut to_light, mut to_dark) = ([0f32; 16], [0f32; 16]);
    for &channel in channels {
        let x = &stats.x[channel];
        let (l, d) = (f32::from(x[light]), f32::from(x[dark]));
        let w = model.weight[channel];
        for (pixel, &x) in x.iter().enumerate() {
            let x = f32::from(x);
            let (a, b) = (x - l, x - d);
            to_light[pixel] += w * a * a;
            to_dark[pixel] += w * b * b;
        }
    }
    let mut near_light = 0u16;
    for (pixel, (to_light, to_dark)) in to_light.iter().zip(&to_dark).enumerate() {
        near_light |= u16::from(to_light <= to_dark) << pixel;
    }
    near_light &= half;
    let parts = [present & !half, half & !near_light, near_light];
    Some(matched(parts, present))
}

/// The partitions into three that best match `parts`, three masks of the
/// pixels of `present`: of the first sixteen, and of all. A partition is
/// scored by how many pixels it puts with the same others, under the best
/// of the six ways to match its subsets to the parts, and of two alike the
/// lower is taken.
pub(crate) fn matched(parts: [u16; 3], present: u16) -> (u8, u8) {
    let rows = parts.map(ones);
    // Each partition's score over the count of those after it, as one key:
    // the greatest key is of the first partition of the best score. A lane
    // a partition, in numbers of sixteen bits.
    let mut keys = [0i16; 64];
    for (partition, key) in keys.iter_mut().enumerate() {
        // How many pixels of each part each subset holds: six counts, and
        // the other three by what is left of a part's or a subset's own
        // count, every part lying within the pixels the image has.
        let one = THIRD_LANES[0][partition] & present;
        let two = THIRD_LANES[1][partition] & present;
        let (c01, c02) = (ones(parts[0] & one), ones(parts[0] & two));
        let (c11, c12) = (ones(parts[1] & one), ones(parts[1] & two));
        let c00 = rows[0] - c01 - c02;
        let c10 = rows[1] - c11 - c12;
        let c21 = ones(one) - c01 - c11;
        let c22 = ones(two) - c02 - c12;
        let c20 = rows[2] - c21 - c22;
        // The best of the six ways to match parts to subsets.
        let score = (c00 + c11 + c22)
            .max(c00 + c12 + c21)
            .max(c01 + c10 + c22)
            .max(c01 + c12 + c20)
            .max(c02 + c10 + c21)
            .max(c02 + c11 + c20);
        *key = score << 6 | (63 - partition as i16);
    }
    let first = |keys: &[i16]| 63 - (keys.iter().fold(0, |most, &key| most.max(key)) & 63) as u8;
    (first(&keys[..16]), first(&keys))
}

/// The count of set bits of `x`, as a number of sixteen bits: by pairs,
/// fours, eights and the two halves, the same steps in every lane of a
/// vector.
#[inline(always)]
fn ones(x: u16) -> i16 {
    let x = x - ((x >> 1) & 0x5555);
    let x = (x & 0x3333) + ((x >> 2) & 0x3333);
    let x = (x + (x >> 4)) & 0x0F0F;
    ((x + (x >> 8)) & 0x001F) as i16
}

/// [`THIRD`] a lane a partition: the second subsets' masks, then the
/// third's.
static THIRD_LANES: [[u16; 64]; 2] = {
    let mut lanes = [[0; 64]; 2];
    let mut partition = 0;
    while partition < 64 {
        lanes[0][partition] = THIRD[partition][0];
        lanes[1][partition] = THIRD[partition][1];
        partition += 1;
    }
    lanes
};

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
    // Selects, not branches, which way a plane goes being its own: what a
    // plane of no trace would have, the outline of nothing, is taken at the
    // end.
    match *channels {
        [c] => {
            let trace = weight[c] * entry(c, c);
            let some = something(trace);
            Principal {
                trace: pick(some, trace, 0.0),
                l1: pick(some, trace, 0.0),
                axis: [pick(some, 1.0, 0.0), 0.0, 0.0, 0.0],
            }
        }
        [c, d] => {
            let (w0, w1) = (weight[c], weight[d]);
            let (s00, s01, s11) = (entry(c, c), entry(c, d), entry(d, d));
            let (a, e) = (w0 * s00, w1 * s11);
            let trace = a + e;
            let some = something(trace);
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
            #[expect(
                clippy::needless_bitwise_bool,
                reason = "both tests are made, so that neither is a branch"
            )]
            let alone = (x == 0.0) & (y <= 0.0);
            let axis = [pick(alone, 1.0, x), pick(alone, 0.0, y)];
            Principal {
                trace: pick(some, trace, 0.0),
                l1: pick(some, l1, 0.0),
                axis: [pick(some, axis[0], 0.0), pick(some, axis[1], 0.0), 0.0, 0.0],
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

/// The model's curves for the planes the lean ways cost as several kinds
/// at once, each group laid out entry by entry ([`Laid`]): made once an
/// encode from the tuning's, for each block to read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Families {
    /// The colours of three channels in modes 5, 4 with two-bit indices and
    /// 4 with three.
    colour: Laid,
    /// The same with alpha held among them: two channels.
    paired: Laid,
    /// Their lone channels, in the same order: mode 5's, and mode 4's with
    /// three-bit and two-bit indices.
    lone: Laid,
    /// A subset of modes 1, 3 and 7.
    two: Laid,
    /// Mode 6 with alpha held, and fitted.
    six: Laid,
}

impl Families {
    /// The curves of `model`, one for each kind, laid out.
    pub(crate) const fn of(model: &[Curve; KINDS]) -> Self {
        Self {
            colour: Laid::of(model, [M5_COLOR, M4_COLOR_2, M4_COLOR_3, M5_COLOR]),
            paired: Laid::of(model, [M5_PAIR, M4_PAIR_2, M4_PAIR_3, M5_PAIR]),
            lone: Laid::of(model, [M5_LONE, M4_LONE_3, M4_LONE_2, M5_LONE]),
            two: Laid::of(model, [M1, M3, M7, M7]),
            six: Laid::of(model, [M6_HELD, M6, M6_HELD, M6]),
        }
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
    fn key(channels: &[usize]) -> u16 {
        let mut key = 0;
        for (at, &channel) in channels.iter().enumerate() {
            key |= (channel as u16 + 1) << (4 * at);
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
    /// makes of its subset `subset`, the colours where `colours` (or every
    /// channel the mode fits as one), under `tuning`; nothing where none
    /// is kept for it, or the fit's turns are not the model's and one.
    pub(crate) fn of(
        &self,
        tuning: &Tuning,
        choice: Choice,
        subset: usize,
        colours: bool,
        channels: &[usize],
    ) -> Option<[f32; 4]> {
        if u16::from(tuning.fit_turns) != u16::from(tuning.model_turns) + 1 {
            return None;
        }
        let at = match choice.mode().number() {
            6 => Self::WHOLE,
            4 | 5 if colours => Self::ROTATION + usize::from(choice.rotation() & 3),
            1 | 3 | 7 if choice.partition() == self.partition => Self::SUBSET + (subset & 1),
            _ => return None,
        };
        let key = self.keys[at];
        (key != 0 && key == Self::key(channels)).then_some(self.planes[at])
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
    let [first] = out else {
        let count = rank_listed_with(stats, opaque, weights, tuning, families, out, axes);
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
        if tuning.margin > 0.0 {
            let bar = tuning.margin * best;
            let mut within = 1;
            while within < most && out[within].predicted <= bar {
                within += 1;
            }
            most = within;
        }
        return most;
    };
    let mut best = Best::NONE;
    rank_into(stats, opaque, weights, tuning, families, &mut best, axes);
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
    rank_listed_with(stats, opaque, weights, tuning, &families, out, &mut axes)
}

/// [`rank_listed`], reading and keeping what [`rank_with`] reads and keeps.
fn rank_listed_with(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    families: &Families,
    out: &mut [Candidate],
    axes: &mut Axes,
) -> usize {
    let mut list = List { out, count: 0 };
    rank_into(stats, opaque, weights, tuning, families, &mut list, axes);
    list.count
}

/// [`rank`] into `sink`, reading and keeping what [`rank_with`] reads and
/// keeps.
fn rank_into(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
    families: &Families,
    sink: &mut impl Sink,
    axes: &mut Axes,
) {
    let model = Model {
        tuning,
        families,
        weight: weights.map(|weight| weight as f32),
        unit: *weights == [1; 4],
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
    let best = list.least();
    if three && gate(500.0) && best >= tuning.settle_three {
        threes(stats, &model, channels, &outline, list);
    }
}

/// Mode 6, and modes 5 and 4 where `modes` says, offered to `sink` for the
/// block `stats` is of, the general way: any weights, either form. Gives
/// the whole block's outline in the channels mode 6 fits,
/// `whole_channels`, and whether mode 6 is predicted under
/// [`Tuning::settle`]. `held` says alpha is held.
fn whole_general(
    stats: &Stats,
    model: &Model<'_>,
    held: bool,
    weights: &[u32; 4],
    whole_channels: &[usize],
    modes: [bool; 2],
    sink: &mut impl Sink,
) -> (Principal, bool) {
    let tuning = model.tuning;
    let whole = &stats.whole;
    let n = whole.n;
    // The block's scatter matrix, made once for the planes of all its
    // pixels.
    let scatter = scatter(whole);
    let whole_outline = model.outline_in(&scatter, whole_channels);
    let mut settled = false;
    if tuning.modes >> 6 & 1 != 0 {
        let kind = if held { M6_HELD } else { M6 };
        let span = model.ranges(stats, u16::MAX, whole_channels);
        let reading = model.read_in(n, whole_channels, &whole_outline, span);
        let (predicted, part) = model.cost_in(kind, &reading);
        settled = predicted < tuning.settle;
        let none = Part::default();
        sink.offer(choice(6, 0, 0, false), predicted, || [part, none, none]);
    }
    if modes[0] || modes[1] {
        let whole = (whole_channels, &whole_outline);
        rotations(stats, model, held, weights, whole, modes, sink);
    }
    (whole_outline, settled)
}

/// [`whole_general`] where every channel has some weight and the model
/// reads its curves, and the block has some pixel: the whole block's
/// outline and each rotation's planes in channels known here, outlined
/// from the block's scatter matrix, and each kind's cost read in place.
/// `six` says mode 6 is predicted. `HELD` says alpha is held, `UNIT` that
/// every weight is 1, and `FULL` that the image has every pixel of the
/// block, by whose count, 16, and its square a division is a
/// multiplication, to the bit. The axes the fit would find again are kept
/// in `axes`.
#[inline(never)]
fn whole_lean<const HELD: bool, const UNIT: bool, const FULL: bool>(
    model: &Model<'_>,
    whole: &Moments,
    six: bool,
    modes: [bool; 2],
    sink: &mut impl Sink,
    axes: &mut Axes,
) -> (Principal, bool) {
    let n = whole.n;
    let scatter = scatter(whole);
    let channels: &[usize] = if HELD { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let outline = if HELD {
        turned::<3, UNIT>(model, &scatter, [0, 1, 2], Axes::WHOLE, axes)
    } else {
        turned::<4, UNIT>(model, &scatter, [0, 1, 2, 3], Axes::WHOLE, axes)
    };
    if HELD {
        // Rotation 0's colours are the whole block's channels.
        axes.planes[Axes::ROTATION] = axes.planes[Axes::WHOLE];
        axes.keys[Axes::ROTATION] = axes.keys[Axes::WHOLE];
    }
    let mut settled = false;
    if six {
        let kind = if HELD { M6_HELD } else { M6 };
        let reading = read_at::<UNIT, FULL>(model, n, channels, &outline);
        let predicted =
            model.families.six.costs::<UNIT>(n_of::<FULL>(n), reading)[usize::from(!HELD)];
        settled = predicted < model.tuning.settle;
        let none = Part::default();
        sink.offer(choice(6, 0, 0, false), predicted, || {
            [part_of(model, kind, n, &outline, channels), none, none]
        });
    }
    if modes[0] || modes[1] {
        lean::<HELD, UNIT, FULL, _>(model, n, &scatter, &outline, modes, sink, axes);
    }
    (outline, settled)
}

/// The count of pixels `n` as a float, 16 where `FULL` says it is.
#[inline(always)]
fn n_of<const FULL: bool>(n: u32) -> f32 {
    if FULL { 16.0 } else { n as f32 }
}

/// What [`Model::read`] makes of a plane of the block's `n` pixels in
/// `channels`, which are not none, with the outline `outline`: what no
/// line reaches over the pixels' count, the mean weight, and where the
/// curves are read. `UNIT` says every weight is 1, and `FULL` that `n` is
/// 16.
#[inline(always)]
fn read_at<const UNIT: bool, const FULL: bool>(
    model: &Model<'_>,
    n: u32,
    channels: &[usize],
    outline: &Principal,
) -> (f32, f32, Place) {
    let nf = n_of::<FULL>(n);
    let line = (outline.trace - outline.l1) / nf;
    let spread = outline.l1 / (nf * nf);
    if UNIT {
        return (line, 1.0, Place::of(spread));
    }
    let mut sum = 0.0;
    for &channel in channels {
        sum += model.weight[channel];
    }
    let mean = sum / channels.len() as f32;
    (line, mean, Place::of(spread / mean))
}

/// The part a plane of the block's `n` pixels in `channels` with the
/// outline `outline` was read for, as the kind `kind`.
#[inline(always)]
fn part_of(
    model: &Model<'_>,
    kind: usize,
    n: u32,
    outline: &Principal,
    channels: &[usize],
) -> Part {
    let mut sum = 0.0;
    for &channel in channels {
        sum += model.weight[channel];
    }
    Part {
        kind: kind as u8,
        n: n as u8,
        trace: outline.trace,
        l1: outline.l1,
        span: 0.0,
        weight: sum,
    }
}

/// Modes 0 and 2, of three subsets, offered to `sink`: of every partition
/// into three, or one a mode by splitting the block twice
/// ([`Tuning::split`]): mode 0's of the first sixteen and mode 2's of all.
/// `channels` are those the subsets are outlined in, and `outline` the
/// whole block's outline in them.
///
/// As for two subsets ([`Bound`]), a partition whose least in each mode it
/// is offered in is at or over what the list takes no longer is passed
/// over before its subsets are outlined.
#[inline(never)]
fn threes(
    stats: &Stats,
    model: &Model<'_>,
    channels: &[usize],
    outline: &Principal,
    sink: &mut impl Sink,
) {
    let tuning = model.tuning;
    let has = |mode: u8| tuning.modes >> mode & 1 != 0;
    let (zero, every) = if tuning.split {
        match split(stats, channels, model, outline) {
            Some((zero, two)) => ((1u64 << zero) & 0xFFFF, 1u64 << two),
            None => (0, 0),
        }
    } else {
        (0xFFFF, u64::MAX)
    };
    let modes = [(0, M0), (2, M2)];
    let whole = &stats.whole;
    let none = Part::default();
    let mut floors: [Option<[f32; KNOTS]>; 2] = [None; 2];
    let mut rest = (if has(0) { zero } else { 0 }) | (if has(2) { every } else { 0 });
    while rest != 0 {
        let partition = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let masks = THIRD[partition];
        let wanted = [
            has(0) && zero >> partition & 1 != 0,
            has(2) && every >> partition & 1 != 0,
        ];
        let [second, third] = masks.map(|mask| stats.subset(mask));
        let first = whole.less(&second).less(&third);
        let subsets = [first, second, third];
        let bar = sink.bar();
        if !model.spans() && bar < f32::INFINITY {
            let reach = subsets.map(|moments| model.reach(&moments, channels));
            let mut beaten = true;
            for ((&(_, kind), wanted), floors) in modes.iter().zip(wanted).zip(&mut floors) {
                if wanted {
                    let floors = floors.get_or_insert_with(|| tuning.model[kind].floors());
                    let mut least = 0.0;
                    for reach in &reach {
                        least += model.least(kind, floors, reach);
                    }
                    beaten &= least * MARGIN >= bar;
                }
            }
            if beaten {
                continue;
            }
        }
        let masks = [!(masks[0] | masks[1]), masks[0], masks[1]];
        let outlines = subsets.map(|moments| model.outline(&moments, channels));
        let readings: [Reading; 3] = core::array::from_fn(|at| {
            let span = model.apart(stats, masks[at], channels, &outlines[at]);
            model.read(subsets[at].n, channels, &outlines[at], span)
        });
        for ((mode, kind), wanted) in modes.into_iter().zip(wanted) {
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
            sink.offer(choice(mode, partition as u8, 0, false), predicted, || parts);
        }
    }
}

/// The partitions into two of `chosen`, a bit each, offered to `sink` in
/// order in each of `modes` that the tuning predicts, a pair of its number
/// and its kind, in `channels`.
///
/// A lane for each subset: the outlines of as many as the lanes hold are
/// found together, of those that may be taken. Under the curves, a
/// partition whose least cost in every mode is at or over what the list
/// takes no longer is passed over: it would not be taken ([`Bound`]).
#[inline(never)]
fn partitions_of<S: Sink>(
    stats: &Stats,
    model: &Model<'_>,
    channels: &[usize],
    modes: &[(u8, usize)],
    chosen: u64,
    sink: &mut S,
) {
    let mut rest = chosen;
    // Where more than eight partitions are scored in the block's first
    // channels, every one's least is found at once, and the partitions
    // under what the list takes are scored from the same sums.
    if rest.count_ones() > 8 && !model.spans() {
        let unit = model.unit;
        match (channels, unit) {
            ([0, 1, 2], false) => {
                return partitions_at_once::<3, false, S>(stats, model, modes, chosen, sink);
            }
            ([0, 1, 2], true) => {
                return partitions_at_once::<3, true, S>(stats, model, modes, chosen, sink);
            }
            ([0, 1, 2, 3], false) => {
                return partitions_at_once::<4, false, S>(stats, model, modes, chosen, sink);
            }
            ([0, 1, 2, 3], true) => {
                return partitions_at_once::<4, true, S>(stats, model, modes, chosen, sink);
            }
            _ => {}
        }
    }
    let whole = &stats.whole;
    let bound = Bound::new(model, modes, rest.count_ones());
    let mut batch = [0usize; LANES / 2];
    let mut moments = [Moments::default(); LANES];
    let mut count = 0;
    while rest != 0 {
        let partition = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let bar = sink.bar();
        let second = stats.subset(SECOND[partition]);
        let first = whole.less(&second);
        if bound.kinds.is_some()
            && bar < f32::INFINITY
            && bound.least(model, channels, &first, &second) >= bar
        {
            continue;
        }
        moments[2 * count] = first;
        moments[2 * count + 1] = second;
        batch[count] = partition;
        count += 1;
        if count == LANES / 2 {
            partitions(stats, model, channels, modes, &batch, &moments, sink);
            count = 0;
        }
    }
    if count > 0 {
        partitions(
            stats,
            model,
            channels,
            modes,
            &batch[..count],
            &moments,
            sink,
        );
    }
}

/// The kinds of the modes in `modes` (each one's number and kind) that the
/// tuning predicts, one or two, and how many.
fn wanted(model: &Model<'_>, modes: &[(u8, usize)]) -> ([usize; 2], usize) {
    let mut kinds = [0; 2];
    let mut wanted = 0;
    for &(mode, kind) in modes {
        if model.tuning.modes >> mode & 1 != 0 && wanted < 2 {
            kinds[wanted] = kind;
            wanted += 1;
        }
    }
    (kinds, wanted)
}

/// What passes over the partitions into two that could not be taken, a
/// partition at a time: the least error the model can predict for a
/// partition in the modes asked for, whatever its subsets' outlines, which
/// where it is at or over what a list takes no longer says the partition
/// would not be taken. Under the curves only. (Where many partitions are
/// scored, every one's least is found at once: see
/// [`partitions_at_once`].)
struct Bound {
    /// The kinds of the modes asked for, one or two, and each one's
    /// curve's floors; none where the spans form is read or no mode of
    /// two subsets is asked for.
    kinds: Option<([usize; 2], [[f32; KNOTS]; 2], usize)>,
}

impl Bound {
    /// No bound: every partition is scored.
    const NONE: Self = Self { kinds: None };

    /// The bound for `count` partitions, for `modes` (each one's number and
    /// kind, as many as the tuning predicts). None for fewer than two.
    fn new(model: &Model<'_>, modes: &[(u8, usize)], count: u32) -> Self {
        if count < 2 || model.spans() {
            return Self::NONE;
        }
        let (kinds, wanted) = wanted(model, modes);
        if wanted == 0 {
            return Self::NONE;
        }
        let floors = kinds.map(|kind| model.tuning.model[kind].floors());
        Self {
            kinds: Some((kinds, floors, wanted)),
        }
    }

    /// The least error the model can predict for the partition whose
    /// subsets' moments are `first` and `second`, in the modes asked for,
    /// whatever its subsets' outlines, held under by [`MARGIN`]: a subset
    /// at a time. Nothing where there is no bound.
    fn least(
        &self,
        model: &Model<'_>,
        channels: &[usize],
        first: &Moments,
        second: &Moments,
    ) -> f32 {
        let Some((kinds, floors, wanted)) = &self.kinds else {
            return 0.0;
        };
        let reach = [model.reach(first, channels), model.reach(second, channels)];
        let mut least = f32::INFINITY;
        for (&kind, floors) in kinds.iter().zip(floors).take(*wanted) {
            let cost = model.least(kind, floors, &reach[0]) + model.least(kind, floors, &reach[1]);
            least = if cost < least { cost } else { least };
        }
        least * MARGIN
    }
}

/// What a bound of a cost is held under before it is compared, for the
/// rounding of the operations it and the cost are each made of: a part in
/// a thousand, many times more than they can be apart.
const MARGIN: f32 = 1.0 - 1.0 / 1024.0;

/// The partitions into two of `batch`, whose subsets' moments are in
/// `moments`, two a partition, the first subset's first, offered to `sink`
/// in order in each of `modes` that the tuning predicts, a pair of its
/// number and its kind. Their outlines are found together, a lane each.
fn partitions(
    stats: &Stats,
    model: &Model<'_>,
    channels: &[usize],
    modes: &[(u8, usize)],
    batch: &[usize],
    moments: &[Moments; LANES],
    sink: &mut impl Sink,
) {
    // A partition alone is outlined a subset at a time: the same
    // outlines, without the lanes of nothing.
    let outlines = if batch.len() == 1 {
        let mut outlines = [Principal::default(); LANES];
        outlines[0] = model.outline(&moments[0], channels);
        outlines[1] = model.outline(&moments[1], channels);
        outlines
    } else {
        model.outlines(moments, channels)
    };
    let none = Part::default();
    for (at, &partition) in batch.iter().enumerate() {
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
            if model.tuning.modes >> mode & 1 == 0 {
                continue;
            }
            let (a, one) = model.cost_of(kind, &readings[0]);
            let (b, two) = model.cost_of(kind, &readings[1]);
            sink.offer(choice(mode, partition as u8, 0, false), a + b, || {
                [one, two, none]
            });
        }
    }
}

/// [`partitions_of`] where more than eight partitions of `chosen` are
/// scored in the block's first `N` channels under the curves, `UNIT`
/// saying every weight is 1: every partition's least is found at once
/// ([`leasts`]), and those that may be taken are scored from the same sums
/// of their second subsets, four at a time ([`scored`]).
///
/// Where many partitions are under what the list takes, the four least of
/// them are scored first, so that the list takes the best soon and passes
/// over the most. A sink that keeps the order of choices alike keeps the
/// same choices offered so.
#[inline(never)]
fn partitions_at_once<const N: usize, const UNIT: bool, S: Sink>(
    stats: &Stats,
    model: &Model<'_>,
    modes: &[(u8, usize)],
    chosen: u64,
    sink: &mut S,
) {
    let (kinds, wanted) = wanted(model, modes);
    if wanted == 0 {
        return;
    }
    let whole = &stats.whole;
    let seconds = stats.seconds::<N>();
    let leasts = leasts::<N, UNIT>(&seconds, whole, model, &kinds[..wanted]);
    let mut rest = chosen;
    if S::ORDERED {
        let bar = sink.bar();
        let mut under = 0u64;
        for (partition, &least) in leasts.iter().enumerate() {
            under |= u64::from(least < bar) << partition;
        }
        under &= chosen;
        if under.count_ones() > 16 {
            // The four least, each as its bits, which keep the order of
            // numbers not under nothing, its number under them: kept in
            // order by taking the lesser of two at each place.
            let mut least = [u64::MAX; 4];
            let mut all = under;
            while all != 0 {
                let partition = all.trailing_zeros() as usize;
                all &= all - 1;
                let mut key = u64::from(leasts[partition & 63].to_bits()) << 6 | partition as u64;
                for kept in &mut least {
                    let (low, high) = if key < *kept {
                        (key, *kept)
                    } else {
                        (*kept, key)
                    };
                    *kept = low;
                    key = high;
                }
            }
            let batch = least.map(|key| (key & 63) as usize);
            for &partition in &batch {
                rest &= !(1 << partition);
            }
            scored::<N, UNIT>(&seconds, whole, model, modes, &batch, sink);
        }
    }
    let mut batch = [0usize; 4];
    let mut count = 0;
    while rest != 0 {
        let partition = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        // Strictly over: a partition offered first may have taken the last
        // place, and one alike that comes before it would take it back.
        if leasts[partition & 63] > sink.bar() {
            continue;
        }
        batch[count] = partition;
        count += 1;
        if count == batch.len() {
            scored::<N, UNIT>(&seconds, whole, model, modes, &batch, sink);
            count = 0;
        }
    }
    if count > 0 {
        scored::<N, UNIT>(&seconds, whole, model, modes, &batch[..count], sink);
    }
}

/// `w` times `x`, or `x` where every weight is 1 (`UNIT`): the same number.
#[inline(always)]
fn by<const UNIT: bool>(w: f32, x: f32) -> f32 {
    if UNIT { x } else { w * x }
}

/// The partitions into two of `batch`, four at most, offered to `sink` in
/// order in each of `modes` that the tuning predicts, a pair of its number
/// and its kind. Their subsets' moments are the block's `whole` less the
/// second subset's and the second subset's in `seconds`, in the block's
/// first `N` channels, `UNIT` saying every weight is 1.
///
/// The subsets are outlined together, a lane each, by the steps of
/// [`principals`] in the same order, and read as [`Model::read`] and
/// [`Model::cost_of`] read them: the same numbers, to the bit, with each
/// choice between lanes made by selecting.
fn scored<const N: usize, const UNIT: bool>(
    seconds: &Seconds<N>,
    whole: &Moments,
    model: &Model<'_>,
    modes: &[(u8, usize)],
    batch: &[usize],
    sink: &mut impl Sink,
) {
    /// The lanes: the partitions' first subsets, then their second.
    const L: usize = 8;
    /// Where a partition's second subset is, after its first.
    const H: usize = L / 2;
    let w: [f32; N] = core::array::from_fn(|c| model.weight[c]);
    // The second subsets' sums, a lane a partition, looked up a partition
    // at a time; lanes past the batch hold no pixel.
    let mut count = [0i32; H];
    let mut sums = [[0i32; H]; N];
    let mut products = [[0i32; H]; 10];
    for (at, &partition) in batch.iter().take(H).enumerate() {
        let p = partition & 63;
        count[at] = seconds.n[p];
        for (sums, column) in sums.iter_mut().zip(&seconds.sums) {
            sums[at] = column[p];
        }
        for (products, column) in products
            .iter_mut()
            .zip(&seconds.products)
            .take(N * (N + 1) / 2)
        {
            products[at] = column[p];
        }
    }
    // Each subset's count and the entries of its scatter matrix times its
    // count, at their places in `PAIR`: whole numbers under 2^24, made
    // exactly in floats, the first subsets' as the block's less the
    // second's. A partition past the batch has a first subset of every
    // pixel, which no offer reads.
    let mut n = [0f32; L];
    let mut e = [[0f32; L]; 10];
    let (whole_n, whole_sums) = (whole.n as f32, whole.sum.map(|sum| sum as f32));
    let mut s = [[0f32; L]; N];
    for at in 0..H {
        let second = count[at] as f32;
        n[at] = whole_n - second;
        n[H + at] = second;
    }
    for c in 0..N {
        for at in 0..H {
            let second = sums[c][at] as f32;
            s[c][at] = whole_sums[c] - second;
            s[c][H + at] = second;
        }
    }
    let mut pair = 0;
    for c in 0..N {
        for d in c..N {
            let whole_product = whole.products[PAIR[c][d]] as f32;
            let mut product = [0f32; L];
            for at in 0..H {
                let second = products[pair][at] as f32;
                product[at] = whole_product - second;
                product[H + at] = second;
            }
            for lane in 0..L {
                e[PAIR[c][d]][lane] = n[lane] * product[lane] - s[c][lane] * s[d][lane];
            }
            pair += 1;
        }
    }
    let [trace, l1] = outlined::<N, UNIT>(&mut e, &w, model.tuning.model_turns);
    // What the model reads of each subset: what no line reaches over its
    // count, and where the curves are read, at the spread over the mean
    // weight (see `Place::of`): the entry at or under it, never the last,
    // how far toward the next, and whether it is past the last.
    let mut sum = 0.0;
    for &w in &w {
        sum += w;
    }
    let mean = sum / N as f32;
    let mut lines = [0f32; L];
    let mut spreads = [0f32; L];
    for lane in 0..L {
        lines[lane] = (trace[lane] - l1[lane]) / n[lane];
    }
    for lane in 0..L {
        spreads[lane] = l1[lane] / (n[lane] * n[lane]);
    }
    if !UNIT {
        for spread in &mut spreads {
            *spread /= mean;
        }
    }
    let mut knots = [0usize; L];
    let mut along = [0f32; L];
    let mut past = [false; L];
    for (lane, &at) in spreads.iter().enumerate() {
        let small = at < 0.125;
        let bits = at.to_bits();
        let knot = ((bits >> 23) as i32 - (127 - 3) + 1).clamp(0, 31);
        knots[lane] = if small {
            0
        } else {
            knot.min(KNOTS as i32 - 2) as usize
        };
        along[lane] = if small {
            at * 8.0
        } else {
            f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000) - 1.0
        };
        past[lane] = !small && knot >= KNOTS as i32 - 1;
    }
    // Each subset's cost in each kind predicted, as `Model::cost_of` makes
    // it: the curve's entries either side looked up a lane at a time.
    let mut costs = [[0f32; L]; 2];
    let mut wanted = [(0, 0); 2];
    let mut count = 0;
    for &(mode, kind) in modes {
        if model.tuning.modes >> mode & 1 == 0 || count == 2 {
            continue;
        }
        let curve = &model.tuning.model[kind];
        let (mut low, mut high) = ([0f32; L], [0f32; L]);
        for lane in 0..L {
            low[lane] = curve.cost[knots[lane]];
            high[lane] = curve.cost[knots[lane] + 1];
        }
        for lane in 0..L {
            let between = low[lane] + along[lane] * (high[lane] - low[lane]);
            let read = if past[lane] {
                curve.cost[KNOTS - 1]
            } else {
                between
            };
            let cost = if UNIT { read } else { mean * read };
            let cost = curve.line * lines[lane] + n[lane] * cost;
            costs[count][lane] = if n[lane] == 0.0 { 0.0 } else { cost };
        }
        wanted[count] = (mode, kind);
        count += 1;
    }
    let none = Part::default();
    for (at, &partition) in batch.iter().take(L / 2).enumerate() {
        for (&(mode, kind), costs) in wanted.iter().zip(&costs).take(count) {
            let part = |lane: usize| Part {
                kind: kind as u8,
                n: n[lane] as u8,
                trace: trace[lane],
                l1: l1[lane],
                span: 0.0,
                weight: sum,
            };
            let predicted = costs[at] + costs[H + at];
            sink.offer(choice(mode, partition as u8, 0, false), predicted, || {
                [part(at), part(H + at), none]
            });
        }
    }
}

/// The vector of each of eight lanes `v` multiplied by its lane's scaled
/// matrix in `e` (at the places of `PAIR`), the channels by their weights
/// `w`, `UNIT` saying each is 1: a step of the power method of
/// [`outlined`], sums from the first channel.
#[inline(always)]
fn times<const N: usize, const UNIT: bool>(
    e: &[[f32; 8]; 10],
    w: &[f32; N],
    v: &[[f32; 8]; N],
) -> [[f32; 8]; N] {
    let mut out = [[0f32; 8]; N];
    for (i, out) in out.iter_mut().enumerate() {
        for (lane, out) in out.iter_mut().enumerate() {
            let mut total = e[PAIR[i][0]][lane] * by::<UNIT>(w[0], v[0][lane]);
            for k in 1..N {
                total += e[PAIR[i][k]][lane] * by::<UNIT>(w[k], v[k][lane]);
            }
            *out = total;
        }
    }
    out
}

/// The outlines of eight subsets in the block's first `N` channels whose
/// scatter matrices times their counts are `e`, a lane each, at their
/// places in `PAIR`, each channel of weight `w` (`UNIT` saying each is 1),
/// by `turns` multiplications: the trace and the largest eigenvalue of
/// each, as [`principals`] finds them, by the same steps in the same
/// order, every choice between lanes made by selecting. `e` is scaled on
/// the way.
#[inline(always)]
fn outlined<const N: usize, const UNIT: bool>(
    e: &mut [[f32; 8]; 10],
    w: &[f32; N],
    turns: u8,
) -> [[f32; 8]; 2] {
    const L: usize = 8;
    // The trace, and the channel to begin from: the last whose row is
    // greater in sum than every one before, each entry by its two
    // channels' weights, or the first.
    let mut trace = [0f32; L];
    let mut most = [0f32; L];
    let mut more = [[false; L]; N];
    for (i, more) in more.iter_mut().enumerate() {
        for lane in 0..L {
            trace[lane] += by::<UNIT>(w[i], e[PAIR[i][i]][lane]);
            let mut total = by::<UNIT>(w[0], e[PAIR[i][0]][lane].abs());
            for k in 1..N {
                total += by::<UNIT>(w[k], e[PAIR[i][k]][lane].abs());
            }
            let total = by::<UNIT>(w[i], total);
            more[lane] = total > most[lane];
            most[lane] = if more[lane] { total } else { most[lane] };
        }
    }
    let mut scale = [0f32; L];
    for (scale, &trace) in scale.iter_mut().zip(&trace) {
        *scale = 1.0 / trace;
    }
    for i in 0..N {
        for j in i..N {
            for (entry, &scale) in e[PAIR[i][j]].iter_mut().zip(&scale) {
                *entry *= scale;
            }
        }
    }
    let e = &*e;
    // The column of that channel.
    let mut axis = [[0f32; L]; N];
    for (r, axis) in axis.iter_mut().enumerate() {
        *axis = e[PAIR[r][0]];
        for (i, more) in more.iter().enumerate().skip(1) {
            for lane in 0..L {
                axis[lane] = if more[lane] {
                    e[PAIR[r][i]][lane]
                } else {
                    axis[lane]
                };
            }
        }
    }
    for _ in 0..turns {
        axis = times::<N, UNIT>(e, w, &axis);
    }
    let next = times::<N, UNIT>(e, w, &axis);
    let (mut over, mut under) = ([0f32; L], [0f32; L]);
    for k in 0..N {
        for lane in 0..L {
            let scaled = by::<UNIT>(w[k], axis[k][lane]);
            let (a, b) = (scaled * next[k][lane], scaled * axis[k][lane]);
            over[lane] = if k == 0 { a } else { over[lane] + a };
            under[lane] = if k == 0 { b } else { under[lane] + b };
        }
    }
    let mut l1 = [0f32; L];
    for lane in 0..L {
        l1[lane] = over[lane] / under[lane];
    }
    for lane in 0..L {
        let t = trace[lane];
        let root = at_most(t * l1[lane], t);
        let root = if under[lane] > 0.0 { root } else { 0.0 };
        // A plane of one value has no outline.
        let flat = t <= 0.0;
        l1[lane] = if flat { 0.0 } else { root };
        trace[lane] = if flat { 0.0 } else { t };
    }
    [trace, l1]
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

/// [`partition_alone`] where every channel has some weight and the model
/// reads its curves: the subsets outlined in the block's first `N`
/// channels, known here, and each kind's cost read in place. `UNIT` says
/// every weight is 1. The subsets' axes the fit would find again are kept
/// in `axes`.
#[inline(never)]
fn partition_lean<const N: usize, const UNIT: bool>(
    stats: &Stats,
    model: &Model<'_>,
    modes: [(bool, u8, usize); 2],
    partition: usize,
    sink: &mut impl Sink,
    axes: &mut Axes,
) {
    let channels: [usize; N] = core::array::from_fn(|channel| channel);
    let second = stats.subset(SECOND[partition]);
    let first = stats.whole.less(&second);
    let subsets = [first, second];
    let mut outlines = [Principal::default(); 2];
    for (at, (outline, moments)) in outlines.iter_mut().zip(&subsets).enumerate() {
        let entry = |c: usize, d: usize| moments.scatter(c, d) as f32;
        let (found, next) =
            principal_turned::<N, UNIT>(entry, &channels, &model.weight, model.tuning.model_turns);
        axes.keep(Axes::SUBSET + at, &channels, &found, &next);
        *outline = found;
    }
    axes.partition = partition as u8;
    // A subset of no pixel costs nothing.
    let readings: [_; 2] = core::array::from_fn(|at| {
        let n = subsets[at].n;
        (
            n,
            read_at::<UNIT, false>(model, n, &channels, &outlines[at]),
        )
    });
    // Each subset's cost in the kinds of modes 1, 3 and 7 at once, the
    // first two read for an opaque block and the third for one with alpha.
    let costs = readings.map(|(n, reading)| {
        let costs = model.families.two.costs::<UNIT>(n as f32, reading);
        costs.map(|cost| pick(n != 0, cost, 0.0))
    });
    let none = Part::default();
    for (at, (wanted, mode, kind)) in modes.into_iter().enumerate() {
        if !wanted {
            continue;
        }
        let lane = if N == 3 { at & 1 } else { 2 };
        debug_assert_eq!(kind, [M1, M3, M7][lane], "the kind read is the mode's");
        let (a, b) = (costs[0][lane], costs[1][lane]);
        sink.offer(choice(mode, partition as u8, 0, false), a + b, || {
            let [one, two] = core::array::from_fn(|at| {
                part_of(model, kind, subsets[at].n, &outlines[at], &channels)
            });
            [one, two, none]
        });
    }
}

/// [`rotations`] where every channel has some weight and the model reads
/// its curves: each rotation's planes in channels known here, outlined
/// from the block's scatter matrix `scatter`, and each kind's cost read
/// in place. `n` is the block's count of pixels, which is not 0, and
/// `whole` its outline in the channels mode 6 fits. `HELD` says alpha is
/// held, `UNIT` that every weight is 1, and `FULL` that `n` is 16. The
/// axes of the colours of three channels, which the fit would find again,
/// are kept in `axes`.
#[inline(never)]
fn lean<const HELD: bool, const UNIT: bool, const FULL: bool, S: Sink>(
    model: &Model<'_>,
    n: u32,
    scatter: &Scatter,
    whole: &Principal,
    modes: [bool; 2],
    sink: &mut S,
    axes: &mut Axes,
) {
    // The colours of each rotation, and the channel it puts alone. Held
    // alpha is left out of the colours, and is never alone: rotation 0
    // has no lone plane.
    const COLOURS: [&[usize]; 4] = [&[0, 1, 2], &[3, 1, 2], &[0, 3, 2], &[0, 1, 3]];
    const HELD_COLOURS: [&[usize]; 4] = [&[0, 1, 2], &[1, 2], &[0, 2], &[0, 1]];
    const ALONE: [usize; 4] = [3, 0, 1, 2];
    let nf = n_of::<FULL>(n);
    let read = |channels: &[usize], outline: &Principal| {
        read_at::<UNIT, FULL>(model, n, channels, outline)
    };
    let colours: [&[usize]; 4] = if HELD { HELD_COLOURS } else { COLOURS };
    // Each plane's outline, from the matrix's entries, the channels known.
    let outline_1 = |c: usize| fixed::<1, UNIT>(model, scatter, [c]);
    let outline_2 = |c: usize, d: usize| fixed::<2, UNIT>(model, scatter, [c, d]);
    let mut outline_3 = |channels: [usize; 3], rotation: usize| {
        turned::<3, UNIT>(model, scatter, channels, Axes::ROTATION + rotation, axes)
    };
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
            outline_3([0, 1, 2], 0),
            outline_3([3, 1, 2], 1),
            outline_3([0, 3, 2], 2),
            outline_3([0, 1, 3], 3),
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
        part_of(model, kind, n, &outlines[plane], channels)
    };
    let none = Part::default();
    let families = [
        (modes[0], 5, false, M5_COLOR, M5_LONE),
        // The selector gives the colours three bits of index and the lone
        // channel two.
        (modes[1], 4, false, M4_COLOR_2, M4_LONE_3),
        (modes[1], 4, true, M4_COLOR_3, M4_LONE_2),
    ];
    // Each family's four rotations' predictions, in the order offered:
    // each plane's cost in the three families' kinds at once.
    let laid = model.families;
    let wanted = [modes[0], modes[1], modes[1]];
    let mut predicted = [f32::INFINITY; 12];
    for rotation in 0..4 {
        let colours = if HELD && rotation != 0 {
            &laid.paired
        } else {
            &laid.colour
        };
        let colour = colours.costs::<UNIT>(nf, readings[rotation]);
        let fitted = !HELD || rotation != 0;
        let lone = laid.lone.costs::<UNIT>(nf, readings[4 + rotation]);
        for family in 0..3 {
            let both = if fitted {
                colour[family] + lone[family]
            } else {
                colour[family]
            };
            predicted[4 * family + rotation] = if wanted[family] { both } else { f32::INFINITY };
        }
    }
    if S::LEAST {
        // A sink that keeps the first of the least it is offered, offered
        // only the first of the least of these, keeps what it keeps offered
        // all of them in order. Found by neighbours, of two alike the
        // earlier, so that each key stays the first least of a run of them;
        // no prediction (never NaN) of a family not asked for, at infinity,
        // is under any other.
        let mut keys: [(f32, u8); 16] = core::array::from_fn(|at| {
            (
                if at < 12 {
                    predicted[at]
                } else {
                    f32::INFINITY
                },
                at as u8,
            )
        });
        for width in [8, 4, 2, 1] {
            for at in 0..width {
                let (low, high) = (keys[2 * at], keys[2 * at + 1]);
                keys[at] = if high.0 < low.0 { high } else { low };
            }
        }
        let (least, at) = keys[0];
        let (wanted, mode, selector, _, _) = families[usize::from(at / 4)];
        if wanted {
            sink.offer(choice(mode, 0, at % 4, selector), least, || [none; 3]);
        }
        return;
    }
    for (at, &(wanted, mode, selector, colour, alone)) in families.iter().enumerate() {
        if !wanted {
            continue;
        }
        for rotation in 0..4 {
            let kind = if HELD && rotation != 0 {
                pair_of(colour)
            } else {
                colour
            };
            let fitted = !HELD || rotation != 0;
            sink.offer(
                choice(mode, 0, rotation as u8, selector),
                predicted[4 * at + rotation],
                || {
                    let first = part(kind, rotation, colours[rotation]);
                    let second = if fitted {
                        part(alone, 4 + rotation, &[ALONE[rotation]])
                    } else {
                        none
                    };
                    [first, second, none]
                },
            );
        }
    }
}

/// Mode 6 and modes 5 and 4 for the block `stats` is of, each with its
/// parts, the general way and then the way taken where every channel has
/// some weight and the curves are read, with the whole block's outline
/// and whether mode 6 settles it: for the tests to hold the two alike. The
/// second is empty where its way is not taken.
#[cfg(test)]
pub(crate) fn rotations_both(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> [(std::vec::Vec<Candidate>, Principal, bool); 2] {
    let families = Families::of(&tuning.model);
    let model = Model {
        tuning,
        families: &families,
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
    let whole = &stats.whole;
    let n = whole.n;
    let six = tuning.modes >> 6 & 1 != 0;
    let modes = [tuning.modes >> 5 & 1 != 0, tuning.modes >> 4 & 1 != 0];
    let mut lists = [[Candidate::NONE; 13]; 2];
    let mut list = List {
        out: &mut lists[0],
        count: 0,
    };
    let (outline, settled) = whole_general(
        stats,
        &model,
        held,
        weights,
        whole_channels,
        modes,
        &mut list,
    );
    let general = (list.count, outline, settled);
    let mut lean = (0, Principal::default(), false);
    if !(n == 0 || model.spans() || weights.contains(&0)) {
        let mut list = List {
            out: &mut lists[1],
            count: 0,
        };
        let l = &mut list;
        let mut kept = Axes::NONE;
        let (outline, settled) = match (held, model.unit, n == 16) {
            (false, false, false) => {
                whole_lean::<false, false, false>(&model, whole, six, modes, l, &mut kept)
            }
            (false, false, true) => {
                whole_lean::<false, false, true>(&model, whole, six, modes, l, &mut kept)
            }
            (false, true, false) => {
                whole_lean::<false, true, false>(&model, whole, six, modes, l, &mut kept)
            }
            (false, true, true) => {
                whole_lean::<false, true, true>(&model, whole, six, modes, l, &mut kept)
            }
            (true, false, false) => {
                whole_lean::<true, false, false>(&model, whole, six, modes, l, &mut kept)
            }
            (true, false, true) => {
                whole_lean::<true, false, true>(&model, whole, six, modes, l, &mut kept)
            }
            (true, true, false) => {
                whole_lean::<true, true, false>(&model, whole, six, modes, l, &mut kept)
            }
            (true, true, true) => {
                whole_lean::<true, true, true>(&model, whole, six, modes, l, &mut kept)
            }
        };
        lean = (list.count, outline, settled);
    }
    let [first, second] = &lists;
    [
        (first[..general.0].to_vec(), general.1, general.2),
        (second[..lean.0].to_vec(), lean.1, lean.2),
    ]
}

/// The axes the predictor keeps for the block `stats` is of, every choice
/// offered: each with the channels and the pixels of its plane, for the
/// tests to hold each to the fit's own.
#[cfg(test)]
pub(crate) fn axes_of(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> std::vec::Vec<(std::vec::Vec<usize>, u16, [f32; 4])> {
    let mut every = Every(std::vec::Vec::new());
    let mut axes = Axes::NONE;
    let families = Families::of(&tuning.model);
    rank_into(
        stats, opaque, weights, tuning, &families, &mut every, &mut axes,
    );
    let second = SECOND[usize::from(axes.partition) & 63];
    let mut kept = std::vec::Vec::new();
    for (at, (&key, &axis)) in axes.keys.iter().zip(&axes.planes).enumerate() {
        let channels: std::vec::Vec<usize> = (0..4)
            .map(|place| usize::from(key >> (4 * place) & 15))
            .take_while(|&channel| channel != 0)
            .map(|channel| channel - 1)
            .collect();
        let mask = if at == Axes::SUBSET {
            !second
        } else if at == Axes::SUBSET + 1 {
            second
        } else {
            u16::MAX
        };
        if key != 0 {
            kept.push((channels, mask, axis));
        }
    }
    kept
}

/// The list of `size` that `offers` leave, offered in the order given: for
/// the tests to hold a list offered out of the predictor's order to the
/// list offered in it.
#[cfg(test)]
pub(crate) fn list_of(offers: &[(Choice, f32)], size: usize) -> std::vec::Vec<(Choice, f32)> {
    let mut out = std::vec![Candidate::NONE; size];
    let mut list = List {
        out: &mut out,
        count: 0,
    };
    for &(choice, predicted) in offers {
        list.offer(choice, predicted, || [NO_PART; 3]);
    }
    let count = list.count;
    out[..count]
        .iter()
        .map(|candidate| (candidate.choice, candidate.predicted))
        .collect()
}

/// Every choice the predictor could offer for an opaque block, or for one
/// with alpha, in the order it offers them: see [`order`].
#[cfg(test)]
pub(crate) fn in_order(opaque: bool) -> std::vec::Vec<Choice> {
    let mut choices = std::vec![choice(6, 0, 0, false)];
    for (mode, selector) in [(5, false), (4, false), (4, true)] {
        for rotation in 0..4 {
            choices.push(choice(mode, 0, rotation, selector));
        }
    }
    let families: &[[u8; 2]] = if opaque { &[[1, 3], [0, 2]] } else { &[[7, 7]] };
    for modes in families {
        for partition in 0..64 {
            for (at, &mode) in modes.iter().enumerate() {
                let once = at == 0 || modes[0] != modes[1];
                if once && (mode != 0 || partition < 16) {
                    choices.push(choice(mode, partition, 0, false));
                }
            }
        }
    }
    let orders: std::vec::Vec<u16> = choices.iter().map(|&choice| order(choice)).collect();
    assert!(orders.windows(2).all(|pair| pair[0] < pair[1]));
    choices
}

/// Every choice the predictor offers, in the order it offers them: a sink
/// that is never full, passes nothing over and keeps no order of its own,
/// for the tests to hold a list to the predictor's own order.
#[cfg(test)]
struct Every(std::vec::Vec<Candidate>);

#[cfg(test)]
impl Sink for Every {
    const ORDERED: bool = false;
    const LEAST: bool = false;

    fn offer(&mut self, choice: Choice, predicted: f32, parts: impl FnOnce() -> [Part; 3]) {
        self.0.push(Candidate {
            choice,
            predicted,
            parts: parts(),
        });
    }

    fn least(&self) -> f32 {
        let mut least = f32::INFINITY;
        for candidate in &self.0 {
            if candidate.predicted < least {
                least = candidate.predicted;
            }
        }
        least
    }

    fn bar(&self) -> f32 {
        f32::INFINITY
    }
}

/// Every choice the predictor makes for the block `stats` is of, offered
/// one at a time in its order with nothing passed over, the least
/// predicted first, and of two alike the one offered first: what a list
/// as long as all of them holds.
#[cfg(test)]
pub(crate) fn rank_in_order(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> std::vec::Vec<Candidate> {
    let mut every = Every(std::vec::Vec::new());
    let mut axes = Axes::NONE;
    let families = Families::of(&tuning.model);
    rank_into(
        stats, opaque, weights, tuning, &families, &mut every, &mut axes,
    );
    every.0.sort_by(|a, b| {
        a.predicted
            .partial_cmp(&b.predicted)
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    every.0
}

/// For each partition into two of the block `stats` is of, the least the
/// model can predict for it in the modes of two subsets the tuning asks
/// for, whatever its subsets' outlines, as [`Bound`] finds it: a subset
/// at a time, and every partition at once where that way is taken. For the
/// tests to hold under every prediction.
#[cfg(test)]
pub(crate) fn leasts_both(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> ([f32; 64], Option<[f32; 64]>) {
    let families = Families::of(&tuning.model);
    let model = Model {
        tuning,
        families: &families,
        weight: weights.map(|weight| weight as f32),
        unit: *weights == [1; 4],
    };
    let channels: &[usize] = if opaque { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let (channels, count) = counted(channels, weights);
    let channels = &channels[..count];
    let modes: &[(u8, usize)] = if opaque {
        &[(1, M1), (3, M3)]
    } else {
        &[(7, M7)]
    };
    let few = Bound::new(&model, modes, 2);
    let alone = core::array::from_fn(|partition| {
        let second = stats.subset(SECOND[partition]);
        let first = stats.whole.less(&second);
        few.least(&model, channels, &first, &second)
    });
    let (kinds, wanted) = wanted(&model, modes);
    let kinds = &kinds[..wanted];
    let whole = &stats.whole;
    let many = if model.spans() || wanted == 0 {
        None
    } else {
        match (channels, model.unit) {
            ([0, 1, 2], false) => Some(leasts::<3, false>(&stats.seconds(), whole, &model, kinds)),
            ([0, 1, 2], true) => Some(leasts::<3, true>(&stats.seconds(), whole, &model, kinds)),
            ([0, 1, 2, 3], false) => {
                Some(leasts::<4, false>(&stats.seconds(), whole, &model, kinds))
            }
            ([0, 1, 2, 3], true) => Some(leasts::<4, true>(&stats.seconds(), whole, &model, kinds)),
            _ => None,
        }
    };
    (alone, many)
}

/// Every partition into two of the block `stats` is of, offered in order in
/// the modes of two subsets the tuning asks for, nothing passed over: the
/// general way, a batch of four outlined by [`Model::outlines`] from the
/// moments of each subset, and the way of [`partitions_at_once`], from
/// every second subset's moments summed at once, where that way is taken
/// (and nothing otherwise). For the tests to hold the two alike.
#[cfg(test)]
pub(crate) fn partitions_both(
    stats: &Stats,
    opaque: bool,
    weights: &[u32; 4],
    tuning: &Tuning,
) -> [std::vec::Vec<Candidate>; 2] {
    let families = Families::of(&tuning.model);
    let model = Model {
        tuning,
        families: &families,
        weight: weights.map(|weight| weight as f32),
        unit: *weights == [1; 4],
    };
    let channels: &[usize] = if opaque { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    let (channels, count) = counted(channels, weights);
    let channels = &channels[..count];
    let modes: &[(u8, usize)] = if opaque {
        &[(1, M1), (3, M3)]
    } else {
        &[(7, M7)]
    };
    let mut general = Every(std::vec::Vec::new());
    for batch in (0..64).collect::<std::vec::Vec<usize>>().chunks(LANES / 2) {
        let mut moments = [Moments::default(); LANES];
        for (at, &partition) in batch.iter().enumerate() {
            let second = stats.subset(SECOND[partition]);
            moments[2 * at] = stats.whole.less(&second);
            moments[2 * at + 1] = second;
        }
        partitions(
            stats,
            &model,
            channels,
            modes,
            batch,
            &moments,
            &mut general,
        );
    }
    let mut at_once = Every(std::vec::Vec::new());
    if !model.spans() {
        let every = &mut at_once;
        match (channels, model.unit) {
            ([0, 1, 2], false) => {
                partitions_at_once::<3, false, _>(stats, &model, modes, !0, every);
            }
            ([0, 1, 2], true) => {
                partitions_at_once::<3, true, _>(stats, &model, modes, !0, every);
            }
            ([0, 1, 2, 3], false) => {
                partitions_at_once::<4, false, _>(stats, &model, modes, !0, every);
            }
            ([0, 1, 2, 3], true) => {
                partitions_at_once::<4, true, _>(stats, &model, modes, !0, every);
            }
            _ => {}
        }
    }
    [general.0, at_once.0]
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

/// [`fixed`] of three or four channels, by multiplications, its axis one
/// turn on kept in `axes` at `at`.
#[inline(always)]
fn turned<const N: usize, const UNIT: bool>(
    model: &Model<'_>,
    scatter: &Scatter,
    channels: [usize; N],
    at: usize,
    axes: &mut Axes,
) -> Principal {
    let entry = |c: usize, d: usize| scatter[PAIR[c][d]];
    let (outline, next) =
        principal_turned::<N, UNIT>(entry, &channels, &model.weight, model.tuning.model_turns);
    axes.keep(at, &channels, &outline, &next);
    outline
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
