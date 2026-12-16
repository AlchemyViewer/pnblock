//! The quick fit of one plane: two endpoints and an index a pixel for a
//! subset's pixels in the channels one set of indices interpolates, in
//! closed form.
//!
//! Where [the reference fit](crate::bc7::encode::plane) searches, this one
//! solves: an axis, an assignment of indices along it, the least-squares
//! endpoints of that assignment, their rounding to stored values, and the
//! indices once more against the endpoints as stored. All of it is the
//! crate's plan's own derivation from the format's decoder and from least
//! squares.
//!
//! # The pixels about their mean
//!
//! A subset has `n` pixels whose values in a channel sum to `s`. The fit
//! works with `X = n * x - s`, a pixel's value less the mean, times `n` so
//! that it stays a whole number, and with endpoints in the same measure,
//! `E = n * e - s`. A pixel at an index of weight `w` (of 64) decodes,
//! short of the decoder's last rounding, to `((64 - w) * e0 + w * e1) / 64`,
//! so `4096 * n^2` times a channel's squared error is
//!
//! ```text
//! sum of ((64 - w) * E0 + w * E1 - 64 * X)^2
//!   = g * E0^2 + 2 * b * E0 * E1 + a * E1^2 - 128 * Q * (E1 - E0) + 4096 * sum of X^2
//! ```
//!
//! with `a` the sum of `w^2`, `b` of `w * (64 - w)`, `g` of `(64 - w)^2`
//! and `Q` of `w * X`; the sum of `(64 - w) * X` is `-Q`, because the `X`
//! sum to nothing. With `W1` the sum of `w` and `W2` of `w^2`, `a` is
//! `W2`, `b` is `64 * W1 - W2` and `g` is `4096 * n - 128 * W1 + W2`. So an
//! assignment of indices is three kinds of sum, `W1`, `W2` and a `Q` a
//! channel ([`Sums`]), and [`Sums::form`] is the error of any pair of
//! endpoints under it, less what does not depend on them, in whole
//! numbers. The fit takes it in 32-bit floats, a few steps in a fixed
//! order, each rounded as a float rounds it: forms nearer than a float
//! tells apart are as good, and the first of those is kept.
//!
//! # The endpoints of an assignment
//!
//! The form is least where `E0 = -Q * W1 / D` and `E1 = Q * (64 * n - W1) /
//! D`, with `D = n * W2 - W1^2`: the line of least squares through the
//! pixels' values against their weights. `D` is a whole number of at most
//! `2^20`, and it is 0 only where every pixel has one index. Nothing in
//! these two quotients is a difference of large numbers, so 32-bit
//! floating point finds them to a small part of a code value
//! ([`Sums::targets_of`]).
//!
//! # Rounding the endpoints
//!
//! Endpoints are stored in few bits, and a P-bit is one low bit shared by
//! every channel of an endpoint, or of a subset's pair. For each setting
//! of the P-bits, and each channel, each real endpoint has a stored value
//! under it and one over it. The four pairs are scored by the form, which
//! keeps the term that couples the two ends, and the least is kept; of two
//! as good, the pair farther apart, since the indices are chosen again
//! afterwards and a longer span gives them finer steps. Channels are
//! independent once the indices and the P-bits are held, so the least a
//! channel is the least for the setting ([`Plane::quantise`]). No pixel
//! is touched: the comparison is of numbers made from the sums.
//!
//! # Which indices
//!
//! The first assignment spreads the index levels over the span of the
//! pixels along the principal axis of their scatter
//! ([`principal`]), or over that span drawn in or
//! pushed out at its ends ([`Tuning::insets`]). Each such assignment is
//! solved and rounded as above under each setting of the P-bits.
//!
//! The last assignment is against endpoints as stored, and there are two
//! ways to make it ([`Tuning::exact_indices`]). By the first, a pixel
//! takes the index that decodes nearest it, every level tried
//! ([`Plane::nearest`]): that is the decoder's own arithmetic, and it
//! gives the error of the fit as a sum on the way. By the second, a pixel
//! takes the index whose point on the line between the two endpoints is
//! nearest its own projection on that line, a comparison of whole numbers
//! against the midpoints of the format's weights ([`Plane::along`]): less
//! work, blind to the rounding of each decoded value, and without an
//! error.
//!
//! Which of the first assignments and settings is kept is by that error
//! where it is to hand and asked for ([`Tuning::check_p`]), and by the
//! form otherwise. The form misjudges most where the pixels' values are
//! few code values apart: it holds the first assignment's indices, and
//! there the last assignment moves nearly every one. The endpoints may
//! then be solved again for the last indices, and kept where the error,
//! or failing that the form, says they are better ([`Tuning::refits`]).
//!
//! On forty textures the error of a quick fit over the reference fit's,
//! for the choice predicted best, was 0.29 dB by the form and the line
//! alone, 0.21 dB with every pick made by the error, and 0.15 dB with
//! three first assignments in place of one.
//!
//! # One value
//!
//! A subset whose pixels are all one value has no axis. Each channel's
//! value lies between two stored values, or on one, and one index for
//! every pixel interpolates between a pair of them: each setting of the
//! P-bits and each index of the lower half is tried, each channel taking
//! the pair of its two neighbours that lands nearest ([`Plane::flat`]).
//!
//! # Numbers
//!
//! Floating point finds the axis, places the first assignment along it
//! and solves for the real endpoints: 32-bit, each operation correctly
//! rounded, in the order written here. Everything else, and every
//! comparison that picks one fit over another, is in whole numbers.
//!
//! The pixels stay in their four planes of sixteen and a subset is a mask
//! over them, so that each step over pixels is one a vector of sixteen
//! lanes can take: nothing is gathered or sorted.
//!
//! [`Tuning::insets`]: super::Tuning::insets
//! [`Tuning::refits`]: super::Tuning::refits
//! [`Tuning::exact_indices`]: super::Tuning::exact_indices
//! [`Tuning::check_p`]: super::Tuning::check_p

#[cfg(test)]
mod tests;

use core::hint::select_unpredictable;

use crate::bc7::block::PBits;
use crate::tables;

#[cfg(any(feature = "unstable-measure", test))]
use super::model::principal;
use super::stats::{PAIR, Stats};
use super::{Extremes, Tuning, UNLIMITED, price_in};

/// A value of `precision` bits as the decoder widens it to eight: the bits
/// at the top, and the top bits again in what is left.
const fn widen(code: i32, precision: u8) -> i32 {
    (code << (8 - precision)) | (code >> (2 * precision - 8))
}

/// The mean of the pixels `moments` are of, each channel rounded to the
/// nearest whole number; 0 where they are none.
fn mean(moments: &super::stats::Moments) -> [u8; 4] {
    let n = moments.n.max(1);
    moments.sum.map(|sum| ((2 * sum + n) / (2 * n)) as u8)
}

/// The least and the greatest of sixteen values, by halves: each step
/// takes the lesser and the greater of a lane and the lane half the width
/// on, so that the work is four steps deep where one value after another
/// is sixteen.
fn extent(values: &[u8; 16]) -> (u8, u8) {
    let (mut low, mut high) = (*values, *values);
    for width in [8, 4, 2, 1] {
        for lane in 0..width {
            low[lane] = low[lane].min(low[lane + width]);
            high[lane] = high[lane].max(high[lane + width]);
        }
    }
    (low[0], high[0])
}

/// The two values an endpoint's channel can take beside `value` as codes
/// of `precision` bits, the lowest a P-bit and that `p` where `paired`:
/// the greatest at `value` or under it and the next above, each as it is
/// stored and as it widens, `[under, under widened, over, over widened]`.
/// Where there is none on one side, both are the nearest there is.
const fn beside(value: u8, precision: u8, paired: bool, p: u8) -> [u8; 4] {
    let value = value as i32;
    let (p, step) = if paired { (p as i32, 2) } else { (0, 1) };
    // A code is the stored bits over the P-bit: of the codes that end in
    // this P-bit, the greatest whose top bits are the value's or less, and
    // the one before where that widens past the value.
    let mut code = value >> (8 - precision);
    if paired {
        code -= (code ^ p) & 1;
    }
    if code >= 0 && widen(code, precision) > value {
        code -= step;
    }
    let most = (1 << precision) - 1;
    let over = if code < 0 {
        // Nothing at the value or under it: the least there is.
        code = p;
        code
    } else if code + step <= most {
        code + step
    } else {
        code
    };
    let shift = if paired { 1 } else { 0 };
    [
        (code >> shift) as u8,
        widen(code, precision) as u8,
        (over >> shift) as u8,
        widen(over, precision) as u8,
    ]
}

/// The row of [`BESIDE`] for codes of `precision` bits, 5 to 8, the lowest
/// a P-bit and that `p` where `paired`.
pub(super) const fn row(precision: u8, paired: bool, p: u8) -> u8 {
    3 * (precision - 5) + if paired { 1 + (p & 1) } else { 0 }
}

/// [`beside`] for every value, a row for each precision of 5 to 8 bits,
/// without a P-bit and over each P-bit: 12 kilobytes.
pub(super) static BESIDE: [[[u8; 4]; 256]; 12] = {
    let mut table = [[[0; 4]; 256]; 12];
    let mut precision = 5;
    while precision <= 8 {
        let mut kind = 0;
        while kind < 3 {
            let (paired, p) = (kind > 0, if kind == 2 { 1 } else { 0 });
            let mut value = 0;
            while value < 256 {
                table[row(precision, paired, p) as usize][value] =
                    beside(value as u8, precision, paired, p);
                value += 1;
            }
            kind += 1;
        }
        precision += 1;
    }
    table
};

/// The settings of the P-bits of each kind of plane, in the order
/// [`Plane::settings`] gives them: a P-bit an endpoint, one a subset, none,
/// and both held at 1.
pub(super) const SETTINGS: [[[u8; 2]; 4]; 4] = [
    [[0, 0], [0, 1], [1, 0], [1, 1]],
    [[0, 0], [1, 1], [0, 0], [0, 0]],
    [[0, 0]; 4],
    [[1, 1]; 4],
];

/// How many settings each row of [`SETTINGS`] holds.
pub(super) const SETTING_COUNTS: [usize; 4] = [4, 2, 1, 1];

/// The weights of 2-, 3- and 4-bit indices, each made up to sixteen with
/// 64s, so that a table of every level's value is sixteen lanes whatever
/// the index's width; the lanes past the levels are never read.
static PADDED: [[u8; 16]; 3] = [padded(2), padded(3), padded(4)];

/// The weights of `bits`-bit indices made up to sixteen with 64s.
const fn padded(bits: u8) -> [u8; 16] {
    let weights = tables::weights(bits);
    let mut out = [64; 16];
    let mut level = 0;
    while level < weights.len() {
        out[level] = weights[level];
        level += 1;
    }
    out
}

/// What each level decodes to between `ends` in each of their first `N`
/// channels, a plane of sixteen a channel, by the format's interpolation
/// `((64 - w) * e0 + w * e1 + 32) >> 6`, in 16-bit lanes. Made inline,
/// where the compiler otherwise keeps it apart, at the cost of a call a
/// search.
#[inline(always)]
fn palette<const N: usize>(ends: &Ends, index_bits: u8) -> [[u8; 16]; N] {
    let weights = PADDED[usize::from(index_bits - 2) % 3].map(i16::from);
    let mut palette = [[0u8; 16]; N];
    for (channel, plane) in palette.iter_mut().enumerate() {
        // `64 * e0` is a whole number of 64ths, so the rounding is of the
        // step alone: `e0 + ((w * (e1 - e0) + 32) >> 6)`, the step within
        // 16,352 either way and the shift the floor.
        let first = i16::from(ends.wide[0][channel]);
        let span = i16::from(ends.wide[1][channel]) - first;
        let wide: [i16; 16] =
            core::array::from_fn(|level| first + ((weights[level] * span + 32) >> 6));
        *plane = wide.map(|value| value as u8);
    }
    palette
}

/// The most the weights of a plane's channels may sum to for its last
/// indices to be found in 32-bit lanes ([`Plane::corrected_lanes`]): a
/// projection times 128 is then at most `128 * 255 * 255^2`, under `2^31`.
pub(super) const LANE_WEIGHT: u32 = 255;

/// For 2-, 3- and 4-bit indices, the factor that makes a level's weight of
/// the level: `w = ((128 * k + top) * magic) >> 16`, the format's
/// `round(64 * k / top)`, the quotient of `128 * k + top` by `2 * top`.
pub(super) const WEIGHT_MAGIC: [i32; 3] = [10_923, 4_682, 2_185];

/// `w` times `x`, or `x` where every weight is 1 (`UNIT`): the same number.
#[inline(always)]
const fn by<const UNIT: bool>(w: i32, x: i32) -> i32 {
    if UNIT { x } else { w * x }
}

/// The count of the midpoints between levels that lie under `place`, a
/// pixel's projection times 128 on a line of squared length `length`,
/// from the lower half of them, `lower`, each times `length`: the level
/// nearest the projection, the lower of two as near, of `top + 1`.
///
/// The weights are symmetric, `64 - w` the weight as far from the top as
/// `w` is from the bottom, so the midpoint `k` from the top lies at `128 *
/// length` less the `k`th from the bottom. A place past the middle
/// midpoint, `64 * length`, is turned about to `128 * length - place`; a
/// midpoint it was strictly over is then one this is strictly under, so
/// one is added to count those it is at or over, and the count is taken
/// from the top.
fn folded(place: i64, length: i64, lower: &[i64], top: usize) -> usize {
    let high = place > 64 * length;
    let turned = if high {
        128 * length - place + 1
    } else {
        place
    };
    let mut count = 0;
    for &middle in lower {
        count += usize::from(turned > middle);
    }
    if high { top - count } else { count }
}

/// Of the four pairs of an end's two values and the other's, scored by
/// their forms `forms[l][h]`, the least and which pair: the pair farthest
/// apart first, so that it is kept where another is as good, then both
/// lower, both upper, and the pair nearest together; `turn` says the
/// first real end lies above the second. Each pick is a select, and the
/// pair kept a code of the four, read back as its two halves from a
/// constant of four bits a half.
#[inline(always)]
fn least_pair(forms: [[f32; 2]; 2], turn: bool) -> (f32, usize, usize) {
    let (apart, near) =
        select_unpredictable(turn, (forms[1][0], forms[0][1]), (forms[0][1], forms[1][0]));
    let mut least = apart;
    let mut code = 0u32;
    for (next, form) in [(1, forms[0][0]), (2, forms[1][1]), (3, near)] {
        let better = form < least;
        least = select_unpredictable(better, form, least);
        code = select_unpredictable(better, next, code);
    }
    // By code, the first end's half and the second's: (0, 1), (0, 0),
    // (1, 1), (1, 0) unturned, the ends' halves swapped turned.
    let (firsts, seconds) = select_unpredictable(turn, (0b0101u32, 0b1100), (0b1100, 0b0101));
    (
        least,
        ((firsts >> code) & 1) as usize,
        ((seconds >> code) & 1) as usize,
    )
}

/// The value an end takes from the two beside its real one in a row of
/// [`BESIDE`], `[under, under widened, over, over widened]`: the lower
/// where `half` is 0 and the upper where 1, as stored and as it widens.
#[inline(always)]
fn pair_of(beside: [u8; 4], half: usize) -> [u8; 2] {
    let pair = u32::from_le_bytes(beside) >> (16 * (half & 1));
    [pair as u8, (pair >> 8) as u8]
}

/// The axis [`principal_of`](super::model::principal_of) finds for the
/// channels `channels` of `moments`, each of weight `weight`, by `turns`
/// multiplications, and nothing where the trace of their scatter is not
/// above nothing: the same floats by the same operations in the same
/// order, made only as far as the fit reads them.
///
/// The matrix is symmetric, so each entry off the diagonal is made once
/// and set in both places. Every product by a weight is made, a weight of
/// 1 included: a product by 1 is its other factor to the bit, so a plane
/// of such weights needs no form of its own. The eigenvalue, which the
/// fit never reads, is not made.
#[inline(always)]
fn axis<const N: usize>(
    moments: &super::stats::Moments,
    channels: &[usize; N],
    weight: &[f32; N],
    turns: u8,
) -> Option<[f32; N]> {
    let mut scatter = [[0f32; N]; N];
    for i in 0..N {
        for j in i..N {
            let entry = moments.scatter(channels[i], channels[j]) as f32;
            scatter[i][j] = entry;
            scatter[j][i] = entry;
        }
    }
    // The trace, and the channel to begin from: the one whose row, each
    // entry by its channel's weight, is greatest in sum by its own.
    let mut trace = 0.0;
    let mut first = 0;
    let mut most = 0.0;
    for (i, row) in scatter.iter().enumerate() {
        trace += weight[i] * row[i];
        let mut total = weight[0] * row[0].abs();
        for k in 1..N {
            total += weight[k] * row[k].abs();
        }
        if weight[i] * total > most {
            most = weight[i] * total;
            first = i;
        }
    }
    if trace <= 0.0 {
        return None;
    }
    let scale = 1.0 / trace;
    for row in &mut scatter {
        for entry in row {
            *entry *= scale;
        }
    }
    let mut axis: [f32; N] = core::array::from_fn(|i| scatter[i][first]);
    for _ in 0..turns {
        let scaled: [f32; N] = core::array::from_fn(|k| weight[k] * axis[k]);
        axis = core::array::from_fn(|i| {
            let row = &scatter[i];
            let mut total = row[0] * scaled[0];
            for k in 1..N {
                total += row[k] * scaled[k];
            }
            total
        });
    }
    Some(axis)
}

/// The values the pair either side of each projection decodes to in one
/// channel from `from` by the step `d`: the lower level `lower`, and the
/// upper the next held within the levels where the projection, `place`,
/// is past the first level's point (nothing) and the lower itself where
/// not; their weights by the format's rounding, `round(64 * k / top)` as
/// the quotient of `128 * k + top` by `2 * top`, and their values by its
/// interpolation, all in 16-bit lanes.
#[inline(always)]
fn pair_values<T: Copy + PartialOrd + Default>(
    lower: &[i16; 16],
    place: &[T; 16],
    top: i16,
    bits: u8,
    from: i16,
    d: i16,
) -> ([i16; 16], [i16; 16]) {
    let magic = WEIGHT_MAGIC[usize::from(bits - 2) % 3] as i16;
    let weight_of = |level: i16| ((i32::from(128 * level + top) * i32::from(magic)) >> 16) as i16;
    let mut low = [0i16; 16];
    let mut high = [0i16; 16];
    for pixel in 0..16 {
        let any = -i16::from(place[pixel] > T::default());
        let upper = (lower[pixel] + 1).min(top) & any;
        low[pixel] = from + ((weight_of(lower[pixel]) * d + 32) >> 6);
        high[pixel] = from + ((weight_of(upper) * d + 32) >> 6);
    }
    (low, high)
}

/// A lane of all ones for each pixel of `mask`, and of none for the rest.
#[inline(always)]
fn lanes(mask: u16) -> [i16; 16] {
    let mut lanes = [0i16; 16];
    for (pixel, lane) in lanes.iter_mut().enumerate() {
        *lane = -i16::from(mask & 1 << pixel != 0);
    }
    lanes
}

/// The least and the greatest of the places `at` of the pixels of `mask`,
/// by halves, the lanes outside the mask at the infinities. The least and
/// greatest of numbers that are neither NaN nor -0, as the places are (a
/// sum from +0 is never -0), are the same in any order.
#[inline(always)]
fn reach(at: &[f32; 16], mask: u16) -> (f32, f32) {
    if mask == u16::MAX {
        // Most planes are of every pixel: no lane to set aside.
        let (mut low, mut high) = (*at, *at);
        for width in [8, 4, 2, 1] {
            for lane in 0..width {
                let (a, b) = (low[lane], low[lane + width]);
                low[lane] = if b < a { b } else { a };
                let (a, b) = (high[lane], high[lane + width]);
                high[lane] = if b > a { b } else { a };
            }
        }
        return (low[0], high[0]);
    }
    let mut low: [f32; 16] = core::array::from_fn(|pixel| {
        if mask & 1 << pixel != 0 {
            at[pixel]
        } else {
            f32::INFINITY
        }
    });
    let mut high: [f32; 16] = core::array::from_fn(|pixel| {
        if mask & 1 << pixel != 0 {
            at[pixel]
        } else {
            f32::NEG_INFINITY
        }
    });
    for width in [8, 4, 2, 1] {
        for lane in 0..width {
            let (a, b) = (low[lane], low[lane + width]);
            low[lane] = if b < a { b } else { a };
            let (a, b) = (high[lane], high[lane + width]);
            high[lane] = if b > a { b } else { a };
        }
    }
    (low[0], high[0])
}

/// [`Plane::spread`] for `BITS`-bit indices: the levels over `low` to
/// `high`, and each place's count of the midpoints between them under it.
#[inline(always)]
fn spread<const BITS: u8>(at: &[f32; 16], low: f32, high: f32) -> [u8; 16] {
    let weights = tables::weights(BITS);
    let span = high - low;
    let mut indices = [0; 16];
    for pair in weights.windows(2) {
        // Sums of two weights are whole numbers, and their part of 128 an
        // exact binary fraction.
        let middle = low + span * (f32::from(pair[0] + pair[1]) / 128.0);
        for (index, &at) in indices.iter_mut().zip(at) {
            *index += u8::from(at > middle);
        }
    }
    indices
}

/// One plane to fit: some of a block's pixels, the channels one set of
/// indices interpolates, and how the mode stores their endpoints and
/// indices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane<'a> {
    /// The block.
    pub(crate) stats: &'a Stats,
    /// The subset's pixels, a bit each. Those the image lacks are fitted
    /// to nothing.
    pub(crate) mask: u16,
    /// The channels the plane interpolates, in the order the block stores
    /// them; only the first [`Plane::count`] are meant.
    pub(crate) channels: [usize; 4],
    /// How many channels the plane has, 1 to 4.
    pub(crate) count: usize,
    /// What a unit of squared error counts for in each channel of the
    /// block, by the channel's own number.
    pub(crate) weight: [u32; 4],
    /// How many times a squared error in `weight`'s units is halved to be
    /// in the uniform metric's, which the tuning's prices and the
    /// predictor's axes are in.
    pub(crate) shift: u8,
    /// The bits stored of each channel of an endpoint.
    pub(crate) bits: u8,
    /// The P-bits under the plane's endpoints.
    pub(crate) p: PBits,
    /// Whether the P-bits are held at 1, as under an opaque block's alpha.
    pub(crate) p_one: bool,
    /// The bits of an index.
    pub(crate) index_bits: u8,
    /// The extreme alpha the plane must keep ([`Tuning::extremes`]):
    /// nothing, unless the plane fits alpha and its subset holds 0 or 255.
    pub(crate) keep: Keep,
}

/// What exact extremes ask of a plane ([`Tuning::extremes`]): that its
/// pixels whose alpha is 0 or 255 decode to exactly that. An end of
/// alpha is pinned to each extreme the subset holds, and those pixels
/// take only the levels that decode to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Keep {
    /// Alpha's place among the plane's channels; 4 where nothing is kept.
    at: usize,
    /// Whether some pixel of the subset is at 255.
    high: bool,
    /// Whether some pixel of the subset is at 0.
    low: bool,
    /// The one alpha every pixel of the subset has, where it is 0 or 255:
    /// then both ends are pinned to it.
    every: Option<u8>,
    /// Whether those pixels take only the levels that keep their alpha.
    exact: bool,
}

/// Whether `tuning` fits a plane both efforts' way: one first assignment,
/// solved once, and the last indices corrected, nothing refitted.
const fn quick_way(tuning: &Tuning) -> bool {
    tuning.inset_count == 1
        && tuning.refits == 0
        && tuning.corrected
        && !tuning.exact_indices
        && !tuning.packed
}

impl Keep {
    /// Nothing to keep.
    pub(crate) const NONE: Self = Self {
        at: 4,
        high: false,
        low: false,
        every: None,
        exact: false,
    };

    /// Whether anything is kept.
    const fn active(&self) -> bool {
        self.at < 4
    }

    /// The alpha each end must decode to, where `high` is the end whose
    /// alpha is the higher.
    fn wanted(&self, high: usize) -> [Option<u8>; 2] {
        if let Some(value) = self.every {
            return [Some(value); 2];
        }
        let mut wanted = [None; 2];
        if self.high {
            wanted[high] = Some(255);
        }
        if self.low {
            wanted[1 - high] = Some(0);
        }
        wanted
    }

    /// Whether `ends` decode alpha as the subset needs.
    #[cfg(any(feature = "unstable-measure", test))]
    fn kept(&self, ends: &Ends) -> bool {
        if !self.active() {
            return true;
        }
        let (a, b) = (ends.wide[0][self.at], ends.wide[1][self.at]);
        if let Some(value) = self.every {
            return a == value && b == value;
        }
        (!self.high || a.max(b) == 255) && (!self.low || a.min(b) == 0)
    }
}

/// A plane as fitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fitted {
    /// Each end's stored value in each of the plane's channels.
    pub(crate) stored: [[u8; 4]; 2],
    /// Each end's P-bit; 0 in a mode without them.
    pub(crate) p: [u8; 2],
    /// An index for every pixel of the block, as though each were the
    /// subset's: the caller keeps those of the subset's pixels.
    pub(crate) indices: [u8; 16],
    /// The squared error of the subset's pixels that the image has, as
    /// they decode, each channel's by its weight.
    pub(crate) error: u64,
}

/// The sums an assignment of indices is to the fit: see the module's
/// account of them.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    /// The pixels, `n`.
    n: i64,
    /// Of `w`.
    w1: i64,
    /// Of `w^2`.
    w2: i64,
    /// Of `w * (n * x - s)`, a channel each.
    q: [i64; 4],
}

impl Sums {
    /// The form's factors `a`, `2 * b` and `g`, and `128 * Q` of
    /// `channel`, in 32-bit floats: whole numbers, exact.
    fn factors(&self, channel: usize) -> [f32; 4] {
        [
            self.w2 as f32,
            (2 * (64 * self.w1 - self.w2)) as f32,
            (4096 * self.n - 128 * self.w1 + self.w2) as f32,
            (128 * self.q[channel]) as f32,
        ]
    }

    /// `4096 * n^2` times the squared error of `channel` with the
    /// endpoints `e0` and `e1`, each `n` times a code value less the
    /// channel's sum, less what does not depend on them: in 32-bit
    /// floats, each end's own term, `e0 * (g * e0 + q)` and
    /// `e1 * (a * e1 - q)`, and the term of both, `2 * b * e0` times `e1`,
    /// summed in that order, each step rounded as the lanes round it.
    fn form(&self, channel: usize, e0: f32, e1: f32) -> f32 {
        let [a, twice_b, g, q] = self.factors(channel);
        e0 * (g * e0 + q) + twice_b * e0 * e1 + e1 * (a * e1 - q)
    }

    /// [`Sums::form`] in whole numbers, exactly: what the tests hold its
    /// algebra to.
    #[cfg(test)]
    const fn exact_form(&self, channel: usize, e0: i64, e1: i64) -> i64 {
        let a = self.w2;
        let b = 64 * self.w1 - self.w2;
        let g = 4096 * self.n - 128 * self.w1 + self.w2;
        g * e0 * e0 + 2 * b * e0 * e1 + a * e1 * e1 - 128 * self.q[channel] * (e1 - e0)
    }

    /// [`Sums::targets_of`] for `count` channels.
    #[cfg(test)]
    fn targets(&self, sum: &[i64; 4], count: usize) -> [[f32; 4]; 2] {
        match count {
            1 => self.targets_of::<1>(sum),
            2 => self.targets_of::<2>(sum),
            3 => self.targets_of::<3>(sum),
            _ => self.targets_of::<4>(sum),
        }
    }

    /// The real endpoints at which the form is least, in code values: an
    /// end a row, a channel a column, each held within 0 to 255, for the
    /// first `N` channels. `sum` is each channel's sum over the pixels.
    #[inline(always)]
    fn targets_of<const N: usize>(&self, sum: &[i64; 4]) -> [[f32; 4]; 2] {
        let n = self.n as f32;
        let divisor = self.n * self.w2 - self.w1 * self.w1;
        let mut targets = [[0.0; 4]; 2];
        for channel in 0..N {
            // Each end is the mean and a step from it along the line. A
            // channel of one value has no step, and its mean is found
            // exactly.
            let mean = sum[channel] as f32 / n;
            let [low, high] = if divisor == 0 {
                // One index for every pixel: any endpoints that meet the
                // mean there. The mean at both ends does.
                [mean; 2]
            } else {
                // `n * divisor` is at most 2^24, which a float holds.
                let over = 1.0 / (self.n * divisor) as f32;
                let q = self.q[channel] as f32;
                let (w1, rest) = (self.w1 as f32, (64 * self.n - self.w1) as f32);
                [mean - (q * w1) * over, mean + (q * rest) * over]
            };
            targets[0][channel] = low.clamp(0.0, 255.0);
            targets[1][channel] = high.clamp(0.0, 255.0);
        }
        targets
    }
}

/// Two endpoints as stored, and as the decoder widens them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Ends {
    /// Each end's stored value in each channel.
    stored: [[u8; 4]; 2],
    /// Each end's value in each channel, widened to eight bits.
    wide: [[u8; 4]; 2],
    /// Each end's P-bit.
    p: [u8; 2],
}

impl Plane<'_> {
    /// Each channel's weight in the uniform metric's units, as the
    /// predictor reads it: exact.
    fn floats(&self) -> [f32; 4] {
        crate::bc7::encode::weigh::floats(&self.weight, self.shift)
    }

    /// The values an index can take.
    #[cfg(test)]
    const fn levels(&self) -> usize {
        1 << self.index_bits
    }

    /// The channels the plane interpolates.
    fn channels(&self) -> &[usize] {
        &self.channels[..self.count]
    }

    /// The settings the two ends' P-bits can take.
    const fn settings(&self) -> &'static [[u8; 2]] {
        match self.p {
            PBits::None => &[[0, 0]],
            _ if self.p_one => &[[1, 1]],
            PBits::Endpoint => &[[0, 0], [0, 1], [1, 0], [1, 1]],
            PBits::Subset => &[[0, 0], [1, 1]],
        }
    }

    /// The two values an endpoint's channel can take beside `value`, over
    /// the P-bit `p` where the mode has P-bits: the greatest at `value` or
    /// under it and the next above, each as it is stored and as it widens.
    /// Where there is none on one side, both are the nearest there is.
    ///
    /// Read from [`BESIDE`], which [`beside`] made when the crate was
    /// compiled, for every precision a mode has.
    fn beside(&self, value: u8, p: u8) -> [(u8, u8); 2] {
        let paired = self.p != PBits::None;
        let precision = self.bits + u8::from(paired);
        let [under, under_wide, over, over_wide] = if (5..=8).contains(&precision) {
            BESIDE[usize::from(row(precision, paired, p)) % BESIDE.len()][usize::from(value)]
        } else {
            beside(value, precision, paired, p)
        };
        [(under, under_wide), (over, over_wide)]
    }

    /// The stored value under the P-bit `p` that decodes to `value`, 0 or
    /// 255, and that value; nothing where the P-bit cannot reach it.
    fn pinned(&self, value: u8, p: u8) -> Option<(u8, u8)> {
        if self.p != PBits::None && p != u8::from(value == 255) {
            return None;
        }
        let stored = if value == 255 {
            ((1u16 << self.bits) - 1) as u8
        } else {
            0
        };
        Some((stored, value))
    }

    /// The alpha the pixel `pixel` must decode to under exact extremes,
    /// where it must: a pixel of the image whose alpha is 0 or 255.
    fn exact_at(&self, values: &[[u8; 16]; 4], pixel: usize) -> Option<u8> {
        if !self.keep.exact || self.stats.mask >> pixel & 1 == 0 {
            return None;
        }
        match values[3][pixel] {
            value @ (0 | 255) => Some(value),
            _ => None,
        }
    }

    /// Each pixel that must keep its extreme alpha moved to the level that
    /// decodes nearest it of those that keep it, where there is one.
    fn restrict(&self, ends: &Ends, values: &[[u8; 16]; 4], indices: &mut [u8; 16]) {
        let weights = tables::weights(self.index_bits);
        for (pixel, index) in indices.iter_mut().enumerate() {
            if self.mask >> pixel & 1 == 0 {
                continue;
            }
            let Some(alpha) = self.exact_at(values, pixel) else {
                continue;
            };
            let mut best: Option<(usize, u64)> = None;
            for (level, &w) in weights.iter().enumerate() {
                let w = u32::from(w);
                let mut error = 0;
                let mut exact = true;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let (low, high) = (
                        u32::from(ends.wide[0][channel]),
                        u32::from(ends.wide[1][channel]),
                    );
                    let decoded = (((64 - w) * low + w * high + 32) >> 6) as u8;
                    exact &= channel != self.keep.at || decoded == alpha;
                    let difference = u64::from(decoded.abs_diff(values[source][pixel]));
                    error += u64::from(self.weight[source]) * difference * difference;
                }
                if exact && best.is_none_or(|(_, least)| error < least) {
                    best = Some((level, error));
                }
            }
            if let Some((level, _)) = best {
                *index = level as u8;
            }
        }
    }

    /// What exact extremes ask of the plane over the pixels of `mask`.
    fn keep_of(&self, mask: u16) -> Keep {
        // Alpha of no weight is free.
        if self.weight[3] == 0 {
            return Keep::NONE;
        }
        let Some(at) = self.channels().iter().position(|&channel| channel == 3) else {
            return Keep::NONE;
        };
        // The pixels at 255 and at 0, a bit each, without a branch a pixel.
        let (mut at_high, mut at_low) = (0u16, 0u16);
        for (pixel, &alpha) in self.stats.x[3].iter().enumerate() {
            at_high |= u16::from(alpha == 255) << pixel;
            at_low |= u16::from(alpha == 0) << pixel;
        }
        let (at_high, at_low) = (at_high & mask, at_low & mask);
        let (high, low) = (at_high != 0, at_low != 0);
        let other = mask & !(at_high | at_low) != 0;
        if !high && !low {
            return Keep::NONE;
        }
        let every = match (high, low, other) {
            (true, false, false) => Some(255),
            (false, true, false) => Some(0),
            _ => None,
        };
        Keep {
            at,
            high,
            low,
            every,
            exact: false,
        }
    }

    /// The endpoints nearest the real `targets` under the P-bits `p`, and
    /// their form, each channel's by its weight: see the module's account.
    /// [`Plane::solve`] finds the same for every setting at once; this is
    /// what it is held to.
    #[cfg(test)]
    fn quantise(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
        p: [u8; 2],
    ) -> (Ends, f32) {
        let mut ends = Ends {
            p,
            ..Ends::default()
        };
        // Exact extremes pin alpha's ends, the higher in alpha to 255 and
        // the other to 0, as the subset holds them; a setting of the
        // P-bits that cannot reach them is no fit at all.
        let wanted = if self.keep.active() {
            let at = self.keep.at;
            self.keep
                .wanted(usize::from(targets[0][at] <= targets[1][at]))
        } else {
            [None; 2]
        };
        let mut total = 0.0;
        for (channel, &source) in self.channels().iter().enumerate() {
            let (first, second) = (targets[0][channel], targets[1][channel]);
            let mut low = self.beside(first as u8, p[0]);
            let mut high = self.beside(second as u8, p[1]);
            if channel == self.keep.at {
                for (end, wanted) in wanted.iter().enumerate() {
                    let Some(value) = *wanted else {
                        continue;
                    };
                    let Some(code) = self.pinned(value, p[end]) else {
                        return (ends, f32::INFINITY);
                    };
                    if end == 0 {
                        low = [code; 2];
                    } else {
                        high = [code; 2];
                    }
                }
            }
            // The pair farthest apart first, so that it is kept where
            // another is as good.
            let pairs = if first <= second {
                [(0, 1), (0, 0), (1, 1), (1, 0)]
            } else {
                [(1, 0), (0, 0), (1, 1), (0, 1)]
            };
            // The form is a term of each end and one of both: each end's
            // made once for its two values, in the same order.
            let [a, twice_b, g, q] = sums.factors(channel);
            let e0 = low.map(|(_, wide)| (sums.n * i64::from(wide) - sum[channel]) as f32);
            let e1 = high.map(|(_, wide)| (sums.n * i64::from(wide) - sum[channel]) as f32);
            let first = e0.map(|e0| e0 * (g * e0 + q));
            let second = e1.map(|e1| e1 * (a * e1 - q));
            let mut least = f32::INFINITY;
            for (l, h) in pairs {
                let form = first[l] + twice_b * e0[l] * e1[h] + second[h];
                debug_assert_eq!(form, sums.form(channel, e0[l], e1[h]));
                if form < least {
                    least = form;
                    ends.stored[0][channel] = low[l].0;
                    ends.stored[1][channel] = high[h].0;
                    ends.wide[0][channel] = low[l].1;
                    ends.wide[1][channel] = high[h].1;
                }
            }
            total += self.weight[source] as f32 * least;
        }
        (ends, total)
    }

    /// The form of `ends` under `sums`, each channel's by its weight.
    #[cfg(any(feature = "unstable-measure", test))]
    fn form(&self, sums: &Sums, sum: &[i64; 4], ends: &Ends) -> f32 {
        let mut total = 0.0;
        for (channel, &source) in self.channels().iter().enumerate() {
            let e0 = (sums.n * i64::from(ends.wide[0][channel]) - sum[channel]) as f32;
            let e1 = (sums.n * i64::from(ends.wide[1][channel]) - sum[channel]) as f32;
            total += self.weight[source] as f32 * sums.form(channel, e0, e1);
        }
        total
    }

    /// The sums of the assignment `indices` over the pixels of `mask`.
    ///
    /// Each pixel's weight is 0 outside the mask, so that each sum is over
    /// all sixteen lanes. Every sum fits 32 bits: `W1` is at most 1,024,
    /// `W2` 65,536 and each `w * x` 261,120.
    #[cfg(any(feature = "unstable-measure", test))]
    fn sums(&self, indices: &[u8; 16], mask: u16, sum: &[i64; 4]) -> Sums {
        match self.count {
            1 => self.sums_of::<1>(indices, mask, mask.count_ones(), sum),
            2 => self.sums_of::<2>(indices, mask, mask.count_ones(), sum),
            3 => self.sums_of::<3>(indices, mask, mask.count_ones(), sum),
            _ => self.sums_of::<4>(indices, mask, mask.count_ones(), sum),
        }
    }

    /// [`Plane::sums`] for a plane of `N` channels, the pixels of `mask`
    /// being `n`.
    ///
    /// The sums are moments of four planes of sixteen ([`moments_into`]):
    /// each pixel's weight, 0 outside the mask, and the plane's first three
    /// channels. The weights' sum is `W1`, their products with themselves
    /// `W2` and with each channel each `w * x`; a fourth channel's are by
    /// the pixel. Made so, the compiler makes each sum sixteen lanes at a
    /// time, which, written for themselves, the sums are not: with the
    /// planes' other products, which nothing reads, they cost less.
    ///
    /// [`moments_into`]: super::stats::moments_into
    #[inline(always)]
    fn sums_of<const N: usize>(
        &self,
        indices: &[u8; 16],
        mask: u16,
        n: u32,
        sum: &[i64; 4],
    ) -> Sums {
        let weights = &PADDED[usize::from(self.index_bits - 2) % 3];
        let x = &self.stats.x;
        let mut planes = [[0u8; 16]; 4];
        for (pixel, w) in planes[0].iter_mut().enumerate() {
            *w = weights[usize::from(indices[pixel] & 15)] * u8::from(mask >> pixel & 1 != 0);
        }
        for (plane, &channel) in planes[1..].iter_mut().zip(&self.channels[..N.min(3)]) {
            *plane = x[channel & 3];
        }
        let mut moments = super::stats::Moments::default();
        super::stats::moments_into(&planes, 0, &mut moments);
        let products = &moments.products;
        let mut wx = [0i64; 4];
        for (wx, &pair) in wx.iter_mut().zip(&PAIR[0][1..]) {
            *wx = i64::from(products[pair]);
        }
        if N == 4 {
            let mut fourth = 0;
            for (&w, &x) in planes[0].iter().zip(&x[self.channels[3] & 3]) {
                fourth += u32::from(w) * u32::from(x);
            }
            wx[3] = i64::from(fourth);
        }
        let mut sums = Sums {
            n: i64::from(n),
            w1: i64::from(moments.sum[0]),
            w2: i64::from(products[PAIR[0][0]]),
            ..Sums::default()
        };
        for channel in 0..N {
            sums.q[channel] = sums.n * wx[channel] - sum[channel] * sums.w1;
        }
        sums
    }

    /// The endpoints for the assignment `sums` are of, under each setting
    /// of the P-bits, each with its form: those nearest the real ones
    /// ([`Sums::targets_of`]) as `Plane::quantise` finds them for one
    /// setting, and in the same whole numbers.
    ///
    /// An end's two values beside its real one, and its term of the form,
    /// follow from that end's own P-bit alone, so they are made once for
    /// each P-bit it can have and shared by every setting that has it. A
    /// setting that cannot reach the alpha exact extremes pin is no fit at
    /// all: its form is the greatest number, and its endpoints whatever
    /// they were when that was found.
    #[cfg(any(feature = "unstable-measure", test))]
    fn solve(&self, sums: &Sums, sum: &[i64; 4]) -> ([(Ends, f32); 4], usize) {
        match self.count {
            1 => self.solve_of::<1>(sums, sum),
            2 => self.solve_of::<2>(sums, sum),
            3 => self.solve_of::<3>(sums, sum),
            _ => self.solve_of::<4>(sums, sum),
        }
    }

    /// [`Plane::solve`] for a plane of `N` channels.
    #[cfg(any(feature = "unstable-measure", test))]
    #[inline(always)]
    fn solve_of<const N: usize>(&self, sums: &Sums, sum: &[i64; 4]) -> ([(Ends, f32); 4], usize) {
        let targets = sums.targets_of::<N>(sum);
        let settings = self.settings();
        let mut all = [(Ends::default(), 0.0f32); 4];
        if let [p] = settings
            && !self.keep.active()
        {
            // One setting and nothing pinned, as most planes are: each
            // channel straight through.
            all[0] = self.solve_one::<N>(sums, sum, &targets, *p);
        } else {
            all = self.solve_each::<N>(sums, sum, &targets);
        }
        (all, settings.len())
    }

    /// The row of [`BESIDE`] for the plane's codes over the P-bit `p`.
    fn row(&self, p: u8) -> &'static [[u8; 4]; 256] {
        let paired = self.p != PBits::None;
        let precision = self.bits + u8::from(paired);
        debug_assert!(
            (5..=8).contains(&precision),
            "every mode's codes have a row"
        );
        &BESIDE[usize::from(row(precision.clamp(5, 8), paired, p)) % BESIDE.len()]
    }

    /// [`Plane::solve`] for every setting of the P-bits, with alpha pinned
    /// where exact extremes ask, each end's values read from [`BESIDE`].
    ///
    /// Each end's two values, their measure about the mean and their terms
    /// follow from the end's own P-bit, and so does whether it can be
    /// pinned: all are made for each P-bit first, and each setting then
    /// only scores its four pairs. A setting that cannot reach the alpha
    /// pinned is no fit, its form the greatest number, as in the general
    /// way; its endpoints are never read.
    fn solve_each<const N: usize>(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
    ) -> [(Ends, f32); 4] {
        match self.p {
            PBits::None => self.solve_settings::<N, 2>(sums, sum, targets),
            _ if self.p_one => self.solve_settings::<N, 3>(sums, sum, targets),
            PBits::Endpoint => self.solve_settings::<N, 0>(sums, sum, targets),
            PBits::Subset => self.solve_settings::<N, 1>(sums, sum, targets),
        }
    }

    /// [`Plane::solve_each`] for the settings of one kind of P-bits,
    /// `KIND` a row of [`SETTINGS`]: each setting's pair of P-bits is then
    /// known where the code is made, and every value is read from a fixed
    /// place.
    #[inline(never)]
    fn solve_settings<const N: usize, const KIND: usize>(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
    ) -> [(Ends, f32); 4] {
        let settings = &SETTINGS[KIND][..SETTING_COUNTS[KIND]];
        debug_assert_eq!(settings, self.settings());
        // A row of the table for each P-bit; without P-bits, both the same.
        let rows = [self.row(0), self.row(u8::from(self.p != PBits::None))];
        // Each end's pinned code under each P-bit, where exact extremes pin
        // it, and the settings that cannot reach what is pinned.
        let mut pins = [[None; 2]; 2];
        let mut dead = [false; 4];
        if self.keep.active() {
            let at = self.keep.at;
            let wanted = self
                .keep
                .wanted(usize::from(targets[0][at] <= targets[1][at]));
            for end in 0..2 {
                pins[end] = [0, 1].map(|bit| wanted[end].and_then(|v| self.pinned(v, bit)));
            }
            for (dead, &p) in dead.iter_mut().zip(settings) {
                for end in 0..2 {
                    *dead |= wanted[end].is_some() && pins[end][usize::from(p[end] & 1)].is_none();
                }
            }
        }
        let mut all = [(Ends::default(), 0.0f32); 4];
        for (fit, &p) in all.iter_mut().zip(settings) {
            fit.0.p = p;
        }
        for channel in 0..N {
            let (first, second) = (targets[0][channel], targets[1][channel]);
            // Under each P-bit, each end's two values, as stored and as
            // they widen: `[under, under widened, over, over widened]`.
            let mut low = rows.map(|row| row[usize::from(first as u8)]);
            let mut high = rows.map(|row| row[usize::from(second as u8)]);
            // Exact extremes pin alpha's ends, the higher in alpha to 255
            // and the other to 0, as the subset holds them.
            if channel == self.keep.at {
                for bit in 0..2 {
                    if let Some((code, wide)) = pins[0][bit] {
                        low[bit] = [code, wide, code, wide];
                    }
                    if let Some((code, wide)) = pins[1][bit] {
                        high[bit] = [code, wide, code, wide];
                    }
                }
            }
            let total = sum[channel];
            let [a, twice_b, g, q] = sums.factors(channel);
            let e = |wide: u8| (sums.n * i64::from(wide) - total) as f32;
            let e0 = low.map(|values| [e(values[1]), e(values[3])]);
            let e1 = high.map(|values| [e(values[1]), e(values[3])]);
            // Each end's own terms, `g * e0^2 + q * e0` and `a * e1^2 - q *
            // e1`, and the factor of the term of both.
            let t0 = e0.map(|pair| pair.map(|e0| e0 * (g * e0 + q)));
            let t1 = e1.map(|pair| pair.map(|e1| e1 * (a * e1 - q)));
            let cross = e0.map(|pair| pair.map(|e0| twice_b * e0));
            let turn = first > second;
            let weight = self.weight[self.channels[channel] & 3] as f32;
            for (setting, fit) in all[..settings.len()].iter_mut().enumerate() {
                let p = SETTINGS[KIND][setting];
                let (p0, p1) = (usize::from(p[0] & 1), usize::from(p[1] & 1));
                let form = |l: usize, h: usize| t0[p0][l] + cross[p0][l] * e1[p1][h] + t1[p1][h];
                let forms = [[form(0, 0), form(0, 1)], [form(1, 0), form(1, 1)]];
                let (least, l, h) = least_pair(forms, turn);
                debug_assert_eq!(least, sums.form(channel, e0[p0][l], e1[p1][h]));
                let (under, over) = (pair_of(low[p0], l), pair_of(high[p1], h));
                fit.0.stored[0][channel] = under[0];
                fit.0.wide[0][channel] = under[1];
                fit.0.stored[1][channel] = over[0];
                fit.0.wide[1][channel] = over[1];
                fit.1 += weight * least;
            }
        }
        // A setting that is no fit is the greatest number.
        for (fit, &dead) in all.iter_mut().zip(&dead) {
            if dead {
                fit.1 = f32::INFINITY;
            }
        }
        all
    }

    /// [`Plane::solve`] under the one setting `p` of the P-bits, both ends'
    /// alike, with nothing pinned, for a plane of `N` channels: each
    /// channel's two values beside each real end read from [`BESIDE`], and
    /// the four pairs scored in the same whole numbers, the first of those
    /// as good kept.
    fn solve_one<const N: usize>(
        &self,
        sums: &Sums,
        sum: &[i64; 4],
        targets: &[[f32; 4]; 2],
        p: [u8; 2],
    ) -> (Ends, f32) {
        let beside = self.row(p[0]);
        let mut ends = Ends {
            p,
            ..Ends::default()
        };
        let mut total = 0.0;
        for channel in 0..N {
            let (first, second) = (targets[0][channel], targets[1][channel]);
            let low = beside[usize::from(first as u8)];
            let high = beside[usize::from(second as u8)];
            let [a, twice_b, g, q] = sums.factors(channel);
            let e = |wide: u8| (sums.n * i64::from(wide) - sum[channel]) as f32;
            let e0 = [e(low[1]), e(low[3])];
            let e1 = [e(high[1]), e(high[3])];
            let t0 = e0.map(|e0| e0 * (g * e0 + q));
            let t1 = e1.map(|e1| e1 * (a * e1 - q));
            let cross = e0.map(|e0| twice_b * e0);
            let form = |l: usize, h: usize| t0[l] + cross[l] * e1[h] + t1[h];
            let forms = [[form(0, 0), form(0, 1)], [form(1, 0), form(1, 1)]];
            let (least, l, h) = least_pair(forms, first > second);
            debug_assert_eq!(
                least,
                sums.form(channel, e0[l], e1[h]),
                "the form of the pair kept"
            );
            let (under, over) = (pair_of(low, l), pair_of(high, h));
            ends.stored[0][channel] = under[0];
            ends.wide[0][channel] = under[1];
            ends.stored[1][channel] = over[0];
            ends.wide[1][channel] = over[1];
            total += self.weight[self.channels[channel] & 3] as f32 * least;
        }
        (ends, total)
    }

    /// Spreads the index levels over `low` to `high` along the axis and
    /// gives each pixel, at its place `at`, the level it is nearest: the
    /// count of the midpoints between levels that lie under it.
    fn spread(&self, at: &[f32; 16], low: f32, high: f32) -> [u8; 16] {
        match self.index_bits {
            2 => spread::<2>(at, low, high),
            3 => spread::<3>(at, low, high),
            _ => spread::<4>(at, low, high),
        }
    }

    /// Each pixel's index against the endpoints `ends`: the level whose
    /// point on the line between them is nearest the pixel's projection
    /// on it, the lower of two as near. `values` are the pixels'.
    fn along(&self, ends: &Ends, values: &[[u8; 16]; 4]) -> [u8; 16] {
        let weights = tables::weights(self.index_bits);
        let mut step = [0i64; 4];
        let mut length = 0;
        for (channel, &source) in self.channels().iter().enumerate() {
            let d = i64::from(ends.wide[1][channel]) - i64::from(ends.wide[0][channel]);
            step[channel] = i64::from(self.weight[source]) * d;
            length += step[channel] * d;
        }
        let mut indices = [0; 16];
        if length == 0 {
            if self.keep.exact {
                self.restrict(ends, values, &mut indices);
            }
            return indices;
        }
        let mut at = [0i64; 16];
        for (channel, &source) in self.channels().iter().enumerate() {
            let from = i64::from(ends.wide[0][channel]);
            for (at, &value) in at.iter_mut().zip(&values[source]) {
                *at += step[channel] * (i64::from(value) - from);
            }
        }
        for pair in weights.windows(2) {
            let middle = i64::from(pair[0] + pair[1]) * length;
            for (index, &at) in indices.iter_mut().zip(&at) {
                *index += u8::from(128 * at > middle);
            }
        }
        if self.keep.exact {
            self.restrict(ends, values, &mut indices);
        }
        indices
    }

    /// Each pixel's index against the endpoints `ends`: the level that
    /// decodes nearest the pixel, the lowest of those as near. `values` are
    /// the pixels'. With them, the squared error of the subset's pixels
    /// that the image has as they then decode, each channel's by its
    /// weight; or nothing, as soon as that error reaches `bound`.
    ///
    /// Only the subset's pixels are given indices; the others' are 0. A
    /// pixel at a time, so that a fit that cannot be picked, its error
    /// already at the least so far, stops early: which it is, and so what
    /// the fit picks, is the same as with the whole error.
    ///
    /// # Fewer levels, the same answer
    ///
    /// Not every level need be tried. With `u` the step from one endpoint
    /// to the other as they decode, `L` its squared length and `t` the
    /// pixel's projection on it from the first endpoint (each sum over the
    /// channels by their weights, so all whole numbers), a level of weight
    /// `W` lies `W * L / 64` along the line before rounding, and the
    /// decoder's rounding moves each channel of it by half a code value
    /// at most. So 64 times the pixel's offset from the level, projected on
    /// `u`, is at least `G = |64 * t - W * L| - R`, with `R` 32 times the
    /// sum of the weighted `|u|`, and the level's error is at least
    /// `G^2 / (4096 * L)`, by Cauchy and Schwarz. The search starts at the
    /// level nearest the projection and goes out on each side until that
    /// bound passes the least error found: past it every level is farther
    /// still, `W` being in order, and so worse. A level is passed over only
    /// where its error must be over the least, never as good, so the lowest
    /// of the levels as near is still the one found. The test against
    /// every level is `nearest_every`.
    fn nearest(&self, ends: &Ends, values: &[[u8; 16]; 4], bound: u64) -> Option<([u8; 16], u64)> {
        match self.count {
            1 => self.nearest_of::<1>(ends, values, bound),
            2 => self.nearest_of::<2>(ends, values, bound),
            3 => self.nearest_of::<3>(ends, values, bound),
            _ => self.nearest_of::<4>(ends, values, bound),
        }
    }

    /// [`Plane::nearest`] for a plane of `N` channels.
    fn nearest_of<const N: usize>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        bound: u64,
    ) -> Option<([u8; 16], u64)> {
        let weights = tables::weights(self.index_bits);
        let levels = weights.len();
        // What each level decodes to in each channel, and each channel's
        // weight.
        let palette = palette::<N>(ends, self.index_bits);
        let mut weight = [0u64; N];
        let mut step = [0i64; N];
        let mut low = [0i64; N];
        let mut length = 0i64;
        let mut reach = 0i64;
        for channel in 0..N {
            let source = self.channels[channel];
            let (first, last) = (
                u32::from(ends.wide[0][channel]),
                u32::from(ends.wide[1][channel]),
            );
            weight[channel] = u64::from(self.weight[source]);
            let w = i64::from(self.weight[source]);
            let u = i64::from(last) - i64::from(first);
            step[channel] = w * u;
            low[channel] = i64::from(first);
            length += w * u * u;
            reach += 32 * w * u.abs();
        }
        // Where each level lies along the line, and each midpoint between
        // two of the lower half ([`folded`]), times 64 and the squared
        // length: the same for every pixel.
        let mut place = [0i64; 16];
        for level in 0..levels {
            place[level] = i64::from(weights[level]) * length;
        }
        let top = levels - 1;
        let half = top / 2;
        let mut middle = [0i64; 8];
        for (level, middle) in middle.iter_mut().enumerate().take(half) {
            *middle = i64::from(weights[level] + weights[level + 1]) * length;
        }
        let scale = 4096 * (length as u128);
        let error_of = |level: usize, x: &[u8; N]| -> u64 {
            let mut error = 0;
            for channel in 0..N {
                let difference = u64::from(palette[channel][level].abs_diff(x[channel]));
                error += weight[channel] * difference * difference;
            }
            error
        };
        let present = self.mask & self.stats.mask;
        let mut indices = [0; 16];
        let mut total = 0;
        for pixel in 0..16 {
            if self.mask >> pixel & 1 == 0 {
                continue;
            }
            let x: [u8; N] = core::array::from_fn(|channel| values[self.channels[channel]][pixel]);
            // Under exact extremes, of the levels that keep the pixel's
            // alpha, the nearest.
            let kept = self.exact_at(values, pixel).and_then(|alpha| {
                let mut best: Option<(usize, u64)> = None;
                for (level, &value) in palette[self.keep.at][..levels].iter().enumerate() {
                    if value == alpha {
                        let error = error_of(level, &x);
                        if best.is_none_or(|(_, least)| error < least) {
                            best = Some((level, error));
                        }
                    }
                }
                best
            });
            let (index, least) = if let Some(kept) = kept {
                kept
            } else if length == 0 {
                // Every level decodes alike where anything counts.
                (0, error_of(0, &x))
            } else {
                let mut along = 0i64;
                for channel in 0..N {
                    along += step[channel] * (i64::from(x[channel]) - low[channel]);
                }
                // The level nearest the projection, the lower of two as
                // near: the count of midpoints between levels under it.
                let start = folded(128 * along, length, &middle[..half], top);
                // The start and the level either side of it are tried
                // outright, held within the levels: one of them is most
                // often the nearest, and trying a level the bound would
                // pass over changes nothing, its error being over the
                // least. Of those as near, the lowest.
                let (below, above) = (start.saturating_sub(1), (start + 1).min(top));
                let mut index = below;
                let mut least = error_of(below, &x);
                for level in [start, above] {
                    let error = error_of(level, &x);
                    if error < least {
                        least = error;
                        index = level;
                    }
                }
                // Whether the bound passes `least` at `level`:
                // `G^2 > 4096 * L * least`.
                let beyond = |level: usize, least: u64| -> bool {
                    let gap = (64 * along - place[level]).abs() - reach;
                    gap > 0 && (gap as u128) * (gap as u128) > scale * u128::from(least)
                };
                for level in (0..below).rev() {
                    if beyond(level, least) {
                        break;
                    }
                    let error = error_of(level, &x);
                    // Below the rest, a level as near is the lower.
                    if error <= least {
                        least = error;
                        index = level;
                    }
                }
                for level in above + 1..levels {
                    if beyond(level, least) {
                        break;
                    }
                    let error = error_of(level, &x);
                    if error < least {
                        least = error;
                        index = level;
                    }
                }
                (index, least)
            };
            indices[pixel] = index as u8;
            if present >> pixel & 1 != 0 {
                total += least;
                if total >= bound {
                    return None;
                }
            }
        }
        Some((indices, total))
    }

    /// Each pixel's index against the endpoints `ends` by its projection
    /// on the line between them, as [`Plane::along`] gives it, and then
    /// whichever of that level and the next on the side of the projection
    /// decodes nearer the pixel, the lower of two as near; with the
    /// squared error of the subset's pixels that the image has as they
    /// then decode, each channel's by its weight. `values` are the
    /// pixels'.
    fn corrected(&self, ends: &Ends, values: &[[u8; 16]; 4]) -> ([u8; 16], u64) {
        match self.count {
            1 => self.corrected_shaped::<1>(ends, values),
            2 => self.corrected_shaped::<2>(ends, values),
            3 => self.corrected_shaped::<3>(ends, values),
            _ => self.corrected_shaped::<4>(ends, values),
        }
    }

    /// [`Plane::corrected`] for a plane of `N` channels.
    #[inline(always)]
    fn corrected_shaped<const N: usize>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        // In lanes where no pixel need keep its alpha and the weights are
        // small enough for every number to fit 32 bits.
        if !self.keep.exact {
            if N == 1 {
                return match self.index_bits {
                    2 => self.corrected_one::<2>(ends, values),
                    3 => self.corrected_one::<3>(ends, values),
                    _ => self.corrected_one::<4>(ends, values),
                };
            }
            let weights: [u32; N] =
                core::array::from_fn(|channel| self.weight[self.channels[channel] & 3]);
            if weights.iter().all(|&weight| weight == 1) {
                if N == 2 {
                    return match self.index_bits {
                        2 => self.corrected_two::<2>(ends, values),
                        3 => self.corrected_two::<3>(ends, values),
                        _ => self.corrected_two::<4>(ends, values),
                    };
                }
                return self.corrected_lanes::<N, true>(ends, values);
            }
            if weights.iter().sum::<u32>() <= LANE_WEIGHT {
                return self.corrected_lanes::<N, false>(ends, values);
            }
        }
        self.corrected_of::<N>(ends, values)
    }

    /// [`Plane::corrected`] for a plane of one channel of any weight that
    /// keeps no pixel's alpha, in 16-bit lanes.
    ///
    /// The pick needs only the two levels either side of the projection.
    /// Of the levels' points on the line, say `c` lie strictly under a
    /// pixel's projection: it lies past level `c - 1` and at or before
    /// level `c`. The level along the line is one of those two and the next
    /// level on the side of the projection is the other, and where the
    /// projection lies past an end, both are that end's level. So the index
    /// is whichever of the two decodes nearer, the lower of two as near, as
    /// [`Plane::corrected_lanes`] finds it. The lower level is carried by
    /// selects, level after level, and the pair's values are then decoded
    /// from their weights ([`pair_values`]): nothing is gathered from a
    /// table, and only the one level is carried along. (The levels' values
    /// carried as sums of masked steps are a reduction across the levels,
    /// which the compiler vectorises along the levels with horizontal adds.)
    ///
    /// Along one channel the projection is the pixel's own value: a point
    /// lies under it where `w * (e1 - e0) < 64 * (x - e0)`, both sides
    /// turned about where the second endpoint is the lower, and every
    /// number within 16 bits. The weight scales the error alone, and a
    /// weight of 0 leaves every index at 0, as a line of no length does.
    #[inline(never)]
    fn corrected_one<const BITS: u8>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        let weights = tables::weights(BITS);
        let top = weights.len() - 1;
        let source = self.channels[0] & 3;
        let weight = u64::from(self.weight[source]);
        if weight == 0 {
            return ([0; 16], 0);
        }
        let x = values[source].map(i16::from);
        let from = i16::from(ends.wide[0][0]);
        let d = i16::from(ends.wide[1][0]) - from;
        let (sign, reach) = (d.signum(), d.abs());
        let place = x.map(|x| 64 * sign * (x - from));
        // The lower of the pair by selects under masks of all ones or none,
        // level after level: each point passed moves it up one, so that the
        // last passed holds it.
        let mut lower = [0i16; 16];
        for (level, &w) in weights.iter().enumerate() {
            let point = i16::from(w) * reach;
            for pixel in 0..16 {
                let past = -i16::from(place[pixel] > point);
                lower[pixel] = (level as i16 & past) | (lower[pixel] & !past);
            }
        }
        // The upper the next where any point is passed, and both values by
        // the format's interpolation, their weights by its rounding.
        let (low, high) = pair_values(&lower, &place, top as i16, BITS, from, d);
        let inside = lanes(self.mask);
        let present = lanes(self.mask & self.stats.mask);
        let mut indices = [0u8; 16];
        let mut offs = [0i16; 16];
        for pixel in 0..16 {
            let (under, over) = (low[pixel] - x[pixel], high[pixel] - x[pixel]);
            let take = -i16::from(over.abs() < under.abs());
            indices[pixel] = ((lower[pixel] - take) & inside[pixel]) as u8;
            offs[pixel] = ((over & take) | (under & !take)) & present[pixel];
        }
        let total: u32 = offs
            .iter()
            .map(|&off| u32::from((off as u16).wrapping_mul(off as u16)))
            .sum();
        (indices, weight * u64::from(total))
    }

    /// [`Plane::corrected`] for a plane of two channels of weight 1 that
    /// keeps no pixel's alpha, by the pair either side of the projection as
    /// [`Plane::corrected_one`] finds it: the projections and the points in
    /// 32-bit lanes, the levels, weights and values in 16-bit lanes.
    #[inline(never)]
    fn corrected_two<const BITS: u8>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        let weights = tables::weights(BITS);
        let top = weights.len() - 1;
        let x = [0, 1].map(|channel| values[self.channels[channel] & 3].map(i16::from));
        let from = [0, 1].map(|channel| i16::from(ends.wide[0][channel]));
        let d = [0, 1].map(|channel| i16::from(ends.wide[1][channel]) - from[channel]);
        let length = i32::from(d[0]) * i32::from(d[0]) + i32::from(d[1]) * i32::from(d[1]);
        let mut place = [0i32; 16];
        for pixel in 0..16 {
            let along = i32::from(d[0]) * i32::from(x[0][pixel] - from[0])
                + i32::from(d[1]) * i32::from(x[1][pixel] - from[1]);
            place[pixel] = 64 * along;
        }
        // The lower of the pair by selects, level after level, and the
        // upper the next where any point is passed; their weights by the
        // format's rounding and their values by its interpolation, in
        // 16-bit lanes, rather than each level's values carried along.
        let mut lower = [0i16; 16];
        for (level, &w) in weights.iter().enumerate() {
            let point = i32::from(w) * length;
            for pixel in 0..16 {
                let past = -i16::from(place[pixel] > point);
                lower[pixel] = (level as i16 & past) | (lower[pixel] & !past);
            }
        }
        let mut low = [[0i16; 16]; 2];
        let mut high = [[0i16; 16]; 2];
        for channel in 0..2 {
            (low[channel], high[channel]) =
                pair_values(&lower, &place, top as i16, BITS, from[channel], d[channel]);
        }
        let inside = lanes(self.mask);
        let present = lanes(self.mask & self.stats.mask);
        let mut indices = [0u8; 16];
        let mut errors = [0i32; 16];
        for pixel in 0..16 {
            let square = |v: i16| i32::from(v) * i32::from(v);
            let under = square(low[0][pixel] - x[0][pixel]) + square(low[1][pixel] - x[1][pixel]);
            let over = square(high[0][pixel] - x[0][pixel]) + square(high[1][pixel] - x[1][pixel]);
            let take = -i32::from(over < under);
            indices[pixel] = ((lower[pixel] - take as i16) & inside[pixel]) as u8;
            errors[pixel] = ((over & take) | (under & !take)) & i32::from(present[pixel]);
        }
        let total: i32 = errors.iter().sum();
        (indices, total as u64)
    }

    /// [`Plane::corrected_of`] in sixteen lanes of whole numbers within 32
    /// bits, for a plane whose channels' weights sum to at most
    /// [`LANE_WEIGHT`] and that keeps no pixel's alpha: the same indices
    /// and the same error, each step taken for every pixel before the next,
    /// with no branch on a pixel. `UNIT` says every weight is 1.
    ///
    /// The level along the line and the side of it the projection lies on
    /// come from one count. Of the lower half's points of the levels,
    /// `2 * w * L` each, and the midpoints between them, `(w + w') * L`,
    /// which alternate, the count of those under the (folded) projection
    /// times 128 is twice the level and one more where the projection is
    /// past the level's own point. Turned about the middle, a projection
    /// past a point is one at or before the point it mirrors, so the side
    /// is turned too.
    ///
    /// The compiler makes vector code of each step only after the link,
    /// with thin LTO: the library's own assembly shows none of it. Kept
    /// apart from its caller, so that the eight forms are not all inlined
    /// into one.
    #[inline(never)]
    fn corrected_lanes<const N: usize, const UNIT: bool>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        let weights = tables::weights(self.index_bits);
        let top = weights.len() as i32 - 1;
        let half = weights.len() / 2 - 1;
        // Each channel's pixels, its weight, its first endpoint and the
        // step to the second. A channel's number is under 4, which the
        // bounds need not check.
        let planes: [&[u8; 16]; N] =
            core::array::from_fn(|channel| &values[self.channels[channel] & 3]);
        let mut weight = [0i32; N];
        let mut first = [0i16; N];
        let mut span = [0i16; N];
        let mut length = 0i32;
        for channel in 0..N {
            weight[channel] = self.weight[self.channels[channel] & 3] as i32;
            first[channel] = i16::from(ends.wide[0][channel]);
            span[channel] = i16::from(ends.wide[1][channel]) - first[channel];
            let d = i32::from(span[channel]);
            length += by::<UNIT>(weight[channel], d * d);
        }
        // Each pixel's projection from the first endpoint, times 128.
        let mut place = [0i32; 16];
        for channel in 0..N {
            let (from, d) = (first[channel], i32::from(span[channel]));
            for (place, &x) in place.iter_mut().zip(planes[channel]) {
                *place += by::<UNIT>(weight[channel], d * i32::from(i16::from(x) - from));
            }
        }
        // Turned about the middle where past it.
        let (middle, wide) = (64 * length, 128 * length + 1);
        let mut high = [0i32; 16];
        let mut turned = [0i32; 16];
        for pixel in 0..16 {
            let place = 128 * place[pixel];
            let past = place > middle;
            high[pixel] = i32::from(past);
            turned[pixel] = if past { wide - place } else { place };
        }
        let mut count = [0i32; 16];
        for level in 0..=half {
            let point = 2 * i32::from(weights[level]) * length;
            for (count, &turned) in count.iter_mut().zip(&turned) {
                *count += i32::from(turned > point);
            }
            if level < half {
                let between = i32::from(weights[level] + weights[level + 1]) * length;
                for (count, &turned) in count.iter_mut().zip(&turned) {
                    *count += i32::from(turned > between);
                }
            }
        }
        // The level, and the next on the side of the projection held
        // within the levels.
        let mut level = [0i32; 16];
        let mut other = [0i32; 16];
        for pixel in 0..16 {
            let folded = count[pixel] >> 1;
            let beyond = (count[pixel] & 1) != high[pixel];
            let at = if high[pixel] != 0 {
                top - folded
            } else {
                folded
            };
            level[pixel] = at;
            other[pixel] = if beyond {
                (at + 1).min(top)
            } else {
                (at - 1).max(0)
            };
        }
        // Each one's weight, in 16-bit lanes: `128 * k + top` is under
        // 2^11 and the factor under 2^14.
        let magic = WEIGHT_MAGIC[usize::from(self.index_bits - 2) % 3] as i16;
        let low_top = top as i16;
        let weight_of = |level: i32| -> i16 {
            let level = level as i16;
            ((i32::from(128 * level + low_top) * i32::from(magic)) >> 16) as i16
        };
        let near = level.map(weight_of);
        let far = other.map(weight_of);
        // Both levels' errors, as they decode.
        let mut least = [0i32; 16];
        let mut error = [0i32; 16];
        for channel in 0..N {
            let (from, d) = (first[channel], span[channel]);
            for pixel in 0..16 {
                let x = i16::from(planes[channel][pixel]);
                let a = (from + ((near[pixel] * d + 32) >> 6) - x) as u16;
                let b = (from + ((far[pixel] * d + 32) >> 6) - x) as u16;
                least[pixel] += by::<UNIT>(weight[channel], i32::from(a.wrapping_mul(a)));
                error[pixel] += by::<UNIT>(weight[channel], i32::from(b.wrapping_mul(b)));
            }
        }
        // Each pick by a select, no branch: the nearer, the lower of two
        // as near; the error of the subset's pixels the image has.
        let (mask, present) = (i32::from(self.mask), i32::from(self.mask & self.stats.mask));
        let mut chosen = [0i32; 16];
        let mut total = 0i32;
        for pixel in 0..16 {
            let (near, far) = (least[pixel], error[pixel]);
            #[expect(
                clippy::needless_bitwise_bool,
                reason = "lazy operators make branches, which spoil the lanes"
            )]
            let take = (far < near) | ((far == near) & (other[pixel] < level[pixel]));
            let index = if take { other[pixel] } else { level[pixel] };
            let error = if take { far } else { near };
            chosen[pixel] = if mask & 1 << pixel != 0 { index } else { 0 };
            total += if present & 1 << pixel != 0 { error } else { 0 };
        }
        let indices = chosen.map(|index| index as u8);
        (indices, total as u64)
    }

    /// [`Plane::corrected`] for a plane of `N` channels.
    fn corrected_of<const N: usize>(&self, ends: &Ends, values: &[[u8; 16]; 4]) -> ([u8; 16], u64) {
        let weights = tables::weights(self.index_bits);
        let levels = weights.len();
        // What each level decodes to in each channel, each channel's
        // weight, and each midpoint between levels along the line.
        let palette = palette::<N>(ends, self.index_bits);
        let mut weight = [0u64; N];
        let mut step = [0i64; N];
        let mut low = [0i64; N];
        let mut length = 0;
        for channel in 0..N {
            let source = self.channels[channel];
            let (first, last) = (
                u32::from(ends.wide[0][channel]),
                u32::from(ends.wide[1][channel]),
            );
            weight[channel] = u64::from(self.weight[source]);
            let d = i64::from(last) - i64::from(first);
            step[channel] = i64::from(self.weight[source]) * d;
            low[channel] = i64::from(first);
            length += step[channel] * d;
        }
        // The weights are symmetric, the last less one of them 64 less the
        // first and so on in, and so are the midpoints between them about
        // the middle one, 64: the lower half of them is all a pixel need be
        // counted against, its projection turned about where it lies past
        // the middle ([`folded`]).
        let top = levels - 1;
        let half = top / 2;
        let mut middle = [0i64; 8];
        for (level, middle) in middle.iter_mut().enumerate().take(half) {
            *middle = i64::from(weights[level] + weights[level + 1]) * length;
        }
        let error_of = |level: usize, x: &[u8; N]| -> u64 {
            let mut error = 0;
            for channel in 0..N {
                let difference = u64::from(palette[channel][level].abs_diff(x[channel]));
                error += weight[channel] * difference * difference;
            }
            error
        };
        let present = self.mask & self.stats.mask;
        let mut indices = [0; 16];
        let mut total = 0;
        for pixel in 0..16 {
            if self.mask >> pixel & 1 == 0 {
                continue;
            }
            let x: [u8; N] = core::array::from_fn(|channel| values[self.channels[channel]][pixel]);
            let kept = self.exact_at(values, pixel).and_then(|alpha| {
                let mut best: Option<(usize, u64)> = None;
                for (level, &value) in palette[self.keep.at][..levels].iter().enumerate() {
                    if value == alpha {
                        let error = error_of(level, &x);
                        if best.is_none_or(|(_, least)| error < least) {
                            best = Some((level, error));
                        }
                    }
                }
                best
            });
            let (index, least) = if let Some(kept) = kept {
                kept
            } else if length == 0 {
                (0, error_of(0, &x))
            } else {
                let mut at = 0;
                for channel in 0..N {
                    at += step[channel] * (i64::from(x[channel]) - low[channel]);
                }
                let level = folded(128 * at, length, &middle[..half], top);
                // The next level on the side of the projection, held
                // within the levels: where there is none, the level
                // itself, as near as itself and not lower, which changes
                // nothing. Both errors always, and each pick by a select,
                // since which way it goes is the pixel's own.
                let beyond = 64 * at > i64::from(weights[level]) * length;
                let other =
                    select_unpredictable(beyond, (level + 1).min(top), level.saturating_sub(1));
                let least = error_of(level, &x);
                let error = error_of(other, &x);
                let take = error < least || error == least && other < level;
                (
                    select_unpredictable(take, other, level),
                    select_unpredictable(take, error, least),
                )
            };
            indices[pixel] = index as u8;
            total += select_unpredictable(present >> pixel & 1 != 0, least, 0);
        }
        (indices, total)
    }

    /// The plainest fit there is of the plane's pixels: each channel's
    /// least and greatest value cut to the bits stored as the endpoints,
    /// both P-bits set, and each pixel at the index that decodes nearest
    /// it, the lowest of those as near; or nothing, as soon as its error
    /// reaches `bound`. A plane of no pixels has endpoints of nothing.
    pub(crate) fn plainest(&self, bound: u64) -> Option<Fitted> {
        let mask = self.mask & self.stats.mask;
        let ends = if mask == 0 {
            let wide = self.wide(0, 1);
            Ends {
                p: [1, 1],
                wide: [[wide; 4]; 2],
                ..Ends::default()
            }
        } else {
            self.bounds(mask, [1, 1])
        };
        let (indices, error) = self.nearest(&ends, &self.stats.x, bound)?;
        Some(Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        })
    }

    /// The places `at` of the first and the last pixel of `mask` along the
    /// axis `axis` ([`Tuning::packed`]): the axis by the channels'
    /// `weight` made whole numbers, its longest entry 2,048, and each
    /// pixel's product with it times sixteen and its number added, so that
    /// one least and one greatest of whole numbers find both pixels, the
    /// lower-numbered of the least alike and the higher of the greatest.
    #[cfg(any(feature = "unstable-measure", test))]
    fn extremes(
        &self,
        at: &[f32; 16],
        mask: u16,
        weight: &[f32; 4],
        axis: &[f32; 4],
    ) -> (f32, f32) {
        let mut scale = [0f32; 4];
        let mut most = 0f32;
        for (channel, &source) in self.channels().iter().enumerate() {
            scale[channel] = weight[source] * axis[channel];
            most = most.max(scale[channel].abs());
        }
        if most <= 0.0 || mask == 0 {
            return (0.0, 0.0);
        }
        let factor = 2048.0 / most;
        let whole: [i32; 4] = core::array::from_fn(|channel| (scale[channel] * factor) as i32);
        let (mut least, mut greatest) = (i32::MAX, i32::MIN);
        for pixel in 0..16 {
            if mask >> pixel & 1 == 0 {
                continue;
            }
            let mut dot = 0i32;
            for (channel, &source) in self.channels().iter().enumerate() {
                dot += whole[channel] * i32::from(self.stats.x[source][pixel]);
            }
            let key = dot * 16 + pixel as i32;
            least = least.min(key);
            greatest = greatest.max(key);
        }
        (at[(least & 15) as usize], at[(greatest & 15) as usize])
    }

    /// The pixels of the block as a fit of the subset of `moments` sees
    /// them: the image's own, and the subset's mean, rounded, where it
    /// has none.
    fn values(&self, moments: &super::stats::Moments) -> [[u8; 16]; 4] {
        let mean = mean(moments);
        let mut values = self.stats.x;
        for (values, mean) in values.iter_mut().zip(mean) {
            for (pixel, value) in values.iter_mut().enumerate() {
                if self.stats.mask >> pixel & 1 == 0 {
                    *value = mean;
                }
            }
        }
        values
    }

    /// The last indices against `ends` by the rule the tuning asks for,
    /// and their error; nothing as soon as the error reaches `bound`,
    /// where it is known as it goes.
    fn last(
        &self,
        tuning: &Tuning,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        bound: u64,
    ) -> Option<([u8; 16], u64)> {
        if tuning.exact_indices {
            self.nearest(ends, values, bound)
        } else if tuning.corrected {
            Some(self.corrected(ends, values))
        } else {
            Some((self.along(ends, values), 0))
        }
    }

    /// The fit of the subset straight from two of its pixels, `low` and
    /// `high`, as the two ends: each channel of each at the stored value
    /// nearest it, each end's P-bit the one that leaves it nearer, summed
    /// by the weights (0 of two as near), and the indices by the tuning's
    /// rule for the last ones. No axis and no least squares.
    pub(crate) fn between(&self, tuning: &Tuning, low: usize, high: usize) -> Fitted {
        debug_assert!(self.p != PBits::Subset, "each end's P-bit is its own");
        let mask = self.mask & self.stats.mask;
        let moments = self.stats.moments(mask);
        let values = self.values(&moments);
        let mut ends = Ends::default();
        for (end, pixel) in [low, high].into_iter().enumerate() {
            let mut least = u64::MAX;
            let options: &[u8] = match self.p {
                PBits::None => &[0],
                _ if self.p_one => &[1],
                _ => &[0, 1],
            };
            for &p in options {
                let mut stored = [0u8; 4];
                let mut wide = [0u8; 4];
                let mut total = 0;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let value = values[source][pixel];
                    let [under, over] = self.beside(value, p);
                    let (a, b) = (under.1.abs_diff(value), over.1.abs_diff(value));
                    let (code, d) = if b < a { (over, b) } else { (under, a) };
                    stored[channel] = code.0;
                    wide[channel] = code.1;
                    total += u64::from(self.weight[source]) * u64::from(d) * u64::from(d);
                }
                if total < least {
                    least = total;
                    ends.stored[end] = stored;
                    ends.wide[end] = wide;
                    ends.p[end] = p;
                }
            }
        }
        let Some((indices, error)) = self.last(tuning, &ends, &values, u64::MAX) else {
            unreachable!("no error reaches the greatest number");
        };
        let error = if tuning.exact_indices || tuning.corrected {
            error
        } else {
            self.measure(&ends, &indices, mask)
        };
        Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        }
    }

    /// The same as [`Plane::nearest`] with no bound, by trying every
    /// level: what it is held to.
    #[cfg(test)]
    fn nearest_every(&self, ends: &Ends, values: &[[u8; 16]; 4]) -> ([u8; 16], u64) {
        let weights = tables::weights(self.index_bits);
        let present = self.mask & self.stats.mask;
        let mut indices = [0; 16];
        let mut total = 0;
        for pixel in 0..16 {
            if self.mask >> pixel & 1 == 0 {
                continue;
            }
            let mut least = u64::MAX;
            for (level, &w) in weights.iter().enumerate() {
                let w = u32::from(w);
                let mut error = 0;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let (low, high) = (ends.wide[0][channel], ends.wide[1][channel]);
                    let decoded =
                        (((64 - w) * u32::from(low) + w * u32::from(high) + 32) >> 6) as u8;
                    let difference = u64::from(decoded.abs_diff(values[source][pixel]));
                    error += u64::from(self.weight[source]) * difference * difference;
                }
                if error < least {
                    least = error;
                    indices[pixel] = level as u8;
                }
            }
            if present >> pixel & 1 != 0 {
                total += least;
            }
        }
        (indices, total)
    }

    /// The stored value `stored` over the P-bit `p`, as the decoder
    /// widens it.
    fn wide(&self, stored: u8, p: u8) -> u8 {
        if self.p == PBits::None {
            widen(i32::from(stored), self.bits) as u8
        } else {
            widen(i32::from(stored) << 1 | i32::from(p), self.bits + 1) as u8
        }
    }

    /// The plainest endpoints there are under the P-bits `p`: each
    /// channel's least and greatest value over the pixels of `mask`, cut
    /// to the bits stored.
    fn bounds(&self, mask: u16, p: [u8; 2]) -> Ends {
        self.bounds_of(&self.range(mask), p)
    }

    /// Each channel's least and greatest value over the pixels of `mask`,
    /// cut to the bits stored: an end a row.
    ///
    /// Taking every pixel, those outside the mask as 255 for the least and
    /// 0 for the greatest, was slower: the compiler made sixteen spilled
    /// scalar masks of it, and most planes are of every pixel anyway.
    fn range(&self, mask: u16) -> [[u8; 4]; 2] {
        let mut range = [[0u8; 4]; 2];
        for (channel, &source) in self.channels().iter().enumerate() {
            let plane = &self.stats.x[source];
            let (mut least, mut most) = (255u8, 0u8);
            if mask == u16::MAX {
                // Most planes are of every pixel: no mask to apply.
                (least, most) = extent(plane);
            } else {
                let mut bits = mask;
                while bits != 0 {
                    // Under 16, which the bounds of the plane need not check.
                    let pixel = (bits.trailing_zeros() & 15) as usize;
                    bits &= bits - 1;
                    least = least.min(plane[pixel]);
                    most = most.max(plane[pixel]);
                }
            }
            range[0][channel] = least >> (8 - self.bits);
            range[1][channel] = most >> (8 - self.bits);
        }
        range
    }

    /// The plainest endpoints under the P-bits `p` from the stored values
    /// [`Plane::range`] gives.
    fn bounds_of(&self, range: &[[u8; 4]; 2], p: [u8; 2]) -> Ends {
        let mut ends = Ends {
            p,
            stored: *range,
            ..Ends::default()
        };
        for channel in 0..self.count {
            for end in 0..2 {
                ends.wide[end][channel] = self.wide(range[end][channel], p[end]);
            }
        }
        ends
    }

    /// The squared error of the pixels of `mask` with the endpoints `ends`
    /// and the indices `indices`, each channel's by its weight.
    fn measure(&self, ends: &Ends, indices: &[u8; 16], mask: u16) -> u64 {
        let weights = tables::weights(self.index_bits);
        let mut total = 0;
        for (channel, &source) in self.channels().iter().enumerate() {
            let (low, high) = (
                u32::from(ends.wide[0][channel]),
                u32::from(ends.wide[1][channel]),
            );
            let weight = u64::from(self.weight[source]);
            for (pixel, &value) in self.stats.x[source].iter().enumerate() {
                if mask >> pixel & 1 == 0 {
                    continue;
                }
                let w = u32::from(weights[usize::from(indices[pixel])]);
                let decoded = (((64 - w) * low + w * high + 32) >> 6) as u8;
                let difference = u64::from(decoded.abs_diff(value));
                total += weight * difference * difference;
            }
        }
        total
    }

    /// The fit of a subset whose pixels of `mask` are all `value` in the
    /// plane's channels, or that has none: see the module's account.
    fn flat(&self, value: &[u8; 4], mask: u16) -> Fitted {
        let weights = tables::weights(self.index_bits);
        let mut best = (Ends::default(), 0u8);
        let mut least = u64::MAX;
        'settings: for &p in self.settings() {
            for (level, &w) in weights[..weights.len() / 2].iter().enumerate() {
                let w = u32::from(w);
                let mut ends = Ends {
                    p,
                    ..Ends::default()
                };
                let mut total = 0;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let low = self.beside(value[channel], p[0]);
                    let high = self.beside(value[channel], p[1]);
                    let mut nearest = u64::MAX;
                    for (l, h) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let (e0, e1) = (u32::from(low[l].1), u32::from(high[h].1));
                        let decoded = (((64 - w) * e0 + w * e1 + 32) >> 6) as u8;
                        let difference = u64::from(decoded.abs_diff(value[channel]));
                        // Exact extremes take only an alpha that decodes
                        // to the subset's own.
                        if channel == self.keep.at && difference != 0 {
                            continue;
                        }
                        if difference < nearest {
                            nearest = difference;
                            ends.stored[0][channel] = low[l].0;
                            ends.stored[1][channel] = high[h].0;
                            ends.wide[0][channel] = low[l].1;
                            ends.wide[1][channel] = high[h].1;
                        }
                    }
                    if nearest == u64::MAX {
                        total = u64::MAX;
                        break;
                    }
                    total += u64::from(self.weight[source]) * nearest * nearest;
                }
                if total < least {
                    least = total;
                    best = (ends, level as u8);
                }
                if least == 0 {
                    break 'settings;
                }
            }
        }
        let (ends, level) = best;
        let indices = [level; 16];
        // Every pixel of the mask is the value where anything counts, so
        // each decodes as far from it as the one tried; where no setting
        // could keep the alpha asked for, the endpoints found are measured.
        let error = if least == u64::MAX {
            self.measure(&ends, &indices, mask)
        } else {
            u64::from(mask.count_ones()) * least
        };
        debug_assert_eq!(error, self.measure(&ends, &indices, mask));
        Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        }
    }

    /// Fits the plane: see the module's account of how.
    ///
    /// A subset with no pixel of the image is fitted to the block's mean
    /// in each of the plane's channels.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "for the tests: an encode fits by `fit_along`")
    )]
    pub(crate) fn fit(&self, tuning: &Tuning) -> Fitted {
        self.fit_along(tuning, None)
    }

    /// [`Plane::fit`], with the axis the fit would find given where it is
    /// known already: what [`axis`] gives for the plane's channels of its
    /// pixels by [`Tuning::fit_turns`], to the bit, the plane's trace being
    /// above nothing.
    pub(crate) fn fit_along(&self, tuning: &Tuning, axis: Option<[f32; 4]>) -> Fitted {
        if tuning.extremes != Extremes::Free && !self.keep.active() {
            // Exact extremes are kept, both efforts' way, by a price no
            // error reaches, as the lanes keep them; any other way, by
            // taking only the levels that keep them.
            let keep = Keep {
                exact: tuning.extremes == Extremes::Exact && !quick_way(tuning),
                ..self.keep_of(self.mask & self.stats.mask)
            };
            if keep.active() {
                let pinned = Plane { keep, ..*self }.fit_along(tuning, axis);
                if tuning.margin_of() == 0 {
                    return pinned;
                }
                // Where pinning costs more than the margin's factor on the
                // error the plane is fitted to with alpha free, it is not
                // pinned; or, at a price on extremes lost, where it costs
                // more than the free fit and the price of what it loses.
                let free = Tuning {
                    extremes: Extremes::Free,
                    ..*tuning
                };
                let unpinned = self.fit_along(&free, axis);
                if tuning.extreme_price != 0 {
                    let price = u64::from(tuning.extreme_price) << self.shift;
                    let pinned_cost = pinned.error + price * self.lost(&pinned, keep.at);
                    let free_cost = unpinned.error + price * self.lost(&unpinned, keep.at);
                    return if pinned_cost > free_cost {
                        unpinned
                    } else {
                        pinned
                    };
                }
                return if pinned.error > u64::from(tuning.pin_margin) * unpinned.error {
                    unpinned
                } else {
                    pinned
                };
            }
        }
        // Any other way is the tools' alone.
        #[cfg(any(feature = "unstable-measure", test))]
        if !quick_way(tuning) {
            return self.general(tuning);
        }
        debug_assert!(quick_way(tuning), "an effort's tuning");
        // Both efforts' way: one first assignment, solved once, and the
        // last indices corrected, in fixed counts of channels and levels.
        match self.count {
            1 => self.small::<1>(tuning, None),
            2 => self.small::<2>(tuning, None),
            3 => self.small::<3>(tuning, axis),
            _ => self.small::<4>(tuning, axis),
        }
    }

    /// [`Plane::fit`] for a plane of `N` channels,
    /// under a tuning of one first assignment, no refit and the last
    /// indices corrected, as both efforts are: the steps of
    /// [`Plane::general`] for that tuning, in the same arithmetic, each
    /// over a fixed count of channels. `given` is the axis where it is
    /// known already ([`Plane::fit_along`]).
    #[inline(never)]
    fn small<const N: usize>(&self, tuning: &Tuning, given: Option<[f32; 4]>) -> Fitted {
        let mask = self.mask & self.stats.mask;
        let moments = self.stats.moments(mask);
        if moments.n == 0 {
            let otherwise = mean(&self.stats.whole);
            let value = core::array::from_fn(|channel| otherwise[self.channels[channel]]);
            return self.flat(&value, mask);
        }
        // A channel's number is under 4, which the bounds need not check.
        let channels: [usize; N] = core::array::from_fn(|channel| self.channels[channel] & 3);
        let floats = self.floats();
        let weight: [f32; N] = core::array::from_fn(|channel| floats[channels[channel]]);
        let found = match given {
            Some(given) => Some(core::array::from_fn(|channel| given[channel])),
            None => axis::<N>(&moments, &channels, &weight, tuning.fit_turns),
        };
        debug_assert!(
            given.is_none()
                || found.map(|found| found.map(f32::to_bits))
                    == axis::<N>(&moments, &channels, &weight, tuning.fit_turns)
                        .map(|found| found.map(f32::to_bits)),
            "the axis given is the fit's own"
        );
        let Some(axis) = found else {
            let mean = mean(&moments);
            let value = core::array::from_fn(|channel| mean[self.channels[channel]]);
            return self.flat(&value, mask);
        };
        let mut at = [0f32; 16];
        for (channel, &source) in channels.iter().enumerate() {
            let scale = weight[channel] * axis[channel];
            for (at, &value) in at.iter_mut().zip(&self.stats.x[source]) {
                *at += scale * f32::from(value);
            }
        }
        let (low, high) = if N == 1 {
            // One channel's places are its values by one scale above
            // nothing, which rounding keeps in order: the least and
            // greatest places are those of the least and greatest values,
            // found in bytes.
            let x = &self.stats.x[channels[0]];
            let (least, most) = if mask == u16::MAX {
                extent(x)
            } else {
                let inside = lanes(mask);
                let mut low = [0u8; 16];
                let mut high = [0u8; 16];
                for pixel in 0..16 {
                    let inside = inside[pixel] as u8;
                    low[pixel] = x[pixel] | !inside;
                    high[pixel] = x[pixel] & inside;
                }
                (extent(&low).0, extent(&high).1)
            };
            let scale = weight[0] * axis[0];
            (
                0.0 + scale * f32::from(least),
                0.0 + scale * f32::from(most),
            )
        } else {
            reach(&at, mask)
        };
        let mut sum = [0i64; 4];
        for (sum, &source) in sum.iter_mut().zip(&channels) {
            *sum = i64::from(moments.sum[source]);
        }
        let filled;
        let values = if self.stats.mask == u16::MAX {
            &self.stats.x
        } else {
            filled = self.values(&moments);
            &filled
        };
        let span = high - low;
        let inset = &tuning.insets[0];
        let first = self.spread(&at, low + inset[0] * span, high - inset[1] * span);
        let sums = self.sums_of::<N>(&first, mask, moments.n, &sum);
        let targets = sums.targets_of::<N>(&sum);
        let ends = match self.settings() {
            // One setting and nothing pinned, as most planes are.
            [p] if !self.keep.active() => self.solve_one::<N>(&sums, &sum, &targets, *p).0,
            settings => {
                let fits = self.solve_each::<N>(&sums, &sum, &targets);
                let mut ends = Ends::default();
                let mut least = f32::INFINITY;
                for fit in &fits[..settings.len()] {
                    if fit.1 < least {
                        ends = fit.0;
                        least = fit.1;
                    }
                }
                ends
            }
        };
        let (mut indices, mut error) = self.corrected_shaped::<N>(&ends, values);
        let price = tuning.price_of();
        if price != 0 && self.priced(&ends, values, &mut indices, price_in(price, self.shift)) {
            error = self.measure(&ends, &indices, mask);
        }
        debug_assert_eq!(error, self.measure(&ends, &indices, mask));
        Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        }
    }

    /// Each pixel of the plane's subset that the image has, whose alpha is
    /// 0 or 255 and decodes to something else under `ends` with `indices`,
    /// moved to the level nearest it of those that keep its alpha, where
    /// that costs no more than `price` in squared error, each channel's by
    /// its weight, or at any cost where it is [`UNLIMITED`]. Gives whether
    /// any was moved. A plane without alpha, or whose alpha counts nothing,
    /// has nothing to keep.
    fn priced(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
        indices: &mut [u8; 16],
        price: u32,
    ) -> bool {
        let Some(at) = self.channels().iter().position(|&channel| channel == 3) else {
            return false;
        };
        if self.weight[3] == 0 {
            return false;
        }
        let weights = tables::weights(self.index_bits);
        let mask = self.mask & self.stats.mask;
        let mut moved = false;
        for (pixel, index) in indices.iter_mut().enumerate() {
            let alpha = values[3][pixel];
            if mask >> pixel & 1 == 0 || (alpha != 0 && alpha != 255) {
                continue;
            }
            let (mut current, mut kept) = (0u64, false);
            let mut best: Option<(u8, u64)> = None;
            for (level, &w) in weights.iter().enumerate() {
                let w = u32::from(w);
                let mut error = 0;
                let mut exact = true;
                for (channel, &source) in self.channels().iter().enumerate() {
                    let (low, high) = (
                        u32::from(ends.wide[0][channel]),
                        u32::from(ends.wide[1][channel]),
                    );
                    let decoded = (((64 - w) * low + w * high + 32) >> 6) as u8;
                    exact &= channel != at || decoded == alpha;
                    let difference = u64::from(decoded.abs_diff(values[source][pixel]));
                    error += u64::from(self.weight[source]) * difference * difference;
                }
                if level == usize::from(*index) {
                    (current, kept) = (error, exact);
                }
                if exact && best.is_none_or(|(_, least)| error < least) {
                    best = Some((level as u8, error));
                }
            }
            if let Some((level, error)) = best
                && !kept
                && (price == UNLIMITED || error <= current + u64::from(price))
            {
                *index = level;
                moved = true;
            }
        }
        moved
    }

    /// How many pixels of the plane's subset that the image has, whose alpha
    /// is 0 or 255, decode to something else under `fitted`, alpha being
    /// the plane's channel `at`.
    fn lost(&self, fitted: &Fitted, at: usize) -> u64 {
        let weights = tables::weights(self.index_bits);
        let at = at & 3;
        let wide = |end: usize| -> u32 {
            let stored = i32::from(fitted.stored[end][at]);
            let value = if self.p == PBits::None {
                widen(stored, self.bits)
            } else {
                widen(stored << 1 | i32::from(fitted.p[end]), self.bits + 1)
            };
            value as u32
        };
        let (low, high) = (wide(0), wide(1));
        let mask = self.mask & self.stats.mask;
        let mut lost = 0;
        for (pixel, &alpha) in self.stats.x[3].iter().enumerate() {
            if mask >> pixel & 1 == 0 || (alpha != 0 && alpha != 255) {
                continue;
            }
            let w = u32::from(weights[usize::from(fitted.indices[pixel])]);
            let decoded = (((64 - w) * low + w * high + 32) >> 6) as u8;
            lost += u64::from(decoded != alpha);
        }
        lost
    }

    /// [`Plane::fit`] under any tuning, a plane of any shape: see the
    /// module's account of how. Only the tools' tunings fit by it.
    #[cfg(any(feature = "unstable-measure", test))]
    fn general(&self, tuning: &Tuning) -> Fitted {
        let mask = self.mask & self.stats.mask;
        let moments = self.stats.moments(mask);
        if moments.n == 0 {
            let otherwise = mean(&self.stats.whole);
            let value = core::array::from_fn(|channel| otherwise[self.channels[channel]]);
            return self.flat(&value, mask);
        }
        let weight = self.floats();
        let outline = principal(&moments, self.channels(), &weight, tuning.fit_turns);
        if outline.trace <= 0.0 {
            let mean = mean(&moments);
            let value = core::array::from_fn(|channel| mean[self.channels[channel]]);
            return self.flat(&value, mask);
        }

        // Each pixel's place along the axis, and the span of the subset's.
        let mut at = [0f32; 16];
        for (channel, &source) in self.channels().iter().enumerate() {
            let scale = weight[source] * outline.axis[channel];
            for (at, &value) in at.iter_mut().zip(&self.stats.x[source]) {
                *at += scale * f32::from(value);
            }
        }
        let (low, high) = if tuning.packed {
            self.extremes(&at, mask, &weight, &outline.axis)
        } else {
            reach(&at, mask)
        };

        let sum: [i64; 4] = core::array::from_fn(|channel| {
            if channel < self.count {
                i64::from(moments.sum[self.channels[channel]])
            } else {
                0
            }
        });
        // The pixels as the last assignment sees them: the image's own,
        // and the mean where it has none; where it has every one, as most
        // blocks are, the image's own as they stand.
        let filled;
        let values = if self.stats.mask == u16::MAX {
            &self.stats.x
        } else {
            filled = self.values(&moments);
            &filled
        };
        // A fit's indices and its measure, the less the better: the
        // error as it decodes where the indices are each pixel's nearest
        // or corrected so, and nothing yet where they are its nearest
        // along the line.
        let assign = |ends: &Ends, bound: u64| self.last(tuning, ends, values, bound);
        let measured = tuning.exact_indices && tuning.check_p;
        if !measured && tuning.inset_count == 1 && tuning.refits == 0 {
            // One first assignment, its setting of the P-bits picked by the
            // form, the first of those as good, and the last indices once:
            // what the general way below does then, with nothing to keep
            // between tries.
            let span = high - low;
            let inset = &tuning.insets[0];
            let first = self.spread(&at, low + inset[0] * span, high - inset[1] * span);
            let (fits, count) = self.solve(&self.sums(&first, mask, &sum), &sum);
            let mut ends = Ends::default();
            let mut least = f32::INFINITY;
            for fit in &fits[..count] {
                if fit.1 < least {
                    ends = fit.0;
                    least = fit.1;
                }
            }
            let Some((indices, mut error)) = assign(&ends, u64::MAX) else {
                unreachable!("no error reaches the greatest number");
            };
            if !tuning.exact_indices && !tuning.corrected {
                error = self.measure(&ends, &indices, mask);
            }
            debug_assert_eq!(error, self.measure(&ends, &indices, mask));
            return Fitted {
                stored: ends.stored,
                p: ends.p,
                indices,
                error,
            };
        }
        // The endpoints measured so far. Different starts often round to
        // the same endpoints, and one measured again cannot win: a pick
        // takes only an error under the least so far.
        // A pair is known by its stored values and its P-bits, which the
        // widened values follow from: one number to compare.
        let mut seen = [0u128; 32];
        let mut seen_count = 0;
        let mut fresh = |ends: &Ends| {
            let key = u128::from(u32::from_le_bytes(ends.stored[0]))
                | u128::from(u32::from_le_bytes(ends.stored[1])) << 32
                | u128::from(ends.p[0]) << 64
                | u128::from(ends.p[1]) << 72;
            if seen[..seen_count].contains(&key) {
                return false;
            }
            if seen_count < seen.len() {
                seen[seen_count] = key;
                seen_count += 1;
            }
            true
        };

        // The first endpoints: where every pick is by the error as it
        // decodes, the plainest there are, each channel's least and
        // greatest value, so that no fit is worse than they are; then the
        // first assignments, each under each setting of the P-bits.
        let span = high - low;
        let mut ends = Ends::default();
        let mut found = ([0; 16], u64::MAX);
        let mut least = f32::INFINITY;
        if measured {
            let range = self.range(mask);
            for &p in self.settings() {
                let plain = self.bounds_of(&range, p);
                if !self.keep.kept(&plain) || !fresh(&plain) {
                    continue;
                }
                if let Some(assigned) = assign(&plain, found.1) {
                    ends = plain;
                    found = assigned;
                }
            }
        }
        for inset in &tuning.insets[..usize::from(tuning.inset_count)] {
            let first = self.spread(&at, low + inset[0] * span, high - inset[1] * span);
            let (fits, count) = self.solve(&self.sums(&first, mask, &sum), &sum);
            for fit in &fits[..count] {
                if measured {
                    if fit.1.is_infinite() || !fresh(&fit.0) {
                        continue;
                    }
                    if let Some(assigned) = assign(&fit.0, found.1) {
                        ends = fit.0;
                        found = assigned;
                    }
                } else if fit.1 < least {
                    ends = fit.0;
                    least = fit.1;
                }
            }
        }
        if !measured {
            let Some(assigned) = assign(&ends, u64::MAX) else {
                unreachable!("no error reaches the greatest number");
            };
            found = assigned;
        }
        let (mut indices, mut error) = found;

        // The endpoints solved again for the indices as they stand, and
        // kept where they are better: by the error as it decodes where
        // that is known, and by the form of the new indices where not.
        for _ in 0..tuning.refits {
            let sums = self.sums(&indices, mask, &sum);
            let (fits, count) = self.solve(&sums, &sum);
            let mut least = if tuning.exact_indices {
                0.0
            } else {
                self.form(&sums, &sum, &ends)
            };
            let mut better = false;
            for fit in &fits[..count] {
                if fit.0 == ends {
                    continue;
                }
                if tuning.exact_indices {
                    if fit.1.is_infinite() || !fresh(&fit.0) {
                        continue;
                    }
                    if let Some(assigned) = assign(&fit.0, error) {
                        ends = fit.0;
                        (indices, error) = assigned;
                        better = true;
                    }
                } else if fit.1 < least {
                    ends = fit.0;
                    least = fit.1;
                    better = true;
                }
            }
            if !better {
                break;
            }
            if !tuning.exact_indices {
                let Some(assigned) = assign(&ends, u64::MAX) else {
                    unreachable!("no error reaches the greatest number");
                };
                (indices, error) = assigned;
            }
        }
        if !tuning.exact_indices && !tuning.corrected {
            error = self.measure(&ends, &indices, mask);
        }
        debug_assert_eq!(error, self.measure(&ends, &indices, mask));
        Fitted {
            stored: ends.stored,
            p: ends.p,
            indices,
            error,
        }
    }
}
