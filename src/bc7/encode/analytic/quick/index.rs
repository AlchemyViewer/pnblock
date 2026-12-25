//! The quick fit's indices: the first assignment, the levels spread over the
//! pixels' places along the plane's axis, and the last, each pixel's nearest
//! along the line between the endpoints as stored, corrected by one level
//! where that decodes nearer. The module above says why.

use core::hint::select_unpredictable;

use crate::bptc;

use super::super::kernel::layout::{LANE_WEIGHT, WEIGHT_MAGIC};
use super::Moments;
use super::Plane;
use super::ends::Ends;

/// The least and the greatest of sixteen values, by halves: each step
/// takes the lesser and the greater of a lane and the lane half the width
/// on, so that the work is four steps deep where one value after another
/// is sixteen.
#[inline]
pub(super) fn extent(values: &[u8; 16]) -> (u8, u8) {
    let (mut low, mut high) = (*values, *values);
    for width in [8, 4, 2, 1] {
        for lane in 0..width {
            low[lane] = low[lane].min(low[lane + width]);
            high[lane] = high[lane].max(high[lane + width]);
        }
    }
    (low[0], high[0])
}

/// The weights of 2-, 3- and 4-bit indices, each made up to sixteen with
/// 64s, so that a table of every level's value is sixteen lanes whatever
/// the index's width; the lanes past the levels are never read.
pub(super) static PADDED: [[u8; 16]; 3] = [padded(2), padded(3), padded(4)];

/// The weights of `bits`-bit indices made up to sixteen with 64s.
const fn padded(bits: u8) -> [u8; 16] {
    let weights = bptc::weights(bits);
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
pub(super) fn palette<const N: usize>(ends: &Ends, index_bits: u8) -> [[u8; 16]; N] {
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
pub(super) fn folded(place: i64, length: i64, lower: &[i64], top: usize) -> usize {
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

/// The axis [`principal_of`](super::super::model::principal_of) finds for the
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
pub(super) fn axis<const N: usize>(
    moments: &Moments,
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
pub(super) fn lanes(mask: u16) -> [i16; 16] {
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
pub(super) fn reach(at: &[f32; 16], mask: u16) -> (f32, f32) {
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
    let weights = bptc::weights(BITS);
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

impl Plane<'_> {
    /// Spreads the index levels over `low` to `high` along the axis and
    /// gives each pixel, at its place `at`, the level it is nearest: the
    /// count of the midpoints between levels that lie under it.
    pub(super) fn spread(&self, at: &[f32; 16], low: f32, high: f32) -> [u8; 16] {
        match self.index_bits {
            2 => spread::<2>(at, low, high),
            3 => spread::<3>(at, low, high),
            _ => spread::<4>(at, low, high),
        }
    }

    /// Each pixel's index against the endpoints `ends`: the level whose
    /// point on the line between them is nearest the pixel's projection on
    /// it, the lower of two as near, and then whichever of that level and
    /// the next on the side of the projection decodes nearer the pixel, the
    /// lower of two as near; with the squared error of the subset's pixels
    /// that the image has as they then decode, each channel's by its weight.
    /// `values` are the pixels', and the plane is of `N` channels.
    #[inline(always)]
    pub(super) fn corrected_shaped<const N: usize>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        // In lanes where the weights are small enough for every number to
        // fit 32 bits.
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
        self.corrected_of::<N>(ends, values)
    }

    /// [`Plane::corrected_shaped`] for a plane of one channel of any weight, in
    /// 16-bit lanes.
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
        let weights = bptc::weights(BITS);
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

    /// [`Plane::corrected_shaped`] for a plane of two channels of weight 1, by the
    /// pair either side of the projection as [`Plane::corrected_one`] finds
    /// it: the projections and the points in 32-bit lanes, the levels,
    /// weights and values in 16-bit lanes.
    #[inline(never)]
    fn corrected_two<const BITS: u8>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        let weights = bptc::weights(BITS);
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
    /// [`LANE_WEIGHT`]: the same indices and the same error, each step taken
    /// for every pixel before the next, with no branch on a pixel. `UNIT`
    /// says every weight is 1.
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
        let weights = bptc::weights(self.index_bits);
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

    /// [`Plane::corrected_shaped`] for any weights, a pixel at a time.
    pub(super) fn corrected_of<const N: usize>(
        &self,
        ends: &Ends,
        values: &[[u8; 16]; 4],
    ) -> ([u8; 16], u64) {
        let weights = bptc::weights(self.index_bits);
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
            let (index, least) = if length == 0 {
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
}
