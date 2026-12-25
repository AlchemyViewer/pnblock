//! The quick fit of one subset: the block's line, and the best of the four
//! modes for it.

use fearless_simd::prelude::*;

use super::lanes::{
    Color, F, Form, Line, M, MORE, Pixels, Sums, Tally, U, apart, axis, beside, decoded, dot, far,
    index, middle, per_index, picked, quantized, rounded, unquantized, whole,
};
use super::{Care, Fits, Plan};

/// The last index.
const TOP: f32 = 15.0;

/// The modes, the finest endpoints first: the block's first bits, the bits of
/// an endpoint, and those of the difference, or none.
const MODES: [(u32, u32, Option<u32>); 4] = [
    (15, 16, Some(4)),
    (11, 12, Some(8)),
    (7, 11, Some(9)),
    (3, 10, None),
];

/// How many times a covariance is squared for its first eigenvector.
const SQUARED: usize = 3;

/// Where the outermost values of a block are among the indices, to start with,
/// the most useful first.
const STARTS: [[f32; 2]; 4] = [[-0.15, 15.15], [0.0, 14.0], [0.0, 13.0], [0.0, 12.0]];

/// The best block of one subset for each lane.
#[derive(Clone, Copy)]
pub(super) struct Fit<S: Simd> {
    pub(super) error: Tally<S>,
    /// The mode's first bits.
    number: U<S>,
    /// The bits that the second endpoint is stored in.
    mask: U<S>,
    /// In full, the first by which the first pixel's index is of the lower
    /// half.
    ends: [Color<S>; 2],
    /// Four bits a pixel, eight pixels to a word.
    indices: [U<S>; 2],
}

/// The fit of a batch by `plan`, with its errors where they are `measured`; and
/// the axes of each block.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    plan: &Plan,
    measured: bool,
) -> (Fit<S>, [Color<S>; 3]) {
    let care = &plan.one;
    let (mut sums, axes, flat) = along(simd, pixels, care);
    for _ in 1..care.rounds {
        let ends = sums.ends::<WEIGHTED>(simd);
        sums = placed(simd, pixels, &Line::new::<WEIGHTED>(simd, &ends, TOP));
    }
    let measured = measured || plan.again > 0;
    let (mut best, mut line) =
        coded::<S, SIGNED, WEIGHTED>(simd, pixels, &sums, flat, care, measured);
    for _ in 0..plan.again {
        sums = placed(simd, pixels, &line);
        let next = coded::<S, SIGNED, WEIGHTED>(simd, pixels, &sums, flat, care, measured);
        best = next.0.or(next.0.error.by.simd_lt(best.error.by), &best);
        line = next.1;
    }
    (best, axes)
}

/// The sums by the indices that fit best of those a plan starts with, along the
/// line that each block lies about; the block's axes; and whether all of its
/// pixels are in one place.
#[cfg_attr(not(debug_assertions), inline(always))]
fn along<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    care: &Care,
) -> (Sums<S>, [Color<S>; 3], M<S>) {
    let zero = F::splat(simd, 0.0);
    let root = pixels.root();
    let mut squares = [zero; 6];
    for pixel in 0..16 {
        let [r, g, b] = pixels.evened(&root, pixel);
        let [x, y, z] = if WEIGHTED {
            let own = pixels.own(simd, pixel);
            [r * own, g * own, b * own]
        } else {
            [r, g, b]
        };
        let products = [r * x, g * y, b * z, r * y, r * z, g * z];
        for (sum, product) in squares.iter_mut().zip(products) {
            *sum += product;
        }
    }
    let first = axis(simd, squares, SQUARED);

    let mut along = [zero; 16];
    let (mut low, mut high) = (F::splat(simd, f32::MAX), F::splat(simd, f32::MIN));
    for (pixel, along) in along.iter_mut().enumerate() {
        *along = dot(&first, &pixels.evened(&root, pixel));
        if WEIGHTED {
            // A pixel that doesn't count is no end of the line.
            let counts = pixels.own(simd, pixel).simd_gt(zero);
            low = counts.select(low.min(*along), low);
            high = counts.select(high.max(*along), high);
        } else {
            low = low.min(*along);
            high = high.max(*along);
        }
    }
    let length = high - low;
    let scale = per_index(simd, length, 1.0);

    let mut best = Sums::new(simd, &pixels.count);
    let mut gains = F::splat(simd, -1.0);
    for (n, [from, to]) in STARTS[..care.starts].iter().enumerate() {
        let by = scale * F::splat(simd, to - from);
        let mut sums = Sums::new(simd, &pixels.count);
        for (pixel, along) in along.iter().enumerate() {
            let index = index(simd, (*along - low) * by + F::splat(simd, *from), TOP);
            let (far, weight) = (far(simd, index, TOP), pixels.weight(simd, pixel));
            sums.add::<WEIGHTED>(far, &pixels.color(pixel), &weight);
        }
        if n == 0 && care.starts == 1 {
            best = sums;
        } else {
            let gain = sums.gain::<WEIGHTED>(simd);
            let better = gain.simd_gt(gains * F::splat(simd, MORE));
            gains = better.select(gain, gains);
            best = sums.or::<WEIGHTED>(better, &best);
        }
    }
    let flat = length.simd_le(zero);
    (best, axes(simd, &squares, &first), flat)
}

/// The eigenvectors, each of length 1 or 0, of the covariance whose sums are
/// `m`; the first is along `first`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn axes<S: Simd>(simd: S, m: &[F<S>; 6], first: &Color<S>) -> [Color<S>; 3] {
    let [x, y, z] = unit(simd, first);
    let [rr, gg, bb, rg, rb, gb] = *m;
    let long = x * (rr * x + rg * y + rb * z)
        + y * (rg * x + gg * y + gb * z)
        + z * (rb * x + gb * y + bb * z);
    // What is left without the first. No square is below 0 but by rounding.
    let zero = F::splat(simd, 0.0);
    let rest = [
        (rr - long * (x * x)).max(zero),
        (gg - long * (y * y)).max(zero),
        (bb - long * (z * z)).max(zero),
        rg - long * (x * y),
        rb - long * (x * z),
        gb - long * (y * z),
    ];
    let [u, v, w] = unit(simd, &axis(simd, rest, SQUARED));
    let third = [y * w - z * v, z * u - x * w, x * v - y * u];
    [[x, y, z], [u, v, w], third]
}

/// `v` made 1 long, where it has a length.
#[cfg_attr(not(debug_assertions), inline(always))]
fn unit<S: Simd>(simd: S, v: &Color<S>) -> Color<S> {
    let largest = v[0].abs().max(v[1].abs()).max(v[2].abs());
    let some = largest.simd_gt(F::splat(simd, f32::MIN_POSITIVE));
    let by = some.select(F::splat(simd, 1.0) / largest, F::splat(simd, 0.0));
    let v = [v[0] * by, v[1] * by, v[2] * by];
    let length = dot(&v, &v).sqrt();
    let by = some.select(F::splat(simd, 1.0) / length, F::splat(simd, 0.0));
    [v[0] * by, v[1] * by, v[2] * by]
}

/// The sums by the nearest indices between the ends of `line`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn placed<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    line: &Line<S>,
) -> Sums<S> {
    let mut sums = Sums::new(simd, &pixels.count);
    for pixel in 0..16 {
        let index = pixels.index(simd, line, pixel, TOP);
        let (far, weight) = (far(simd, index, TOP), pixels.weight(simd, pixel));
        sums.add::<WEIGHTED>(far, &pixels.color(pixel), &weight);
    }
    sums
}

/// The best mode's block for the indices that gave `sums`, with the nearest
/// indices between the endpoints it stores; and the line between those.
#[cfg_attr(not(debug_assertions), inline(always))]
fn coded<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    sums: &Sums<S>,
    flat: M<S>,
    care: &Care,
    measured: bool,
) -> (Fit<S>, Line<S>) {
    let form = Form::new::<WEIGHTED>(simd, sums, &pixels.mean);
    let (mut ends, mut least) = stored::<S, SIGNED>(simd, &form, MODES[0], care.both);
    // The first has the exact value of a block that is flat, whatever the
    // others seem to come to.
    least = flat.select(F::splat(simd, -1.0), least);
    let mut number = U::splat(simd, MODES[0].0);
    let mut mask = U::splat(simd, 0xF);
    let mut step = F::splat(simd, 1.0);
    for mode in &MODES[1..] {
        let (other, error) = stored::<S, SIGNED>(simd, &form, *mode, care.both);
        let better = error.simd_lt(least);
        least = better.select(error, least);
        number = better.select(U::splat(simd, mode.0), number);
        mask = better.select(U::splat(simd, (1 << mode.2.unwrap_or(10)) - 1), mask);
        step = better.select(F::splat(simd, (1u32 << (16 - mode.1)) as f32), step);
        for end in 0..2 {
            ends[end] = picked(better, &other[end], &ends[end]);
        }
    }

    // The nearest indices, from the end by which the first pixel's is of the
    // lower half.
    let mut wide = ends;
    let mut decoded = ends;
    let plain = step.simd_eq(F::splat(simd, 1.0));
    for end in 0..2 {
        for channel in 0..3 {
            let all = unquantized::<S, SIGNED>(simd, ends[end][channel], step);
            wide[end][channel] = plain.select(ends[end][channel], all);
            decoded[end][channel] =
                middle::<S, SIGNED>(simd, wide[end][channel]) - pixels.mean[channel];
        }
    }
    let line = Line::new::<WEIGHTED>(simd, &decoded, TOP);
    let first = pixels.index(simd, &line, 0, TOP);
    let turned = first.simd_gt(F::splat(simd, 7.5));
    let top = F::splat(simd, TOP);
    let [low, high] = ends;
    let ends = [picked(turned, &high, &low), picked(turned, &low, &high)];
    let [low, high] = wide;
    let wide = [picked(turned, &high, &low), picked(turned, &low, &high)];
    let (start, way) = between(simd, &wide);
    let mut indices = [U::splat(simd, 0); 2];
    let mut error = Tally::new(simd);
    for pixel in 0..16 {
        let index = pixels.index(simd, &line, pixel, TOP);
        let index = turned.select(top - index, index);
        let bits = whole(simd, index) & U::splat(simd, 15);
        indices[pixel / 8] |= bits << (4 * (pixel as u32 % 8));
        if measured {
            let level = rounded(simd, index * F::splat(simd, 64.0 / TOP));
            let mut off = pixels.values(simd, pixel);
            for channel in 0..3 {
                let between = start[channel] + level * way[channel];
                off[channel] = apart::<S, SIGNED>(simd, between, off[channel]);
            }
            error.add(simd, &off, pixels, pixel);
        }
    }
    let fit = Fit {
        error,
        number,
        mask,
        ends,
        indices,
    };
    (fit, line)
}

/// The endpoints of `mode` that come nearest to the ends of `form`, and the
/// error they come to. The first is tried from either side of where it would be
/// where `both` is set, and else from the nearer.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stored<S: Simd, const SIGNED: bool>(
    simd: S,
    form: &Form<S>,
    (_, bits, difference): (u32, u32, Option<u32>),
    both: bool,
) -> ([Color<S>; 2], F<S>) {
    let mut ends = form.ends;
    let mut all = F::splat(simd, 0.0);
    for channel in 0..3 {
        let first = form.ends[0][channel];
        let near = quantized::<S, SIGNED>(simd, first, bits);
        let (mut pair, mut error) = drawn::<S, SIGNED>(simd, form, channel, near, bits, difference);
        // A step of the finest is less than one of the values.
        if both && bits < 16 {
            let other = beside::<S, SIGNED>(simd, near, first, bits);
            let (others, off) = drawn::<S, SIGNED>(simd, form, channel, other, bits, difference);
            let better = off.simd_lt(error);
            error = better.select(off, error);
            pair = [
                better.select(others[0], pair[0]),
                better.select(others[1], pair[1]),
            ];
        }
        all += error;
        ends[0][channel] = pair[0];
        ends[1][channel] = pair[1];
    }
    (ends, all)
}

/// A channel's endpoints where the first is `end`, the two drawn together where
/// they are farther apart than `difference` bits can say; and their error.
#[cfg_attr(not(debug_assertions), inline(always))]
fn drawn<S: Simd, const SIGNED: bool>(
    simd: S,
    form: &Form<S>,
    channel: usize,
    end: F<S>,
    bits: u32,
    difference: Option<u32>,
) -> ([F<S>; 2], F<S>) {
    let [first, second] = [form.ends[0][channel], form.ends[1][channel]];
    let x = decoded::<S, SIGNED>(simd, end, bits) - first;
    let other = quantized::<S, SIGNED>(simd, form.second(channel, x), bits);
    let mut pair = [end, other];
    let mut x = x;
    if let Some(difference) = difference {
        // Never the least there is, which has no opposite: the ends may have to
        // change places.
        let most = F::splat(simd, ((1u32 << (difference - 1)) - 1) as f32);
        let way = other - end;
        let near = way.max(-most).min(most);
        // What is too much is taken from both ends, as the indices have it: the
        // least squares' answer for ends so far apart.
        pair[0] = end + rounded(simd, (way - near) * form.far[channel]);
        pair[1] = pair[0] + near;
        x = decoded::<S, SIGNED>(simd, pair[0], bits) - first;
    }
    let y = decoded::<S, SIGNED>(simd, pair[1], bits) - second;
    (pair, form.error(channel, x, y))
}

/// Of two endpoints of sixteen bits: the first in 64ths and a half more, and
/// how far the second is from it.
#[cfg_attr(not(debug_assertions), inline(always))]
fn between<S: Simd>(simd: S, wide: &[Color<S>; 2]) -> (Color<S>, Color<S>) {
    let mut start = wide[0];
    let mut way = wide[1];
    for channel in 0..3 {
        start[channel] = start[channel] * F::splat(simd, 64.0) + F::splat(simd, 32.0);
        way[channel] -= wide[0][channel];
    }
    (start, way)
}

impl<S: Simd> Fit<S> {
    /// `self` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn or(&self, which: M<S>, other: &Self) -> Self {
        Self {
            error: self.error.or(which, &other.error),
            number: which.select(self.number, other.number),
            mask: which.select(self.mask, other.mask),
            ends: [
                picked(which, &self.ends[0], &other.ends[0]),
                picked(which, &self.ends[1], &other.ends[1]),
            ],
            indices: [
                which.select(self.indices[0], other.indices[0]),
                which.select(self.indices[1], other.indices[1]),
            ],
        }
    }

    /// Writes the blocks to `fits`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn store(&self, simd: S, fits: &mut Fits) {
        let Self {
            number, mask, ends, ..
        } = *self;
        let ten = U::splat(simd, 0x3FF);
        // Mode 3 stores the second endpoint, and the others how far it is from
        // the first.
        let plain = number.simd_eq(U::splat(simd, 3));
        let mut first = [U::splat(simd, 0); 3];
        let mut second = first;
        for channel in 0..3 {
            let (a, b) = (ends[0][channel], ends[1][channel]);
            let other = plain.select(whole(simd, b), whole(simd, b - a));
            let a = whole(simd, a) & U::splat(simd, 0xFFFF);
            first[channel] = a & ten;
            // The first endpoint's bits from the eleventh up follow the second's,
            // the highest first: of ten bits those fill the places the second
            // leaves, and what is past them is its sign.
            let mut high = U::splat(simd, 0);
            for bit in 0..6 {
                high |= ((a >> (10 + bit)) & U::splat(simd, 1)) << (9 - bit);
            }
            second[channel] = (other & mask) | (high & (mask ^ ten));
        }
        let [r, g, b] = first;
        let [s, t, u] = second;
        let [low, up] = self.indices;
        let words = [
            number | (r << 5) | (g << 15) | (b << 25),
            (b >> 7) | (s << 3) | (t << 13) | (u << 23),
            // The first index has three bits.
            (u >> 9) | ((low & U::splat(simd, 7)) << 1) | (low & U::splat(simd, 0xFFFF_FFF0)),
            up,
        ];
        for (to, words) in fits.words.iter_mut().zip(words) {
            words.store_array(to);
        }
        self.error.about.store_array(&mut fits.about);
        self.error.low.store_array(&mut fits.low);
    }
}
