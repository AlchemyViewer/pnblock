//! The quick fit of one subset: the block's line, and the best of the four
//! modes for it.

use fearless_simd::prelude::*;

use super::lanes::{
    Between, Color, F, Form, Line, M, MORE, OUT, Pixels, Sums, Tally, U, Worth, against, are_out,
    axis, decoded, dot, far, index, per_index, picked, quantized, range, rounded, whole,
};
use super::{Fits, Plan};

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

/// A mode, and its endpoints.
#[derive(Clone, Copy)]
struct Mode<S: Simd> {
    /// The block's first bits.
    number: U<S>,
    /// How far apart two endpoints of the mode are of sixteen bits.
    step: F<S>,
    /// How far apart the two ends can be stored.
    most: F<S>,
    /// In full.
    ends: [Color<S>; 2],
}

/// The best block of one subset for each lane.
#[derive(Clone, Copy)]
pub(super) struct Fit<S: Simd> {
    pub(super) error: Tally<S>,
    mode: Mode<S>,
    /// Four bits a pixel, eight pixels to a word.
    indices: [U<S>; 2],
    /// Whether the ends change places in the block, for the first pixel's index
    /// to be of the lower half. The indices are as they are then.
    turned: M<S>,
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
    let (mut ends, axes) = along::<S, SIGNED, WEIGHTED>(simd, pixels, plan.starts);
    // Least squares a second time, from the ends of the first. A third gains a
    // hundredth of a decibel.
    for end in &mut ends {
        for channel in 0..3 {
            end[channel] -= pixels.mean[channel];
        }
    }
    let sums = placed(simd, pixels, &Line::new::<WEIGHTED>(simd, &ends, TOP));
    let form = Form::new::<WEIGHTED>(simd, &sums, &pixels.mean).begun::<SIGNED>(simd);
    let mode = held::<S, SIGNED>(simd, &form);
    let fit = indexed::<S, SIGNED, WEIGHTED>(simd, pixels, &mode, measured);
    (fit, axes)
}

/// The ends that fit the indices of the best of the first `starts` layouts,
/// along the line that each block lies about; and the block's axes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn along<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    starts: usize,
) -> ([Color<S>; 2], [Color<S>; 3]) {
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

    for along in &mut along {
        *along = (*along - low) * scale;
    }

    let mut best = Sums::new(simd, &pixels.count);
    let mut gains = F::splat(simd, -1.0);
    for layout in &STARTS[..starts] {
        let sums = laid(simd, pixels, &along, *layout);
        let gain = sums.gain::<WEIGHTED>(simd);
        let better = gain.simd_gt(gains * F::splat(simd, MORE));
        gains = better.select(gain, gains);
        best = sums.or::<WEIGHTED>(better, &best);
    }
    let mut ends = best.ends::<WEIGHTED>(simd);
    for end in &mut ends {
        for channel in 0..3 {
            end[channel] += pixels.mean[channel];
        }
    }
    if are_out::<S, SIGNED>(simd, &ends).any_true() {
        let (along, best) = (along, best);
        ends = kept_in::<S, SIGNED, WEIGHTED>(simd, pixels, &along, &best);
    }
    (ends, axes(simd, &squares, &first))
}

/// The sums by the nearest indices to the pixels' places `along` the line, of
/// which the outermost have the indices `from` and `to`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn laid<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    along: &[F<S>; 16],
    [from, to]: [f32; 2],
) -> Sums<S> {
    let (from, by) = (F::splat(simd, from), F::splat(simd, to - from));
    let mut sums = Sums::new(simd, &pixels.count);
    for (pixel, along) in along.iter().enumerate() {
        let far = far(simd, index(simd, *along * by + from, TOP), TOP);
        sums.add::<WEIGHTED>(far, &pixels.color(pixel), &pixels.weight(simd, pixel));
    }
    sums
}

/// The ends of `best` that a block can hold, or where that costs much, those of
/// the layout that fits best with ends that it can. A layout that leaves the
/// last indices out reaches past the values there, so each is tried the other
/// way around too.
///
/// Out of line, as few blocks need it.
#[inline(never)]
fn kept_in<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    along: &[F<S>; 16],
    best: &Sums<S>,
) -> [Color<S>; 2] {
    simd.vectorize(
        #[inline(always)]
        || {
            let form = Form::new::<WEIGHTED>(simd, best, &pixels.mean);
            let (mut ends, cost) = form.kept::<SIGNED>(simd);
            let out = cost.simd_gt(form.count(0) * F::splat(simd, OUT));
            if !out.any_true() {
                return ends;
            }
            let mut gains = form.gain(simd) - cost;
            for [from, to] in STARTS {
                for layout in [[from, to], [TOP - to, TOP - from]] {
                    let sums = laid(simd, pixels, along, layout);
                    let form = Form::new::<WEIGHTED>(simd, &sums, &pixels.mean);
                    let (others, cost) = form.kept::<SIGNED>(simd);
                    let gain = form.gain(simd) - cost;
                    let better = gain.simd_gt(gains) & out;
                    gains = better.select(gain, gains);
                    for end in 0..2 {
                        ends[end] = picked(better, &others[end], &ends[end]);
                    }
                }
            }
            ends
        },
    )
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

/// The mode whose endpoints have the least error by `form`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn held<S: Simd, const SIGNED: bool>(simd: S, form: &Form<S>) -> Mode<S> {
    let mut best = Mode {
        number: U::splat(simd, 0),
        step: F::splat(simd, 0.0),
        most: F::splat(simd, 0.0),
        ends: form.ends,
    };
    let mut least = F::splat(simd, f32::INFINITY);
    let mut spread = F::splat(simd, 0.0);
    for channel in 0..3 {
        spread = spread.max((form.ends[1][channel] - form.ends[0][channel]).abs());
    }
    // Of a block that is flat only the first is worth it, which has every value
    // there is. What another decodes to is told too roughly for that.
    let mut worth = Worth::new(simd, spread);
    for mode in &MODES {
        let &(number, bits, difference) = mode;
        let worth = worth.next::<SIGNED>(simd, bits, [difference; 2]);
        if !worth.any_true() {
            continue;
        }
        let (ends, error) = stored::<S, SIGNED>(simd, form, *mode);
        let better = error.simd_lt(least) & worth;
        least = better.select(error, least);
        let step = (1u32 << (16 - bits)) as f32;
        let most = difference.map_or(1e9, most);
        best.number = better.select(U::splat(simd, number), best.number);
        best.step = better.select(F::splat(simd, step), best.step);
        best.most = better.select(F::splat(simd, most), best.most);
        for end in 0..2 {
            best.ends[end] = picked(better, &ends[end], &best.ends[end]);
        }
    }
    best
}

/// How far apart two ends can be whose difference has `bits` bits. Never the
/// least there is, which has no opposite: the ends may have to change places.
const fn most(bits: u32) -> f32 {
    ((1u32 << (bits - 1)) - 1) as f32
}

/// The block of the endpoints of `mode`, and the nearest indices between them;
/// its error where it is `measured`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn indexed<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    mode: &Mode<S>,
    measured: bool,
) -> Fit<S> {
    let between = Between::new::<SIGNED>(simd, &pixels.mean, &mode.ends, mode.step);
    let line = between.line::<WEIGHTED>(simd, TOP);
    let turned = pixels
        .index(simd, &line, 0, TOP)
        .simd_gt(F::splat(simd, 0.5 * TOP));
    let mut indices = [U::splat(simd, 0); 2];
    let mut error = Tally::new(simd);
    for pixel in 0..16 {
        let index = pixels.index(simd, &line, pixel, TOP);
        if measured {
            let off = between.apart::<SIGNED>(simd, index, TOP, &pixels.values(simd, pixel));
            error.add(simd, &off, pixels, pixel);
        }
        // From the other end the same place has the index that is left.
        let index = turned.select(F::splat(simd, TOP) - index, index);
        let bits = whole(simd, index) & U::splat(simd, 15);
        indices[pixel / 8] |= bits << (4 * (pixel as u32 % 8));
    }
    Fit {
        error,
        mode: *mode,
        indices,
        turned,
    }
}

/// `fit` with each endpoint moved a step wherever that is better, `sweeps`
/// times over all of them. Every move is measured with the indices that are the
/// nearest then.
///
/// Out of line, so that what it takes of the stack is not there for the rest.
#[inline(never)]
pub(super) fn nudged<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    fit: &Fit<S>,
    sweeps: usize,
) -> Fit<S> {
    simd.vectorize(
        #[inline(always)]
        || nudged_here::<S, SIGNED, WEIGHTED>(simd, pixels, fit, sweeps),
    )
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn nudged_here<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    fit: &Fit<S>,
    sweeps: usize,
) -> Fit<S> {
    let mode = fit.mode;
    let Mode { step, most, .. } = mode;
    let (least, top) = range::<S, SIGNED>(simd, step);
    let mut ends = mode.ends;
    let mut between = Between::new::<SIGNED>(simd, &pixels.mean, &ends, step);
    let mut error = between_error::<S, SIGNED, WEIGHTED>(simd, pixels, &between);
    for _ in 0..sweeps {
        let ways = ways::<S, WEIGHTED>(simd, pixels, &between);
        for channel in 0..3 {
            for end in 0..2 {
                let mut next = ends;
                next[end][channel] += ways[end][channel];
                let mut tried = between;
                tried.set::<SIGNED>(simd, &pixels.mean, &next, step, channel);
                let found = between_error::<S, SIGNED, WEIGHTED>(simd, pixels, &tried);
                let moved = next[end][channel];
                let far = (next[1][channel] - next[0][channel]).abs();
                let better = found.simd_lt(error)
                    & moved.simd_ge(least)
                    & moved.simd_le(top)
                    & far.simd_le(most);
                error = better.select(found, error);
                ends[end][channel] = better.select(moved, ends[end][channel]);
                between.set::<SIGNED>(simd, &pixels.mean, &ends, step, channel);
            }
        }
    }
    let mode = Mode { ends, ..mode };
    indexed::<S, SIGNED, WEIGHTED>(simd, pixels, &mode, true)
}

/// Which way each end would have to move, a step, for the pixels to come nearer
/// with the indices they have: against what the error grows by.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ways<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    between: &Between<S>,
) -> [Color<S>; 2] {
    let zero = F::splat(simd, 0.0);
    let line = between.line::<WEIGHTED>(simd, TOP);
    let mut slopes = [[zero; 3]; 2];
    for pixel in 0..16 {
        let index = pixels.index(simd, &line, pixel, TOP);
        let color = pixels.color(pixel);
        let off = between.about(simd, index, TOP, &color);
        let weight = pixels.weight(simd, pixel);
        let far = far(simd, index, TOP);
        for channel in 0..3 {
            let mut off = off[channel];
            if WEIGHTED {
                off *= weight[channel];
            }
            let second = off * far;
            slopes[0][channel] += off - second;
            slopes[1][channel] += second;
        }
    }
    for slope in slopes.as_flattened_mut() {
        *slope = against(simd, *slope);
    }
    slopes
}

/// The error of the nearest indices along `between`, by the weights.
///
/// Out of line, as every move of an endpoint takes it.
#[inline(never)]
fn between_error<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    between: &Between<S>,
) -> F<S> {
    simd.vectorize(
        #[inline(always)]
        || {
            let line = between.line::<WEIGHTED>(simd, TOP);
            let mut error = F::splat(simd, 0.0);
            for pixel in 0..16 {
                let index = pixels.index(simd, &line, pixel, TOP);
                let values = pixels.values(simd, pixel);
                let off = between.apart::<SIGNED>(simd, index, TOP, &values);
                error += pixels.squared(simd, &off, pixel);
            }
            error
        },
    )
}

/// The endpoints of `mode` that come nearest to the ends of `form`, and the
/// error they come to. Two that are farther apart than the mode can say are
/// drawn together.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stored<S: Simd, const SIGNED: bool>(
    simd: S,
    form: &Form<S>,
    (_, bits, difference): (u32, u32, Option<u32>),
) -> ([Color<S>; 2], F<S>) {
    let mut ends = form.ends;
    let mut error = F::splat(simd, 0.0);
    for channel in 0..3 {
        let own = form.channel(channel);
        let (first, second) = (own.first, own.last);
        let end = quantized::<S, SIGNED>(simd, own.start, bits);
        let mut x = decoded::<S, SIGNED>(simd, end, bits) - first;
        // What the first is off by, the second makes up for.
        let other = quantized::<S, SIGNED>(simd, own.second(x), bits);
        let mut pair = [end, other];
        if let Some(difference) = difference {
            let most = F::splat(simd, most(difference));
            let way = other - end;
            let near = way.max(-most).min(most);
            // What is too much is taken from both ends, as the indices have it:
            // the least squares' answer for ends so far apart.
            pair[0] = end + rounded(simd, (way - near) * form.far[channel]);
            pair[1] = pair[0] + near;
            x = decoded::<S, SIGNED>(simd, pair[0], bits) - first;
        }
        let y = decoded::<S, SIGNED>(simd, pair[1], bits) - second;
        error += own.error(x, y);
        ends[0][channel] = pair[0];
        ends[1][channel] = pair[1];
    }
    (ends, error)
}

impl<S: Simd> Fit<S> {
    /// `self` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn or(&self, which: M<S>, other: &Self) -> Self {
        let (a, b) = (&self.mode, &other.mode);
        Self {
            error: self.error.or(which, &other.error),
            mode: Mode {
                number: which.select(a.number, b.number),
                step: which.select(a.step, b.step),
                most: which.select(a.most, b.most),
                ends: [
                    picked(which, &a.ends[0], &b.ends[0]),
                    picked(which, &a.ends[1], &b.ends[1]),
                ],
            },
            indices: [
                which.select(self.indices[0], other.indices[0]),
                which.select(self.indices[1], other.indices[1]),
            ],
            turned: (which & self.turned) | (!which & other.turned),
        }
    }

    /// Writes the blocks to `fits`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn store(&self, simd: S, fits: &mut Fits) {
        let Mode { number, most, .. } = self.mode;
        let [low, high] = self.mode.ends;
        let ends = [
            picked(self.turned, &high, &low),
            picked(self.turned, &low, &high),
        ];
        let ten = U::splat(simd, 0x3FF);
        // Mode 3 stores the second endpoint, and the others how far it is from
        // the first.
        let plain = number.simd_eq(U::splat(simd, 3));
        // The bits of the second: one more than the most it can be apart has.
        let two = F::splat(simd, 2.0);
        let bits = whole(simd, two * most + F::splat(simd, 1.0));
        let mask = plain.select(ten, bits & ten);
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
