//! The quick fit of two subsets: the partitions most likely to be a block's
//! best, and the best of the ten modes for each.
//!
//! Every lane has a partition of its own, so both of its lines are fitted in
//! one pass over the pixels, each of which picks the numbers of its half.

use fearless_simd::prelude::*;

use super::lanes::{
    Between, Channel, Color, F, Form, Line, M, MORE, OUT, Pixels, ROUND, Sums, Tally, U, Worth,
    against, are_out, beside, decoded, dot, far, index, over, per_index, picked, quantized, range,
    whole,
};
use super::{LANES, Plan};
use crate::bc6h::tables::{FIELDS, M as M_FIELD, MODES, PB, endpoint};
use crate::bptc::{ANCHORS2, PARTITIONS2};

/// The partitions a block can have.
pub(super) const PARTITIONS: usize = 32;

/// The last index of a half.
const TOP: f32 = 7.0;

/// The pixels of each partition's second half, a bit each.
const SECOND: [u32; PARTITIONS] = {
    let mut all = [0; PARTITIONS];
    let mut partition = 0;
    while partition < PARTITIONS {
        let mut pixel = 0;
        while pixel < 16 {
            all[partition] |= (PARTITIONS2[partition][pixel] as u32) << pixel;
            pixel += 1;
        }
        partition += 1;
    }
    all
};

/// The modes that have endpoints of so many bits.
struct Group {
    bits: u32,
    /// The bits of a difference from the first endpoint, the most first, or
    /// none where the endpoints are stored whole.
    differences: [Option<u32>; 2],
    /// Each mode's row, and which of the two each channel has.
    modes: &'static [(u32, [usize; 3])],
}

const GROUPS: [Group; 6] = [
    Group {
        bits: 11,
        differences: [Some(5), Some(4)],
        modes: &[(2, [0, 1, 1]), (3, [1, 0, 1]), (4, [1, 1, 0])],
    },
    Group {
        bits: 10,
        differences: [Some(5), Some(5)],
        modes: &[(0, [0, 0, 0])],
    },
    Group {
        bits: 9,
        differences: [Some(5), Some(5)],
        modes: &[(5, [0, 0, 0])],
    },
    Group {
        bits: 8,
        differences: [Some(6), Some(5)],
        modes: &[(6, [0, 1, 1]), (7, [1, 0, 1]), (8, [1, 1, 0])],
    },
    Group {
        bits: 7,
        differences: [Some(6), Some(6)],
        modes: &[(1, [0, 0, 0])],
    },
    Group {
        bits: 6,
        differences: [None, None],
        modes: &[(9, [0, 0, 0])],
    },
];

/// The most bits of endpoints whose rounding is worth trying either way.
const COARSE: u32 = 8;

/// The best blocks of two subsets.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(super) struct Halved {
    /// The squared error of each by the weights, and every value alike as
    /// [`super::Fits`] has it.
    pub(super) error: [f32; LANES],
    pub(super) about: [f32; LANES],
    pub(super) low: [u32; LANES],
    row: [u32; LANES],
    partition: [u32; LANES],
    /// By endpoint and channel, as the mode stores them, in the low bits; each
    /// endpoint has a fourth channel that is never read.
    ends: [[u32; LANES]; 16],
    /// Three bits a pixel, eight pixels to a word.
    indices: [[u32; LANES]; 2],
}

impl Halved {
    pub(super) const fn new() -> Self {
        Self {
            error: [0.0; LANES],
            about: [0.0; LANES],
            low: [0; LANES],
            row: [0; LANES],
            partition: [0; LANES],
            ends: [[0; LANES]; 16],
            indices: [[0; LANES]; 2],
        }
    }

    /// The bytes of the block of `lane`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn block(&self, lane: usize) -> [u8; 16] {
        let partition = self.partition[lane] as usize % PARTITIONS;
        let row = self.row[lane] as usize % RUNS.len();
        let mut indices = u64::from(self.indices[0][lane]) | u64::from(self.indices[1][lane]) << 24;
        // The second half's anchor has an index of the lower half: its two
        // ends may have to change places.
        let anchor = 3 * u32::from(ANCHORS2[partition]) + 2;
        let turned = indices >> anchor & 1;
        if turned == 1 {
            indices ^= INDICES[partition];
        }

        // The third changes places with the fourth.
        let turned = 4 * turned as usize;
        let mut ends = [0; 16];
        for (n, end) in ends.iter_mut().enumerate() {
            *end = self.ends[n ^ (turned & (n >> 1))][lane];
        }
        debug_assert!(fit_the_mode(row, &ends), "{ends:x?} in row {row}");
        let runs = &RUNS[row];
        let low = u64::from(MODES[row].number) | bits(&runs.low, &ends);
        let mut high = (partition as u64) << 13 | bits(&runs.high, &ends);

        // An anchor's index has no top bit.
        let without = |indices: u64, bit: u32| {
            let low = (1 << bit) - 1;
            (indices & low) | (indices >> 1 & !low)
        };
        let indices = without(without(indices, anchor), 2);
        high |= indices << 18;
        let mut block = [0; 16];
        block[..8].copy_from_slice(&low.to_le_bytes());
        block[8..].copy_from_slice(&high.to_le_bytes());
        block
    }
}

/// Whether every end of `ends` is one that the mode of `row` can store: the
/// bits past its own would be lost, and with them what it stands for.
fn fit_the_mode(row: usize, ends: &[u32; 16]) -> bool {
    ends.iter().enumerate().all(|(n, &end)| {
        let (end_of, channel) = (n / 4, n % 4);
        // As a float of that size has it: its low bits are the number's.
        let end = (end as i32).wrapping_sub(ROUND.to_bits() as i32);
        let half = if end_of == 0 || !MODES[row].transformed {
            // In the signed format it has a sign, and else a bit more.
            1 << MODES[row].endpoint_bits
        } else {
            1 << (MODES[row].delta_bits[channel.min(2)] - 1)
        };
        channel == 3 || (-half..half).contains(&end)
    })
}

/// The bits that `runs` have of `ends`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn bits(runs: &[Run], ends: &[u32; 16]) -> u64 {
    let mut word = 0;
    for run in runs {
        let value = ends[usize::from(run.end % 16)];
        word |= u64::from(value >> (run.from % 32) & u32::from(run.mask)) << (run.at % 64);
    }
    word
}

/// Bits of a block that are bits of an endpoint, one after the other.
#[derive(Clone, Copy)]
struct Run {
    /// Four times the endpoint, and the channel.
    end: u8,
    /// The endpoint's first bit of them, and as many ones as there are.
    from: u8,
    mask: u16,
    /// Their first bit of the half of the block that they are in.
    at: u8,
}

/// A mode's endpoints: the runs of each half of its blocks.
#[derive(Clone, Copy)]
struct Runs {
    low: [Run; 21],
    high: [Run; 7],
}

/// Each mode's endpoints, by row.
const RUNS: [Runs; 10] = {
    let none = Run {
        end: 0,
        from: 0,
        mask: 0,
        at: 0,
    };
    let mut all = [Runs {
        low: [none; 21],
        high: [none; 7],
    }; 10];
    let mut row = 0;
    while row < all.len() {
        let (mut low, mut high, mut at, mut field) = (0, 0, 0, 0);
        while field < FIELDS[row].len() {
            let own = FIELDS[row][field];
            let len = own.len();
            field += 1;
            if own.var == M_FIELD || own.var == PB {
                assert!(own.var == M_FIELD || at == 77);
                at += len;
                continue;
            }
            // None is turned around, but some are of both halves.
            assert!(own.a >= own.b);
            let var = own.var - endpoint(0, 0);
            let mut done = 0;
            while done < len {
                let most = len - done;
                let bits = if at < 64 && at + most > 64 {
                    64 - at
                } else {
                    most
                };
                let run = Run {
                    end: 4 * (var / 3) + var % 3,
                    from: own.b + done,
                    mask: (1 << bits) - 1,
                    at: at % 64,
                };
                if at < 64 {
                    all[row].low[low] = run;
                    low += 1;
                } else {
                    all[row].high[high] = run;
                    high += 1;
                }
                at += bits;
                done += bits;
            }
        }
        assert!(at == 82);
        row += 1;
    }
    all
};

/// The bits of the indices of each partition's second half, three a pixel.
const INDICES: [u64; PARTITIONS] = {
    let mut all = [0; PARTITIONS];
    let mut partition = 0;
    while partition < PARTITIONS {
        let mut pixel = 0;
        while pixel < 16 {
            if SECOND[partition] >> pixel & 1 == 1 {
                all[partition] |= 7 << (3 * pixel);
            }
            pixel += 1;
        }
        partition += 1;
    }
    all
};

/// The fit of a partition, as [`Halved`] has it.
#[derive(Clone, Copy)]
pub(super) struct Fit<S: Simd> {
    pub(super) error: Tally<S>,
    mode: Mode<S>,
    partition: U<S>,
    /// Three bits a pixel, eight pixels to a word.
    indices: [U<S>; 2],
}

impl<S: Simd> Fit<S> {
    /// `self` where `which` is set, and `other` elsewhere.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn or(&self, which: M<S>, other: &Self) -> Self {
        Self {
            error: self.error.or(which, &other.error),
            mode: Mode {
                row: which.select(self.mode.row, other.mode.row),
                step: which.select(self.mode.step, other.mode.step),
                ends: [
                    picked(which, &self.mode.ends[0], &other.mode.ends[0]),
                    picked(which, &self.mode.ends[1], &other.mode.ends[1]),
                    picked(which, &self.mode.ends[2], &other.mode.ends[2]),
                    picked(which, &self.mode.ends[3], &other.mode.ends[3]),
                ],
            },
            partition: which.select(self.partition, other.partition),
            indices: [
                which.select(self.indices[0], other.indices[0]),
                which.select(self.indices[1], other.indices[1]),
            ],
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn store(&self, simd: S, to: &mut Halved) {
        self.error.by.store_array(&mut to.error);
        self.error.about.store_array(&mut to.about);
        self.error.low.store_array(&mut to.low);
        self.mode.row.store_array(&mut to.row);
        self.partition.store_array(&mut to.partition);
        for half in 0..2 {
            self.indices[half].store_array(&mut to.indices[half]);
        }
        // All modes but the last store how far the others are from the first.
        let plain = self.mode.row.simd_eq(U::splat(simd, 9));
        for channel in 0..3 {
            let first = self.mode.ends[0][channel];
            whole(simd, first).store_array(&mut to.ends[channel]);
            let from = plain.select(F::splat(simd, 0.0), first);
            for end in 1..4 {
                let stored = self.mode.ends[end][channel] - from;
                whole(simd, stored).store_array(&mut to.ends[4 * end + channel]);
            }
        }
    }
}

/// How many sums rank a partition: of the weights, of the values along each of
/// the block's axes, of how much the squares along the first are more than
/// those along the second, and of the products of those two.
const SUMS: usize = 6;

/// The partitions of a batch by how near to a line their halves lie.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(super) struct Ranked {
    /// How far each pixel is along the first two axes.
    plane: [[[f32; LANES]; 16]; 2],
    /// The sums of each partition's second half. Where every value counts alike
    /// the first is left out.
    sums: [[[f32; LANES]; PARTITIONS]; SUMS],
    /// The same of the whole block.
    all: [[f32; LANES]; SUMS],
    /// About the error of each.
    scores: [[f32; LANES]; PARTITIONS],
}

impl Ranked {
    pub(super) const fn new() -> Self {
        Self {
            plane: [[[0.0; LANES]; 16]; 2],
            sums: [[[0.0; LANES]; PARTITIONS]; SUMS],
            all: [[0.0; LANES]; SUMS],
            scores: [[0.0; LANES]; PARTITIONS],
        }
    }

    /// The likeliest partition of each lane after `last`: the one with the next
    /// score, or of two that are alike, the later.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn next<S: Simd>(&self, simd: S, last: &mut Likely<S>) -> [u32; LANES] {
        let mut least = F::splat(simd, f32::INFINITY);
        let mut which = U::splat(simd, 0);
        for (partition, scores) in self.scores.iter().enumerate() {
            let score = F::load_array_ref(simd, scores);
            let partition = U::splat(simd, partition as u32);
            let later = score.simd_eq(last.score) & partition.simd_gt(last.partition);
            let left = score.simd_gt(last.score) | later;
            let better = score.simd_lt(least) & left;
            least = better.select(score, least);
            which = better.select(partition, which);
        }
        *last = Likely {
            score: least,
            partition: which,
        };
        let mut next = [0; LANES];
        which.store_array(&mut next);
        next
    }
}

/// A partition of each lane, and its score.
#[derive(Clone, Copy)]
struct Likely<S: Simd> {
    score: F<S>,
    partition: U<S>,
}

/// The best block of two subsets for each of a batch, by `plan`. The `axes` are
/// each block's own.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn fitted<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    axes: &[Color<S>; 3],
    plan: &Plan,
    ranking: &mut Ranked,
) -> Fit<S> {
    ranked(simd, pixels, axes, ranking);
    let mut last = Likely {
        score: F::splat(simd, f32::NEG_INFINITY),
        partition: U::splat(simd, 0),
    };
    let mut best = halves::<S, SIGNED, WEIGHTED>(simd, pixels, plan.both, ranking, &mut last);
    for _ in 1..plan.partitions {
        let other = halves::<S, SIGNED, WEIGHTED>(simd, pixels, plan.both, ranking, &mut last);
        best = other.or(other.error.by.simd_lt(best.error.by), &best);
    }
    best
}

/// Ranks the partitions by how near to a line each of their halves lies.
///
/// The `axes` are the block's own, so a line that a half lies about is taken to
/// be in the plane of the first two.
///
/// Out of line, so that what it takes of the stack is not there for the rest.
#[inline(never)]
fn ranked<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    axes: &[Color<S>; 3],
    ranking: &mut Ranked,
) {
    simd.vectorize(
        #[inline(always)]
        || ranked_here(simd, pixels, axes, ranking),
    );
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn ranked_here<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    axes: &[Color<S>; 3],
    ranking: &mut Ranked,
) {
    let zero = F::splat(simd, 0.0);
    let root = pixels.root();
    let mut each = [[zero; 16]; SUMS];
    for pixel in 0..16 {
        let color = pixels.evened(&root, pixel);
        let (x, y) = (dot(&axes[0], &color), dot(&axes[1], &color));
        let z = dot(&axes[2], &color);
        x.store_array(&mut ranking.plane[0][pixel]);
        y.store_array(&mut ranking.plane[1][pixel]);
        let own = pixels.own(simd, pixel);
        let [u, v, w] = if WEIGHTED {
            [x * own, y * own, z * own]
        } else {
            [x, y, z]
        };
        let all = [own, u, v, w, x * u - y * v, x * v];
        for (each, all) in each.iter_mut().zip(all) {
            each[pixel] = all;
        }
    }

    // The partitions have few rows between them that differ, so each is the
    // sum of four.
    for (n, each) in each.iter().enumerate() {
        if !WEIGHTED && n == 0 {
            continue;
        }
        let mut rows = [[zero; 16]; 4];
        for (row, each) in rows.iter_mut().zip(each.as_chunks::<4>().0) {
            for pixel in 0..4 {
                for lower in 0..1 << pixel {
                    row[(1 << pixel) + lower] = row[lower] + each[pixel];
                }
            }
        }
        let all = (rows[0][15] + rows[1][15]) + (rows[2][15] + rows[3][15]);
        all.store_array(&mut ranking.all[n]);
        for (second, sums) in SECOND.iter().zip(&mut ranking.sums[n]) {
            let row = |at: u32| (second >> (4 * at) & 15) as usize;
            let [a, b, c, d] = [row(0), row(1), row(2), row(3)];
            let sum = (rows[0][a] + rows[1][b]) + (rows[2][c] + rows[3][d]);
            sum.store_array(sums);
        }
    }

    let mut all = [zero; SUMS];
    for (all, from) in all.iter_mut().zip(&ranking.all) {
        *all = F::load_array_ref(simd, from);
    }
    for partition in 0..PARTITIONS {
        let mut second = [zero; SUMS];
        for (second, from) in second.iter_mut().zip(&ranking.sums) {
            *second = F::load_array_ref(simd, &from[partition]);
        }
        let mut first = all;
        for (first, second) in first.iter_mut().zip(&second) {
            *first -= *second;
        }
        if WEIGHTED {
            first[0] = over(simd, first[0]);
            second[0] = over(simd, second[0]);
        } else {
            let count = SECOND[partition].count_ones() as f32;
            first[0] = F::splat(simd, 1.0 / (16.0 - count));
            second[0] = F::splat(simd, 1.0 / count);
        }
        let score = apart_from_line(simd, &first) + apart_from_line(simd, &second);
        score.store_array(&mut ranking.scores[partition]);
    }
}

/// How much of the squared length of a line's pixels the steps of its indices
/// leave as error.
const STEPS: f32 = 1.0 / 120.0;

/// By the sums of a half, of which the first is one over their count: how much
/// more its pixels vary along the first axis than along the second, and twice
/// how much they do along both together.
#[cfg_attr(not(debug_assertions), inline(always))]
fn slant<S: Simd>(_: S, sums: &[F<S>; SUMS]) -> [F<S>; 2] {
    let [per, x, y, _, apart, both] = *sums;
    let both = both - (x * y) * per;
    [apart - (x * x - y * y) * per, both + both]
}

/// About what the error is of pixels coded by a line, by their sums, less what
/// it is in every partition.
#[cfg_attr(not(debug_assertions), inline(always))]
fn apart_from_line<S: Simd>(simd: S, sums: &[F<S>; SUMS]) -> F<S> {
    let [per, x, y, z, ..] = *sums;
    let [apart, twice] = slant(simd, sums);
    // Of the two eigenvalues in the plane, half the sum less half the root is
    // off the line. All that the squares come to is the same in every
    // partition, so only what the mean takes from it is left.
    let root = (apart * apart + twice * twice).sqrt();
    let mean = (x * x + y * y) * F::splat(simd, 0.5 + 0.5 * STEPS) + z * z;
    -(mean * per + root * F::splat(simd, 0.5 - 0.5 * STEPS))
}

/// Which half each pixel of a lane is of.
#[derive(Clone, Copy)]
struct Split<S: Simd> {
    second: U<S>,
}

impl<S: Simd> Split<S> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn new(simd: S, partition: &[u32; LANES]) -> Self {
        let mut second = [0; LANES];
        for (second, &partition) in second.iter_mut().zip(partition) {
            *second = SECOND[partition as usize % PARTITIONS];
        }
        Self {
            second: U::load_array(simd, second),
        }
    }

    /// The lanes in which `pixel` is of the first half.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn first(&self, simd: S, pixel: usize) -> M<S> {
        (self.second & U::splat(simd, 1 << pixel)).simd_eq(U::splat(simd, 0))
    }
}

/// The sums of a half, whose values are taken from its own mean.
#[derive(Clone, Copy)]
struct Half<S: Simd> {
    /// The mean, from the block's.
    mean: Color<S>,
    sums: Sums<S>,
}

/// The fit of the likeliest partition of each lane after `last` in `ranking`,
/// with the first ends tried from either side where `both` is set.
///
/// Out of line, as every partition of a plan takes it.
#[inline(never)]
fn halves<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    both: bool,
    ranking: &Ranked,
    last: &mut Likely<S>,
) -> Fit<S> {
    simd.vectorize(
        #[inline(always)]
        || halves_here::<S, SIGNED, WEIGHTED>(simd, pixels, both, ranking, last),
    )
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn halves_here<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    both: bool,
    ranking: &Ranked,
    last: &mut Likely<S>,
) -> Fit<S> {
    let partition = ranking.next(simd, last);
    let split = Split::new(simd, &partition);
    let along = along(simd, pixels, &split, ranking, &partition);
    let mut laid = laid(simd, pixels, &split, &along);
    let out = are_out::<S, SIGNED>(simd, &laid.forms[0].ends)
        | are_out::<S, SIGNED>(simd, &laid.forms[1].ends);
    if out.any_true() {
        let (along, best) = (along, laid);
        laid = kept_in::<S, SIGNED, WEIGHTED>(simd, pixels, &split, &along, &best);
    }
    // The first end is the one that the others are stored from, and the first
    // pixel's index is of the lower half.
    let turned = laid.first.simd_gt(F::splat(simd, 0.5 * TOP));
    let [one, two] = laid.forms;
    let one = one.turned::<WEIGHTED>(simd, turned);
    let forms = [one.begun::<SIGNED>(simd), two.begun::<SIGNED>(simd)];
    let mode = held::<S, SIGNED>(simd, &forms, both);
    let partition = U::load_array(simd, partition);
    indexed::<S, SIGNED, WEIGHTED>(simd, pixels, &split, partition, &mode)
}

/// How far each pixel is along the line of its half of `split`, whose partitions
/// are `partition`, as a part of the way between the outermost.
#[cfg_attr(not(debug_assertions), inline(always))]
fn along<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    ranking: &Ranked,
    partition: &[u32; LANES],
) -> [F<S>; 16] {
    let zero = F::splat(simd, 0.0);
    // The covariance of each half, by the sums that the ranking made.
    let mut parts = [[zero; SUMS]; 2];
    for n in 0..SUMS {
        let mut second = [0.0; LANES];
        for (lane, second) in second.iter_mut().enumerate() {
            let partition = partition[lane] as usize % PARTITIONS;
            *second = if !WEIGHTED && n == 0 {
                SECOND[partition].count_ones() as f32
            } else {
                ranking.sums[n][partition][lane]
            };
        }
        parts[1][n] = F::load_array(simd, second);
        let all = if !WEIGHTED && n == 0 {
            F::splat(simd, 16.0)
        } else {
            F::load_array_ref(simd, &ranking.all[n])
        };
        parts[0][n] = all - parts[1][n];
    }
    let mut axes = [[zero; 2]; 2];
    for (part, axis) in parts.iter_mut().zip(&mut axes) {
        part[0] = over(simd, part[0]);
        // The first eigenvector, by the axis it is nearer to.
        let [apart, twice] = slant(simd, part);
        let long = apart.abs() + (apart * apart + twice * twice).sqrt();
        let first = apart.simd_ge(zero);
        *axis = [first.select(long, twice), first.select(twice, long)];
    }

    let mut along = [zero; 16];
    let most = F::splat(simd, f32::MAX);
    let (mut low, mut high) = ([most; 2], [-most; 2]);
    for (pixel, along) in along.iter_mut().enumerate() {
        let first = split.first(simd, pixel);
        let x = F::load_array_ref(simd, &ranking.plane[0][pixel]);
        let y = F::load_array_ref(simd, &ranking.plane[1][pixel]);
        *along =
            first.select(axes[0][0], axes[1][0]) * x + first.select(axes[0][1], axes[1][1]) * y;
        let (mut least, mut greatest) = (*along, *along);
        if WEIGHTED {
            let counts = pixels.own(simd, pixel).simd_gt(zero);
            least = counts.select(least, most);
            greatest = counts.select(greatest, -most);
        }
        low[0] = low[0].min(first.select(least, most));
        high[0] = high[0].max(first.select(greatest, -most));
        low[1] = low[1].min(first.select(most, least));
        high[1] = high[1].max(first.select(-most, greatest));
    }
    let scale = [
        per_index(simd, high[0] - low[0], 1.0),
        per_index(simd, high[1] - low[1], 1.0),
    ];
    for (pixel, along) in along.iter_mut().enumerate() {
        let first = split.first(simd, pixel);
        let from = first.select(low[0], low[1]);
        *along = (*along - from) * first.select(scale[0], scale[1]);
    }

    along
}

/// What the halves come to by a layout of the indices.
#[derive(Clone, Copy)]
struct Laid<S: Simd> {
    /// The first pixel's index.
    first: F<S>,
    forms: [Form<S>; 2],
}

/// The halves of `split` by the layout that fits each best, whose pixels are
/// `along` of the way.
#[cfg_attr(not(debug_assertions), inline(always))]
fn laid<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    along: &[F<S>; 16],
) -> Laid<S> {
    let layouts = laid_out(simd, pixels, split, along);
    let mut halves = parted(simd, pixels, split);
    laid_by(simd, pixels, split, along, &layouts, &mut halves)
}

/// The same by `layouts`, one for each of `halves`, whose sums are made anew.
#[cfg_attr(not(debug_assertions), inline(always))]
fn laid_by<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    along: &[F<S>; 16],
    layouts: &[[F<S>; 2]; 2],
    halves: &mut [Half<S>; 2],
) -> Laid<S> {
    let mut indices = [F::splat(simd, 0.0); 16];
    for (pixel, index) in indices.iter_mut().enumerate() {
        let first = split.first(simd, pixel);
        let from = first.select(layouts[0][0], layouts[1][0]);
        let by = first.select(layouts[0][1], layouts[1][1]);
        *index = self::index(simd, along[pixel] * by + from, TOP);
    }
    summed(simd, pixels, split, &indices, halves);
    let mut means = [pixels.mean; 2];
    for (mean, half) in means.iter_mut().zip(&*halves) {
        for channel in 0..3 {
            mean[channel] += half.mean[channel];
        }
    }
    Laid {
        first: indices[0],
        forms: [
            Form::new::<WEIGHTED>(simd, &halves[0].sums, &means[0]),
            Form::new::<WEIGHTED>(simd, &halves[1].sums, &means[1]),
        ],
    }
}

/// `best`, or for a half whose ends are far past what a block can hold, the
/// layout that fits it best with ends that it can. A layout that leaves the
/// last indices out reaches past the values there, so each is tried the other
/// way around too.
///
/// Out of line, as few blocks need it.
#[inline(never)]
fn kept_in<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    along: &[F<S>; 16],
    best: &Laid<S>,
) -> Laid<S> {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut best = *best;
            let [one, two] = best.forms;
            let costs = [one.kept::<SIGNED>(simd).1, two.kept::<SIGNED>(simd).1];
            let far = F::splat(simd, OUT);
            let out = [
                costs[0].simd_gt(one.count(0) * far),
                costs[1].simd_gt(two.count(0) * far),
            ];
            if !(out[0] | out[1]).any_true() {
                return best;
            }
            let mut gains = [one.gain(simd) - costs[0], two.gain(simd) - costs[1]];
            let mut halves = parted(simd, pixels, split);
            for [from, to] in STARTS {
                for [from, to] in [[from, to], [TOP - to, TOP - from]] {
                    let layout = [F::splat(simd, from), F::splat(simd, to - from)];
                    let other = laid_by(simd, pixels, split, along, &[layout; 2], &mut halves);
                    for half in 0..2 {
                        let form = &other.forms[half];
                        let gain = form.gain(simd) - form.kept::<SIGNED>(simd).1;
                        let better = gain.simd_gt(gains[half]) & out[half];
                        gains[half] = better.select(gain, gains[half]);
                        best.forms[half] = form.or(better, &best.forms[half]);
                        if half == 0 {
                            best.first = better.select(other.first, best.first);
                        }
                    }
                }
            }
            best
        },
    )
}

/// The layout of the indices that fits the pixels of each half best, which are
/// `along` of the way between its outermost values: the index of the first of
/// those, and how many there are to the other.
///
/// How well one fits is how much of the pixels' spread along the line least
/// squares accounts for. The other two directions are nearly the same in all.
#[cfg_attr(not(debug_assertions), inline(always))]
fn laid_out<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    along: &[F<S>; 16],
) -> [[F<S>; 2]; 2] {
    let zero = F::splat(simd, 0.0);
    // What each pixel counts for in either half, and its place by that.
    let mut owns = [[zero; 16]; 2];
    let mut ways = [[zero; 16]; 2];
    let mut counts = [zero; 2];
    let mut means = [zero; 2];
    for (pixel, along) in along.iter().enumerate() {
        let first = split.first(simd, pixel);
        let own = pixels.own(simd, pixel);
        let each = [first.select(own, zero), first.select(zero, own)];
        for half in 0..2 {
            owns[half][pixel] = each[half];
            ways[half][pixel] = each[half] * *along;
            counts[half] += each[half];
            means[half] += ways[half][pixel];
        }
    }
    for (mean, count) in means.iter_mut().zip(counts) {
        *mean *= over(simd, count);
    }

    let mut best = [[zero; 2]; 2];
    let mut gains = [F::splat(simd, -1.0); 2];
    for [from, to] in &STARTS {
        let (from, by) = (F::splat(simd, *from), F::splat(simd, to - from));
        let mut fars = [zero; 2];
        let mut squares = [zero; 2];
        let mut products = [zero; 2];
        for pixel in 0..16 {
            let far = far(simd, index(simd, along[pixel] * by + from, TOP), TOP);
            for half in 0..2 {
                let own = far * owns[half][pixel];
                fars[half] += own;
                squares[half] += own * far;
                products[half] += far * ways[half][pixel];
            }
        }
        for half in 0..2 {
            let (count, far) = (counts[half], fars[half]);
            let apart = products[half] - far * means[half];
            let det = count * squares[half] - far * far;
            // Where every pixel has the same index, nothing is gained.
            let least = count * count * F::splat(simd, 1e-5);
            let some = det.simd_gt(least);
            let gain = apart * apart * count / det.max(F::splat(simd, f32::MIN_POSITIVE));
            let gain = some.select(gain, zero);
            let better = gain.simd_gt(gains[half] * F::splat(simd, MORE));
            gains[half] = better.select(gain, gains[half]);
            best[half][0] = better.select(from, best[half][0]);
            best[half][1] = better.select(by, best[half][1]);
        }
    }
    best
}

/// Where the outermost values of a half are among the indices, to start with.
/// With so many, least squares gains nothing by a second round, and others gain
/// a hundredth of a decibel at most.
const STARTS: [[f32; 2]; 6] = [
    [-0.07, 7.07],
    [0.0, 6.0],
    [0.0, 5.0],
    [0.0, 4.0],
    [-0.35, 7.0],
    [0.0, 7.35],
];

/// The halves of `split`, with no sums by index yet.
#[cfg_attr(not(debug_assertions), inline(always))]
fn parted<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
) -> [Half<S>; 2] {
    let zero = F::splat(simd, 0.0);
    let mut counts = [[zero; 3]; 2];
    let mut means = [[zero; 3]; 2];
    let one = F::splat(simd, 1.0);
    for pixel in 0..16 {
        let first = split.first(simd, pixel);
        let color = pixels.color(pixel);
        if WEIGHTED {
            let weight = pixels.weight(simd, pixel);
            for channel in 0..3 {
                let value = weight[channel] * color[channel];
                means[0][channel] += first.select(value, zero);
                means[1][channel] += first.select(zero, value);
                counts[0][channel] += first.select(weight[channel], zero);
                counts[1][channel] += first.select(zero, weight[channel]);
            }
        } else {
            for channel in 0..3 {
                means[1][channel] += first.select(zero, color[channel]);
            }
            counts[1][0] += first.select(zero, one);
        }
    }
    if !WEIGHTED {
        // The values are from the block's mean, so in all they come to 0.
        means[0] = [-means[1][0], -means[1][1], -means[1][2]];
        counts = [[F::splat(simd, 16.0) - counts[1][0]; 3], [counts[1][0]; 3]];
    }
    for (count, mean) in counts.iter().zip(&mut means) {
        if WEIGHTED {
            for channel in 0..3 {
                mean[channel] *= over(simd, count[channel]);
            }
        } else {
            let per = one / count[0];
            for mean in mean {
                *mean *= per;
            }
        }
    }
    [
        Half {
            mean: means[0],
            sums: Sums::new(simd, &counts[0]),
        },
        Half {
            mean: means[1],
            sums: Sums::new(simd, &counts[1]),
        },
    ]
}

/// Gives `halves` their sums by `indices`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn summed<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    indices: &[F<S>; 16],
    halves: &mut [Half<S>; 2],
) {
    let zero = F::splat(simd, 0.0);
    let mut sums = [
        Sums::new(simd, &halves[0].sums.count),
        Sums::new(simd, &halves[1].sums.count),
    ];
    for (pixel, &index) in indices.iter().enumerate() {
        let first = split.first(simd, pixel);
        let far = far(simd, index, TOP);
        let (one, two) = (first.select(far, zero), first.select(zero, far));
        let (color, weight) = (pixels.color(pixel), pixels.weight(simd, pixel));
        sums[0].add::<WEIGHTED>(one, &color, &weight);
        sums[1].add::<WEIGHTED>(two, &color, &weight);
    }
    for (half, sums) in halves.iter_mut().zip(sums) {
        half.sums = sums;
        for channel in 0..3 {
            let far = sums.far[if WEIGHTED { channel } else { 0 }];
            half.sums.by[channel] -= far * half.mean[channel];
        }
    }
}

/// The endpoints of a mode.
#[derive(Clone, Copy)]
struct Mode<S: Simd> {
    row: U<S>,
    /// How far apart two endpoints of the mode are of sixteen bits.
    step: F<S>,
    /// In full.
    ends: [Color<S>; 4],
}

impl<S: Simd> Mode<S> {
    /// The two lines, in blocks whose mean is `mean`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn between<const SIGNED: bool>(&self, simd: S, mean: &Color<S>) -> [Between<S>; 2] {
        [
            Between::new::<SIGNED>(simd, mean, &self.ends[..2], self.step),
            Between::new::<SIGNED>(simd, mean, &self.ends[2..], self.step),
        ]
    }
}

/// The mode whose endpoints have the least error by `forms`. The ends are tried
/// from either side of where they would be where `both` is set, and else from
/// the nearer.
#[cfg_attr(not(debug_assertions), inline(always))]
fn held<S: Simd, const SIGNED: bool>(simd: S, forms: &[Form<S>; 2], both: bool) -> Mode<S> {
    let zero = F::splat(simd, 0.0);
    let mut best = Mode {
        row: U::splat(simd, 0),
        step: zero,
        ends: [[zero; 3]; 4],
    };
    let mut least = F::splat(simd, f32::INFINITY);
    // By which of the differences, and by channel. They are written in place:
    // a copy would be read back in wider pieces than it was made in, which a
    // processor waits for.
    let mut errors = [[zero; 3]; 2];
    let mut stored = [[[zero; 3]; 4]; 2];
    let mut spread = zero;
    for channel in 0..3 {
        let base = forms[0].ends[0][channel];
        for (half, end) in [(0, 1), (1, 0), (1, 1)] {
            spread = spread.max((forms[half].ends[end][channel] - base).abs());
        }
    }
    let mut worth = Worth::new(simd, spread);
    for group in &GROUPS {
        let worth = worth.next::<SIGNED>(simd, group.bits, group.differences);
        if !worth.any_true() {
            continue;
        }
        let kinds = if group.modes.len() == 1 { 1 } else { 2 };
        for channel in 0..3 {
            let own = Own {
                one: forms[0].channel(channel),
                two: forms[1].channel(channel),
                bits: group.bits,
            };
            let bases = own.bases::<SIGNED>(simd, both);
            for which in 0..kinds {
                let difference = group.differences[which];
                let (ends, error) = own.ends::<SIGNED>(simd, &bases, difference, both);
                errors[which][channel] = error;
                for end in 0..4 {
                    stored[which][end][channel] = ends[end];
                }
            }
        }
        for (row, which) in group.modes {
            let error = errors[which[0]][0] + errors[which[1]][1] + errors[which[2]][2];
            let better = error.simd_lt(least) & worth;
            least = better.select(error, least);
            best.row = better.select(U::splat(simd, *row), best.row);
            let step = F::splat(simd, (1u32 << (16 - group.bits)) as f32);
            best.step = better.select(step, best.step);
            for end in 0..4 {
                for channel in 0..3 {
                    best.ends[end][channel] = better.select(
                        stored[which[channel]][end][channel],
                        best.ends[end][channel],
                    );
                }
            }
        }
    }
    best
}

/// A channel of the endpoints of the modes that have so many bits.
#[derive(Clone, Copy)]
struct Own<S: Simd> {
    one: Channel<S>,
    two: Channel<S>,
    bits: u32,
}

/// Where the ends of a channel begin.
#[derive(Clone, Copy)]
struct Bases<S: Simd> {
    /// The first half's two ends, and how far what the first decodes to is from
    /// where it would be.
    one: [F<S>; 2],
    x: F<S>,
    /// The same from the other side of where the first would be.
    beside: [F<S>; 2],
    y: F<S>,
    /// The second half's first end, and that on the other side.
    starts: [F<S>; 2],
}

impl<S: Simd> Own<S> {
    /// Whether the first end of each half is worth trying from either side.
    const fn is_coarse(&self) -> bool {
        self.bits <= COARSE
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn bases<const SIGNED: bool>(&self, simd: S, both: bool) -> Bases<S> {
        let base = quantized::<S, SIGNED>(simd, self.one.start, self.bits);
        let start = quantized::<S, SIGNED>(simd, self.two.start, self.bits);
        let (second, x) = self.second::<SIGNED>(simd, base);
        let mut bases = Bases {
            one: [base, second],
            x,
            beside: [base, second],
            y: x,
            starts: [start; 2],
        };
        if both && self.is_coarse() {
            let base = beside::<S, SIGNED>(simd, base, self.one.start, self.bits);
            let (second, y) = self.second::<SIGNED>(simd, base);
            bases.beside = [base, second];
            bases.y = y;
            bases.starts[1] = beside::<S, SIGNED>(simd, start, self.two.start, self.bits);
        }
        bases
    }

    /// The second end of the first half where the first is `base`, and how far
    /// what that decodes to is from where it would be: what the first is off
    /// by, the second makes up for.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn second<const SIGNED: bool>(&self, simd: S, base: F<S>) -> (F<S>, F<S>) {
        let x = decoded::<S, SIGNED>(simd, base, self.bits) - self.one.first;
        let second = quantized::<S, SIGNED>(simd, self.one.second(x), self.bits);
        (second, x)
    }

    /// The best endpoints that can be stored with `difference`, and the error
    /// they come to. The first of each half is tried from either side of where
    /// it would be where `both` is set and the bits are few, and else from the
    /// nearer.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ends<const SIGNED: bool>(
        &self,
        simd: S,
        bases: &Bases<S>,
        difference: Option<u32>,
        both: bool,
    ) -> ([F<S>; 4], F<S>) {
        let (one, x, starts) = (bases.one, bases.x, bases.starts);
        let (mut ends, mut error) = self.from::<SIGNED>(simd, one, x, starts[0], difference);
        if both && self.is_coarse() {
            let (beside, y) = (bases.beside, bases.y);
            for (one, x, start) in [
                (one, x, starts[1]),
                (beside, y, starts[0]),
                (beside, y, starts[1]),
            ] {
                let (others, other) = self.from::<SIGNED>(simd, one, x, start, difference);
                let better = other.simd_lt(error);
                error = better.select(other, error);
                for end in 0..4 {
                    ends[end] = better.select(others[end], ends[end]);
                }
            }
        }
        (ends, error)
    }

    /// The endpoints nearest to `one` and `start` that can be stored with
    /// `difference`, and their error. What the first of the first half decodes
    /// to is `x` from where it would be.
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn from<const SIGNED: bool>(
        &self,
        simd: S,
        [base, second]: [F<S>; 2],
        x: F<S>,
        start: F<S>,
        difference: Option<u32>,
    ) -> ([F<S>; 4], F<S>) {
        let bits = self.bits;
        let second = held_by(simd, base, second, difference);
        let y = decoded::<S, SIGNED>(simd, second, bits) - self.one.last;
        let third = held_by(simd, base, start, difference);
        let u = decoded::<S, SIGNED>(simd, third, bits) - self.two.first;
        let fourth = quantized::<S, SIGNED>(simd, self.two.second(u), bits);
        let fourth = held_by(simd, base, fourth, difference);
        let v = decoded::<S, SIGNED>(simd, fourth, bits) - self.two.last;
        let error = self.one.error(x, y) + self.two.error(u, v);
        ([base, second, third, fourth], error)
    }
}

/// The endpoint nearest to `end` whose difference from `base` has no more than
/// `difference` bits.
#[cfg_attr(not(debug_assertions), inline(always))]
fn held_by<S: Simd>(simd: S, base: F<S>, end: F<S>, difference: Option<u32>) -> F<S> {
    let Some(bits) = difference else {
        return end;
    };
    let half = (1u32 << (bits - 1)) as f32;
    let least = base - F::splat(simd, half);
    let most = base + F::splat(simd, half - 1.0);
    end.max(least).min(most)
}

/// The nearest index for `pixel`, which is of the first half where `first` is
/// set, along `lines`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn nearest<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    lines: &[Line<S>; 2],
    first: M<S>,
    pixel: usize,
) -> F<S> {
    let line = Line::picked(first, &lines[0], &lines[1]);
    let index = pixels.index(simd, &line, pixel, TOP);
    if pixel == 0 {
        // It has two bits.
        index.min(F::splat(simd, 3.0))
    } else {
        index
    }
}

/// The block of the endpoints of `mode`, and the nearest indices between them.
#[cfg_attr(not(debug_assertions), inline(always))]
fn indexed<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    partition: U<S>,
    mode: &Mode<S>,
) -> Fit<S> {
    let between = mode.between::<SIGNED>(simd, &pixels.mean);
    let lines = [
        between[0].line::<WEIGHTED>(simd, TOP),
        between[1].line::<WEIGHTED>(simd, TOP),
    ];
    let mut indices = [U::splat(simd, 0); 2];
    let mut error = Tally::new(simd);
    for pixel in 0..16 {
        let first = split.first(simd, pixel);
        let index = nearest(simd, pixels, &lines, first, pixel);
        let between = Between::picked(first, &between[0], &between[1]);
        let off = between.apart::<SIGNED>(simd, index, TOP, &pixels.values(simd, pixel));
        let bits = whole(simd, index) & U::splat(simd, 7);
        indices[pixel / 8] |= bits << (3 * (pixel as u32 % 8));
        error.add(simd, &off, pixels, pixel);
    }
    Fit {
        error,
        mode: *mode,
        partition,
        indices,
    }
}

/// Which way each end would have to move, a step, for the pixels to come nearer
/// with the indices they have: against what the error grows by.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ways<S: Simd, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    between: &[Between<S>; 2],
) -> [Color<S>; 4] {
    let zero = F::splat(simd, 0.0);
    let lines = [
        between[0].line::<WEIGHTED>(simd, TOP),
        between[1].line::<WEIGHTED>(simd, TOP),
    ];
    let mut slopes = [[zero; 3]; 4];
    for pixel in 0..16 {
        let first = split.first(simd, pixel);
        let index = nearest(simd, pixels, &lines, first, pixel);
        let between = Between::picked(first, &between[0], &between[1]);
        let off = between.about(simd, index, TOP, &pixels.color(pixel));
        let weight = pixels.weight(simd, pixel);
        let far = far(simd, index, TOP);
        for channel in 0..3 {
            let mut off = off[channel];
            if WEIGHTED {
                off *= weight[channel];
            }
            let last = off * far;
            slopes[0][channel] += first.select(off - last, zero);
            slopes[1][channel] += first.select(last, zero);
            slopes[2][channel] += first.select(zero, off - last);
            slopes[3][channel] += first.select(zero, last);
        }
    }
    for slope in slopes.as_flattened_mut() {
        *slope = against(simd, *slope);
    }
    slopes
}

/// About the error of each half by the weights, its indices the nearest along
/// `between`: what the decoder rounds is left out.
///
/// Out of line, as every move of an endpoint takes it.
#[inline(never)]
fn errors<S: Simd, const SIGNED: bool, const WEIGHTED: bool>(
    simd: S,
    pixels: &Pixels<'_, S, WEIGHTED>,
    split: &Split<S>,
    between: &[Between<S>; 2],
) -> [F<S>; 2] {
    simd.vectorize(
        #[inline(always)]
        || {
            let zero = F::splat(simd, 0.0);
            let lines = [
                between[0].line::<WEIGHTED>(simd, TOP),
                between[1].line::<WEIGHTED>(simd, TOP),
            ];
            let mut errors = [zero; 2];
            for pixel in 0..16 {
                let first = split.first(simd, pixel);
                let index = nearest(simd, pixels, &lines, first, pixel);
                let between = Between::picked(first, &between[0], &between[1]);
                let off = between.about(simd, index, TOP, &pixels.color(pixel));
                let error = pixels.squared(simd, &off, pixel);
                errors[0] += first.select(error, zero);
                errors[1] += first.select(zero, error);
            }
            errors
        },
    )
}

/// How far each channel of a mode's endpoints can be from the first, half of
/// what the bits say, by row.
const REACH: [[f32; 3]; 10] = {
    let mut all = [[1e9; 3]; 10];
    let mut row = 0;
    while row < all.len() {
        let mut channel = 0;
        while channel < 3 {
            if MODES[row].transformed {
                all[row][channel] = (1 << (MODES[row].delta_bits[channel] - 1)) as f32;
            }
            channel += 1;
        }
        row += 1;
    }
    all
};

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
    let (mut rows, mut partition) = ([0; LANES], [0; LANES]);
    fit.mode.row.store_array(&mut rows);
    fit.partition.store_array(&mut partition);
    let split = Split::new(simd, &partition);
    let mut reach = [F::splat(simd, 0.0); 3];
    for (channel, reach) in reach.iter_mut().enumerate() {
        let mut each = [0.0; LANES];
        for (each, &row) in each.iter_mut().zip(&rows) {
            *each = REACH[row as usize % REACH.len()][channel];
        }
        *reach = F::load_array(simd, each);
    }
    let one = F::splat(simd, 1.0);
    let mut mode = fit.mode;
    let (least, top) = range::<S, SIGNED>(simd, mode.step);
    let mut between = mode.between::<SIGNED>(simd, &pixels.mean);
    let mut errors = self::errors::<S, SIGNED, WEIGHTED>(simd, pixels, &split, &between);
    for _ in 0..sweeps {
        let ways = ways::<S, WEIGHTED>(simd, pixels, &split, &between);
        for channel in 0..3 {
            let (low, high) = (-reach[channel], reach[channel] - one);
            for end in 0..2 {
                // One end of each half at a time: what either gains is its
                // own.
                let ends = mode.ends;
                let mut next = ends;
                next[end][channel] += ways[end][channel];
                next[end + 2][channel] += ways[end + 2][channel];
                let mut tried = between;
                for (half, tried) in tried.iter_mut().enumerate() {
                    let ends = &next[2 * half..];
                    tried.set::<SIGNED>(simd, &pixels.mean, ends, mode.step, channel);
                }
                let found = self::errors::<S, SIGNED, WEIGHTED>(simd, pixels, &split, &tried);
                let mut better = [found[0].simd_lt(errors[0]), found[1].simd_lt(errors[1])];
                // The first may move only where all the others can still be
                // stored from it, and another only where it can. The third
                // moves at once with the first, so it has to be near enough
                // to where that is and to where it may go.
                let base = next[0][channel];
                for (half, better) in better.iter_mut().enumerate() {
                    let moved = next[2 * half + end][channel];
                    *better = *better & moved.simd_ge(least) & moved.simd_le(top);
                    if half == 0 && end == 0 {
                        for other in &ends[1..] {
                            let far = other[channel] - base;
                            *better = *better & far.simd_ge(low) & far.simd_le(high);
                        }
                    } else {
                        for from in [ends[0][channel], base] {
                            let far = moved - from;
                            *better = *better & far.simd_ge(low) & far.simd_le(high);
                            if end == 1 {
                                break;
                            }
                        }
                    }
                }
                for half in 0..2 {
                    let at = 2 * half + end;
                    let moved = better[half];
                    mode.ends[at][channel] = moved.select(next[at][channel], ends[at][channel]);
                    errors[half] = moved.select(found[half], errors[half]);
                    let ends = &mode.ends[2 * half..];
                    between[half].set::<SIGNED>(simd, &pixels.mean, ends, mode.step, channel);
                }
            }
        }
    }
    indexed::<S, SIGNED, WEIGHTED>(simd, pixels, &split, fit.partition, &mode)
}

const _: () = {
    let mut group = 0;
    while group < GROUPS.len() {
        let Group {
            bits,
            differences,
            modes,
        } = &GROUPS[group];
        let mut n = 0;
        while n < modes.len() {
            let (row, which) = &modes[n];
            let mode = &MODES[*row as usize];
            assert!(mode.endpoint_bits as u32 == *bits);
            let mut channel = 0;
            while channel < 3 {
                match differences[which[channel]] {
                    Some(bits) => {
                        assert!(mode.transformed && mode.delta_bits[channel] as u32 == bits);
                    }
                    None => assert!(!mode.transformed),
                }
                channel += 1;
            }
            n += 1;
        }
        group += 1;
    }
};
