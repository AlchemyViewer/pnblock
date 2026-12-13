//! Rate-distortion choice of blocks, for a compressor that runs after the
//! encoder: an encode's blocks are rewritten in rows from the top, each so
//! that more of its bytes repeat those of the block before it or the block
//! above, where the error that adds is worth the bytes it saves.
//!
//! A block is chosen among candidates made from its two neighbours,
//! already final:
//!
//! - a neighbour's fields but for its indices (its mode, partition and
//!   endpoints), with this block's pixels at their nearest indices;
//! - a neighbour's indices, with this block's endpoints fitted to them by
//!   least squares;
//! - the block's own fields;
//!
//! and from each of these, the same with a run of bytes taken from the
//! neighbour: a run at the end, or every byte but a run, as long as the
//! bytes that say the mode, partition and endpoints stay the candidate's.
//! A run that covers the whole block is the neighbour itself.
//!
//! Each candidate's error is exact: the error of every index of every
//! pixel, under a candidate's fields, is laid out once in a table, and a
//! candidate's indices are looked up in it. Its size is a model of the
//! compressor: a byte that is not part of a run of at least
//! [`Rdo::min_match`] bytes equal to the same bytes of the block before or
//! above costs [`Rdo::literal_bits`], and each such run
//! [`Rdo::match_bits`], or nothing where it goes on from the run the block
//! before ended with. The least error plus [`Rdo::lambda`] times size
//! wins, the lambda scaled down where a block's pixels vary little
//! ([`Rdo::smooth`]), so that smooth gradients keep their steps.
//!
//! A candidate is never taken where it decodes a pixel whose alpha is 0 or
//! 255, which the block decoded exactly, to anything else, nor where a
//! channel decodes further from the pixels than [`Rdo::cap`] allows, nor
//! where its error passes the budget [`Rdo::slack`] gives.

use crate::block::Block;
use crate::encode::texels::Texels;
use crate::pixels::Pixels;
use crate::tables;

/// How [`rdo`](super::measure::rdo) weighs error against size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rdo {
    /// The squared error, each channel's by its weight, that a bit saved
    /// is worth in a busy block.
    pub lambda: f64,
    /// The variance of a block's pixels, each channel's by its weight and
    /// summed, at which the lambda is halved: it is scaled by the variance
    /// over the variance plus this. Zero holds it the same everywhere.
    pub smooth: f64,
    /// What a run of bytes repeated costs, in bits.
    pub match_bits: f64,
    /// What a byte not in such a run costs, in bits.
    pub literal_bits: f64,
    /// The fewest bytes that make a run.
    pub min_match: u8,
    /// Where set, no channel of a pixel may decode further from the pixels
    /// than this, or than the block given did where that is further.
    pub cap: Option<u8>,
    /// Where set, no block's error may grow past the error of the block
    /// given by more than this share of it: a block given with no error
    /// keeps none.
    pub slack: Option<f64>,
}

impl Rdo {
    /// The settings with `lambda`, no smoothing and no cap, runs of four
    /// bytes or more, and a byte's bits and a run's priced at 8 and 16.
    #[must_use]
    pub const fn new(lambda: f64) -> Self {
        Self {
            lambda,
            smooth: 0.0,
            match_bits: 16.0,
            literal_bits: 8.0,
            min_match: 4,
            cap: None,
            slack: None,
        }
    }
}

/// What [`rdo`](super::measure::rdo) chose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// The blocks looked at.
    pub blocks: u64,
    /// The blocks of each kind kept, as [`KEPT`] to [`WHOLE_ABOVE`] number
    /// them.
    pub kinds: [u64; CANDIDATE_KINDS],
    /// The squared error of the blocks given, each channel's by its weight.
    pub error_before: u64,
    /// The same of the blocks written.
    pub error_after: u64,
}

impl Tally {
    /// Adds `other`'s counts to these.
    pub fn merge(&mut self, other: &Self) {
        self.blocks += other.blocks;
        for (kind, more) in self.kinds.iter_mut().zip(&other.kinds) {
            *kind += more;
        }
        self.error_before += other.error_before;
        self.error_after += other.error_after;
    }
}

/// The block given, kept.
pub const KEPT: usize = 0;
/// The block before's fields with this block's indices, or a mix of the
/// two.
pub const LEFT: usize = 1;
/// The block above's, likewise.
pub const ABOVE: usize = 2;
/// The block given with a run of the block before's bytes.
pub const OWN_LEFT: usize = 3;
/// The block given with a run of the block above's bytes.
pub const OWN_ABOVE: usize = 4;
/// The block before's indices with endpoints fitted to them, or with a run
/// of its bytes.
pub const REFIT_LEFT: usize = 5;
/// The block above's, likewise.
pub const REFIT_ABOVE: usize = 6;
/// The block before, whole.
pub const WHOLE_LEFT: usize = 7;
/// The block above, whole.
pub const WHOLE_ABOVE: usize = 8;
/// How many kinds there are.
pub const CANDIDATE_KINDS: usize = 9;

/// Rewrites `blocks`, an encode of `pixels` whose sizes the caller has
/// checked, in rows from the top, counting a unit of squared error in each
/// channel as `weights` do.
pub(crate) fn rewrite(
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    weights: &[u32; 4],
    rdo: &Rdo,
) -> Tally {
    let across = (pixels.width as usize).div_ceil(4);
    let mut tally = Tally::default();
    let mut carry = None;
    let lambda = rdo.lambda;
    for n in 0..blocks.len() {
        let texels = Texels::cut(pixels, 4 * (n % across), 4 * (n / across));
        let window = Window {
            left: n.checked_sub(1).map(|k| u128::from_le_bytes(blocks[k])),
            above: n
                .checked_sub(across)
                .map(|k| u128::from_le_bytes(blocks[k])),
            carry,
            rdo,
        };
        let chosen = choose(&texels, weights, rdo, lambda, blocks[n], &window);
        blocks[n] = chosen.bits.to_le_bytes();
        carry = chosen.trail;
        tally.blocks += 1;
        tally.kinds[chosen.kind] += 1;
        tally.error_before += chosen.before;
        tally.error_after += chosen.error;
    }
    tally
}

/// The neighbour a run of bytes repeats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Left,
    Above,
}

/// The bytes before a block that the model of the compressor sees.
struct Window<'a> {
    left: Option<u128>,
    above: Option<u128>,
    /// The neighbour whose run the block before ended in.
    carry: Option<Source>,
    rdo: &'a Rdo,
}

/// A bit for each byte of `a` equal to the same byte of `b`.
fn same(a: u128, b: u128) -> u32 {
    /// The high bit of each byte of `z` that is 0, gathered.
    fn zeros(z: u64) -> u32 {
        const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
        let nonzero = (((z & LOW) + LOW) | z) & !LOW;
        let zero = !nonzero & !LOW;
        ((zero >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32
    }
    let z = a ^ b;
    zeros(z as u64) | zeros((z >> 64) as u64) << 8
}

impl Window<'_> {
    /// What the block `bits` costs, in bits, and the neighbour whose run
    /// it ends in.
    fn bits(&self, bits: u128) -> (f64, Option<Source>) {
        let left = self.left.map_or(0, |l| same(bits, l));
        let above = self.above.map_or(0, |a| same(bits, a));
        // The run of set bits of `mask` from bit `at`.
        let run = |mask: u32, at: u32| (!(mask >> at)).trailing_zeros().min(16 - at);
        let (mut at, mut cost, mut trail) = (0, 0.0, None);
        if let Some(carry) = self.carry {
            let r = run(if carry == Source::Left { left } else { above }, 0);
            if r > 0 {
                at = r;
                trail = Some(carry);
            }
        }
        while at < 16 {
            let (l, a) = (run(left, at), run(above, at));
            let (r, source) = if l >= a {
                (l, Source::Left)
            } else {
                (a, Source::Above)
            };
            if r >= u32::from(self.rdo.min_match) {
                cost += self.rdo.match_bits;
                at += r;
                trail = Some(source);
            } else {
                cost += self.rdo.literal_bits;
                at += 1;
                trail = None;
            }
        }
        (cost, trail)
    }
}

/// Where one set of a block's indices lies, a pixel at a time: the first
/// bit and the width of each, an anchor's a bit short. A mode with one set
/// has a second of width 0.
type Places = [(u8, u8); 16];

/// The first bit of the indices of blocks of `block`'s mode and partition,
/// where each pixel's two indices lie, and, for each byte, the pixels with
/// a bit of an index in it (the first set's in the low sixteen bits, the
/// second's in the high).
fn places(block: &Block) -> (u8, Places, Places, [u32; 16]) {
    let m = block.mode.info();
    let start = block.mode.layout().indices;
    let mut anchors = 0u16;
    for subset in 0..usize::from(m.subsets) {
        let pixel = block.anchor(subset);
        if block.subset(pixel) == subset {
            anchors |= 1 << pixel;
        }
    }
    let mut first = [(0, 0); 16];
    let mut second = [(0, 0); 16];
    let mut at = start;
    for (pixel, place) in first.iter_mut().enumerate() {
        let width = m.index_bits - (anchors >> pixel & 1) as u8;
        *place = (at, width);
        at += width;
    }
    if m.index_bits2 != 0 {
        for (pixel, place) in second.iter_mut().enumerate() {
            let width = m.index_bits2 - (anchors >> pixel & 1) as u8;
            *place = (at, width);
            at += width;
        }
    }
    let mut touches = [0u32; 16];
    for (set, places) in [first, second].iter().enumerate() {
        for (pixel, &(at, width)) in places.iter().enumerate() {
            for bit in at..at + width {
                touches[usize::from(bit / 8)] |= 1 << (16 * set + pixel);
            }
        }
    }
    (start, first, second, touches)
}

/// The value of the field `(first, width)` of `bits`.
fn field(bits: u128, (first, width): (u8, u8)) -> usize {
    if width == 0 {
        return 0;
    }
    ((bits >> first) as u32 & ((1 << width) - 1)) as usize
}

/// More error than any block has: what an index that a candidate may not
/// take costs.
const BARRED: u64 = 1 << 50;

/// What a block's pixels are held to: their error under the metric, and
/// what a candidate may not do.
struct Target<'a> {
    texels: &'a Texels,
    weights: &'a [u32; 4],
    /// The pixels whose alpha must decode to what it is.
    exact: u16,
    /// The furthest a channel may decode from the pixels.
    limit: u8,
}

/// The head of a block (its fields but for its indices) and what each
/// index of each pixel costs under it.
struct Table {
    /// The head, its indices 0.
    head: u128,
    start: u8,
    first: Places,
    second: Places,
    touches: [u32; 16],
    /// The error of each index of each pixel, in the first set and the
    /// second: [`BARRED`] where a candidate may not take it, 0 for a pixel
    /// the image lacks.
    cost: [[[u64; 16]; 16]; 2],
}

impl Table {
    /// The table of `block`'s head for `target`.
    fn new(block: &Block, bits: u128, target: &Target<'_>) -> Self {
        let m = block.mode.info();
        let (start, first, second, touches) = places(block);
        let head = bits & ((1u128 << start) - 1);
        // The channels each set interpolates, as the decoder lays them out
        // before its rotation, and where the rotation puts each.
        let rotation = usize::from(block.rotation & 3);
        let moved = |stored: usize| match rotation {
            0 => stored,
            r if stored == 3 => r - 1,
            r if stored == r - 1 => 3,
            _ => stored,
        };
        let (color_set, alpha_set) = if m.index_bits2 == 0 {
            (0, 0)
        } else if block.index_selector {
            (1, 0)
        } else {
            (0, 1)
        };
        // Each set's palette of each subset: what every index decodes to,
        // in the channels the set interpolates, at their places after the
        // rotation.
        let mut palettes = [[[[0u8; 4]; 16]; 3]; 2];
        let mut channels = [[0usize; 4]; 2];
        let mut counts = [0usize; 2];
        for stored in 0..4 {
            let set = if stored < 3 { color_set } else { alpha_set };
            channels[set][counts[set]] = stored;
            counts[set] += 1;
        }
        for set in 0..2 {
            let bits = if set == 0 {
                m.index_bits
            } else {
                m.index_bits2
            };
            if bits == 0 {
                continue;
            }
            let subsets = palettes[set].iter_mut().take(usize::from(m.subsets));
            for (subset, palette) in subsets.enumerate() {
                let (low, high) = (block.endpoint(subset, 0), block.endpoint(subset, 1));
                for (entry, &w) in palette.iter_mut().zip(tables::weights(bits)) {
                    let w = u32::from(w);
                    for &stored in &channels[set][..counts[set]] {
                        let (lo, hi) = (u32::from(low[stored]), u32::from(high[stored]));
                        entry[stored] = (((64 - w) * lo + w * hi + 32) >> 6) as u8;
                    }
                }
            }
        }
        let mut cost = [[[0; 16]; 16]; 2];
        for pixel in 0..16 {
            if !target.texels.has(pixel) {
                continue;
            }
            let source = target.texels.rgba[pixel];
            let subset = block.subset(pixel);
            let held = target.exact >> pixel & 1 != 0;
            for (set, bits) in [(0, m.index_bits), (1, m.index_bits2)] {
                if bits == 0 {
                    continue;
                }
                let palette = &palettes[set][subset];
                for (index, error) in cost[set][pixel][..1 << bits].iter_mut().enumerate() {
                    let mut sum = 0;
                    for &stored in &channels[set][..counts[set]] {
                        let channel = moved(stored);
                        let difference = source[channel].abs_diff(palette[index][stored]);
                        if difference > target.limit || held && channel == 3 && difference != 0 {
                            sum = BARRED;
                            break;
                        }
                        let d = u64::from(difference);
                        sum += u64::from(target.weights[channel]) * d * d;
                    }
                    *error = sum;
                }
            }
        }
        Self {
            head,
            start,
            first,
            second,
            touches,
            cost,
        }
    }

    /// The error of the block whose bits are `bits`, under this head.
    fn error(&self, bits: u128) -> u64 {
        let mut error = 0;
        for pixel in 0..16 {
            error += self.cost[0][pixel][field(bits, self.first[pixel])];
            error += self.cost[1][pixel][field(bits, self.second[pixel])];
        }
        error
    }

    /// The error of the pixels `touched` ([`places`]) in `bits`.
    fn part(&self, bits: u128, touched: u32) -> u64 {
        let mut error = 0;
        let mut rest = touched;
        while rest != 0 {
            let k = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let (set, pixel) = (k / 16, k % 16);
            let place = if set == 0 {
                self.first[pixel]
            } else {
                self.second[pixel]
            };
            error += self.cost[set][pixel][field(bits, place)];
        }
        error
    }

    /// The head with each pixel at its nearest index, or at the index
    /// `toward` has there where that is as near, as `toward` has it for a
    /// pixel the image lacks.
    fn nearest(&self, toward: u128) -> u128 {
        let mut bits = self.head;
        for (set, places) in [&self.first, &self.second].into_iter().enumerate() {
            for (pixel, &place) in places.iter().enumerate() {
                let (first, width) = place;
                if width == 0 {
                    continue;
                }
                let costs = &self.cost[set][pixel][..1 << width];
                let mut index = field(toward, place);
                for (i, &c) in costs.iter().enumerate() {
                    if c < costs[index] {
                        index = i;
                    }
                }
                bits |= (index as u128) << first;
            }
        }
        bits
    }
}

/// A candidate as good as any so far.
#[derive(Clone, Copy, Debug)]
struct Chosen {
    bits: u128,
    /// The error plus the lambda times the bits.
    cost: f64,
    bits_cost: f64,
    error: u64,
    /// The error of the block given.
    before: u64,
    /// The most error a candidate may have.
    budget: u64,
    trail: Option<Source>,
    kind: usize,
}

impl Chosen {
    /// Takes `bits` where it costs less, or as much in fewer bits.
    fn offer(&mut self, bits: u128, error: u64, window: &Window<'_>, lambda: f64, kind: usize) {
        if error >= BARRED || error > self.budget || error as f64 >= self.cost {
            return;
        }
        let (size, trail) = window.bits(bits);
        let cost = error as f64 + lambda * size;
        if cost < self.cost || cost <= self.cost && size < self.bits_cost {
            *self = Self {
                bits,
                cost,
                bits_cost: size,
                error,
                before: self.before,
                budget: self.budget,
                trail,
                kind,
            };
        }
    }
}

/// The variance of `texels`' pixels the image has, each channel's by its
/// weight, summed over the channels.
fn variance(texels: &Texels, weights: &[u32; 4]) -> f64 {
    let n = f64::from(texels.mask.count_ones());
    let mut sum = [0.0f64; 4];
    let mut squares = [0.0f64; 4];
    for texel in texels.present() {
        for channel in 0..4 {
            let x = f64::from(texel[channel]);
            sum[channel] += x;
            squares[channel] += x * x;
        }
    }
    (0..4)
        .map(|c| f64::from(weights[c]) * (squares[c] / n - (sum[c] / n) * (sum[c] / n)).max(0.0))
        .sum()
}

/// The block for `texels` among those made from `given` and its
/// neighbours in `window`, at the image's `lambda`.
fn choose(
    texels: &Texels,
    weights: &[u32; 4],
    rdo: &Rdo,
    lambda: f64,
    given: [u8; 16],
    window: &Window<'_>,
) -> Chosen {
    let bits = u128::from_le_bytes(given);
    let parsed = Block::parse(&given);
    // What the block given decodes to says what a candidate must keep.
    let decoded = parsed.map_or([[0; 4]; 16], |block| block.decode());
    let mut exact = 0u16;
    let mut furthest = 0u8;
    for pixel in 0..16 {
        if !texels.has(pixel) {
            continue;
        }
        let (source, out) = (texels.rgba[pixel], decoded[pixel]);
        if matches!(source[3], 0 | 255) && out[3] == source[3] {
            exact |= 1 << pixel;
        }
        for c in 0..4 {
            furthest = furthest.max(source[c].abs_diff(out[c]));
        }
    }
    let target = Target {
        texels,
        weights,
        exact,
        limit: rdo.cap.map_or(u8::MAX, |cap| cap.max(furthest)),
    };
    let variance = variance(texels, weights);
    let lambda = if rdo.smooth > 0.0 {
        lambda * variance / (variance + rdo.smooth)
    } else {
        lambda
    };
    let before = texels.error(&decoded, weights);
    let (size, trail) = window.bits(bits);
    let mut chosen = Chosen {
        bits,
        cost: before as f64 + lambda * size,
        bits_cost: size,
        error: before,
        before,
        budget: rdo
            .slack
            .map_or(u64::MAX, |slack| before + (before as f64 * slack) as u64),
        trail,
        kind: KEPT,
    };
    // A reserved block, which no encode writes, is left as it is.
    let Some(own) = parsed else {
        return chosen;
    };
    let own = Table::new(&own, bits, &target);

    let neighbours = [
        (window.left, Source::Left),
        (
            window.above.filter(|&a| Some(a) != window.left),
            Source::Above,
        ),
    ];
    for (neighbour, source) in neighbours {
        let Some(theirs) = neighbour else { continue };
        let Some(block) = Block::parse(&theirs.to_le_bytes()) else {
            continue;
        };
        let (head, mine, refit, whole) = match source {
            Source::Left => (LEFT, OWN_LEFT, REFIT_LEFT, WHOLE_LEFT),
            Source::Above => (ABOVE, OWN_ABOVE, REFIT_ABOVE, WHOLE_ABOVE),
        };
        // Their head, and their bytes or this block's indices.
        let table = Table::new(&block, theirs, &target);
        search(
            &table,
            theirs,
            true,
            window,
            lambda,
            head,
            whole,
            &mut chosen,
        );
        // This block's head with runs of their bytes, unless the heads are
        // one.
        if own.head != table.head {
            search(
                &own,
                theirs,
                false,
                window,
                lambda,
                mine,
                whole,
                &mut chosen,
            );
        }
        // Their indices with endpoints fitted to them.
        let fitted = refit_ends(&block, texels, weights);
        let Ok(packed) = fitted.pack() else { continue };
        let fitted_bits = u128::from_le_bytes(packed);
        let table = Table::new(&fitted, fitted_bits, &target);
        if table.head != own.head {
            search(
                &table,
                theirs,
                false,
                window,
                lambda,
                refit,
                whole,
                &mut chosen,
            );
        }
    }
    chosen
}

/// Offers `chosen` the candidates of `table`'s head mixed with `theirs`,
/// a neighbour: the head at its nearest indices (ties to theirs), with a
/// run of their bytes; and with their bytes but for a run. Where `shared`
/// the head is theirs, and a run may start anywhere; otherwise it starts
/// at the first byte wholly of indices, so the head stays the table's.
#[expect(clippy::too_many_arguments, reason = "a prototype's search")]
fn search(
    table: &Table,
    theirs: u128,
    shared: bool,
    window: &Window<'_>,
    lambda: f64,
    kind: usize,
    whole: usize,
    chosen: &mut Chosen,
) {
    let from = usize::from(if shared {
        table.start / 8
    } else {
        table.start.div_ceil(8)
    });
    if from >= 16 {
        return;
    }
    let nearest = table.nearest(theirs);
    // No candidate under the head has less error than its nearest indices.
    let least = table.error(nearest);
    if least > chosen.budget || least as f64 >= chosen.cost {
        return;
    }
    let tail = !0u128 << (8 * from);
    let mixed = (nearest & !tail) | (theirs & tail);
    // Each family: a start, and the bytes put in from the other.
    for (start, other) in [(nearest, theirs), (mixed, nearest)] {
        let error = table.error(start);
        let kind_of = |bits: u128| if bits == theirs { whole } else { kind };
        chosen.offer(start, error, window, lambda, kind_of(start));
        for a in from..16 {
            let (mut bits, mut error) = (start, error);
            for b in a..16 {
                let byte = 0xFFu128 << (8 * b);
                if (bits ^ other) & byte == 0 {
                    continue;
                }
                let touched = table.touches[b];
                error -= table.part(bits, touched);
                bits = (bits & !byte) | (other & byte);
                error += table.part(bits, touched);
                chosen.offer(bits, error, window, lambda, kind_of(bits));
            }
        }
    }
}

/// `block` with its endpoints fitted to `texels` by least squares under
/// its indices, cut to the bits the mode stores, and its P-bits those that
/// give the least error. A subset with none of the image's pixels keeps
/// its endpoints.
fn refit_ends(block: &Block, texels: &Texels, weights: &[u32; 4]) -> Block {
    let m = block.mode.info();
    let mut out = *block;
    let rotation = usize::from(block.rotation & 3);
    let moved = |stored: usize| match rotation {
        0 => stored,
        r if stored == 3 => r - 1,
        r if stored == r - 1 => 3,
        _ => stored,
    };
    // The indices that interpolate each stored channel, and their width.
    let set = |stored: usize| -> (&[u8; 16], u8) {
        if m.index_bits2 == 0 || (stored < 3) != block.index_selector {
            (&block.indices, m.index_bits)
        } else {
            (&block.indices2, m.index_bits2)
        }
    };
    for subset in 0..usize::from(m.subsets) {
        let members: u16 = (0..16)
            .filter(|&p| texels.has(p) && block.subset(p) == subset)
            .fold(0, |mask, p| mask | 1 << p);
        if members == 0 {
            continue;
        }
        // The two ends of each stored channel, unrounded.
        let mut ends = [[0.0f64; 4]; 2];
        for stored in 0..4 {
            if m.channel_bits(stored) == 0 {
                continue;
            }
            let (indices, bits) = set(stored);
            let table = tables::weights(bits);
            let (mut aa, mut ab, mut bb, mut ax, mut bx, mut n, mut sum) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for p in (0..16).filter(|&p| members >> p & 1 != 0) {
                let t = f64::from(table[usize::from(indices[p])]) / 64.0;
                let x = f64::from(texels.rgba[p][moved(stored)]);
                aa += (1.0 - t) * (1.0 - t);
                ab += (1.0 - t) * t;
                bb += t * t;
                ax += (1.0 - t) * x;
                bx += t * x;
                n += 1.0;
                sum += x;
            }
            let det = aa * bb - ab * ab;
            let (low, high) = if det.abs() < 1e-9 {
                (sum / n, sum / n)
            } else {
                ((bb * ax - ab * bx) / det, (aa * bx - ab * ax) / det)
            };
            ends[0][stored] = low.clamp(0.0, 255.0);
            ends[1][stored] = high.clamp(0.0, 255.0);
        }
        // Each choice of P-bits, the ends rounded under it.
        let choices: &[[u8; 2]] = if !m.has_p_bits() {
            &[[0, 0]]
        } else if m.shared_p_bits != 0 {
            &[[0, 0], [1, 1]]
        } else {
            &[[0, 0], [0, 1], [1, 0], [1, 1]]
        };
        let mut best = (u64::MAX, [[0u8; 4]; 2], [0u8; 2]);
        for &p in choices {
            let mut stored = [[0u8; 4]; 2];
            let mut wide = [[255u8; 4]; 2];
            for end in 0..2 {
                for channel in 0..4 {
                    let width = m.channel_bits(channel);
                    if width == 0 {
                        continue;
                    }
                    let p = m.has_p_bits().then_some(p[end]);
                    let (s, w) = round(ends[end][channel], width, p);
                    stored[end][channel] = s;
                    wide[end][channel] = w;
                }
            }
            let mut error = 0u64;
            for pixel in (0..16).filter(|&p| members >> p & 1 != 0) {
                for stored_channel in 0..4 {
                    let (indices, bits) = set(stored_channel);
                    let w = u32::from(tables::weights(bits)[usize::from(indices[pixel])]);
                    let (lo, hi) = (
                        u32::from(wide[0][stored_channel]),
                        u32::from(wide[1][stored_channel]),
                    );
                    let value = (((64 - w) * lo + w * hi + 32) >> 6) as u8;
                    let channel = moved(stored_channel);
                    let d = u64::from(texels.rgba[pixel][channel].abs_diff(value));
                    error += u64::from(weights[channel]) * d * d;
                }
            }
            if error < best.0 {
                best = (error, stored, p);
            }
        }
        for end in 0..2 {
            for channel in 0..4 {
                if m.channel_bits(channel) != 0 {
                    out.endpoints[subset][end][channel] = best.1[end][channel];
                }
            }
        }
        if m.has_p_bits() {
            out.p_bits[subset] = best.2;
        }
    }
    out
}

/// The stored value of `width` bits, over the P-bit `p` where the mode has
/// one, that widens nearest `value`, and what it widens to.
fn round(value: f64, width: u8, p: Option<u8>) -> (u8, u8) {
    let widen = |s: u8| {
        let mut wide = (u16::from(s) << (8 - width)) & 0xFF;
        let mut precision = width;
        if let Some(p) = p {
            wide |= u16::from(p) << (7 - width);
            precision += 1;
        }
        (wide | wide >> precision) as u8
    };
    let most = (1u16 << width) - 1;
    // Rounded half up: the value is never negative.
    let guess = (value / 255.0 * f64::from(most) + 0.5) as u16;
    let mut best = (u8::MAX, 0u8, f64::MAX);
    for s in guess.saturating_sub(1)..=(guess + 1).min(most) {
        let wide = widen(s as u8);
        let distance = (f64::from(wide) - value).abs();
        if distance < best.2 {
            best = (s as u8, wide, distance);
        }
    }
    (best.0, best.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{Effort, Encoder, Settings};

    /// An image of soft gradients and noise, with an alpha of 0 and 255
    /// in parts.
    fn image(width: usize, height: usize) -> std::vec::Vec<u8> {
        let mut seed = 0x2545_F491_u32;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 9) as u8
        };
        let mut out = std::vec::Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let alpha = match (x / 8 + y / 8) % 3 {
                    0 => 255,
                    1 => 0,
                    _ => (x * 7 + y) as u8,
                };
                out.extend([
                    (x * 3) as u8 + noise(),
                    (y * 2) as u8 + noise(),
                    ((x + y) * 2) as u8,
                    alpha,
                ]);
            }
        }
        out
    }

    fn encoded(pixels: &Pixels<'_>) -> std::vec::Vec<[u8; 16]> {
        let count = (pixels.width as usize).div_ceil(4) * (pixels.height as usize).div_ceil(4);
        let mut blocks = std::vec![0u8; 16 * count];
        let encoder = Encoder::new(&Settings::new(Effort::Fast));
        encoder.encode(*pixels, &mut blocks).unwrap();
        blocks.as_chunks::<16>().0.to_vec()
    }

    #[test]
    fn the_tally_is_the_blocks_error() {
        let (width, height) = (37, 30);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let weights = [1; 4];
        for lambda in [0.0, 20.0, 400.0] {
            let mut blocks = encoded(&pixels);
            let given = blocks.clone();
            let rdo = Rdo {
                cap: Some(24),
                ..Rdo::new(lambda)
            };
            let tally = rewrite(&pixels, &mut blocks, &weights, &rdo);
            let across = width.div_ceil(4);
            let (mut before, mut after) = (0, 0);
            for (n, (old, new)) in given.iter().zip(&blocks).enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let (old, new) = (crate::reference::texels(old), crate::reference::texels(new));
                before += texels.error(&old, &weights);
                after += texels.error(&new, &weights);
                // Alpha decoded exactly stays so, and no channel goes past
                // the cap or the block's own furthest.
                for pixel in (0..16).filter(|&p| texels.has(p)) {
                    let source = texels.rgba[pixel];
                    if matches!(source[3], 0 | 255) && old[pixel][3] == source[3] {
                        assert_eq!(new[pixel][3], source[3], "block {n} pixel {pixel}");
                    }
                }
                let furthest = |d: &[[u8; 4]; 16]| {
                    (0..16)
                        .filter(|&p| texels.has(p))
                        .flat_map(|p| (0..4).map(move |c| texels.rgba[p][c].abs_diff(d[p][c])))
                        .max()
                        .unwrap_or(0)
                };
                assert!(furthest(&new) <= furthest(&old).max(24), "block {n}");
            }
            assert_eq!((tally.error_before, tally.error_after), (before, after));
            assert_eq!(tally.kinds.iter().sum::<u64>(), tally.blocks);
            if lambda > 0.0 {
                assert!(tally.kinds[KEPT] < tally.blocks, "some blocks change");
            } else {
                assert!(after <= before, "no lambda, no more error");
            }
        }
    }

    #[test]
    fn a_block_beside_its_twin_repeats_it() {
        // Two blocks of nearly the same pixels side by side: at a lambda
        // that prices a byte above any error, the second is written as the
        // first's bytes.
        let mut data = std::vec![0u8; 8 * 4 * 4];
        for y in 0..4 {
            for x in 0..8 {
                let near = 6 * u8::from(x >= 4 && (x + y) % 3 == 0);
                let px = [(x % 4 * 40) as u8 + near, (y * 50) as u8, 90 - near, 255];
                data[(y * 8 + x) * 4..][..4].copy_from_slice(&px);
            }
        }
        let pixels = Pixels::rgba8(&data, 8, 4, 32);
        let mut blocks = encoded(&pixels);
        assert_ne!(blocks[0], blocks[1]);
        rewrite(&pixels, &mut blocks, &[1; 4], &Rdo::new(1e9));
        assert_eq!(blocks[0], blocks[1]);
    }

    #[test]
    fn refit_reaches_the_least_squares_of_exact_indices() {
        // A block of mode 6 that decodes exactly is refitted to itself.
        let mut block = Block::new(crate::block::Mode::new(6).unwrap());
        block.endpoints[0] = [[10, 20, 30, 127], [100, 90, 80, 127]];
        block.p_bits[0] = [1, 1];
        for (pixel, index) in block.indices.iter_mut().enumerate() {
            *index = (pixel as u8 * 5) % 8;
        }
        let texels = Texels {
            rgba: block.decode(),
            mask: u16::MAX,
        };
        let fitted = refit_ends(&block, &texels, &[1; 4]);
        assert_eq!(texels.error(&fitted.decode(), &[1; 4]), 0);
    }

    #[test]
    fn a_tables_error_is_the_decoders() {
        // Every block of an encode, its indices replaced by noise: the
        // table of its head gives the error a decode does.
        let (width, height) = (24, 16);
        let data = image(width, height);
        let pixels = Pixels::rgba8(&data, width as u32, height as u32, 4 * width);
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let across = width / 4;
        for effort in [Effort::Fastest, Effort::Fast, Effort::Default] {
            let count = across * height / 4;
            let mut blocks = std::vec![0u8; 16 * count];
            let encoder = Encoder::new(&Settings::new(effort));
            encoder.encode(pixels, &mut blocks).unwrap();
            for (n, given) in blocks.as_chunks::<16>().0.iter().enumerate() {
                let texels = Texels::cut(&pixels, 4 * (n % across), 4 * (n / across));
                let block = Block::parse(given).unwrap();
                let bits = u128::from_le_bytes(*given);
                let target = Target {
                    texels: &texels,
                    weights: &[1, 2, 3, 4],
                    exact: 0,
                    limit: u8::MAX,
                };
                let table = Table::new(&block, bits, &target);
                for _ in 0..8 {
                    let tail = u128::from(noise()) << 64 | u128::from(noise());
                    let candidate = table.head | (tail & !0u128 << table.start);
                    let decoded = crate::reference::texels(&candidate.to_le_bytes());
                    let error = texels.error(&decoded, &[1, 2, 3, 4]);
                    assert_eq!(table.error(candidate), error, "{effort:?} block {n}");
                }
            }
        }
    }

    #[test]
    fn same_finds_equal_bytes() {
        let a = u128::from_le_bytes(*b"abcdefghijklmnop");
        let b = u128::from_le_bytes(*b"abXdefghijkXmnoX");
        assert_eq!(same(a, b), 0b0111_0111_1111_1011);
        assert_eq!(same(a, a), 0xFFFF);
    }
}
