//! The bounds on the partitions into two: the least each could be predicted
//! at, from its subsets' traces and the curves' floors, so that a
//! partition the list could not take is passed over before its subsets are
//! outlined; for every partition at once, a lane each.

use super::super::model::{KNOTS, Place, root_above};
use super::super::stats::{Moments, PAIR, Seconds};
use super::curves::Model;
use super::shortlists::wanted;

/// For each partition into two, a lane each, the least error the model can
/// predict for it in any of `kinds`, whatever its subsets' outlines, and
/// held under by [`MARGIN`]: what [`Model::least`] gives its two subsets,
/// summed, found for every partition at once from the second subsets'
/// moments `seconds` and the block's `whole`. The planes are the block's
/// first `N` channels, each of some weight, and `UNIT` says each weight is
/// 1. The model reads its curves.
pub(super) fn leasts<const N: usize, const UNIT: bool>(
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
pub(super) struct Reaches {
    pub(super) scale: [f32; 64],
    pub(super) whole: [f32; 64],
    pub(super) top: [f32; 64],
    pub(super) along: [f32; 64],
    pub(super) knot: [u32; 64],
}

impl Reaches {
    /// To be filled.
    pub(super) const NONE: Self = Self {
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
pub(super) fn reach_lanes<const N: usize, const UNIT: bool, const FIRST: bool>(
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
pub(super) const RECIPROCALS: [f32; 5] = [0.0, 1.0, 0.5, 1.0 / 3.0, 0.25];

/// For each count of pixels to sixteen, the reciprocal of its square, at
/// the count's place less sixteen: 16 at 0.
pub(super) const SQUARED_RECIPROCALS: [f32; 16] = {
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
pub(super) struct Reach {
    /// The pixels' count times the mean weight of the channels.
    pub(super) scale: f32,
    /// The trace over the pixels' squared count and the mean weight: the
    /// spread where every pixel lies on the line.
    pub(super) whole: f32,
    /// The most the spread can be, at most `whole`.
    pub(super) top: f32,
    /// Where the curves are read at `top`.
    pub(super) place: Place,
}

impl Reach {
    /// A plane of no pixel or no channel, which costs nothing.
    pub(super) const NONE: Self = Self {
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

/// What passes over the partitions into two that could not be taken, a
/// partition at a time: the least error the model can predict for a
/// partition in the modes asked for, whatever its subsets' outlines, which
/// where it is at or over what a list takes no longer says the partition
/// would not be taken. Under the curves only. (Where many partitions are
/// scored, every one's least is found at once: see
/// [`partitions_at_once`].)
pub(super) struct Bound {
    /// The kinds of the modes asked for, one or two, and each one's
    /// curve's floors; none where the spans form is read or no mode of
    /// two subsets is asked for.
    pub(super) kinds: Option<([usize; 2], [[f32; KNOTS]; 2], usize)>,
}

impl Bound {
    /// No bound: every partition is scored.
    pub(super) const NONE: Self = Self { kinds: None };

    /// The bound for `count` partitions, for `modes` (each one's number and
    /// kind, as many as the tuning predicts). None for fewer than two.
    pub(super) fn new(model: &Model<'_>, modes: &[(u8, usize)], count: u32) -> Self {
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
    pub(super) fn least(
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
pub(super) const MARGIN: f32 = 1.0 - 1.0 / 1024.0;
