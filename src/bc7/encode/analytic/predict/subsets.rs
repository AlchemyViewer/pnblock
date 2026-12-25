//! The choices of two and three subsets: each partition's subsets'
//! moments, outlines and costs, offered to the list, one partition at a
//! time or many at once, a lane each.

use super::super::model::{KNOTS, LANES, M0, M2, Principal};
use super::super::stats::{Moments, PAIR, SECOND, Seconds, Stats, THIRD};
use super::bounds::{Bound, MARGIN, leasts};
use super::curves::{Model, Reading, outlined};
use super::shortlists::wanted;
use super::{Part, Sink, choice};

/// Modes 0 and 2, of three subsets, offered to `sink` for every partition
/// into three: mode 0's the first sixteen and mode 2's all of them.
/// `channels` are those the subsets are outlined in.
///
/// As for two subsets ([`Bound`]), a partition whose least in each mode it
/// is offered in is at or over what the list takes no longer is passed
/// over before its subsets are outlined.
#[inline(never)]
pub(super) fn threes(stats: &Stats, model: &Model<'_>, channels: &[usize], sink: &mut impl Sink) {
    let tuning = model.tuning;
    let has = |mode: u8| tuning.modes >> mode & 1 != 0;
    let modes = [(0, M0), (2, M2)];
    let whole = &stats.whole;
    let none = Part::default();
    let mut floors: [Option<[f32; KNOTS]>; 2] = [None; 2];
    let count = if has(2) { 64 } else { 16 };
    for (partition, masks) in THIRD.iter().enumerate().take(count) {
        let wanted = [has(0) && partition < 16, has(2)];
        let [second, third] = masks.map(|mask| stats.subset(mask));
        let first = whole.less(&second).less(&third);
        let subsets = [first, second, third];
        let bar = sink.bar();
        if bar < f32::INFINITY {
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
        let readings: [Reading; 3] = subsets
            .map(|moments| model.read(moments.n, channels, &model.outline(&moments, channels)));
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
/// found together, of those that may be taken. A partition whose least cost
/// in every mode is at or over what the list takes no longer is passed over:
/// it would not be taken ([`Bound`]).
#[inline(never)]
pub(super) fn partitions_of<S: Sink>(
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
    if rest.count_ones() > 8 {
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
            partitions(model, channels, modes, &batch, &moments, sink);
            count = 0;
        }
    }
    if count > 0 {
        partitions(model, channels, modes, &batch[..count], &moments, sink);
    }
}

/// The partitions into two of `batch`, whose subsets' moments are in
/// `moments`, two a partition, the first subset's first, offered to `sink`
/// in order in each of `modes` that the tuning predicts, a pair of its
/// number and its kind. Their outlines are found together, a lane each.
pub(super) fn partitions(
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
        let readings =
            [2 * at, 2 * at + 1].map(|of| model.read(moments[of].n, channels, &outlines[of]));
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
/// scored in the block's first `N` channels, `UNIT` saying every weight is
/// 1: every partition's least is found at once ([`leasts`]), and those that
/// may be taken are scored from the same sums of their second subsets, four
/// at a time ([`scored`]).
///
/// Where many partitions are under what the list takes, the four least of
/// them are scored first, so that the list takes the best soon and passes
/// over the most. A sink that keeps the order of choices alike keeps the
/// same choices offered so.
///
/// The lanes predict most blocks. What comes here is `Default`'s blocks at
/// their image's edge, which this makes about twice as fast to encode, and
/// blocks held to a limit under weights too heavy for the fit's lanes.
#[inline(never)]
pub(super) fn partitions_at_once<const N: usize, const UNIT: bool, S: Sink>(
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

/// The partitions into two of `batch`, four at most, offered to `sink` in
/// order in each of `modes` that the tuning predicts, a pair of its number
/// and its kind. Their subsets' moments are the block's `whole` less the
/// second subset's and the second subset's in `seconds`, in the block's
/// first `N` channels, `UNIT` saying every weight is 1.
///
/// The subsets are outlined together, a lane each, by the steps of
/// [`principals`](super::super::model::principals) in the same order, and read
/// as [`Model::read`] and [`Model::cost_of`] read them: the same numbers, to
/// the bit, with each choice between lanes made by selecting.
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
                weight: sum,
            };
            let predicted = costs[at] + costs[H + at];
            sink.offer(choice(mode, partition as u8, 0, false), predicted, || {
                [part(at), part(H + at), none]
            });
        }
    }
}
