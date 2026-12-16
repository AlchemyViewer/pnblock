//! The choices of two and three subsets: each partition's subsets'
//! moments, outlines and costs, offered to the list, one partition at a
//! time or many at once, a lane each.

use super::super::model::{KNOTS, LANES, M0, M1, M2, M3, M7, Principal, pick, principal_turned};
use super::super::stats::{Moments, PAIR, SECOND, Seconds, Stats, THIRD};
use super::bounds::{Bound, MARGIN, leasts};
use super::curves::{Model, Reading, outlined, read_at};
use super::shortlists::{split, wanted};
use super::{Axes, Part, Sink, choice};

/// The part a plane of the block's `n` pixels in `channels` with the
/// outline `outline` was read for, as the kind `kind`.
#[inline(always)]
pub(super) fn part_of(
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
pub(super) fn threes(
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

/// The partitions into two of `batch`, whose subsets' moments are in
/// `moments`, two a partition, the first subset's first, offered to `sink`
/// in order in each of `modes` that the tuning predicts, a pair of its
/// number and its kind. Their outlines are found together, a lane each.
pub(super) fn partitions(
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
/// [`principals`] in the same order, and read as [`Model::read`] and
/// [`Model::cost_of`] read them: the same numbers, to the bit, with each
/// choice between lanes made by selecting.
pub(super) fn scored<const N: usize, const UNIT: bool>(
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

/// Modes 1 and 3, or mode 7, of the one partition into two `partition`
/// offered to `sink`: `modes` holds whether each is predicted, its number
/// and its kind, in order. `channels` are those the subsets are outlined
/// in.
#[inline(never)]
pub(super) fn partition_alone(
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
pub(super) fn partition_lean<const N: usize, const UNIT: bool>(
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
