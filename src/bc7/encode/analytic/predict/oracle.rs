//! The predictor as the tests hold it: every choice in the predictor's
//! order, and each fast way beside the general one it stands for.

use super::super::Tuning;
use super::super::model::{LANES, M1, M3, M7};
use super::super::stats::{Moments, SECOND, Stats};
use super::bounds::{Bound, leasts};
use super::curves::{Model, counted};
use super::shortlists::wanted;
use super::subsets::{partitions, partitions_at_once};
use super::{Candidate, List, NO_PART, Part, Sink, choice, order, rank_into};
use crate::bc7::choice::Choice;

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
pub(super) struct Every(std::vec::Vec<Candidate>);

#[cfg(test)]
impl Sink for Every {
    const ORDERED: bool = false;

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
    let weight = weights.map(|weight| weight as f32);
    rank_into(stats, opaque, (weights, &weight), tuning, &mut every);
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
    let model = Model {
        tuning,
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
    let many = match (channels, model.unit) {
        _ if wanted == 0 => None,
        ([0, 1, 2], false) => Some(leasts::<3, false>(&stats.seconds(), whole, &model, kinds)),
        ([0, 1, 2], true) => Some(leasts::<3, true>(&stats.seconds(), whole, &model, kinds)),
        ([0, 1, 2, 3], false) => Some(leasts::<4, false>(&stats.seconds(), whole, &model, kinds)),
        ([0, 1, 2, 3], true) => Some(leasts::<4, true>(&stats.seconds(), whole, &model, kinds)),
        _ => None,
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
    let model = Model {
        tuning,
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
        partitions(&model, channels, modes, batch, &moments, &mut general);
    }
    let mut at_once = Every(std::vec::Vec::new());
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
    [general.0, at_once.0]
}
