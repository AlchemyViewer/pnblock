//! The reference effort: every mode a block can have, with every partition,
//! each fitted as well as [the fits](super::fit) can, and the best kept.
//!
//! A block of one colour is coded by [the rule](super::solid) and nothing is
//! searched, since nothing can better an error of 0.
//!
//! # What is passed over
//!
//! There are 320 blocks of two subsets to fit and four of one. Most can be
//! told from less than a fit to be no better than the best so far:
//!
//! 1. The values of a part lie some way off the line nearest to them, and no
//!    endpoints or indices take that away. It costs little to find, and the
//!    partitions are searched from the least of it up.
//! 2. The best that a part can have between endpoints of any fineness is
//!    about the best it can have in any mode's.
//! 3. The best that it can have in endpoints of so many bits, however far
//!    apart, is the best it can have in the modes with such endpoints.
//!
//! A decoder rounds, so a block can come nearer to its values than an ideal
//! one, but by no more than about a step a value ([`slack`]).
//!
//! # What it promises
//!
//! The search is in a fixed order, keeps the first of the best, and does the
//! same sums in the same order everywhere, so the same values always make
//! the same bytes.
//!
//! It is not every block there is, as BC4's search is: a mode has more pairs
//! of endpoints than could ever be tried. So what another encoder loses to it
//! is the least it could have lost.

#[cfg(test)]
pub(crate) mod tests;

use super::part::Part;
use super::shapes::{Starts, off_the_line, shapes};
use super::texels::Texels;
use super::two::{Halves, beyond, slack};
use super::{Fitted, fit, solid};
use crate::bc6h::tables::{MODES, row};

/// The first bits of the modes of one subset, in the order they are searched:
/// of two as good, the block of the earlier is kept. The one whose endpoints
/// are the finest comes first.
const ONE: [u8; 4] = [15, 11, 7, 3];

/// The first bits of the modes of two subsets, in their order: from the finest
/// endpoints to the coarsest, those of as many bits together.
const TWO: [u8; 10] = [2, 6, 10, 0, 14, 18, 22, 26, 1, 30];

/// Where the fits of one subset begin.
const STARTS: Starts = Starts {
    insets: &[
        -0.3, -0.2, -0.15, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2, 0.3,
    ],
    drawn: 512,
};

/// The best block for `texels`.
pub(crate) fn best(texels: &Texels) -> Fitted {
    if let Some(color) = texels.solid() {
        return texels.measured(solid::block(color, texels.signed));
    }
    let mut order: [(f64, u8); 32] = core::array::from_fn(|partition| {
        let partition = partition as u8;
        (Halves::of(texels, partition).off_the_lines(), partition)
    });
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut best: Option<Fitted> = None;
    // One subset after the first partition: where an edge runs through the
    // block, that says early how little one line can do.
    let [first, others @ ..] = &order;
    two(texels, *first, &mut best);
    one(texels, &mut best);
    for partition in others {
        two(texels, *partition, &mut best);
    }
    let Some(best) = best else {
        unreachable!("the first partition has a block, and no error reaches no limit");
    };
    best
}

/// The error of `best`, or more than any.
fn limit(best: Option<Fitted>) -> f64 {
    best.map_or(f64::INFINITY, |best| best.error)
}

/// Tries the modes of one subset.
fn one(texels: &Texels, best: &mut Option<Fitted>) {
    let part = Part::whole(texels);
    let slack = slack(&part, texels.signed);
    if beyond(off_the_line(&part), slack, limit(*best)) {
        return;
    }
    let shapes = shapes(&part, &STARTS);
    for row in ONE.into_iter().filter_map(row) {
        if beyond(shapes.error(), slack, limit(*best)) || limit(*best) <= 0.0 {
            return;
        }
        *best = fit::mode(texels, &part, &shapes, row, limit(*best)).or(*best);
    }
}

/// Tries the modes of two subsets with a partition, whose values lie `off`
/// their lines.
fn two(texels: &Texels, (off, partition): (f64, u8), best: &mut Option<Fitted>) {
    let halves = Halves::of(texels, partition);
    let slack = halves.slack(texels.signed);
    if beyond(off, slack, limit(*best)) || limit(*best) <= 0.0 {
        return;
    }
    let shapes = halves.shapes();
    let ideal = shapes[0].error() + shapes[1].error();
    let mut free = None;
    for row in TWO.into_iter().filter_map(row) {
        if beyond(ideal, slack, limit(*best)) {
            return;
        }
        let bits = MODES[row].endpoint_bits;
        let lines = match free {
            Some((of, lines)) if of == bits => lines,
            _ => halves.free(&shapes, bits, texels.signed),
        };
        free = Some((bits, lines));
        if lines.error() < limit(*best) {
            *best = halves
                .mode(texels, (&shapes, &lines), row, limit(*best))
                .or(*best);
        }
    }
}
