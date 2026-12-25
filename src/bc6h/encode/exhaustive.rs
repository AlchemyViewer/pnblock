//! The reference effort: every mode a block can have, each fitted as well as
//! [the fit](super::fit) can, and the best kept. For now those are the four
//! modes of one subset.
//!
//! A block of one colour is coded by [the rule](super::solid) and nothing is
//! searched, since nothing can better an error of 0.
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

use super::texels::Texels;
use super::{Fitted, fit, solid};
use crate::bc6h::tables::row;

/// The first bits of the modes of one subset, in the order they are
/// searched: of two as good, the block of the earlier is kept. The one whose
/// endpoints are the finest comes first.
const ORDER: [u8; 4] = [15, 11, 7, 3];

/// The best block for `texels`.
pub(crate) fn best(texels: &Texels) -> Fitted {
    if let Some(color) = texels.solid() {
        return texels.measured(solid::block(color, texels.signed));
    }
    let shapes = fit::shapes(texels);
    let mut best: Option<Fitted> = None;
    for row in ORDER.into_iter().filter_map(row) {
        let limit = best.map_or(f64::INFINITY, |best| best.error);
        best = fit::mode(texels, row, &shapes, limit).or(best);
    }
    let Some(best) = best else {
        unreachable!("the first mode has a block, and no error reaches the first limit");
    };
    best
}
