//! The reference effort: every choice a block's alpha allows, each fitted
//! as well as [the fitter](crate::bc7::encode::fit) can, and the best kept.
//!
//! An opaque block has all 285 choices, and so does any block where alpha
//! has no weight. Otherwise a block with a pixel that is not opaque has the
//! 77 of modes 4 to 7, which store alpha: modes 0 to 3 decode to an alpha of
//! 255, and are never used where that is wrong. A block of one colour is
//! coded by [the rule](crate::bc7::encode::solid) and nothing is searched,
//! since nothing can better an error of 0.
//!
//! The search is in a fixed order and keeps the first of the best, so the
//! same pixels always make the same bytes. The single-subset modes come
//! first: they are the cheapest to fit, and a good block early lets a
//! partition's fit stop at the first subset that already costs more.

use crate::bc7::block::Mode;
use crate::bc7::choice::Choice;
use crate::bc7::encode::fit::{self, Fitted};
use crate::bc7::encode::solid;
use crate::encode::color::texels::Texels;

/// The order the modes are searched in. Of two choices as good, the one
/// whose mode is earlier here is kept.
const ORDER: [u8; 8] = [6, 5, 4, 1, 3, 7, 0, 2];

/// The best block for `texels` of every choice, counting a unit of
/// squared error in each channel as `weights`; with `exact`, keeping every
/// alpha of 0 or 255 ([`fit::fit`]).
pub(crate) fn best(texels: &Texels, (weights, exact): (&[u32; 4], bool)) -> Fitted {
    let texels = &texels.weighed(weights);
    if let Some(color) = texels.solid() {
        return Fitted {
            block: solid::block(color),
            error: 0,
        };
    }
    let opaque = texels.opaque();
    let mut best: Option<Fitted> = None;
    let modes = ORDER.into_iter().filter_map(Mode::new);
    for mode in modes.filter(|mode| opaque || mode.alpha_bits() != 0) {
        for choice in Choice::of_mode(mode) {
            let limit = best.map_or(u64::MAX, |best| best.error);
            if let Some(fitted) = fit::fit(texels, choice, (weights, exact), limit) {
                if fitted.error == 0 {
                    return fitted;
                }
                best = Some(fitted);
            }
        }
    }
    // Mode 6 stores alpha, so it is searched for every block, and no error
    // reaches the first limit.
    let Some(best) = best else {
        unreachable!("the first choice fitted is kept");
    };
    best
}

/// The best block for `texels` of every choice, counting the error by
/// `measure`, as [`best`] does by weights.
#[cfg(any(feature = "unstable-measure", test))]
pub(crate) fn best_measured(texels: &Texels, measure: &fit::Measure) -> Fitted {
    // Where colour counts by what shows, alpha is read whatever it weighs.
    let reads = measure.visible.is_some() || measure.form[3][3] != 0;
    let texels = &texels.weighed(&[1, 1, 1, u32::from(reads)]);
    if let Some(color) = texels.solid() {
        return Fitted {
            block: solid::block(color),
            error: 0,
        };
    }
    let opaque = texels.opaque();
    let mut best: Option<Fitted> = None;
    let modes = ORDER.into_iter().filter_map(Mode::new);
    for mode in modes.filter(|mode| opaque || mode.alpha_bits() != 0) {
        for choice in Choice::of_mode(mode) {
            let limit = best.map_or(u64::MAX, |best| best.error);
            if let Some(fitted) = fit::fit_measured(texels, choice, measure, limit) {
                if fitted.error == 0 {
                    return fitted;
                }
                best = Some(fitted);
            }
        }
    }
    let Some(best) = best else {
        unreachable!("the first choice fitted is kept");
    };
    best
}
