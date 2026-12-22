//! The best block there is for a channel's values, found by trying every
//! pair of endpoints in both modes: what every other way of coding a
//! channel is measured against.
//!
//! The endpoints are the whole of the search, since each value then takes
//! the nearest of the eight the block has. Which endpoint comes first only
//! says the mode, so there are 32,640 pairs in one mode and 32,896 in the
//! other, or 32,385 and 32,640 signed.
//!
//! Most pairs are passed over without looking at a palette. A value outside
//! the endpoints can't come nearer than the endpoint on its side, or, in
//! the mode that has them, the channel's least or greatest value. The error
//! from the values under the lower endpoint depends on that endpoint alone,
//! and so for the upper: each is found once, and where the two come to as
//! much as the best block so far, the pair is no better.

#[cfg(test)]
pub(crate) mod tests;

use super::Fitted;
use super::values::{Values, squared};
use crate::rgtc::block::{Channel, Mode};

/// The modes, in the order they are tried between the same endpoints.
const MODES: [Mode; 2] = [Mode::Eight, Mode::Six];

/// The block of the least error for `values`, and of those as good, the one
/// whose endpoints are the nearest each other: hardware's rounding strays
/// from the exact values by less the closer they are.
///
/// With `exact`, the best of those that keep each value that counts and is
/// the channel's least or greatest. [`Mode::Six`] has both whatever its
/// endpoints, so there always is one.
pub(crate) fn best(values: &Values, exact: bool) -> Fitted {
    let scale = values.source().scale();
    let [first, last] = scale.ends;
    let outside = MODES.map(|mode| Outside::of(values, mode));
    // No error reaches the limit: the box's own is one less.
    let mut limit = of_box(values, exact).saturating_add(1);
    let mut best = (Mode::Six, [first; 2]);
    'search: for width in 0..=last - first {
        for (mode, outside) in MODES.into_iter().zip(&outside) {
            if width == 0 && mode == Mode::Eight {
                // Equal endpoints are never in this mode.
                continue;
            }
            for low in first..=last - width {
                let pair = [low, low + width];
                if outside.error(first, pair) >= limit {
                    continue;
                }
                let palette = scale.palette(mode, stored(mode, pair));
                if let Some(error) = values.nearest(&palette, exact, limit) {
                    (limit, best) = (error, (mode, pair));
                    if error == 0 {
                        break 'search;
                    }
                }
            }
        }
    }
    let (mode, pair) = best;
    let ends = stored(mode, pair);
    let block = Channel {
        ends: ends.map(|end| end as u8),
        codes: values.codes(&scale.palette(mode, ends)),
    };
    debug_assert_eq!(block.mode(values.source().signed()), mode);
    Fitted {
        block,
        error: limit,
    }
}

/// The endpoints `low` and `high` in the order that says `mode`.
fn stored(mode: Mode, [low, high]: [i32; 2]) -> [i32; 2] {
    match mode {
        Mode::Eight => [high, low],
        Mode::Six => [low, high],
    }
}

/// The error between the endpoints just outside the values that count, in
/// the better mode: a good block to begin from.
fn of_box(values: &Values, exact: bool) -> u64 {
    let scale = values.source().scale();
    let counted = || values.counted().map(|(value, _)| value);
    let (Some(least), Some(most)) = (counted().min(), counted().max()) else {
        return 0;
    };
    let low = least.div_euclid(scale.end);
    let high = -(-most).div_euclid(scale.end);
    let errors = MODES.into_iter().filter_map(|mode| {
        if mode == Mode::Eight && low == high {
            return None;
        }
        let palette = scale.palette(mode, stored(mode, [low, high]));
        values.nearest(&palette, exact, u64::MAX)
    });
    // The mode with the least and the greatest value has an error always.
    errors.min().unwrap_or(u64::MAX)
}

/// The least error the values outside a block's endpoints can have.
struct Outside {
    /// The error of the values under each endpoint, from the least up.
    under: [u64; 256],
    /// The error of the values over each endpoint, from the least up.
    over: [u64; 256],
}

impl Outside {
    /// The errors of `values` in `mode`.
    fn of(values: &Values, mode: Mode) -> Self {
        let scale = values.source().scale();
        let error = |end: usize, over: bool| {
            let end = (scale.ends[0] + end as i32) * scale.end;
            let extreme = if over { scale.most } else { scale.least };
            let outside = values
                .counted()
                .filter(|&(value, _)| if over { value > end } else { value < end });
            outside
                .map(|(value, weight)| {
                    let apart = squared(value, end);
                    u64::from(weight)
                        * match mode {
                            Mode::Eight => apart,
                            Mode::Six => apart.min(squared(value, extreme)),
                        }
                })
                .sum()
        };
        let count = (scale.ends[1] - scale.ends[0]) as usize;
        // Signed, there are 255 endpoints, and the last place is unused.
        Self {
            under: core::array::from_fn(|end| if end > count { 0 } else { error(end, false) }),
            over: core::array::from_fn(|end| if end > count { 0 } else { error(end, true) }),
        }
    }

    /// The least error of a block between the endpoints `low` and `high`,
    /// where the least endpoint is `first`.
    fn error(&self, first: i32, [low, high]: [i32; 2]) -> u64 {
        self.under[(low - first) as usize] + self.over[(high - first) as usize]
    }
}
