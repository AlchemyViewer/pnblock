//! How BC7's efforts count error under each metric ([`weigh`]): the shared
//! rules, with the weights of [`Metric::Perceptual`] tuned for each effort.

use crate::encode::color::weigh::Weigh;
use crate::encode::{Effort, Metric};

/// How `metric` counts error at `effort`: the reference effort weighs as
/// [`Effort::Default`] does.
pub(crate) const fn weigh(metric: Metric, effort: Effort) -> Weigh {
    Weigh::of(metric, colors(effort))
}

/// [`Metric::Perceptual`]'s red, green and blue at `effort`, in 32nds of
/// the unit, on an opaque block: tuned on whole colour textures against
/// every figure at once.
const fn colors(effort: Effort) -> [u32; 3] {
    match effort {
        Effort::Faster => [24, 51, 21],
        Effort::Fast => [30, 37, 29],
        Effort::Fastest | Effort::Default | Effort::Reference => [21, 58, 17],
    }
}

#[cfg(test)]
mod tests;
