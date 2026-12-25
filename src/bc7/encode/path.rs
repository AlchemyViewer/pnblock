//! Which of the encoders in this folder makes an encode's blocks: [`Path`].

use super::{Effort, Settings, analytic};

/// How an encoder's blocks are encoded, chosen once from its settings.
#[derive(Clone, Copy)]
pub(super) enum Path {
    /// Fastest's or Faster's estimates and fit in vector lanes, under the
    /// effort's constants with exact extremes or without.
    Lean(&'static analytic::lean::Lean),
    /// Fast's predictor and fit in vector lanes, with exact extremes or
    /// without.
    Fast { exact: bool },
    /// Default's, likewise.
    Default { exact: bool },
    /// The reference effort's search, a block at a time.
    Reference,
}

impl Path {
    /// The path of an encoder with `settings`.
    pub(super) const fn of(settings: &Settings) -> Self {
        let exact = settings.exact_extremes();
        match settings.effort() {
            Effort::Fastest if exact => Self::Lean(&analytic::lean::FASTEST_EXACT),
            Effort::Fastest => Self::Lean(&analytic::lean::FASTEST),
            Effort::Faster if exact => Self::Lean(&analytic::lean::FASTER_EXACT),
            Effort::Faster => Self::Lean(&analytic::lean::FASTER),
            Effort::Fast => Self::Fast { exact },
            Effort::Default => Self::Default { exact },
            Effort::Reference => Self::Reference,
        }
    }

    /// The analytical encoder's constants of Fast's or Default's path,
    /// with exact extremes or without.
    pub(super) const fn tuning(self) -> &'static analytic::Tuning {
        match self {
            Self::Fast { exact: false } => &analytic::FAST,
            Self::Fast { exact: true } => &analytic::FAST_EXACT,
            Self::Default { exact: false } => &analytic::DEFAULT,
            Self::Default { exact: true } => &analytic::DEFAULT_EXACT,
            // Only Fast's and Default's paths read constants of their own.
            Self::Lean(_) | Self::Reference => unreachable!(),
        }
    }
}
