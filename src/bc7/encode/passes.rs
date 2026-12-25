//! What an encode does with its blocks once they are fitted: [`Passes`],
//! settled here alone, whether the image is encoded whole or in bands.

use super::{Effort, Encoder};
#[cfg(feature = "unstable-rdo")]
use super::{Rdo, rdo};
use crate::encode::color::check::{Checks, Limit};

/// What an encode does with its blocks once they are fitted, in turn.
#[derive(Clone, Copy, Debug)]
pub(super) struct Passes {
    /// The effort that encodes again the blocks over the limit, and the
    /// limit: a band at a time.
    pub(super) again: Option<(Effort, Limit)>,
    /// The pass that chooses the blocks again for their size, in the units
    /// of the encoder's weights: over the whole image, once every band is
    /// encoded.
    #[cfg(feature = "unstable-rdo")]
    pub(super) size: Option<rdo::Rdo>,
    /// What is counted of the blocks as they are written: by each band, or
    /// after the pass for size where there is one.
    pub(super) checks: Checks,
}

impl Passes {
    /// Whether a pass for size writes the blocks anew once the bands are
    /// encoded.
    #[cfg_attr(
        not(feature = "unstable-rdo"),
        expect(clippy::unused_self, reason = "only RDO has such a pass")
    )]
    pub(super) const fn rewrites(&self) -> bool {
        #[cfg(feature = "unstable-rdo")]
        return self.size.is_some();
        #[cfg(not(feature = "unstable-rdo"))]
        false
    }
}

impl Encoder {
    /// The passes of an encode, which the settings ask for. One `told` its
    /// choices follows them: no pass changes a block of its.
    pub(super) fn passes(&self, told: bool) -> Passes {
        let settings = &self.settings;
        let limit = settings.threshold().map(|threshold| Limit {
            threshold,
            clear_color_ignored: settings.clear_color_ignored(),
            error_of_shown: false,
            cutoff: 0,
        });
        let mut passes = Passes {
            again: settings.escalation().filter(|_| !told).zip(limit),
            #[cfg(feature = "unstable-rdo")]
            size: if told { None } else { self.pass() },
            checks: Checks {
                limit,
                alpha: settings.alpha_counts(),
            },
        };
        // Encoding blocks again counts those still over, which stands unless
        // a pass for size changes them after.
        if passes.again.is_some() && !passes.rewrites() {
            passes.checks.limit = None;
        }
        passes
    }

    /// The pass for size the settings' [`Rdo`] asks for, or none where they
    /// ask for none, or where it would change no block: the reference effort
    /// has none, and some weights are more than it holds.
    #[cfg(feature = "unstable-rdo")]
    fn pass(&self) -> Option<rdo::Rdo> {
        let rdo = self.settings.rdo()?;
        // Each effort's lambda: the higher of 0.15 and 0.25 at which its
        // scores on a set of textures held; for normal maps the lower at
        // every effort, which held more of their angles. The reference
        // effort has none.
        let lambda = match (rdo, self.settings.effort()) {
            (_, Effort::Reference) => return None,
            (Rdo::NormalMap, _) | (Rdo::Standard, Effort::Fastest) => 0.15,
            (Rdo::Standard, Effort::Faster | Effort::Fast | Effort::Default) => 0.25,
        };
        // Each row starts afresh and its guard reads its own blocks, so a
        // band below the row above writes what the whole image does.
        let pass = rdo::Rdo {
            cap: self.settings.threshold(),
            clear_color_ignored: self.settings.clear_color_ignored(),
            guard: Some(rdo::Guard {
                growth: 1.0,
                floor: 4,
                mean: 1.0,
            }),
            #[cfg(any(feature = "unstable-measure", test))]
            afresh: true,
            #[cfg(any(feature = "unstable-measure", test))]
            mean_of: rdo::MeanOf::Row,
            ..rdo::Rdo::new(lambda)
        };
        rdo::in_units(&self.weigh, &pass)
    }
}
