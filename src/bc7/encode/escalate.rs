//! Encoding again with another effort the blocks an encode left over its
//! threshold ([`Settings::with_escalation`]), by the
//! [escalation](crate::encode::color::escalate) every colour format shares.

use super::check::Bc7;
use super::{Encoder, Report, Scratch, Settings};
use crate::bc7::block::Mode;
use crate::encode::color::check::Limit;
use crate::encode::color::escalate::{self, Again};
use crate::pixels::Pixels;

/// The encoder of the settings' escalation, and the report's modes, which
/// follow the blocks kept.
struct Up<'a> {
    encoder: Encoder,
    scratch: Option<&'a mut Scratch>,
    modes: &'a mut [u64; 8],
}

impl Again<16> for Up<'_> {
    const WITHIN: bool = true;

    fn encode(&mut self, strip: &Pixels<'_>, blocks: &mut [[u8; 16]]) {
        let (blocks, scratch) = (blocks.as_flattened_mut(), self.scratch.as_deref_mut());
        let encoded = self.encoder.encode_blocks(strip, None, blocks, scratch);
        if encoded.is_err() {
            unreachable!("a strip of whole blocks, its sizes as the encoder takes them");
        }
    }

    fn replaced(&mut self, before: &[u8; 16], after: &[u8; 16]) {
        self.modes[mode(before)] -= 1;
        self.modes[mode(after)] += 1;
    }
}

impl Encoder {
    /// Encodes again with the settings' escalation the blocks of `blocks`,
    /// the image `pixels` as this encoder encoded them, that are over
    /// `limit`, in `scratch` where it is given, keeps each new block that is
    /// within the limit or whose error is less, and makes `report` say of
    /// the blocks kept what it said of those encoded: their error, the worst,
    /// their modes, and those over the threshold.
    pub(super) fn escalate(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        limit: Limit,
        scratch: Option<&mut Scratch>,
        report: &mut Report,
    ) {
        let Some(effort) = self.settings.escalation() else {
            return;
        };
        let level = self.level.unwrap_or_else(crate::level::best);
        let encoder = Encoder {
            level: Some(level),
            limit: Some(limit),
            ..Encoder::new(
                Settings::new(effort)
                    .with_metric(self.settings.metric())
                    .with_exact_extremes(self.settings.exact_extremes()),
            )
        };
        let up = Up {
            encoder,
            scratch,
            modes: &mut report.modes,
        };
        let held = (&self.counted, limit);
        let kept = escalate::escalate(up, Bc7, level, pixels, blocks, held, report.error);
        report.error = kept.error;
        report.worst = kept.worst;
        report.over = report.over.map(|over| over + kept.over);
    }
}

/// The number of the mode `block` is coded in.
fn mode(block: &[u8; 16]) -> usize {
    match Mode::of(block[0]) {
        Some(mode) => usize::from(mode.number()),
        None => unreachable!("no encode writes the reserved block"),
    }
}
