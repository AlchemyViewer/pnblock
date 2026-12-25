//! The blocks over the settings' threshold, counted, and encoded again where
//! the settings ask: the [check](crate::encode::color::check) and the
//! [escalation](crate::encode::color::escalate) every colour format shares.

use fearless_simd::Level;

use super::settings::LeftOut;
use super::{Encoder, Report, alpha};
use crate::decode::Image;
use crate::encode::color::check::{self, Checks, Decode, Limit, RUN};
use crate::encode::color::escalate::{self, Again};
use crate::format::Format;
use crate::pixels::{PixelFormat, Pixels, Rows};
use crate::profile::Profile;
use crate::s3tc::block::Color;

/// A format's blocks, as the check decodes them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stored(Format);

impl Stored {
    /// Those of `format`. A pixel that BC1 makes transparent is not looked
    /// at, so its blocks are read alike with alpha and without.
    pub(super) const fn of(format: Format) -> Self {
        Self(match format {
            Format::Bc1Rgba => Format::Bc1Rgb,
            _ => format,
        })
    }
}

impl<const BYTES: usize> Decode<BYTES> for Stored {
    #[inline(always)]
    fn decode(self, level: Level, run: &[[u8; BYTES]], decoded: &mut [u8; RUN * 64]) {
        let wide = 4 * run.len();
        let image = &mut Image {
            format: self.0,
            profile: Profile::Exact,
            blocks: run.as_flattened(),
            width: wide,
            height: 4,
            pixels: PixelFormat::Rgba8,
            out: decoded,
            rows: Rows::upright(4 * wide),
        };
        crate::s3tc::image(Some(level), image);
    }
}

/// The encoder of the settings' escalation, and the report, whose modes
/// follow the blocks kept.
struct Up<'a> {
    encoder: Encoder,
    report: &'a mut Report,
}

impl<const BYTES: usize> Again<BYTES> for Up<'_> {
    const WITHIN: bool = false;

    fn encode(&mut self, strip: &Pixels<'_>, blocks: &mut [[u8; BYTES]]) {
        let across = blocks.len();
        self.encoder.fitted(strip, blocks, across, false);
    }

    fn replaced(&mut self, before: &[u8; BYTES], after: &[u8; BYTES]) {
        match self.encoder.settings.format() {
            Format::Bc3 => {
                let [before, after] = [before, after].map(|&block| alpha::modes(&[block]));
                self.report.recount_alpha(before, after);
            }
            // Its colours are four in every block, and its alpha has no modes.
            Format::Bc2 => {}
            _ => {
                let [before, after] = [before, after].map(|block| {
                    let halves = block.as_chunks::<8>().0;
                    Color::parse(&halves[BYTES / 8 - 1]).mode()
                });
                self.report.recount(before, after);
            }
        }
    }
}

impl Encoder {
    /// Counts into `report` the blocks of `blocks`, the image `pixels` as this
    /// encoder encoded it, that are over the settings' threshold, if they have
    /// one; and first, where the settings have an escalation, encodes those
    /// again and keeps each new block whose error is less.
    pub(super) fn hold<const BYTES: usize>(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
        report: &mut Report,
    ) {
        let Some(threshold) = self.settings.threshold() else {
            return;
        };
        let ignored = self.settings.left_out() == Some(LeftOut::Clear);
        let limit = Limit {
            threshold,
            clear_color_ignored: ignored,
            error_of_shown: ignored,
            cutoff: self.settings.cutoff().unwrap_or(0),
        };
        let (level, own) = (self.vectors(), &self.counting.own);
        let stored = Stored::of(self.settings.format());
        let Some(effort) = self.settings.escalation() else {
            let checks = Checks {
                limit: Some(limit),
                alpha: false,
            };
            let counted = check::check(level, stored, pixels, blocks, across, own, checks);
            *report = report.with_over(counted.over);
            return;
        };
        let encoder = Self {
            level: Some(level),
            ..Self::new(self.settings.with_effort(effort))
        };
        let error = report.error();
        let up = Up {
            encoder,
            report: &mut *report,
        };
        let kept = escalate::escalate(up, stored, level, pixels, blocks, (own, limit), error);
        *report = report
            .with_errors(kept.error, kept.worst)
            .with_over(kept.over);
    }
}
