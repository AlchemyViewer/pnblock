//! The blocks over the settings' threshold, counted, and encoded again where
//! the settings ask: the [check](crate::encode::color::check) and the
//! [escalation](crate::encode::color::escalate) every colour format shares.

use fearless_simd::Level;

use super::{Encoder, Report};
use crate::encode::color::check::{self, Checks, Decode, Limit, RUN};
use crate::encode::color::escalate::{self, Again};
use crate::format::Format;
use crate::pixels::{PixelFormat, Pixels};
use crate::profile::Profile;
use crate::s3tc::block::Color;

/// BC1's blocks, as the check decodes them.
#[derive(Clone, Copy, Debug)]
struct Bc1;

impl Decode<8> for Bc1 {
    #[inline(always)]
    fn decode(self, level: Level, run: &[[u8; 8]], decoded: &mut [u8; RUN * 64]) {
        let wide = 4 * run.len();
        let decoded = &mut decoded[..64 * run.len()];
        let (format, pixels) = (Format::Bc1Rgb, PixelFormat::Rgba8);
        crate::s3tc::DECODERS.image(
            Some(level),
            Profile::Exact,
            format,
            pixels,
            run.as_flattened(),
            wide,
            4,
            decoded,
            4 * wide,
        );
    }
}

/// The encoder of the settings' escalation, and the report, whose modes
/// follow the blocks kept.
struct Up<'a> {
    encoder: Encoder,
    report: &'a mut Report,
}

impl Again<8> for Up<'_> {
    const WITHIN: bool = false;

    fn encode(&mut self, strip: &Pixels<'_>, blocks: &mut [[u8; 8]]) {
        let across = blocks.len();
        self.encoder.fitted(strip, blocks, across, false);
    }

    fn replaced(&mut self, before: &[u8; 8], after: &[u8; 8]) {
        let [before, after] = [before, after].map(|block| Color::parse(block).mode());
        self.report.recount(before, after);
    }
}

impl Encoder {
    /// Counts into `report` the blocks of `blocks`, the image `pixels` as this
    /// encoder encoded it, that are over the settings' threshold, if they have
    /// one; and first, where the settings have an escalation, encodes those
    /// again and keeps each new block whose error is less.
    pub(super) fn hold(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 8]],
        across: usize,
        report: &mut Report,
    ) {
        let Some(threshold) = self.settings.threshold() else {
            return;
        };
        let limit = Limit {
            threshold,
            clear_color_ignored: false,
            cutoff: self.settings.cutoff().unwrap_or(0),
        };
        let (level, own) = (self.vectors(), &self.counting.own);
        let Some(effort) = self.settings.escalation() else {
            let checks = Checks {
                limit: Some(limit),
                alpha: false,
            };
            let counted = check::check(level, Bc1, pixels, blocks, across, own, checks);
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
        let kept = escalate::escalate(up, Bc1, level, pixels, blocks, (own, limit), error);
        *report = report
            .with_errors(kept.error, kept.worst)
            .with_over(kept.over);
    }
}
