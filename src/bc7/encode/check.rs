//! What BC7's encodes report beside their error, counted by the
//! [check](crate::encode::color::check) every colour format shares.

use fearless_simd::Level;

use super::{Encoder, Report};
use crate::decode::Image;
use crate::encode::color::check::{self, Checks, Decode, RUN};
use crate::format::Format;
use crate::pixels::{PixelFormat, Pixels, Rows};
use crate::profile::Profile;

/// BC7's blocks, as the check decodes them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bc7;

impl Decode<16> for Bc7 {
    #[inline(always)]
    fn decode(self, level: Level, run: &[[u8; 16]], decoded: &mut [u8; RUN * 64]) {
        let wide = 4 * run.len();
        let image = &mut Image {
            format: Format::Bc7,
            profile: Profile::Exact,
            blocks: run.as_flattened(),
            width: wide,
            height: 4,
            pixels: PixelFormat::Rgba8,
            out: decoded,
            rows: Rows::upright(4 * wide),
        };
        crate::bc7::image(Some(level), image);
    }
}

impl Encoder {
    /// Counts into `report` what `checks` asks, if anything, of `blocks`, the
    /// image `pixels` as this encoder encoded it, `across` a row.
    pub(super) fn check(
        &self,
        pixels: &Pixels<'_>,
        blocks: &[[u8; 16]],
        across: usize,
        checks: Checks,
        report: &mut Report,
    ) {
        if checks.limit.is_none() && !checks.alpha {
            return;
        }
        let level = self.vectors();
        let counted = check::check(level, Bc7, pixels, blocks, across, &self.counted, checks);
        report.over = report.over.map(|over| over + counted.over);
        report.alpha = report.alpha.map(|alpha| alpha.with(counted.alpha));
    }
}

#[cfg(test)]
mod tests;
