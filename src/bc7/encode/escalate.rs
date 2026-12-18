//! Encoding again with another effort the blocks an encode left further
//! than the settings' threshold from the pixels
//! ([`Settings::with_escalation`]).
//!
//! The blocks are held to the pixels a run at a time, as the threshold's
//! count holds them ([`check::over`]), which gives each block's error as
//! well. The blocks over are gathered, their pixels side by side in an
//! image four pixels high, [`GATHERED`] at a time, and that image is
//! encoded with the other effort. Each new block is held to the pixels at
//! its own place and kept where its error is less, and the report follows
//! the blocks kept. A block at the image's edge is gathered with the
//! pixels it lacks repeated from those it has; its error, as always, is of
//! those it has.
//!
//! [`Settings::with_escalation`]: super::Settings::with_escalation

use fearless_simd::Level;

use super::check::{self, RUN};
use super::texels::Texels;
use super::weigh::Weigh;
use super::{Encoder, Report, Scratch, Settings};
use crate::bc7::block::Mode;
use crate::pixels::Pixels;

/// The most blocks encoded again at a time: few enough that their pixels
/// fit on the stack beside the working memory of the encode that takes
/// them, which an encode without a scratch holds there too. Four times as
/// many is no quicker.
const GATHERED: usize = 64;

/// The blocks over the threshold, gathered to be encoded again, and what
/// the blocks held to the pixels so far come to.
struct Escalation<'a> {
    /// The encoder that encodes them again.
    up: Encoder,
    level: Level,
    pixels: &'a Pixels<'a>,
    across: usize,
    /// How a block's error counts.
    counted: Weigh,
    limit: check::Limit,
    /// Where a run decodes.
    decoded: [u8; RUN * 64],
    /// The errors of a run's blocks.
    errors: [u64; RUN],
    /// Each block gathered: its place among the image's blocks, and its
    /// error.
    gathered: [(usize, u64); GATHERED],
    len: usize,
    /// The gathered blocks' pixels, side by side four rows high, as RGBA.
    strip: [u8; GATHERED * 64],
    /// Their blocks encoded again.
    encoded: [[u8; 16]; GATHERED],
    /// The error of the block that has most, of those held so far.
    worst: u64,
    /// The blocks held so far that are over the threshold.
    over: u64,
}

impl Encoder {
    /// Encodes again with the settings' escalation the blocks of `blocks`,
    /// the image `pixels` as this encoder encoded them, that are over
    /// `limit`, keeps each new block whose error is less, in `scratch`
    /// where it is given, and makes `report` say of the blocks kept what it
    /// said of those encoded: their error, the worst, their modes, and
    /// those over the threshold.
    ///
    /// Out of line: inlined into [`Encoder::run`], its buffers took over
    /// 8 KB of every encode's stack, an escalation or not.
    #[inline(never)]
    pub(super) fn escalate(
        &self,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        limit: check::Limit,
        mut scratch: Option<&mut Scratch>,
        report: &mut Report,
    ) {
        let Some(effort) = self.settings.escalation else {
            return;
        };
        let level = self.level.unwrap_or_else(crate::decode::best);
        let up = Encoder {
            level: Some(level),
            ..Encoder::new(Settings {
                exact_extremes: self.settings.exact_extremes,
                ..Settings::new(effort).with_metric(self.settings.metric)
            })
        };
        let across = (pixels.width as usize).div_ceil(4);
        let mut escalation = Escalation {
            up,
            level,
            pixels,
            across,
            counted: self.counted,
            limit,
            decoded: [0; RUN * 64],
            errors: [0; RUN],
            gathered: [(0, 0); GATHERED],
            len: 0,
            strip: [0; GATHERED * 64],
            encoded: [[0; 16]; GATHERED],
            worst: 0,
            over: 0,
        };
        let rows = blocks.len().checked_div(across).unwrap_or(0);
        for row in 0..rows {
            for column in (0..across).step_by(RUN) {
                let (first, len) = (row * across + column, RUN.min(across - column));
                let e = &mut escalation;
                let over = check::over(
                    level,
                    pixels,
                    &blocks[first..first + len],
                    (column, row),
                    &e.counted,
                    limit,
                    Some(&mut e.errors),
                    &mut e.decoded,
                );
                for k in 0..len {
                    let error = e.errors[k];
                    if over >> k & 1 == 0 {
                        e.worst = e.worst.max(error);
                        continue;
                    }
                    e.gathered[e.len] = (first + k, error);
                    e.len += 1;
                    if e.len == GATHERED {
                        e.again(blocks, scratch.as_deref_mut(), report);
                    }
                }
            }
        }
        escalation.again(blocks, scratch, report);
        report.worst = escalation.worst;
        report.over = report.over.map(|over| over + escalation.over);
    }
}

impl Escalation<'_> {
    /// Encodes the blocks gathered again, keeps in `blocks` each new one
    /// whose error is less, in `scratch` where it is given, and counts in
    /// `report` the error and mode of each block kept in place of another.
    fn again(
        &mut self,
        blocks: &mut [[u8; 16]],
        scratch: Option<&mut Scratch>,
        report: &mut Report,
    ) {
        let len = self.len;
        if len == 0 {
            return;
        }
        self.len = 0;
        // The gathered blocks' pixels side by side, sixteen bytes of each
        // row a block.
        let stride = 16 * len;
        for (j, &(n, _)) in self.gathered[..len].iter().enumerate() {
            let texels = Texels::cut(self.pixels, 4 * (n % self.across), 4 * (n / self.across));
            // The image has a block's pixels from its top left, as many
            // across as its first row has and as many down as its first
            // column has.
            let wide = (0..4).filter(|&x| texels.has(x)).count();
            let high = (0..4).filter(|&y| texels.has(4 * y)).count();
            for y in 0..4 {
                for x in 0..4 {
                    let from = texels.rgba[4 * y.min(high - 1) + x.min(wide - 1)];
                    let at = y * stride + 16 * j + 4 * x;
                    self.strip[at..at + 4].copy_from_slice(&from);
                }
            }
        }
        let strip = Pixels::rgba8(&self.strip[..4 * stride], 4 * len as u32, 4, stride);
        let encoded = self.encoded[..len].as_flattened_mut();
        let up = &self.up;
        if up.encode_blocks(&strip, None, encoded, scratch).is_err() {
            unreachable!("a strip of whole blocks, its sizes as the encoder takes them");
        }
        for (j, &(n, before)) in self.gathered[..len].iter().enumerate() {
            let block = self.encoded[j];
            let over = check::over(
                self.level,
                self.pixels,
                core::slice::from_ref(&block),
                (n % self.across, n / self.across),
                &self.counted,
                self.limit,
                Some(&mut self.errors),
                &mut self.decoded,
            );
            let after = self.errors[0];
            let (error, over) = if after < before {
                report.error = report.error.saturating_sub(before).saturating_add(after);
                report.modes[mode(&blocks[n])] -= 1;
                report.modes[mode(&block)] += 1;
                blocks[n] = block;
                (after, over)
            } else {
                (before, 1)
            };
            self.worst = self.worst.max(error);
            self.over += u64::from(over);
        }
    }
}

/// The number of the mode `block` is coded in.
fn mode(block: &[u8; 16]) -> usize {
    match Mode::of(block[0]) {
        Some(mode) => usize::from(mode.number()),
        None => unreachable!("no encode writes the reserved block"),
    }
}
