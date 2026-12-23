//! Encoding again with another effort the blocks an encode left further
//! than the settings' threshold from the pixels.
//!
//! The blocks are held to the pixels a run at a time, as the threshold's
//! count holds them ([`check::over`]), which gives each block's error as
//! well. The blocks over are gathered, their pixels side by side in an
//! image four pixels high, [`GATHERED`] at a time, and that image is
//! encoded with the other effort ([`Again::encode`]). Each new block is
//! held to the pixels at its own place and kept where its error is less, or,
//! for a format whose encoder looks for one within the threshold
//! ([`Again::WITHIN`]), where it is within it, whatever its error. A block at
//! the image's edge is gathered with the pixels it lacks repeated from those
//! it has; its error, as always, is of those it has.

use fearless_simd::Level;

use super::check::{self, Decode, RUN};
use super::texels::Texels;
use super::weigh::Weigh;
use crate::pixels::Pixels;

/// The most blocks encoded again at a time: few enough that their pixels
/// fit on the stack beside the working memory of the encode that takes
/// them, which an encode without a scratch holds there too. Four times as
/// many is no quicker.
const GATHERED: usize = 64;

/// What escalation asks of a format's encoder, whose blocks are `BLOCK`
/// bytes.
pub(crate) trait Again<const BLOCK: usize> {
    /// Whether [`encode`](Self::encode) looks for blocks within the
    /// threshold, at the cost of some error where the block of least error is
    /// over it: such a block is then kept though its error is more than that
    /// of the block it replaces, which was over.
    const WITHIN: bool;

    /// Encodes `strip`, an image of RGBA8 one block high and a whole number
    /// across, into `blocks`, one for each, with the other effort.
    fn encode(&mut self, strip: &Pixels<'_>, blocks: &mut [[u8; BLOCK]]);

    /// Counts the block `after` in place of `before`, which it replaces.
    fn replaced(&mut self, before: &[u8; BLOCK], after: &[u8; BLOCK]);
}

/// What the blocks kept come to, of an image's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kept {
    /// The squared error of them all.
    pub(crate) error: u64,
    /// The error of the block that has most.
    pub(crate) worst: u64,
    /// The blocks still over the threshold.
    pub(crate) over: u64,
}

/// The blocks over the threshold, gathered to be encoded again, and what
/// the blocks held to the pixels so far come to.
struct Escalation<'a, A, D, const BLOCK: usize> {
    /// The encoder that encodes them again.
    again: A,
    /// How its blocks decode.
    format: D,
    level: Level,
    pixels: &'a Pixels<'a>,
    across: usize,
    /// How a block's error counts.
    counted: &'a Weigh,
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
    encoded: [[u8; BLOCK]; GATHERED],
    /// The error of every block and the worst and the count over of those
    /// held so far.
    kept: Kept,
}

/// Encodes again with `again` the blocks of `blocks` that are over `limit`,
/// and keeps each new block whose error is less, or that is within the limit
/// where `again` looks for those ([`Again::WITHIN`]).
///
/// `blocks` are the image `pixels` as an encode of `error`, in all, left
/// it, in the format of `format`, and their error is counted by `counted`.
/// They are decoded and held to the pixels with `level`'s instruction set.
///
/// Out of line: inlined into an encode, its buffers took over 8 KB of every
/// encode's stack, an escalation or not.
#[inline(never)]
pub(crate) fn escalate<const BLOCK: usize>(
    again: impl Again<BLOCK>,
    format: impl Decode<BLOCK>,
    level: Level,
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; BLOCK]],
    (counted, limit): (&Weigh, check::Limit),
    error: u64,
) -> Kept {
    let across = (pixels.width as usize).div_ceil(4);
    let mut escalation = Escalation {
        again,
        format,
        level,
        pixels,
        across,
        counted,
        limit,
        decoded: [0; RUN * 64],
        errors: [0; RUN],
        gathered: [(0, 0); GATHERED],
        len: 0,
        strip: [0; GATHERED * 64],
        encoded: [[0; BLOCK]; GATHERED],
        kept: Kept {
            error,
            worst: 0,
            over: 0,
        },
    };
    let rows = blocks.len().checked_div(across).unwrap_or(0);
    for row in 0..rows {
        for column in (0..across).step_by(RUN) {
            let (first, len) = (row * across + column, RUN.min(across - column));
            let e = &mut escalation;
            let over = check::over(
                level,
                format,
                pixels,
                &blocks[first..first + len],
                (column, row),
                counted,
                limit,
                Some(&mut e.errors),
                &mut e.decoded,
            );
            for k in 0..len {
                let error = e.errors[k];
                if over >> k & 1 == 0 {
                    e.kept.worst = e.kept.worst.max(error);
                    continue;
                }
                e.gathered[e.len] = (first + k, error);
                e.len += 1;
                if e.len == GATHERED {
                    e.encode(blocks);
                }
            }
        }
    }
    escalation.encode(blocks);
    escalation.kept
}

impl<A: Again<BLOCK>, D: Decode<BLOCK>, const BLOCK: usize> Escalation<'_, A, D, BLOCK> {
    /// Encodes the blocks gathered again, and keeps in `blocks` each new
    /// one that [`escalate`] says is kept.
    fn encode(&mut self, blocks: &mut [[u8; BLOCK]]) {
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
        self.again.encode(&strip, &mut self.encoded[..len]);
        for (j, &(n, before)) in self.gathered[..len].iter().enumerate() {
            let block = self.encoded[j];
            let over = check::over(
                self.level,
                self.format,
                self.pixels,
                core::slice::from_ref(&block),
                (n % self.across, n / self.across),
                self.counted,
                self.limit,
                Some(&mut self.errors),
                &mut self.decoded,
            );
            let after = self.errors[0];
            let within = A::WITHIN && over == 0;
            let (error, over) = if after < before || within {
                self.kept.error = self.kept.error.saturating_sub(before).saturating_add(after);
                self.again.replaced(&blocks[n], &block);
                blocks[n] = block;
                (after, over)
            } else {
                (before, 1)
            };
            self.kept.worst = self.kept.worst.max(error);
            self.kept.over += u64::from(over);
        }
    }
}
