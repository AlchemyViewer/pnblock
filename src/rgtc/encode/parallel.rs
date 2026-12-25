//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, as
//! [the crate's encoders](crate::encode::threads) spread them.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

use super::{Encoder, Report, Slot, Slots};
use crate::encode::Effort;
use crate::encode::threads::{Spread, Threads, bands};
use crate::error::Error;
use crate::pixels::Pixels;

/// The fewest blocks a band holds at `effort`: from a twentieth of a
/// millisecond of work, of 8-bit pixels, to a third, of 16-bit ones, against a
/// few hundred nanoseconds to set a band up.
const fn band_blocks(effort: Effort) -> usize {
    match effort {
        Effort::Fastest => 32_768,
        Effort::Faster => 16_384,
        Effort::Fast => 8_192,
        Effort::Default => 4_096,
        Effort::Reference => 1,
    }
}

impl Encoder {
    /// [`Encoder::encode`], spread over `threads`.
    ///
    /// The threads are counted only for an image large enough to share: to
    /// ask rayon for its global pool starts it.
    pub(super) fn run_on(
        &self,
        threads: Threads<'_>,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let mut spread = Spread {
            workers: 1,
            band: None,
        };
        let Some((_, across)) = self.sized(pixels, blocks)? else {
            return self.run(pixels, blocks, true);
        };
        let count = blocks.len() / self.settings.format().block_bytes();
        if count > spread.rows(band_blocks(self.settings.effort()), across) * across {
            spread.workers = threads.count();
        }
        self.run_spread(threads, spread, pixels, blocks)
    }

    /// [`Encoder::encode`], spread over `threads` as `spread` says.
    pub(crate) fn run_spread(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let Some((slots, across)) = self.sized(pixels, blocks)? else {
            return Ok(Report::default());
        };
        Ok(match slots {
            Slots::One(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<8>();
                self.spread(threads, spread, pixels, &slots, across, blocks)
            }
            Slots::Two(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<16>();
                self.spread(threads, spread, pixels, &slots, across, blocks)
            }
        })
    }

    /// [`Encoder::blocks`], spread over `threads` as `spread` says, but for
    /// an image too small to share.
    fn spread<const CHANNELS: usize, const BYTES: usize>(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        slots: &[Slot; CHANNELS],
        across: usize,
        blocks: &mut [[u8; BYTES]],
    ) -> Report {
        let rows = spread.rows(band_blocks(self.settings.effort()), across);
        if spread.workers <= 1 || blocks.len() <= rows * across {
            return self.blocks(pixels, slots, across, blocks, true);
        }
        let shape = (across, rows, spread.workers);
        bands(
            threads,
            shape,
            pixels,
            blocks,
            None::<&mut ()>,
            &|pixels, blocks, _, _| self.blocks(pixels, slots, across, blocks, true),
        )
    }
}
