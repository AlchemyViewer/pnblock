//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, as
//! [the crate's encoders](crate::encode::threads) spread them.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

use super::{Encoder, Report};
use crate::encode::Effort;
use crate::encode::threads::{Spread, Threads, bands};
use crate::error::Error;
use crate::pixels::Pixels;

/// The fewest blocks a band holds at `effort`: about a tenth of a millisecond
/// of work, against a few hundred nanoseconds to set a band up.
const fn band_blocks(effort: Effort) -> usize {
    match effort {
        Effort::Fastest => 32_768,
        Effort::Faster => 16_384,
        Effort::Fast => 4_096,
        Effort::Default => 2_048,
        Effort::Reference => 1,
    }
}

impl Encoder {
    /// The fewest blocks a band holds, by the slower of the efforts the
    /// settings name: an escalation can encode every block again.
    fn band_blocks(&self) -> usize {
        let settings = &self.settings;
        let own = band_blocks(settings.effort());
        match settings.threshold().and(settings.escalation()) {
            Some(again) => own.min(band_blocks(again)),
            None => own,
        }
    }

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
        let Some(across) = self.sized(pixels, blocks)? else {
            return self.run(pixels, blocks, true);
        };
        let count = blocks.len() / self.settings.format().block_bytes();
        if count > spread.rows(self.band_blocks(), across) * across {
            spread.workers = threads.count();
        }
        self.run_spread(threads, spread, pixels, blocks)
    }

    /// [`Encoder::encode`], spread over `threads` as `spread` says, but for
    /// an image too small to share.
    pub(crate) fn run_spread(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, blocks)? else {
            return Ok(self.of_nothing());
        };
        Ok(if self.settings.format().block_bytes() == 8 {
            let (blocks, _) = blocks.as_chunks_mut::<8>();
            self.spread(threads, spread, pixels, blocks, across)
        } else {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.spread(threads, spread, pixels, blocks, across)
        })
    }

    /// [`Encoder::run_spread`] into `blocks`, `across` a row, whose sizes are
    /// checked.
    fn spread<const BYTES: usize>(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
    ) -> Report {
        let rows = spread.rows(self.band_blocks(), across);
        if spread.workers <= 1 || blocks.len() <= rows * across {
            return self.blocks(pixels, blocks, across, true);
        }
        let shape = (across, rows, spread.workers);
        bands(
            threads,
            shape,
            pixels,
            blocks,
            None::<&mut ()>,
            &|pixels, blocks, _, _| self.blocks(pixels, blocks, across, true),
        )
    }
}
