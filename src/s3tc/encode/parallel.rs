//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, as
//! [the crate's encoders](crate::encode::threads) spread them.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

use super::{Encoder, Report};
use crate::encode::Effort;
use crate::encode::threads::{Spread, Threads, shared};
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

    /// [`Encoder::encode`], spread over `threads` as `spread` says, or without
    /// one, over all of them.
    pub(super) fn run_on(
        &self,
        threads: Threads<'_>,
        spread: Option<Spread>,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let Some(across) = self.sized(pixels, blocks)? else {
            return Ok(self.of_nothing());
        };
        Ok(if self.settings.format().block_bytes() == 8 {
            let (blocks, _) = blocks.as_chunks_mut::<8>();
            self.shared(threads, spread, pixels, blocks, across)
        } else {
            let (blocks, _) = blocks.as_chunks_mut::<16>();
            self.shared(threads, spread, pixels, blocks, across)
        })
    }

    /// [`Encoder::run_on`] into `blocks`, `across` a row, whose sizes are
    /// checked.
    fn shared<const BYTES: usize>(
        &self,
        threads: Threads<'_>,
        spread: Option<Spread>,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; BYTES]],
        across: usize,
    ) -> Report {
        let shape = (self.band_blocks(), across);
        shared(threads, spread, shape, pixels, blocks, &|pixels, blocks| {
            self.blocks(pixels, blocks, across, true)
        })
    }
}
