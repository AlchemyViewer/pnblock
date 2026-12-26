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
        Effort::Fastest => 2_048,
        Effort::Faster => 512,
        Effort::Fast => 256,
        Effort::Default => 128,
        Effort::Reference => 1,
    }
}

impl Encoder {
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
            return Ok(Report::default());
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        let shape = (band_blocks(self.settings.effort()), across);
        let encode = |pixels: &Pixels<'_>, blocks: &mut [[u8; 16]]| {
            self.blocks(pixels, blocks, across, true)
        };
        Ok(shared(threads, spread, shape, pixels, blocks, &encode))
    }
}
