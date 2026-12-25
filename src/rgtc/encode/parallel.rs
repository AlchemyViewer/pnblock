//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, as
//! [the crate's encoders](crate::encode::threads) spread them.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

use super::{Encoder, Report, Slot, Slots};
use crate::encode::Effort;
use crate::encode::threads::{Spread, Threads, shared};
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
    /// [`Encoder::encode`], spread over `threads` as `spread` says, or without
    /// one, over all of them.
    pub(super) fn run_on(
        &self,
        threads: Threads<'_>,
        spread: Option<Spread>,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let Some((slots, across)) = self.sized(pixels, blocks)? else {
            return Ok(Report::default());
        };
        Ok(match slots {
            Slots::One(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<8>();
                self.shared(threads, spread, pixels, &slots, across, blocks)
            }
            Slots::Two(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<16>();
                self.shared(threads, spread, pixels, &slots, across, blocks)
            }
        })
    }

    /// [`Encoder::blocks`], spread as [`Encoder::run_on`] says.
    fn shared<const CHANNELS: usize, const BYTES: usize>(
        &self,
        threads: Threads<'_>,
        spread: Option<Spread>,
        pixels: &Pixels<'_>,
        slots: &[Slot; CHANNELS],
        across: usize,
        blocks: &mut [[u8; BYTES]],
    ) -> Report {
        let shape = (band_blocks(self.settings.effort()), across);
        shared(threads, spread, shape, pixels, blocks, &|pixels, blocks| {
            self.blocks(pixels, slots, across, blocks, true)
        })
    }
}
