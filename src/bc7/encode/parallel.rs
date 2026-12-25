//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, as
//! [the crate's encoders](crate::encode::threads) spread them, and, with
//! RDO, the pass for size as a wavefront of rows, each row behind the one
//! above (`wavefront`). There too any worker alone would do it all, and none
//! waits for another.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

#[cfg(feature = "unstable-rdo")]
mod wavefront;

use super::{Effort, Encoder, Passes, Report, Scratch};
use crate::bc7::choice::Choice;
use crate::encode::threads::{Merge, Spread, Threads, bands};
use crate::error::Error;
use crate::pixels::Pixels;

/// In what pieces an encode is spread.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pieces {
    /// The workers, and the bands of blocks.
    pub(crate) spread: Spread,
    /// The blocks of a segment of a row in the pass for size.
    #[cfg_attr(
        not(feature = "unstable-rdo"),
        expect(dead_code, reason = "only the pass for size reads it")
    )]
    pub(crate) segment: usize,
}

impl Merge for Report {
    fn merge(&mut self, other: &Self) {
        Self::merge(self, other);
    }
}

/// The fewest blocks a band holds at `effort`: about a quarter of a
/// millisecond of work, against a few hundred nanoseconds to set a band up.
const fn band_blocks(effort: Effort) -> usize {
    match effort {
        Effort::Fastest => 4096,
        Effort::Faster | Effort::Fast => 2048,
        Effort::Default => 1024,
        Effort::Reference => 1,
    }
}

/// The blocks of a segment of a row in the pass for size: about 30 µs of
/// work.
pub(crate) const SEGMENT: usize = 16;

impl Encoder {
    /// The fewest blocks a band holds, by the slower of its efforts: `passes`
    /// can encode every block again.
    fn band_blocks(&self, passes: &Passes) -> usize {
        let own = band_blocks(self.settings.effort());
        match passes.again {
            Some((again, _)) => own.min(band_blocks(again)),
            None => own,
        }
    }

    /// Whether an image of `count` blocks, `across` a row, is large enough
    /// for threads to share in the bands of `spread`: otherwise it stays on
    /// the caller's.
    fn shares(&self, spread: Spread, passes: &Passes, count: usize, across: usize) -> bool {
        let rows = count / across;
        // The pass for size shares an image of any two rows.
        rows > spread.rows(self.band_blocks(passes), across) || (passes.rewrites() && rows > 1)
    }

    /// [`Encoder::run`], spread over `threads`, the caller's thread among
    /// them.
    pub(super) fn run_on(
        &self,
        threads: Threads<'_>,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        scratch: Option<&mut Scratch>,
        above: &[[u8; 16]],
    ) -> Result<Report, Error> {
        let mut spread = Spread {
            workers: 1,
            band: None,
        };
        let passes = self.passes(choices.is_some());
        // The threads are counted only for an image large enough to share: to
        // ask rayon for its global pool starts it.
        if let Some(across) = self.sized(pixels, choices, blocks)?
            && self.shares(spread, &passes, blocks.len() / 16, across)
        {
            spread.workers = threads.count();
        }
        if spread.workers <= 1 {
            return self.run(pixels, choices, blocks, scratch, above);
        }
        let pieces = Pieces {
            spread,
            segment: SEGMENT,
        };
        self.run_spread(threads, pieces, pixels, choices, blocks, scratch, above)
    }

    /// [`Encoder::run`], spread over `threads` in `pieces`: each band as an
    /// image of its own ([`Encoder::band`]), then the pass for size.
    #[expect(
        clippy::too_many_arguments,
        reason = "a job's options, the pool and how it is spread"
    )]
    pub(crate) fn run_spread(
        &self,
        threads: Threads<'_>,
        pieces: Pieces,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        scratch: Option<&mut Scratch>,
        above: &[[u8; 16]],
    ) -> Result<Report, Error> {
        let (spread, passes) = (pieces.spread, self.passes(choices.is_some()));
        let across = match self.sized(pixels, choices, blocks)? {
            Some(across) if self.shares(spread, &passes, blocks.len() / 16, across) => across,
            _ => return self.run(pixels, choices, blocks, scratch, above),
        };
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        let rows = spread.rows(self.band_blocks(&passes), across);
        let shape = (across, rows, spread.workers);
        let report = bands(
            threads,
            shape,
            pixels,
            blocks,
            scratch,
            &|pixels, blocks, first, scratch| {
                let told = choices.map(|choices| &choices[first..first + blocks.len()]);
                self.band(&passes, pixels, told, blocks, across, scratch)
            },
        );
        #[cfg(feature = "unstable-rdo")]
        if let Some(pass) = &passes.size {
            let tally = self.wavefront(threads, pieces, pixels, blocks, above, pass);
            let written = bands(
                threads,
                shape,
                pixels,
                blocks,
                None::<&mut ()>,
                &|pixels, blocks, _, _| self.written(&passes, pixels, blocks, across),
            );
            return Ok(report.rewritten_as(&tally, &written));
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests;
