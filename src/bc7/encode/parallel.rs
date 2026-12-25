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

use super::{Effort, Encoder, Report, Scratch};
use crate::bc7::choice::Choice;
use crate::encode::color::check::{Checks, Limit};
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
    /// The fewest blocks a band holds, by the slower of the efforts the
    /// settings name: an escalation can encode every block again.
    fn band_blocks(&self) -> usize {
        let own = band_blocks(self.settings.effort());
        match self.settings.threshold().and(self.settings.escalation()) {
            Some(again) => own.min(band_blocks(again)),
            None => own,
        }
    }

    /// Whether an image of `count` blocks, `across` a row, is large enough
    /// for threads to share in the bands of `spread`: otherwise it stays on
    /// the caller's.
    fn shares(
        &self,
        spread: Spread,
        choices: Option<&[Choice]>,
        count: usize,
        across: usize,
    ) -> bool {
        let rows = count / across;
        // The pass for size shares an image of any two rows.
        #[cfg(feature = "unstable-rdo")]
        let rewrite = choices.is_none() && self.pass().is_some();
        #[cfg(not(feature = "unstable-rdo"))]
        let rewrite = {
            let _ = choices;
            false
        };
        rows > spread.rows(self.band_blocks(), across) || (rewrite && rows > 1)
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
        // The threads are counted only for an image large enough to share: to
        // ask rayon for its global pool starts it.
        if let Some(across) = self.sized(pixels, choices, blocks)?
            && self.shares(spread, choices, blocks.len() / 16, across)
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

    /// [`Encoder::run`], spread over `threads` in `pieces`.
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
        let Some(across) = self.sized(pixels, choices, blocks)? else {
            return self.run(pixels, choices, blocks, scratch, above);
        };
        let band = pieces.spread.rows(self.band_blocks(), across);
        #[cfg(feature = "unstable-rdo")]
        let pass = choices.is_none().then(|| self.pass()).flatten();
        // Whether the pass for size rewrites the blocks once every band is
        // encoded.
        #[cfg(feature = "unstable-rdo")]
        let rewrite = pass.is_some();
        #[cfg(not(feature = "unstable-rdo"))]
        let rewrite = false;
        if !self.shares(pieces.spread, choices, blocks.len() / 16, across) {
            return self.run(pixels, choices, blocks, scratch, above);
        }
        let level = self.level.unwrap_or_else(crate::level::best);
        let again = choices.is_none() && self.settings.escalation().is_some();
        let limit = self.settings.threshold().map(|threshold| Limit {
            threshold,
            clear_color_ignored: self.settings.clear_color_ignored(),
            error_of_shown: false,
            cutoff: 0,
        });
        let checks = Checks {
            limit: limit.filter(|_| !again || rewrite),
            alpha: self.settings.alpha_counts(),
        };
        let checking = checks.limit.is_some() || checks.alpha;
        let (blocks, _) = blocks.as_chunks_mut::<16>();
        // The blocks a band at a time, each band encoded again where the
        // settings say, and checked unless the pass for size rewrites it.
        let encode = |pixels: &Pixels<'_>,
                      blocks: &mut [[u8; 16]],
                      first: usize,
                      mut scratch: Option<&mut Scratch>| {
            let told = choices.map(|choices| &choices[first..first + blocks.len()]);
            let report = self.encode_weighed(pixels, told, blocks, across, scratch.as_deref_mut());
            let mut report = self.in_metric_units(report).counting(&self.settings);
            if let (true, Some(limit)) = (again, limit) {
                self.escalate(pixels, blocks, limit, scratch, &mut report);
            }
            if !rewrite && checking {
                self.check(level, pixels, blocks, across, checks, &mut report);
            }
            report
        };
        let shape = (across, band, pieces.spread.workers);
        let report = bands(threads, shape, pixels, blocks, scratch, &encode);
        #[cfg(feature = "unstable-rdo")]
        if let Some(pass) = pass {
            let rewritten = self.rewrite_on(
                threads, pieces, shape, level, pixels, blocks, above, &pass, checks, report,
            );
            return Ok(rewritten);
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests;
