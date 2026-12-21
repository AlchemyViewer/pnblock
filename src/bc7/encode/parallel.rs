//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, and,
//! with RDO, the pass for size as a wavefront of rows, each row behind the
//! one above (`wavefront`).
//!
//! The pool is the one the calling thread is in, or rayon's global pool, or
//! one the caller names. Either way the calling thread works too, and every
//! worker takes the next piece of work until none is left, so any one of
//! them alone would do it all: no worker ever waits for another.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

#[cfg(feature = "unstable-rdo")]
mod wavefront;

use std::sync::{Mutex, MutexGuard, PoisonError};

use rayon::{Scope, ThreadPool};

use super::check::{self, Checks};
use super::{Effort, Encoder, Report, Scratch};
use crate::bc7::choice::Choice;
use crate::error::Error;
use crate::pixels::Pixels;

/// The threads an encode is spread over.
#[derive(Clone, Copy)]
pub(crate) enum Threads<'a> {
    /// The pool the calling thread is in, or rayon's global pool where it
    /// is in none.
    Current,
    /// A pool the caller names, whatever thread it calls from.
    Pool(&'a ThreadPool),
}

impl Threads<'_> {
    /// The number of threads in the pool.
    fn count(self) -> usize {
        match self {
            Self::Current => rayon::current_num_threads(),
            Self::Pool(pool) => pool.current_num_threads(),
        }
    }

    /// Runs `op` on the calling thread, with a scope whose jobs go to the
    /// pool, and returns once they have all run.
    fn scope<'s, R>(self, op: impl FnOnce(&Scope<'s>) -> R) -> R {
        match self {
            Self::Current => rayon::in_place_scope(op),
            Self::Pool(pool) => pool.in_place_scope(op),
        }
    }
}

// The pool as its kind alone: rayon's own print of a pool is its whole
// state.
impl core::fmt::Debug for Threads<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Current => "Current",
            Self::Pool(_) => "Pool",
        })
    }
}

/// How an encode is spread: over how many workers at most, and in what
/// pieces.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spread {
    /// The most workers at a time, the caller's thread among them.
    pub(crate) workers: usize,
    /// The fewest blocks a band holds, made up to whole rows; the effort's
    /// own number where none.
    pub(crate) band: Option<usize>,
    /// The blocks of a segment of a row in the pass for size.
    #[cfg_attr(
        not(feature = "unstable-rdo"),
        expect(dead_code, reason = "only the pass for size reads it")
    )]
    pub(crate) segment: usize,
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

/// The image `pixels`, a band's work: its pixels, its blocks, the number
/// of its first block in the image, and the scratch of the caller's thread
/// where it works on it. It gives the band's report.
type Band<'b> =
    dyn Fn(&Pixels<'_>, &mut [[u8; 16]], usize, Option<&mut Scratch>) -> Report + Sync + 'b;

impl Encoder {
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
        let workers = threads.count();
        if workers <= 1 {
            return self.run(pixels, choices, blocks, scratch, above);
        }
        let spread = Spread {
            workers,
            band: None,
            segment: SEGMENT,
        };
        self.run_spread(threads, spread, pixels, choices, blocks, scratch, above)
    }

    /// [`Encoder::run`], spread over `threads` as `spread` says.
    #[expect(
        clippy::too_many_arguments,
        reason = "a job's options, the pool and how it is spread"
    )]
    pub(crate) fn run_spread(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        choices: Option<&[Choice]>,
        blocks: &mut [u8],
        scratch: Option<&mut Scratch>,
        above: &[[u8; 16]],
    ) -> Result<Report, Error> {
        let Some(across) = Self::sized(pixels, choices, blocks)? else {
            return self.run(pixels, choices, blocks, scratch, above);
        };
        let rows = blocks.len() / 16 / across;
        let band = spread
            .band
            .unwrap_or(band_blocks(self.settings.effort))
            .div_ceil(across)
            .max(1);
        #[cfg(feature = "unstable-rdo")]
        let pass = choices.is_none().then(|| self.pass()).flatten();
        // Whether the pass for size rewrites the blocks once every band is
        // encoded.
        #[cfg(feature = "unstable-rdo")]
        let rewrite = pass.is_some();
        #[cfg(not(feature = "unstable-rdo"))]
        let rewrite = false;
        // An image too small to share stays on the caller's thread.
        if rows <= band && (!rewrite || rows < 2) {
            return self.run(pixels, choices, blocks, scratch, above);
        }
        let level = self.level.unwrap_or_else(crate::decode::best);
        let again = choices.is_none() && self.settings.escalation.is_some();
        let limit = self.settings.threshold.map(|threshold| check::Limit {
            threshold,
            clear_color_ignored: self.settings.clear_color_ignored,
        });
        let checks = Checks {
            limit: limit.filter(|_| !again || rewrite),
            alpha: self.settings.alpha_counts,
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
                check::check(
                    level,
                    pixels,
                    blocks,
                    across,
                    &self.counted,
                    checks,
                    &mut report,
                );
            }
            report
        };
        let shape = (across, band, spread.workers);
        let report = bands(threads, shape, pixels, blocks, scratch, &encode);
        #[cfg(feature = "unstable-rdo")]
        if let Some(pass) = pass {
            let rewritten = self.rewrite_on(
                threads, spread, shape, level, pixels, blocks, above, &pass, checks, report,
            );
            return Ok(rewritten);
        }
        Ok(report)
    }
}

/// Runs `band` on each band of `rows` rows of `blocks`, an image of
/// `pixels` `across` blocks a row, on as many of `workers` as there are
/// bands: the caller's thread, given `scratch`, and the threads of
/// `threads`, given none. Gives the bands' reports merged.
fn bands(
    threads: Threads<'_>,
    (across, rows, workers): (usize, usize, usize),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; 16]],
    scratch: Option<&mut Scratch>,
    band: &Band<'_>,
) -> Report {
    let size = across * rows;
    let count = blocks.len().div_ceil(size);
    let next = Mutex::new(blocks.chunks_mut(size).enumerate());
    let merged = Mutex::new(Report::default());
    let work = |mut scratch: Option<&mut Scratch>| {
        let mut mine = Report::default();
        loop {
            let Some((b, part)) = lock(&next).next() else {
                break;
            };
            let y = 4 * b * rows;
            let height = (pixels.height as usize - y).min(4 * rows);
            let pixels = Pixels {
                data: &pixels.data[y * pixels.stride..],
                height: height as u32,
                ..*pixels
            };
            mine.merge(&band(&pixels, part, b * size, scratch.as_deref_mut()));
        }
        lock(&merged).merge(&mine);
    };
    threads.scope(|s| {
        for _ in 1..workers.min(count) {
            s.spawn(|_| work(None));
        }
        work(scratch);
    });
    merged.into_inner().unwrap_or_else(PoisonError::into_inner)
}

/// `mutex`'s value, whether or not a worker panicked while it held it: the
/// panic ends the encode all the same, once every worker has stopped.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
