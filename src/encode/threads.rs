//! An encode spread over a rayon pool, the blocks in bands of whole rows of
//! blocks ([`bands`]).
//!
//! The pool is the one the calling thread is in, or rayon's global pool, or
//! one the caller names. Either way the calling thread works too, and every
//! worker takes the next piece of work until none is left, so any one of
//! them alone would do it all: no worker ever waits for another.

use std::sync::{Mutex, MutexGuard, PoisonError};

use rayon::{Scope, ThreadPool};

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
    pub(crate) fn count(self) -> usize {
        match self {
            Self::Current => rayon::current_num_threads(),
            Self::Pool(pool) => pool.current_num_threads(),
        }
    }

    /// Runs `op` on the calling thread, with a scope whose jobs go to the
    /// pool, and returns once they have all run.
    pub(crate) fn scope<'s, R>(self, op: impl FnOnce(&Scope<'s>) -> R) -> R {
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
/// bands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spread {
    /// The most workers at a time, the caller's thread among them.
    pub(crate) workers: usize,
    /// The fewest blocks a band holds, made up to whole rows; the encoder's
    /// own number where none.
    pub(crate) band: Option<usize>,
}

impl Spread {
    /// The rows of blocks of a band of an image `across` blocks a row,
    /// where the encoder's own bands hold `blocks` at the fewest: one row in
    /// a build for fuzzing, whose images are all far smaller than a band and
    /// would never be spread.
    pub(crate) fn rows(self, blocks: usize, across: usize) -> usize {
        let blocks = if cfg!(fuzzing) { 1 } else { blocks };
        self.band.unwrap_or(blocks).div_ceil(across).max(1)
    }
}

/// What an encode of a band reports: the bands' reports merge into the
/// image's, and the default is that of no blocks.
pub(crate) trait Merge: Default + Send {
    /// Adds the counts of `other` to these.
    fn merge(&mut self, other: &Self);
}

/// The encode of a band: of its pixels, into its blocks of `BYTES` each,
/// the first of them of this number in the image, in the scratch of the
/// caller's thread where it works on it. It gives the band's report.
pub(crate) type Band<'b, const BYTES: usize, Report, Scratch> =
    dyn Fn(&Pixels<'_>, &mut [[u8; BYTES]], usize, Option<&mut Scratch>) -> Report + Sync + 'b;

/// Runs `band` on each band of `rows` rows of `blocks`, an image of
/// `pixels` `across` blocks a row, on as many of `workers` as there are
/// bands: the caller's thread, given `scratch`, and the threads of
/// `threads`, given none. Gives the bands' reports merged.
pub(crate) fn bands<const BYTES: usize, Report: Merge, Scratch>(
    threads: Threads<'_>,
    (across, rows, workers): (usize, usize, usize),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; BYTES]],
    scratch: Option<&mut Scratch>,
    band: &Band<'_, BYTES, Report, Scratch>,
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
            let pixels = pixels.band(y, height);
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

/// The report of `encode` over an image of `pixels` and its `blocks`, `across`
/// a row: over bands of them on `threads` as `spread` says, or without one, on
/// all of them. A band is of the `fewest` blocks or more but where `spread`
/// says otherwise. An image of no more than a band is encoded whole, on the
/// caller's thread.
///
/// The threads are counted only for an image large enough to share: to ask
/// rayon for its global pool starts it.
pub(crate) fn shared<const BYTES: usize, Report: Merge>(
    threads: Threads<'_>,
    spread: Option<Spread>,
    (fewest, across): (usize, usize),
    pixels: &Pixels<'_>,
    blocks: &mut [[u8; BYTES]],
    encode: &(dyn Fn(&Pixels<'_>, &mut [[u8; BYTES]]) -> Report + Sync),
) -> Report {
    let own = Spread {
        workers: 1,
        band: None,
    };
    let rows = spread.unwrap_or(own).rows(fewest, across);
    let workers = match spread {
        _ if blocks.len() <= rows * across => 1,
        Some(spread) => spread.workers,
        None => threads.count(),
    };
    if workers <= 1 {
        return encode(pixels, blocks);
    }
    bands(
        threads,
        (across, rows, workers),
        pixels,
        blocks,
        None::<&mut ()>,
        &|pixels, blocks, _, _| encode(pixels, blocks),
    )
}

/// `mutex`'s value, whether or not a worker panicked while it held it: the
/// panic ends the encode all the same, once every worker has stopped.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
