//! An encode spread over a rayon pool ([`Job::parallel`],
//! [`Job::parallel_in`]): the blocks in bands of whole rows of blocks, and
//! the pass for size as a wavefront of rows, each row behind the one above.
//!
//! The pool is the one the calling thread is in, or rayon's global pool, or
//! one the caller names. Either way the calling thread works too, and
//! every worker takes the next piece of
//! work until none is left, so any one of them alone would do it all: no
//! worker ever waits for another. A row of the pass that has caught up with
//! the row above is set aside, and taken up again by whichever worker
//! finishes the part of the row above that it needs. The pass rewrites
//! each row with the code the serial pass runs, so both write the same
//! blocks.
//!
//! [`Job::parallel`]: super::Job::parallel
//! [`Job::parallel_in`]: super::Job::parallel_in

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::vec::Vec;

use fearless_simd::Level;
use rayon::{Scope, ThreadPool};

use super::check::{self, Checks};
use super::rdo::{self, Tables, Tally};
use super::weigh::Weigh;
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
        let pass = choices.is_none().then(|| self.pass()).flatten();
        // An image too small to share stays on the caller's thread.
        if rows <= band && (pass.is_none() || rows < 2) {
            return self.run(pixels, choices, blocks, scratch, above);
        }
        let level = self.level.unwrap_or_else(crate::decode::best);
        let again = choices.is_none() && self.settings.escalation.is_some();
        let limit = self.settings.threshold.map(|threshold| check::Limit {
            threshold,
            clear_color_ignored: self.settings.clear_color_ignored,
        });
        let checks = Checks {
            limit: limit.filter(|_| !again || pass.is_some()),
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
            if pass.is_none() && checking {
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
        let mut report = bands(threads, shape, pixels, blocks, scratch, &encode);
        let Some(pass) = pass else {
            return Ok(report);
        };
        let tally = self.wavefront(threads, spread, level, pixels, blocks, above, &pass);
        // The modes of the blocks written, and the checks of them.
        let tail =
            |pixels: &Pixels<'_>, blocks: &mut [[u8; 16]], _: usize, _: Option<&mut Scratch>| {
                let mut report = Report::default().counting(&self.settings);
                for block in blocks.iter() {
                    report.modes[block[0].trailing_zeros() as usize] += 1;
                }
                if checking {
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
        let tail = bands(threads, shape, pixels, blocks, None, &tail);
        report.error = tally.error_after;
        report.worst = tally.worst_after;
        report.rewritten = Some(tally.rewritten);
        report.modes = tail.modes;
        report.over = tail.over;
        report.alpha = tail.alpha;
        Ok(report)
    }

    /// The pass for size `pass` over `blocks`, an encode of `pixels` below
    /// the row of blocks `above`, as a wavefront of rows over `threads`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's blocks and settings, the pool and how it is spread"
    )]
    fn wavefront(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        level: Level,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        above: &[[u8; 16]],
        pass: &rdo::Rdo,
    ) -> Tally {
        // Each row is set up as `Row::start` sets one up alone: afresh, and
        // with the guard's mean of the row's own blocks, as an encode's
        // pass has it. The measuring tool's passes that carry a row into
        // the next, or read a mean of other rows, run on one thread.
        #[cfg(any(feature = "unstable-measure", test))]
        debug_assert!(
            pass.afresh
                && (pass.mean_of == rdo::MeanOf::Row
                    || pass.guard.is_none_or(|guard| guard.mean <= 0.0)),
            "a wavefront runs only a pass that starts each row afresh"
        );
        let Some(units) = rdo::in_units(&self.weigh, pass) else {
            return rdo::in_metric_units(rdo::kept(pixels, blocks, &self.weigh), &self.weigh);
        };
        let across = (pixels.width as usize).div_ceil(4);
        let segment = spread.segment.max(1);
        let segments = across.div_ceil(segment);
        let lanes = blocks
            .chunks_mut(across)
            .enumerate()
            .map(|(r, row)| {
                let ready = match r {
                    0 if above.is_empty() => core::iter::repeat_n(None, segments).collect(),
                    0 => above.chunks(segment).map(Some).collect(),
                    _ => VecDeque::with_capacity(segments),
                };
                Mutex::new(Lane {
                    ready,
                    parked: Some(Work {
                        r,
                        rest: row,
                        row: None,
                        tally: Tally::default(),
                    }),
                })
            })
            .collect();
        let front = Front {
            level,
            pixels,
            weigh: &self.weigh,
            rdo: &units,
            segment,
            workers: spread.workers,
            lanes,
            queue: Mutex::new(Queue {
                runnable: VecDeque::new(),
                active: 1,
            }),
        };
        let first = lock(&front.lanes[0]).parked.take();
        threads.scope(|s| worker(s, &front, first));
        let mut tally = Tally::default();
        for lane in front.lanes {
            match lane
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .parked
            {
                Some(work) if work.rest.is_empty() => tally.merge(&work.tally),
                _ => unreachable!("every row of the pass is finished"),
            }
        }
        rdo::in_metric_units(tally, &self.weigh)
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

/// The pass for size as a wavefront: each row's work, and the rows ready
/// to go on.
struct Front<'f, 'a> {
    level: Level,
    pixels: &'f Pixels<'f>,
    weigh: &'f Weigh,
    /// The pass's settings, in the weights' units.
    rdo: &'f rdo::Rdo,
    segment: usize,
    workers: usize,
    /// Each row's, from the top.
    lanes: Vec<Mutex<Lane<'a>>>,
    queue: Mutex<Queue<'a>>,
}

/// A row of the pass.
struct Lane<'a> {
    /// The segments of the row above that are final, in order; none for
    /// each of the top row's where the image has no row above.
    ready: VecDeque<Option<&'a [[u8; 16]]>>,
    /// The row's work, here while no worker has it and it waits for the
    /// row above, and once it is finished.
    parked: Option<Work<'a>>,
}

/// What a row of the pass takes with it from worker to worker.
struct Work<'a> {
    /// The row's number.
    r: usize,
    /// Its blocks not yet rewritten.
    rest: &'a mut [[u8; 16]],
    /// Where the pass is in the row; none before its first block.
    row: Option<rdo::Row>,
    tally: Tally,
}

/// The rows ready to go on that no worker has yet, and the workers at work.
struct Queue<'a> {
    runnable: VecDeque<Work<'a>>,
    active: usize,
}

/// Takes up `first`, then the rows ready to go on, until none is left.
fn worker<'s, 'f: 's, 'a: 's>(s: &Scope<'s>, front: &'s Front<'f, 'a>, first: Option<Work<'a>>) {
    // The pass's tables, about 8 KB, kept from row to row.
    let mut tables = Tables::new();
    if let Some(work) = first {
        front.advance(s, work, &mut tables);
    }
    loop {
        let work = {
            let mut queue = lock(&front.queue);
            let Some(work) = queue.runnable.pop_front() else {
                queue.active -= 1;
                return;
            };
            work
        };
        front.advance(s, work, &mut tables);
    }
}

impl<'f, 'a> Front<'f, 'a> {
    /// Rewrites `work`'s row a segment at a time, as far as the row above
    /// is final, handing each segment to the row below once it is.
    fn advance<'s>(&'s self, s: &Scope<'s>, mut work: Work<'a>, tables: &mut Tables)
    where
        'f: 's,
        'a: 's,
    {
        loop {
            // One lock covers looking for the row above's next segment and
            // setting the row aside, so a segment handed down in between is
            // never missed.
            let above = {
                let mut lane = lock(&self.lanes[work.r]);
                let next = if work.rest.is_empty() {
                    None
                } else {
                    lane.ready.pop_front()
                };
                let Some(above) = next else {
                    lane.parked = Some(work);
                    return;
                };
                above
            };
            let row = work.row.get_or_insert_with(|| {
                rdo::start_row(
                    self.level,
                    self.pixels,
                    self.weigh,
                    self.rdo,
                    work.r,
                    work.rest,
                )
            });
            let len = self.segment.min(work.rest.len());
            let (segment, rest) = core::mem::take(&mut work.rest).split_at_mut(len);
            work.rest = rest;
            let (level, pixels, weigh, rdo) = (self.level, self.pixels, self.weigh, self.rdo);
            rdo::rewrite_run(
                level,
                pixels,
                weigh,
                rdo,
                row,
                segment,
                above,
                tables,
                &mut work.tally,
            );
            // Final from here on: the row below reads it.
            let segment: &'a [[u8; 16]] = segment;
            let Some(below) = self.lanes.get(work.r + 1) else {
                continue;
            };
            let woken = {
                let mut lane = lock(below);
                lane.ready.push_back(Some(segment));
                lane.parked.take()
            };
            if let Some(woken) = woken {
                let mut queue = lock(&self.queue);
                queue.runnable.push_back(woken);
                if queue.active < self.workers {
                    queue.active += 1;
                    drop(queue);
                    s.spawn(move |s| worker(s, self, None));
                }
            }
        }
    }
}

/// `mutex`'s value, whether or not a worker panicked while it held it: the
/// panic ends the encode all the same, once every worker has stopped.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
