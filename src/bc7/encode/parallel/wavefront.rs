//! The pass for size over a rayon pool, as a wavefront of rows, each row
//! behind the one above.
//!
//! A row of the pass that has caught up with the row above is set aside,
//! and taken up again by whichever worker finishes the part of the row
//! above that it needs. The pass rewrites each row with the code the
//! serial pass runs, so both write the same blocks.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};
use std::vec::Vec;

use fearless_simd::Level;
use rayon::Scope;

use super::Pieces;
use crate::bc7::encode::check::{self, Checks};
use crate::bc7::encode::rdo::{self, Tables, Tally};
use crate::bc7::encode::weigh::Weigh;
use crate::bc7::encode::{Encoder, Report, Scratch};
use crate::encode::threads::{Threads, bands, lock};
use crate::pixels::Pixels;

impl Encoder {
    /// The pass for size `pass` over `blocks`, the bands' encode of
    /// `pixels` below the row of blocks `above`, as a wavefront of rows
    /// over `threads`; then `report`, the bands' report, made that of the
    /// blocks written, with `checks` made of them in bands of `shape`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's blocks and settings, the bands' report and checks, the pool and how it is spread"
    )]
    pub(in crate::bc7::encode) fn rewrite_on(
        &self,
        threads: Threads<'_>,
        pieces: Pieces,
        shape: (usize, usize, usize),
        level: Level,
        pixels: &Pixels<'_>,
        blocks: &mut [[u8; 16]],
        above: &[[u8; 16]],
        pass: &rdo::Rdo,
        checks: Checks,
        mut report: Report,
    ) -> Report {
        let tally = self.wavefront(threads, pieces, level, pixels, blocks, above, pass);
        let (across, _, _) = shape;
        let checking = checks.limit.is_some() || checks.alpha;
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
        report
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
        pieces: Pieces,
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
        let segment = pieces.segment.max(1);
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
            workers: pieces.spread.workers,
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
