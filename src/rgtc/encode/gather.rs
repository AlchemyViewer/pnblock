//! An encode by a plan ([`apart`]), sixteen blocks at a time. The blocks of
//! several batches that need the same of the search are [`Gathered`] for it.

use fearless_simd::prelude::*;

use super::fit::{Batch, Begun, Fits, How, LANES, NEVER, Plan, Stage};
use super::read::Slot;
use super::values::Source;
use super::{Report, by_mode};
use crate::pixels::Pixels;

/// The most blocks fitted before the blocks gathered from them are searched,
/// however few those are: a part of a row, or as many whole rows as have no
/// more.
pub(super) const RUN: usize = 64 * LANES;

/// [`Encoder::blocks`](super::Encoder::blocks) by a plan, sixteen blocks at a
/// time.
///
/// Blocks of 8-bit values are often exact by rule. Where a batch has enough of
/// those, the others are gathered with other batches', so that a search has a
/// block in every lane. Where few of a batch's blocks need the search in the
/// second mode, they are gathered for that too.
#[inline(always)]
fn fitted<S: Simd, B: Batch, const CHANNELS: usize, const BYTES: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    across: usize,
    blocks: &mut [[u8; BYTES]],
    (plan, how): (&Plan, How),
) -> Report {
    let mut report = Report::default();
    // The channels are of one source.
    let source = slots[0].source;
    let mut batches = [B::new(source); CHANNELS];
    let mut gathered = [Gathered::<B>::new(source, plan); CHANNELS];
    let mut errors = Errors([0; RUN]);
    let (width, height) = (pixels.width as usize, pixels.height as usize);
    let rows = (RUN / across).max(1);
    for (band, blocks) in blocks.chunks_mut(rows * across).enumerate() {
        for (part, run) in blocks.chunks_mut(RUN).enumerate() {
            errors.0[..run.len()].fill(0);
            let mut six = 0;
            for (y, line) in (0..run.len()).step_by(across).enumerate() {
                let top = 4 * (rows * band + y);
                let end = run.len().min(line + across);
                for first in (line..end).step_by(LANES) {
                    let count = LANES.min(end - first);
                    let left = 4 * (RUN * part + first - line);
                    if left + 4 * LANES <= width && top + 4 <= height {
                        B::read(simd, pixels, slots, [left, top], &mut batches);
                    } else {
                        for (batch, slot) in batches.iter_mut().zip(slots) {
                            batch.put((0..count).map(|n| slot.block(pixels, left + 4 * n, top)));
                        }
                    }
                    for channel in 0..CHANNELS {
                        let mut written = Written {
                            run: &mut *run,
                            errors: &mut errors.0,
                            six: &mut six,
                            channel,
                            measured: how.measured,
                        };
                        let (batch, gathered) = (&batches[channel], &mut gathered[channel]);
                        gathered.fit(simd, (plan, how), batch, (first, count), &mut written);
                    }
                }
            }
            for (channel, gathered) in gathered.iter_mut().enumerate() {
                let mut written = Written {
                    run: &mut *run,
                    errors: &mut errors.0,
                    six: &mut six,
                    channel,
                    measured: how.measured,
                };
                gathered.finish(simd, (plan, how), &mut written);
            }
            if how.measured {
                let halves = (run.len() * CHANNELS) as u32;
                report.count(source, &errors.0[..run.len()], by_mode(halves - six, six));
            }
        }
    }
    report
}

/// [`fitted`], in a function of its own at every level. The one at the level
/// the build is for would else be part of its caller, and its arrays on the
/// stack under those of every other.
#[inline(never)]
pub(super) fn apart<S: Simd, B: Batch, const CHANNELS: usize, const BYTES: usize>(
    simd: S,
    pixels: &Pixels<'_>,
    slots: &[Slot; CHANNELS],
    across: usize,
    blocks: &mut [[u8; BYTES]],
    how: (&Plan, How),
) -> Report {
    simd.vectorize(
        #[inline(always)]
        || fitted::<S, B, CHANNELS, BYTES>(simd, pixels, slots, across, blocks, how),
    )
}

/// The lanes whose bits are set in `mask`, from the first.
fn lanes(mut mask: u16) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask.wrapping_sub(1);
        (lane < LANES).then_some(lane)
    })
}

/// The blocks of a channel gathered from several batches, by what they need.
#[derive(Clone, Copy)]
struct Gathered<B> {
    /// Those that need the whole search.
    new: Group<B>,
    /// Those that need the search in the second mode alone.
    begun: Half<B>,
    /// Room for what the search in the first mode finds of a batch.
    found: Begun,
    /// [`Plan::worth_gathering`] and [`Plan::worth_leaving`].
    worth: [u32; 2],
}

impl<B: Batch> Gathered<B> {
    /// None yet, of `source`, to be fitted to `plan`.
    fn new(source: Source, plan: &Plan) -> Self {
        Self {
            new: Group::new(source),
            begun: Half {
                group: Group::new(source),
                found: Begun::default(),
            },
            found: Begun::default(),
            worth: [plan.worth_gathering(), plan.worth_leaving()],
        }
    }

    /// Fits the blocks of `batch` as `how` says, the first `count` of which
    /// are the run's from `first` on, writes those that are done, and adds the
    /// others to these, fitting sixteen of a kind once there are as many.
    #[inline(always)]
    fn fit<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        (plan, how): (&Plan, How),
        batch: &B,
        (first, count): (usize, usize),
        written: &mut Written<'_, BYTES>,
    ) {
        let Self {
            new,
            begun,
            found,
            worth: [exact, second],
        } = self;
        let stage = Stage::New {
            exact: *exact,
            second: *second,
            begun: found,
        };
        let fits = batch.blocks(simd, plan, how, stage);
        let all = u16::MAX >> (LANES - count);
        if all & fits.done == u16::MAX {
            written.put_all(&fits, first);
            return;
        }
        written.put(&fits, all & fits.done, |lane| first + lane);
        for lane in lanes(all & fits.begun) {
            if begun.add(batch, lane, first + lane, found) {
                begun.finish(simd, (plan, how), written);
            }
        }
        for lane in lanes(all & !(fits.done | fits.begun)) {
            if new.add(batch, lane, first + lane) {
                new.finish(simd, (plan, how), begun, written);
            }
        }
    }

    /// Fits the blocks there still are as `how` says, however few, and writes
    /// them.
    fn finish<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        how: (&Plan, How),
        written: &mut Written<'_, BYTES>,
    ) {
        if self.new.count != 0 {
            self.new.finish(simd, how, &mut self.begun, written);
        }
        if self.begun.group.count != 0 {
            self.begun.finish(simd, how, written);
        }
    }
}

/// Up to sixteen blocks gathered from several batches, and where in a run
/// each came from.
#[derive(Clone, Copy)]
struct Group<B> {
    batch: B,
    places: [usize; LANES],
    count: usize,
}

impl<B: Batch> Group<B> {
    /// None yet, of `source`.
    fn new(source: Source) -> Self {
        Self {
            batch: B::new(source),
            places: [0; LANES],
            count: 0,
        }
    }

    /// Adds the block in `lane` of `batch`, the run's at `place`, and says
    /// whether every lane has a block now.
    #[inline(always)]
    fn add(&mut self, batch: &B, lane: usize, place: usize) -> bool {
        self.batch.take(self.count, batch, lane);
        self.places[self.count] = place;
        self.count += 1;
        self.count == LANES
    }

    /// Fits the blocks as `how` says, writes those that are done, adds the
    /// others to `begun`, and leaves none here.
    fn finish<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        (plan, how): (&Plan, How),
        begun: &mut Half<B>,
        written: &mut Written<'_, BYTES>,
    ) {
        self.batch.fill(self.count);
        let mut found = Begun::default();
        let stage = Stage::New {
            exact: NEVER,
            second: plan.worth_leaving(),
            begun: &mut found,
        };
        let fits = self.batch.blocks(simd, plan, how, stage);
        let all = u16::MAX >> (LANES - self.count);
        written.put(&fits, all & fits.done, |lane| self.places[lane]);
        for lane in lanes(all & fits.begun) {
            if begun.add(&self.batch, lane, self.places[lane], &found) {
                begun.finish(simd, (plan, how), written);
            }
        }
        self.count = 0;
        self.batch.clear();
    }
}

/// Blocks gathered for the search in the second mode.
#[derive(Clone, Copy)]
struct Half<B> {
    group: Group<B>,
    /// What the search in the first mode found of each.
    found: Begun,
}

impl<B: Batch> Half<B> {
    /// [`Group::add`], of a block of which the search in the first mode found
    /// what `found` has in its `lane`.
    #[inline(always)]
    fn add(&mut self, batch: &B, lane: usize, place: usize, found: &Begun) -> bool {
        self.found.take(self.group.count, found, lane);
        self.group.add(batch, lane, place)
    }

    /// Fits the blocks as `how` says, writes them, and leaves none.
    fn finish<S: Simd, const BYTES: usize>(
        &mut self,
        simd: S,
        (plan, how): (&Plan, How),
        written: &mut Written<'_, BYTES>,
    ) {
        let Self { group, found } = self;
        group.batch.fill(group.count);
        found.fill(group.count);
        let stage = Stage::Begun(found);
        let fits = group.batch.blocks(simd, plan, how, stage);
        let all = u16::MAX >> (LANES - group.count);
        written.put(&fits, all, |lane| group.places[lane]);
        group.count = 0;
        group.batch.clear();
    }
}

/// The error of each block of a run, aligned as the widest vectors are: the
/// second channel's are added to the first's just after those are written,
/// and would wait for them across two lines of the cache.
#[repr(C, align(64))]
struct Errors([u64; RUN]);

/// What a run of blocks has come to so far, for one channel of it.
struct Written<'a, const BYTES: usize> {
    run: &'a mut [[u8; BYTES]],
    /// Each block's error, its channels' added up.
    errors: &'a mut [u64; RUN],
    /// The channels' blocks in [`Mode::Six`](crate::rgtc::block::Mode::Six).
    six: &'a mut u32,
    channel: usize,
    /// Whether the errors were measured, or are left at none.
    measured: bool,
}

impl<const BYTES: usize> Written<'_, BYTES> {
    /// Writes the blocks of `fits` in `lanes`, a bit each, each to its
    /// `place` in the run.
    #[inline(always)]
    fn put(&mut self, fits: &Fits, lanes: u16, place: impl Fn(usize) -> usize) {
        for lane in 0..LANES {
            if lanes >> lane & 1 != 0 {
                let place = place(lane);
                self.run[place].as_chunks_mut::<8>().0[self.channel] = *fits.block(lane);
                self.errors[place] += fits.errors[lane];
            }
        }
        *self.six += (fits.six & lanes).count_ones();
    }

    /// Writes all sixteen blocks of `fits`, side by side in the run from its
    /// `first` on.
    #[inline(always)]
    fn put_all(&mut self, fits: &Fits, first: usize) {
        let blocks = &mut self.run[first..first + LANES];
        for (lane, block) in blocks.iter_mut().enumerate() {
            block.as_chunks_mut::<8>().0[self.channel] = *fits.block(lane);
        }
        if self.measured {
            let sums = &mut self.errors[first..first + LANES];
            for (sum, error) in sums.iter_mut().zip(&fits.errors) {
                *sum += error;
            }
        }
        *self.six += fits.six.count_ones();
    }
}
