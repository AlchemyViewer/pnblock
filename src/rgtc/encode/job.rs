//! An encode with options: [`Job`], which spreads one over threads.

use std::panic::AssertUnwindSafe;

use super::{Encoder, Report, Slot, Slots};
use crate::encode::Effort;
use crate::encode::threads::{Spread, Threads, bands};
use crate::error::Error;
use crate::pixels::Pixels;

/// An encode with options, started by [`Encoder::job`].
///
/// It encodes nothing until [`Job::encode`] runs it. With no options, it
/// encodes just as [`Encoder::encode`] does.
///
/// ```
/// use pnblock::rgtc::{Encoder, Settings};
/// use pnblock::{Effort, PixelFormat, Pixels};
///
/// let grey = vec![90; 1024 * 1024];
/// let pixels = Pixels::packed(&grey, 1024, 1024, PixelFormat::R8);
/// let mut blocks = vec![0; 256 * 256 * 8];
/// let encoder = Encoder::new(Settings::bc4(Effort::Default));
/// let report = encoder.job(pixels, &mut blocks).parallel().encode()?;
/// assert_eq!(report.blocks(), 256 * 256);
/// # Ok::<(), pnblock::Error>(())
/// ```
///
/// Needs the `parallel` feature.
#[must_use = "a job encodes nothing until `encode` runs it"]
pub struct Job<'a> {
    encoder: &'a Encoder,
    pixels: Pixels<'a>,
    blocks: &'a mut [u8],
    /// A pool is safe to use after a panic unwinds past it: rayon's own
    /// calls assert as much.
    threads: Option<AssertUnwindSafe<Threads<'a>>>,
}

impl<'a> Job<'a> {
    /// The encode of `pixels` into `blocks` by `encoder`, with no options.
    #[inline]
    pub(super) const fn new(
        encoder: &'a Encoder,
        pixels: Pixels<'a>,
        blocks: &'a mut [u8],
    ) -> Self {
        Self {
            encoder,
            pixels,
            blocks,
            threads: None,
        }
    }

    /// Spreads the encode over the threads of a rayon pool.
    ///
    /// The pool is the one this thread is in, or rayon's global pool if it is
    /// in none.
    ///
    /// Your thread works on the image too, and the call returns once the
    /// work is done. The blocks and the report are the same as on one
    /// thread. A small image, and an encode on a pool of one thread, stay on
    /// your thread.
    ///
    /// Don't call this where the pool's threads are blocked waiting for your
    /// thread, on a lock or a condition variable: the encode waits for them
    /// to take up its jobs, so neither would go on.
    ///
    /// Of this and [`Job::parallel_in`], the one called last counts.
    #[inline]
    pub fn parallel(mut self) -> Self {
        self.threads = Some(AssertUnwindSafe(Threads::Current));
        self
    }

    /// Spreads the encode over the threads of `pool`, whatever thread you
    /// call from.
    ///
    /// This is [`Job::parallel`] with the pool named. pnblock re-exports
    /// rayon as [`pnblock::rayon`](crate::rayon), so you can build the pool
    /// without a rayon dependency of your own.
    #[inline]
    pub fn parallel_in(mut self, pool: &'a rayon::ThreadPool) -> Self {
        self.threads = Some(AssertUnwindSafe(Threads::Pool(pool)));
        self
    }

    /// Runs the encode, and returns its report.
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::encode`]. Nothing is written when an error is
    /// returned.
    pub fn encode(self) -> Result<Report, Error> {
        let Some(AssertUnwindSafe(threads)) = self.threads else {
            return self.encoder.encode(self.pixels, self.blocks);
        };
        let spread = Spread {
            workers: threads.count(),
            band: None,
        };
        self.encoder
            .run_spread(threads, spread, &self.pixels, self.blocks)
    }
}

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
    /// [`Encoder::encode`], spread over `threads` as `spread` says.
    pub(crate) fn run_spread(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        blocks: &mut [u8],
    ) -> Result<Report, Error> {
        let Some((slots, across)) = self.sized(pixels, blocks)? else {
            return Ok(Report::default());
        };
        Ok(match slots {
            Slots::One(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<8>();
                self.spread(threads, spread, pixels, &slots, across, blocks)
            }
            Slots::Two(slots) => {
                let (blocks, _) = blocks.as_chunks_mut::<16>();
                self.spread(threads, spread, pixels, &slots, across, blocks)
            }
        })
    }

    /// [`Encoder::blocks`], spread over `threads` as `spread` says, but for
    /// an image too small to share.
    fn spread<const CHANNELS: usize, const BYTES: usize>(
        &self,
        threads: Threads<'_>,
        spread: Spread,
        pixels: &Pixels<'_>,
        slots: &[Slot; CHANNELS],
        across: usize,
        blocks: &mut [[u8; BYTES]],
    ) -> Report {
        let rows = spread.rows(band_blocks(self.settings.effort), across);
        if spread.workers <= 1 || blocks.len() <= rows * across {
            return self.blocks(pixels, slots, across, blocks, true);
        }
        let shape = (across, rows, spread.workers);
        bands(
            threads,
            shape,
            pixels,
            blocks,
            None::<&mut ()>,
            &|pixels, blocks, _, _| self.blocks(pixels, slots, across, blocks, true),
        )
    }
}

// The encoder and the pixels as they print, and the length of the blocks
// rather than their bytes.
impl core::fmt::Debug for Job<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Job")
            .field("encoder", self.encoder)
            .field("pixels", &self.pixels)
            .field("blocks_len", &self.blocks.len())
            .field("parallel", &self.threads.as_ref().map(|threads| threads.0))
            .finish()
    }
}
