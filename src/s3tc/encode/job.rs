//! An encode with options: [`Job`], which spreads one over threads where
//! the crate is built to (`parallel`).

use super::{Encoder, Report};
#[cfg(feature = "parallel")]
use crate::encode::threads::Threads;
use crate::error::Error;
use crate::pixels::Pixels;

/// An encode with options, started by [`Encoder::job`].
///
/// It encodes nothing until [`Job::encode`] runs it. With no options, it
/// encodes just as [`Encoder::encode`] does.
///
/// The options are `Job::parallel` and `Job::parallel_in`, which spread the
/// encode over a rayon thread pool. They need the `parallel` feature, and
/// without it a job has none.
///
/// ```
/// use pnblock::s3tc::{Encoder, Settings};
/// use pnblock::{Effort, PixelFormat, Pixels};
///
/// let rgba = [90, 160, 220, 255].repeat(1024 * 1024);
/// let pixels = Pixels::packed(&rgba, 1024, 1024, PixelFormat::Rgba8);
/// let mut blocks = vec![0; 256 * 256 * 8];
/// let encoder = Encoder::new(Settings::bc1(Effort::Default));
/// let job = encoder.job(pixels, &mut blocks);
/// # #[cfg(feature = "parallel")]
/// let job = job.parallel();
/// let report = job.encode()?;
/// assert_eq!(report.blocks(), 256 * 256);
/// # Ok::<(), pnblock::Error>(())
/// ```
#[must_use = "a job encodes nothing until `encode` runs it"]
pub struct Job<'a> {
    encoder: &'a Encoder,
    pixels: Pixels<'a>,
    blocks: &'a mut [u8],
    /// The threads the encode is spread over, where it is. A pool is safe to
    /// use after a panic unwinds past it: rayon's own calls assert as much.
    #[cfg(feature = "parallel")]
    threads: Option<core::panic::AssertUnwindSafe<Threads<'a>>>,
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
            #[cfg(feature = "parallel")]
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
    ///
    /// Needs the `parallel` feature.
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[inline]
    pub fn parallel(mut self) -> Self {
        self.threads = Some(core::panic::AssertUnwindSafe(Threads::Current));
        self
    }

    /// Spreads the encode over the threads of `pool`, whatever thread you
    /// call from.
    ///
    /// This is [`Job::parallel`] with the pool named. pnblock re-exports
    /// rayon as [`pnblock::rayon`](crate::rayon), so you can build the pool
    /// without a rayon dependency of your own.
    ///
    /// Needs the `parallel` feature.
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[inline]
    pub fn parallel_in(mut self, pool: &'a rayon::ThreadPool) -> Self {
        self.threads = Some(core::panic::AssertUnwindSafe(Threads::Pool(pool)));
        self
    }

    /// Runs the encode, and returns its report.
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::encode`]. Nothing is written when an error is
    /// returned.
    pub fn encode(self) -> Result<Report, Error> {
        #[cfg(feature = "parallel")]
        if let Some(core::panic::AssertUnwindSafe(threads)) = self.threads {
            return self.encoder.run_on(threads, &self.pixels, self.blocks);
        }
        self.encoder.encode(self.pixels, self.blocks)
    }
}

// The encoder and the pixels as they print, and the length of the blocks
// rather than their bytes.
impl core::fmt::Debug for Job<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut job = f.debug_struct("Job");
        job.field("encoder", self.encoder)
            .field("pixels", &self.pixels)
            .field("blocks_len", &self.blocks.len());
        // Only where the encode is spread, so that turning the feature on,
        // which Cargo does for every crate in a build, changes nothing
        // printed.
        #[cfg(feature = "parallel")]
        if let Some(core::panic::AssertUnwindSafe(threads)) = &self.threads {
            job.field("parallel", threads);
        }
        job.finish()
    }
}
