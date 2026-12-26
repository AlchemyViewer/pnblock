//! An encode with options: the `Job` of BC1 to BC3's encoder, that of BC4 and
//! BC5's, and that of BC6H's. They are three types, and [`job`] defines each.

/// Defines `Job`, an encode with options by the `Encoder` of the module this is
/// called in. The docs given are its example.
macro_rules! job {
    ($(#[$example:meta])*) => {
        /// An encode with options, started by [`Encoder::job`].
        ///
        /// It encodes nothing until [`Job::encode`] runs it. With no options,
        /// it encodes just as [`Encoder::encode`] does.
        ///
        /// The options are `Job::parallel` and `Job::parallel_in`, which spread
        /// the encode over a rayon thread pool. They need the `parallel`
        /// feature, and without it a job has none.
        ///
        $(#[$example])*
        #[must_use = "a job encodes nothing until `encode` runs it"]
        pub struct Job<'a> {
            encoder: &'a Encoder,
            pixels: $crate::pixels::Pixels<'a>,
            blocks: &'a mut [u8],
            /// The threads the encode is spread over, where it is. A pool is
            /// safe to use after a panic unwinds past it: rayon's own calls
            /// assert as much.
            #[cfg(feature = "parallel")]
            threads: Option<core::panic::AssertUnwindSafe<$crate::encode::threads::Threads<'a>>>,
        }

        impl<'a> Job<'a> {
            /// The encode of `pixels` into `blocks` by `encoder`, with no
            /// options.
            #[inline]
            const fn new(
                encoder: &'a Encoder,
                pixels: $crate::pixels::Pixels<'a>,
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
            /// The pool is the one this thread is in, or rayon's global pool if
            /// it is in none.
            ///
            /// Your thread works on the image too, and the call returns once
            /// the work is done. The blocks and the report are the same as on
            /// one thread. A small image, and an encode on a pool of one
            /// thread, stay on your thread.
            ///
            /// Don't call this where the pool's threads are blocked waiting for
            /// your thread, on a lock or a condition variable: the encode waits
            /// for them to take up its jobs, so neither would go on.
            ///
            /// Of this and [`Job::parallel_in`], the one called last counts.
            ///
            /// Needs the `parallel` feature.
            #[cfg(feature = "parallel")]
            #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
            #[inline]
            pub fn parallel(mut self) -> Self {
                let threads = $crate::encode::threads::Threads::Current;
                self.threads = Some(core::panic::AssertUnwindSafe(threads));
                self
            }

            /// Spreads the encode over the threads of `pool`, whatever thread
            /// you call from.
            ///
            /// This is [`Job::parallel`] with the pool named. pnblock
            /// re-exports rayon as [`pnblock::rayon`](crate::rayon), so you can
            /// build the pool without a rayon dependency of your own.
            ///
            /// Needs the `parallel` feature.
            #[cfg(feature = "parallel")]
            #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
            #[inline]
            pub fn parallel_in(mut self, pool: &'a rayon::ThreadPool) -> Self {
                let threads = $crate::encode::threads::Threads::Pool(pool);
                self.threads = Some(core::panic::AssertUnwindSafe(threads));
                self
            }

            /// Runs the encode, and returns its report.
            ///
            /// # Errors
            ///
            /// Those of [`Encoder::encode`]. Nothing is written when an error
            /// is returned.
            pub fn encode(self) -> Result<Report, $crate::error::Error> {
                #[cfg(feature = "parallel")]
                if let Some(core::panic::AssertUnwindSafe(threads)) = self.threads {
                    return self.encoder.run_on(threads, None, &self.pixels, self.blocks);
                }
                self.encoder.encode(self.pixels, self.blocks)
            }
        }

        // The encoder and the pixels as they print, and the length of the
        // blocks rather than their bytes.
        impl core::fmt::Debug for Job<'_> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                let mut job = f.debug_struct("Job");
                job.field("encoder", self.encoder)
                    .field("pixels", &self.pixels)
                    .field("blocks_len", &self.blocks.len());
                // Only where the encode is spread, so that turning the feature
                // on, which Cargo does for every crate in a build, changes
                // nothing printed.
                #[cfg(feature = "parallel")]
                if let Some(core::panic::AssertUnwindSafe(threads)) = &self.threads {
                    job.field("parallel", threads);
                }
                job.finish()
            }
        }
    };
}

pub(crate) use job;
