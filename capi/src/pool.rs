//! Pools of threads that BC7 encodes spread over.

use std::ptr;
#[cfg(feature = "parallel")]
use std::sync::Arc;

use pnblock::bc7::Job;
#[cfg(feature = "parallel")]
use pnblock::rayon::{ThreadPool, ThreadPoolBuilder};

use crate::ffi::guard;

/// Threads that encodes spread over, made by `pnblock_pool_new`.
///
/// Any number of threads may encode on one pool at once, and share its
/// threads. It is freed once, on any thread, with `pnblock_pool_free`.
pub struct pnblock_pool {
    /// The most threads an encode on the pool spreads over, the caller's
    /// among them.
    threads: usize,
    /// The pool's threads; none where it has one, where the system would
    /// not start them, or where the library has no `parallel` feature.
    #[cfg(feature = "parallel")]
    kept: Option<Arc<ThreadPool>>,
}

// The pool by its size alone: rayon's own print of a pool is its whole
// state.
impl std::fmt::Debug for pnblock_pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("pnblock_pool")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

/// The fewest rows of pixels a thread of a pool copies at a time: a few
/// microseconds of work.
#[cfg(feature = "parallel")]
const ROWS: usize = 8;

impl pnblock_pool {
    /// A pool of the threads of `pool`, which whatever else uses it shares.
    ///
    /// Not part of the API: where pnj2k's C API is built into one library
    /// with this one, it lends its own pool's threads to encodes this way.
    #[cfg(feature = "parallel")]
    #[doc(hidden)]
    #[must_use]
    pub fn shared(pool: Arc<ThreadPool>) -> Self {
        Self {
            threads: pool.current_num_threads().max(1),
            kept: Some(pool),
        }
    }

    /// A pool of `threads` threads, or of the caller's alone.
    #[cfg_attr(
        not(feature = "parallel"),
        expect(unused_variables, reason = "a pool keeps no threads")
    )]
    fn new(threads: usize) -> Self {
        #[cfg(feature = "parallel")]
        if threads > 1 {
            let built = ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("pnblock-pool-{i}"))
                .build();
            if let Ok(pool) = built {
                return Self::shared(Arc::new(pool));
            }
        }
        Self {
            threads: 1,
            #[cfg(feature = "parallel")]
            kept: None,
        }
    }

    /// Whether an encode on `pool` spreads over more than one thread.
    pub(crate) fn spreads(pool: Option<&Self>) -> bool {
        pool.is_some_and(|pool| pool.threads > 1)
    }

    /// `job`, spread over the threads of `pool` where it keeps any.
    #[cfg_attr(
        not(feature = "parallel"),
        expect(unused_variables, reason = "a pool keeps no threads")
    )]
    pub(crate) fn spread<'a>(pool: Option<&'a Self>, job: Job<'a>) -> Job<'a> {
        #[cfg(feature = "parallel")]
        if let Some(kept) = pool.and_then(|pool| pool.kept.as_deref()) {
            return job.parallel_in(kept);
        }
        job
    }

    /// Calls `fill` with each row of `bytes`, `row` bytes long, and its
    /// number, on the threads of `pool` where it keeps any.
    #[cfg_attr(
        not(feature = "parallel"),
        expect(unused_variables, reason = "a pool keeps no threads")
    )]
    pub(crate) fn rows(
        pool: Option<&Self>,
        bytes: &mut [u8],
        row: usize,
        fill: impl Fn(usize, &mut [u8]) + Sync,
    ) {
        #[cfg(feature = "parallel")]
        if let Some(kept) = pool.and_then(|pool| pool.kept.as_deref()) {
            use pnblock::rayon::prelude::*;
            kept.install(|| {
                bytes
                    .par_chunks_exact_mut(row)
                    .enumerate()
                    .with_min_len(ROWS)
                    .for_each(|(k, to)| fill(k, to));
            });
            return;
        }
        for (k, to) in bytes.chunks_exact_mut(row).enumerate() {
            fill(k, to);
        }
    }
}

/// Makes a pool of `threads` threads for encodes to share: as many as the
/// machine runs at once for 0, and never more than that.
///
/// An encode whose `pnblock_bc7_encode_params.pool` names the pool spreads
/// over at most that many threads, the caller's among them: the caller's
/// thread starts on the image at once, and the pool's threads join as they
/// come free. The blocks and the report are the same as on one thread. Any
/// number of threads may encode on one pool at once.
///
/// A pool of one thread, a pool whose threads the system would not start,
/// and every pool of a library built without its `parallel` feature encode
/// on the caller's thread alone, and `pnblock_pool_threads` gives 1 for
/// them.
///
/// NULL only after an internal error. Free it with `pnblock_pool_free`.
#[unsafe(no_mangle)]
pub extern "C" fn pnblock_pool_new(threads: u32) -> *mut pnblock_pool {
    let mut made = ptr::null_mut();
    guard(|| {
        let most = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = match threads {
            0 => most,
            n => usize::try_from(n).map_or(most, |n| n.min(most)),
        };
        made = Box::into_raw(Box::new(pnblock_pool::new(threads)));
        Ok(())
    });
    made
}

/// The most threads an encode on `pool` spreads over, the caller's among
/// them: 1 where it encodes on the caller's thread alone, and 0 for NULL.
///
/// # Safety
///
/// `pool` is NULL, or a pool from `pnblock_pool_new` not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_pool_threads(pool: *const pnblock_pool) -> u32 {
    // SAFETY: as this function's contract.
    unsafe { pool.as_ref() }.map_or(0, |pool| u32::try_from(pool.threads).unwrap_or(u32::MAX))
}

/// Frees a pool, on any thread, once no encode given it is running. NULL is
/// ignored.
///
/// Its threads end on their own soon after.
///
/// # Safety
///
/// `pool` is NULL, or from `pnblock_pool_new`, used by no call and not used
/// again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pnblock_pool_free(pool: *mut pnblock_pool) {
    if !pool.is_null() {
        guard(|| {
            // SAFETY: as this function's contract: from `Box::into_raw`, and
            // freed once.
            drop(unsafe { Box::from_raw(pool) });
            Ok(())
        });
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use pnblock::rayon::ThreadPoolBuilder;

    use super::pnblock_pool;

    /// A pool's threads carry its name, and a pool made from another keeps
    /// that one's threads.
    #[test]
    fn a_pools_threads_are_its_own_or_shared() {
        let pool = pnblock_pool::new(2);
        assert_eq!(pool.threads, 2);
        let kept = pool.kept.as_ref().expect("a pool of two threads");
        let name = kept.install(|| thread::current().name().map(str::to_owned));
        assert!(name.is_some_and(|name| name.starts_with("pnblock-pool-")));
        let one = pnblock_pool::new(1);
        assert!(one.threads == 1 && one.kept.is_none());

        let threads = ThreadPoolBuilder::new().num_threads(3).build();
        let threads = Arc::new(threads.expect("three threads"));
        let shared = pnblock_pool::shared(Arc::clone(&threads));
        assert_eq!(shared.threads, 3);
        assert!(shared.kept.is_some_and(|kept| Arc::ptr_eq(&kept, &threads)));
    }
}
