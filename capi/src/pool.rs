//! Pools of threads that BC7 encodes spread over.

use std::ptr;
#[cfg(feature = "parallel")]
use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::thread::{Builder, JoinHandle};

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
    /// The threads the pool started, which it waits for as it is dropped;
    /// none of those it shares.
    #[cfg(feature = "parallel")]
    started: Vec<JoinHandle<()>>,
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

/// Waits for the threads the pool started, so that none is still running
/// the library's code when a program unloads it.
#[cfg(feature = "parallel")]
impl Drop for pnblock_pool {
    fn drop(&mut self) {
        // rayon tells its threads to end once their pool is dropped, and
        // nothing else has the pool of threads started here.
        self.kept = None;
        for thread in self.started.drain(..) {
            // A thread that panicked has ended too.
            let _ = thread.join();
        }
    }
}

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
            started: Vec::new(),
        }
    }

    /// Another pool of the same threads, as pnj2k's would lend them. It is
    /// to be dropped before this one, which waits for its threads to end.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn lend(&self) -> Self {
        Self::shared(Arc::clone(self.kept.as_ref().expect("a pool's threads")))
    }

    /// Runs `work` on every thread of the pool, and does not wait for it.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn occupy(&self, work: impl Fn() + Send + Sync + 'static) {
        let kept = self.kept.as_ref().expect("a pool's threads");
        kept.spawn_broadcast(move |_| work());
    }

    /// A pool of `threads` threads, or of the caller's alone.
    #[cfg_attr(
        not(feature = "parallel"),
        expect(unused_variables, reason = "a pool keeps no threads")
    )]
    pub(crate) fn new(threads: usize) -> Self {
        #[cfg(feature = "parallel")]
        let mut started = Vec::new();
        #[cfg(feature = "parallel")]
        if threads > 1 {
            let built = ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("pnblock-pool-{i}"))
                // As rayon starts its threads, but keeping hold of them.
                .spawn_handler(|thread| {
                    let mut builder = Builder::new();
                    if let Some(name) = thread.name() {
                        builder = builder.name(name.to_owned());
                    }
                    started.push(builder.spawn(|| thread.run())?);
                    Ok(())
                })
                .build();
            if let Ok(pool) = built {
                return Self {
                    threads: pool.current_num_threads(),
                    kept: Some(Arc::new(pool)),
                    started,
                };
            }
        }
        // Where the system started some threads and not all, rayon has told
        // those to end.
        Self {
            threads: 1,
            #[cfg(feature = "parallel")]
            kept: None,
            #[cfg(feature = "parallel")]
            started,
        }
    }

    /// The most threads an encode on `pool` spreads over, the caller's
    /// among them: 1 where there is no pool.
    pub(crate) fn threads(pool: Option<&Self>) -> usize {
        pool.map_or(1, |pool| pool.threads)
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

    /// Runs `mine` on the caller's thread, and `work` on up to `others` of
    /// the threads of `pool` as they come free, and returns once all have
    /// run. A pool that keeps no threads runs `mine` alone, so `mine` must
    /// see to all there is to do.
    #[cfg_attr(
        not(feature = "parallel"),
        expect(unused_variables, reason = "a pool keeps no threads")
    )]
    pub(crate) fn share(
        pool: Option<&Self>,
        others: usize,
        mine: impl FnOnce(),
        work: impl Fn() + Sync,
    ) {
        #[cfg(feature = "parallel")]
        if let Some(kept) = pool.and_then(|pool| pool.kept.as_deref()) {
            return kept.in_place_scope(|scope| {
                for _ in 0..others {
                    scope.spawn(|_| work());
                }
                mine();
            });
        }
        mine();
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
/// The call waits for the pool's threads to end, a fraction of a
/// millisecond, so a program can unload the library straight after it. On
/// Windows, don't call it from a DLL's `DllMain`, or from what runs there,
/// such as the destructor of a DLL's global object: a thread can't end while
/// that runs, so the call can hang.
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::{pnblock_pool, pnblock_pool_free};

    /// A pool's threads carry its name, and a pool made from another keeps
    /// that one's threads.
    #[test]
    fn a_pools_threads_are_its_own_or_shared() {
        let pool = pnblock_pool::new(2);
        assert_eq!((pool.threads, pool.started.len()), (2, 2));
        let kept = pool.kept.as_ref().expect("a pool of two threads");
        let name = kept.install(|| thread::current().name().map(str::to_owned));
        assert!(name.is_some_and(|name| name.starts_with("pnblock-pool-")));
        let one = pnblock_pool::new(1);
        assert!(one.threads == 1 && one.kept.is_none() && one.started.is_empty());

        let shared = pnblock_pool::shared(Arc::clone(kept));
        assert_eq!((shared.threads, shared.started.len()), (2, 0));
        assert!(
            shared
                .kept
                .as_ref()
                .is_some_and(|its| Arc::ptr_eq(its, kept))
        );
    }

    /// A pool's threads have ended once it is freed, down to what each keeps
    /// for itself, so that nothing runs the library's code after.
    #[test]
    fn a_freed_pool_has_no_threads_left() {
        static ENDED: AtomicUsize = AtomicUsize::new(0);

        /// Counts the thread that drops it as it ends.
        struct Last;

        impl Drop for Last {
            fn drop(&mut self) {
                // Late enough that a call that doesn't wait returns first.
                thread::sleep(std::time::Duration::from_millis(20));
                ENDED.fetch_add(1, Ordering::Relaxed);
            }
        }

        thread_local!(static LAST: Last = const { Last });

        let pool = pnblock_pool::new(3);
        let kept = pool.kept.as_ref().expect("a pool of three threads");
        kept.broadcast(|_| LAST.with(|_| ()));
        assert_eq!(ENDED.load(Ordering::Relaxed), 0);
        // SAFETY: from `Box::into_raw`, as `pnblock_pool_new` makes one, and
        // freed once.
        unsafe { pnblock_pool_free(Box::into_raw(Box::new(pool))) };
        assert_eq!(ENDED.load(Ordering::Relaxed), 3);
    }
}
