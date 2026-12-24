//! The threads that the checks of an encode spread over a pool use.

use std::sync::OnceLock;

use pnblock::rayon::{ThreadPool, ThreadPoolBuilder};

/// A pool of three threads, kept from input to input. An encode on it has
/// three workers, the caller's thread among them.
pub(crate) fn pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = ThreadPoolBuilder::new().num_threads(3);
        pool.build().expect("a pool of three threads")
    })
}
