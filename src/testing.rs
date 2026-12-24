//! What the unit tests share.

use std::hash::{BuildHasher, RandomState};
use std::sync::OnceLock;

#[cfg(feature = "unstable-rdo")]
use crate::bc7::Rdo;
#[cfg(feature = "encode")]
use crate::bc7::Settings;

/// `settings` with RDO's standard trade where the build has RDO
/// (`unstable-rdo`), and as they are where it hasn't, so that a test of
/// many settings runs in either build.
#[cfg(feature = "encode")]
pub(crate) const fn standard_rdo(settings: Settings) -> Settings {
    #[cfg(feature = "unstable-rdo")]
    return settings.with_rdo(Rdo::Standard);
    #[cfg(not(feature = "unstable-rdo"))]
    settings
}

/// The scalar fallback, which a target without SIMD runs, for the tests that
/// hold every level to the same results. None where the build leaves it out
/// with `--cfg pnblock_without_fallback` (Cargo.toml).
pub(crate) fn fallback() -> impl Iterator<Item = fearless_simd::Level> {
    #[cfg(not(pnblock_without_fallback))]
    return std::iter::once(fearless_simd::Level::fallback());
    #[cfg(pnblock_without_fallback)]
    std::iter::empty()
}

/// A seed for a test's random numbers, another every run, so that the runs
/// together try ever more of what a test claims of any input: `own`, which
/// tells a run's tests apart, and the run's.
///
/// Each test says the run's, which shows where it fails: the same in
/// `PNBLOCK_SEED` repeats it, and 0 gives each test `own` itself.
pub(crate) fn fresh(own: u64) -> u64 {
    static RUN: OnceLock<u64> = OnceLock::new();
    let run = *RUN.get_or_init(|| match std::env::var("PNBLOCK_SEED") {
        Ok(seed) => seed.parse().expect("PNBLOCK_SEED is a number"),
        Err(_) => RandomState::new().hash_one(own),
    });
    std::println!("PNBLOCK_SEED={run} repeats these random numbers");
    if run == 0 {
        return own;
    }
    mixed(own ^ mixed(run))
}

/// Every bit of `x` spread over all of them, as MurmurHash3 ends: a
/// generator that steps by a constant then makes unlike numbers from runs
/// that are near each other, and not the same ones a few steps on.
fn mixed(mut x: u64) -> u64 {
    x = (x ^ (x >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x = (x ^ (x >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}
