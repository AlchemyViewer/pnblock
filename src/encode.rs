//! What the encoders of every format share: how much work one does
//! ([`Effort`]) and what it counts as error ([`Metric`]), the checks of an
//! image and its blocks ([`size`]), and an encode spread over a thread pool
//! ([`threads`]).
//!
//! What a format reads, how it fits a block and what it reports are its
//! own.

mod effort;
mod metric;
pub(crate) mod size;
#[cfg(feature = "parallel")]
pub(crate) mod threads;

pub use effort::Effort;
pub use metric::Metric;
