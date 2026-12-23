//! What the encoders of the colour formats share: those that read whole
//! pixels of RGBA8, BGRA8 or RGB8.
//!
//! [`source`] and [`texels`] cut a block out of an image, and [`weigh`]
//! says how its error counts. Once an image is encoded, [`check`] counts
//! the blocks that decode further than a threshold from the pixels, and
//! [`escalate`] encodes those again with another effort. Both know a
//! format's blocks only by how they decode ([`check::Decode`]), and its
//! encoder by one call ([`escalate::Again`]).

pub(crate) mod check;
mod counts;
pub(crate) mod escalate;
pub(crate) mod source;
pub(crate) mod texels;
pub(crate) mod weigh;

pub use counts::AlphaCounts;
pub(crate) use counts::sum;
