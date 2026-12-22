//! RGTC's encoder of one channel: sixteen values and a weight for each in,
//! and a [`Channel`] out. It is the whole of BC4's encoder, it codes each
//! half of BC5's block, and it codes BC3's alpha.
//!
//! It takes a block's values and never an image, so reading one is left to
//! each format: [`values::Values`] is what they are read into. The error of
//! a block is exact, in whole numbers, against what the reference decoder
//! makes of it, so every machine finds the same block the best.
//!
//! [`exhaustive`] finds the best block there is, and [`fit`] a good one, for
//! sixteen blocks at once.

pub(crate) mod exhaustive;
pub(crate) mod fit;
pub(crate) mod values;

use super::block::Channel;

/// A block, and how far it decodes from the values it was fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fitted {
    pub(crate) block: Channel,
    /// The weighted squared error, on the scale of the values' source.
    pub(crate) error: u64,
}
