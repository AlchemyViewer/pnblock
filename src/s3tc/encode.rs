//! Encoding to BC1, and the colour of BC2 and BC3: sixteen pixels fitted
//! to a colour block.
//!
//! A fit takes a block's colours, which of them count and how much each
//! channel does ([`colors::Colors`]), and never an image. Its error is
//! exact, in whole numbers, against what the reference decoder makes of the
//! block by the exact profile.
//!
//! [`solid`] looks up the best block of one colour, [`exhaustive`] finds the
//! best there is of any, and [`fit`] a good one, for sixteen blocks at once.

pub(crate) mod colors;
pub(crate) mod exhaustive;
pub(crate) mod fit;
pub(crate) mod solid;

use super::block::Color;

/// A block, and how far it decodes from the colours it was fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fitted {
    pub(crate) block: Color,
    /// The weighted squared error of the pixels that count.
    pub(crate) error: u32,
}
