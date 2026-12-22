//! RGTC, the chapter's formats of one and two channels: BC4 and BC5,
//! unsigned and signed, and the channel BC3's alpha shares. Each channel
//! is a block of two 8-bit endpoints and sixteen 3-bit codes.

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "for the encoders: only the tests use it yet")
)]
pub(crate) mod block;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "no format has its encoder yet: only the tests use it"
    )
)]
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod palette;
pub(crate) mod reference;

use crate::decode::Profiled;

/// The family's decoders, which [`Profiled::image`] chooses between.
pub(crate) const DECODERS: Profiled = Profiled {
    fast: fast::image,
    reference: reference::image,
    runs: crate::level::vectors,
};
