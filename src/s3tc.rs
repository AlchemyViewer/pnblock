//! S3TC, the chapter's formats of RGB565 colour blocks: BC1, with alpha
//! and without, BC2 with four bits of alpha a pixel, and BC3 with an RGTC
//! channel of alpha.

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "for the encoders: only the tests use it yet")
)]
pub(crate) mod block;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "BC1's encoder in the making: only the tests use it yet"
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
    runs: crate::level::shuffles,
};
