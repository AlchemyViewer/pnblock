//! BC6H, the BPTC chapter's format of RGB half floats, unsigned and
//! signed: its tables, a block's fields, its decoders, and the ground its
//! encoder will stand on.
//!
//! BC6H is exact by its specification, in integer steps, so every
//! [`Profile`](crate::Profile) decodes it the same way.

#[cfg(feature = "encode")]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "for the encoder: only the tests use it yet")
)]
pub(crate) mod encode;
pub(crate) mod fast;
pub(crate) mod fields;
pub(crate) mod palette;
pub(crate) mod reference;
pub(crate) mod tables;

use crate::decode::Image;

/// Decodes `image`, of BC6H, at `level` or by the reference
/// ([`Image::decode_by`]).
pub(crate) fn image(level: Option<fearless_simd::Level>, image: &mut Image<'_>) {
    image.decode_by(level, fast::image, reference::image);
}
