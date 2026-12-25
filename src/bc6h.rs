//! BC6H, the BPTC chapter's format of RGB half floats, unsigned and
//! signed: its tables, a block's fields, and its decoders.
//!
//! BC6H is exact by its specification, in integer steps, so every
//! [`Profile`](crate::Profile) decodes it the same way.

pub(crate) mod fast;
pub(crate) mod fields;
pub(crate) mod reference;
pub(crate) mod tables;

use crate::decode::Image;

/// Decodes `image`, of BC6H, at `level` or by the reference
/// ([`Image::decode_by`]).
pub(crate) fn image(level: Option<fearless_simd::Level>, image: &mut Image<'_>) {
    image.decode_by(level, fast::image, reference::image);
}
