//! The reference decoder: the specification's, a block and a field at a
//! time, with no vector code. It is what the fast decoder is held to, and
//! what a target without SIMD runs.
//!
//! A block is decoded by [`Block::decode`], which follows the BPTC
//! chapter of the Khronos Data Format Specification (endpoint bits and
//! P-bits as its section on BC7 describes, its equation 2 for the
//! interpolation, its table 133 for the rotation). A block whose first
//! byte is 0 is reserved, and decodes to zeros in every channel as that
//! chapter says hardware should; it allows an alpha of 255 there too, and
//! this decoder gives 0. [`Profile::Apple`](crate::Profile::Apple) has the
//! 255, which [`image`](super::image) puts in after either decoder.

use crate::bc7::block::Block;
use crate::decode::walk;
use crate::pixels::PixelFormat;

/// The sixteen pixels of the block `bytes` as RGBA, in rows from the top
/// left.
pub(crate) fn texels(bytes: &[u8; 16]) -> [[u8; 4]; 16] {
    Block::parse(bytes).map_or([[0; 4]; 16], |block| block.decode())
}

/// Decodes `blocks`, rows of them from the top, into the `width` by
/// `height` pixels of `out`, whose rows are `stride` bytes apart. The
/// caller has checked the sizes.
pub(crate) fn image(
    blocks: &[[u8; 16]],
    width: usize,
    height: usize,
    out: &mut [u8],
    stride: usize,
    format: PixelFormat,
) {
    let bgra = format == PixelFormat::Bgra8;
    walk::reference(blocks, width, height, out, stride, |bytes| {
        texels(bytes).map(|[r, g, b, a]| if bgra { [b, g, r, a] } else { [r, g, b, a] })
    });
}
