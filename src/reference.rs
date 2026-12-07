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
//! this decoder gives 0.

use crate::block::Block;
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
    let across = width.div_ceil(4);
    for (n, bytes) in blocks.iter().enumerate() {
        let (left, top) = (4 * (n % across), 4 * (n / across));
        let texels = texels(bytes);
        // The pixels of an edge block that lie outside the image are not
        // written.
        for y in top..height.min(top + 4) {
            for x in left..width.min(left + 4) {
                let [r, g, b, a] = texels[4 * (y - top) + (x - left)];
                let at = y * stride + 4 * x;
                out[at..at + 4].copy_from_slice(&match format {
                    PixelFormat::Rgba8 => [r, g, b, a],
                    PixelFormat::Bgra8 => [b, g, r, a],
                });
            }
        }
    }
}
