//! Decoding any bytes as BC7 blocks never panics, gives the same pixels
//! by the fast decoder at every instruction set the machine has as by the
//! reference, and writes nothing outside the image; and every block's
//! fields pack back to its bytes and decode to its pixels. Given sizes
//! that need not agree, each decode refuses exactly where they do not,
//! writing nothing, and otherwise writes inside the image alone.
//!
//! The input's first two bytes choose the image: the first, its width
//! less 1 in bits 0-4 and what the stride has over a row in bits 5-7; the
//! second, BGRA rather than RGBA in bit 0, the rows cut from the last row
//! of blocks in bits 1-2, what the buffer has over the image in bits 3-5,
//! and sizes of the input's own in bit 6. The rest is the blocks, sixteen
//! bytes each, as many whole rows of them as there are. With sizes of its
//! own, the first byte is not read, and the sizes follow the second
//! (`tests/decode/sizes.rs`).

#![no_main]

mod held;
#[path = "../../tests/decode/sizes.rs"]
mod sizes;

use libfuzzer_sys::fuzz_target;
use pnblock::bc7::{Block, Mode};
use pnblock::{Decoder, Format, Level, PixelFormat, PixelsMut};
use sizes::Sizes;

/// The fast decoder as it makes itself, and held to each instruction set
/// level the machine has.
fn fast() -> Vec<Decoder> {
    let mut all = vec![Decoder::new()];
    all.extend(Level::available().filter_map(Decoder::at));
    all
}

fuzz_target!(|data: &[u8]| {
    held::hold(data);
    let [shape, cut, blocks @ ..] = data else {
        return;
    };
    let format = if cut & 1 == 1 {
        PixelFormat::Bgra8
    } else {
        PixelFormat::Rgba8
    };
    if cut & 64 != 0 {
        if let Some((sizes, blocks)) = Sizes::read(blocks, Format::Bc7) {
            sizes.check(Decoder::reference(), &fast(), Format::Bc7, format, blocks);
        }
        return;
    }
    let width = usize::from(shape & 31) + 1;
    let across = width.div_ceil(4);
    let down = blocks.len() / (16 * across);
    if down == 0 {
        return;
    }
    let blocks = &blocks[..16 * across * down];
    let height = 4 * down - usize::from((cut >> 1) & 3);
    let stride = 4 * width + usize::from(shape >> 5);
    let len = stride * (height - 1) + 4 * width + usize::from((cut >> 3) & 7);
    let decode = |decoder: Decoder| {
        let mut out = vec![0xD2u8; len];
        let (w, h) = (width as u32, height as u32);
        let pixels = PixelsMut::new(&mut out, w, h, stride, format);
        decoder
            .decode(Format::Bc7, blocks, pixels)
            .expect("sizes that agree");
        out
    };
    let expected = decode(Decoder::reference());
    for decoder in fast() {
        assert_eq!(decode(decoder), expected, "{decoder:?}");
    }

    // The image again from each block's fields, around bytes no decode
    // may touch.
    let mut by_fields = vec![0xD2u8; len];
    for (n, bytes) in blocks.as_chunks::<16>().0.iter().enumerate() {
        let texels = match Block::parse(bytes) {
            None => {
                assert_eq!(bytes[0], 0, "only a first byte of 0 is reserved");
                [[0; 4]; 16]
            }
            Some(block) => {
                assert_eq!(Mode::of(bytes[0]), Some(block.mode));
                assert_eq!(block.pack(), Ok(*bytes), "{block:?}");
                // A parsed block's anchors are in order already.
                let mut ordered = block;
                ordered.order_anchors();
                assert_eq!(ordered, block);
                block.decode()
            }
        };
        let (left, top) = (4 * (n % across), 4 * (n / across));
        for y in top..height.min(top + 4) {
            for x in left..width.min(left + 4) {
                let [r, g, b, a] = texels[4 * (y - top) + (x - left)];
                let pixel = match format {
                    PixelFormat::Bgra8 => [b, g, r, a],
                    _ => [r, g, b, a],
                };
                by_fields[y * stride + 4 * x..][..4].copy_from_slice(&pixel);
            }
        }
    }
    assert_eq!(by_fields, expected);
});
