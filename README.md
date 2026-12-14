# pnblock

BC7 texture blocks in Rust: the format's tables, one block's fields, an
exact decoder in safe SIMD, and an encoder. BC7 is BPTC in
OpenGL's name for it,
defined by [`ARB_texture_compression_bptc`] and the BPTC chapter of the
[Khronos Data Format Specification]; the crate is written from those two
and from nothing else.

Version 0.1.0 decodes BC7 and encodes it at five efforts. `Fastest` and
`Faster` estimate how each block is coded from a few closed forms of its
statistics and fit it once, in vector code, sixteen blocks at a time.
`Fast` and `Default` predict how each block is coded from its statistics
and fit it in closed form: the better of one or two choices, or the
best of four, in vector code, sixteen blocks or planes at a time.
`Reference` tries every way a block can be coded, each fitted as well
as scalar code can fit it, at milliseconds a block, and is what the
others are measured against. BC4 and BC5 are planned, and the crate is
not on crates.io until it encodes at speed.

```rust
use pnblock::block::{Block, Mode};
use pnblock::{Format, PixelFormat, PixelsMut};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A block of mode 6 whose two endpoints are one colour: seven bits
    // a channel over a P-bit, here 1.
    let mut block = Block::new(Mode::new(6).unwrap());
    block.endpoints[0] = [[100, 50, 25, 127]; 2];
    block.p_bits[0] = [1, 1];
    let bytes = block.pack()?;

    let mut pixels = [0u8; 4 * 4 * 4];
    let out = PixelsMut::new(&mut pixels, 4 * 4, PixelFormat::Rgba8);
    pnblock::decode(Format::Bc7, &bytes, 4, 4, out)?;
    assert_eq!(pixels[..4], [201, 101, 51, 255]);
    Ok(())
}
```

- `decode` and `Decoder` turn an image's blocks of a `Format` into
  pixels of a `PixelFormat` at any width and height, with a stride;
  blocks at the right and bottom edges are cut to the image. So far
  BC7's blocks decode, to RGBA8 or BGRA8, and BC6H's, to RGBA half or
  single floats; BC1 to BC5 are named and refused with `Error::Format`
  until their decoders join them. Decoding BC6H and BC7 is exact by the
  specification, and every instruction set gives the same bytes. `Decoder::reference` is the specification's decoder, a
  field at a time, which the fast one is held to.
- `Encoder` turns RGBA8, BGRA8 or RGB8 pixels (`Pixels`) into blocks, at
  any width and height; a block at an edge is fitted to the pixels the
  image has. A `Choice` says how a block is coded (its mode, and the
  mode's partition, or its rotation and index selection):
  `Encoder::encode` decides for itself and `Encoder::encode_as` is told.
  The `Report` holds the error of the blocks as they decode, the worst
  block and the count of blocks by mode. The `Metric` says how error
  counts: every channel alike, as data wants; by a weight a channel; or,
  for colour textures, perceptually, by weights each effort has tuned for
  its opaque blocks. The same pixels make the same
  bytes on every machine and at every instruction set; `Encoder::at`
  holds an encoder to one. `Encoder::encode_with` keeps the vector
  code's working memory in a `Scratch` from one encode to the next, for
  callers that encode small images or a band of rows at a time.
  `Settings::with_rdo` chooses each block again for its size after a
  general compressor, for blocks kept in a compressed cache: 4 to 14%
  smaller after Zstandard, each effort trading only as much error as its
  scores allowed. `Encoder::encode_below` encodes a band of rows below
  the row above it, so bands write the whole image's blocks. An opaque block decodes opaque (unless the
  metric gives alpha no weight), and a block of one colour decodes to it
  exactly.
- `block::Block` holds a block's fields, with `parse` and `pack` between
  them and the sixteen bytes.

Rust 1.89 or later is required. The `std` feature, on by default, finds
the machine's instruction sets; without it the crate is `no_std`.
`unstable-measure` exposes measurement hooks used by this repository's
own tools, outside semantic versioning. There is no `unsafe` code, no
thread is started and nothing is allocated.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

[`ARB_texture_compression_bptc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_bptc.txt
[Khronos Data Format Specification]: https://registry.khronos.org/DataFormat/
