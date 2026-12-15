# pnblock

Texture blocks in Rust: decoders for BC1 to BC7 in safe SIMD, exact or
as a GPU vendor's hardware decodes, and a BC7 encoder. The formats are
written from the S3TC, RGTC and BPTC chapters of the
[Khronos Data Format Specification] and from the OpenGL extensions that
define them ([`EXT_texture_compression_s3tc`],
[`ARB_texture_compression_rgtc`] and [`ARB_texture_compression_bptc`]),
and the vendor profiles from the values graphics processors decode.

Version 0.1.0 decodes BC1 (with alpha and without), BC2, BC3, BC4 and
BC5 (unsigned and signed), BC6H (unsigned and signed) and BC7. It
encodes BC7 at five efforts. `Fastest` and `Faster` estimate how each
block is coded from a few closed forms of its statistics and fit it
once, in vector code, sixteen blocks at a time. `Fast` and `Default`
predict how each block is coded from its statistics and fit it in closed
form: the better of one or two choices, or the best of four, in vector
code, sixteen blocks or planes at a time. `Reference` tries every way a
block can be coded, each fitted as well as scalar code can fit it, at
milliseconds a block, and is what the others are measured against.
Encoders for BC4 and BC5 are planned, and the crate is not on crates.io
until it encodes at speed.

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
  blocks at the right and bottom edges are cut to the image. A pair of
  formats that does not decode (the table below) is refused with
  `Error::Format`, and nothing is written. `Decoder::reference` is the
  specification's decoder, a field at a time, which the fast one is held
  to. `Decoder::with_profile` sets whose arithmetic BC1 to BC5 follow.
- `Encoder` turns RGBA8, BGRA8 or RGB8 pixels (`Pixels`) into BC7
  blocks, at any width and height; a block at an edge is fitted to the
  pixels the image has. A `Choice` says how a block is coded (its mode,
  and the mode's partition, or its rotation and index selection):
  `Encoder::encode` decides for itself and `Encoder::encode_as` is told.
  The `Report` holds the error of the blocks as they decode, the worst
  block and the count of blocks by mode. The `Metric` says how error
  counts: every channel alike, as data wants; by a weight a channel; or,
  for colour textures, perceptually, by weights each effort has tuned for
  its opaque blocks. The same pixels make the same bytes on every machine
  and at every instruction set; `Encoder::at` holds an encoder to one.
  `Encoder::encode_with` keeps the vector code's working memory in a
  `Scratch` from one encode to the next, for callers that encode small
  images or a band of rows at a time. `Settings::with_rdo` chooses each
  block again for its size after a general compressor, for blocks kept
  in a compressed cache: 4 to 14% smaller after Zstandard, each effort
  trading only as much error as its scores allowed.
  `Encoder::encode_below` encodes a band of rows below the row above it,
  so bands write the whole image's blocks. An opaque block decodes
  opaque (unless the metric gives alpha no weight), and a block of one
  colour decodes to it exactly. `Settings::with_exact_extremes` makes
  every alpha of 0 or 255 decode exactly, for alpha testing and
  premultiplied edges.
- `block::Block` holds a BC7 block's fields, with `parse` and `pack`
  between them and the sixteen bytes.

## Decoding

| `Format` | Bytes a block | Decodes to | `pixel_format()` |
|---|---|---|---|
| `Bc1Rgb`, `Bc1Rgba` | 8 | `Rgba8`, `Bgra8` | `Rgba8` |
| `Bc2`, `Bc3` | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
| `Bc4Unorm` | 8 | `R8`, `R16`, `R32f`; `Rgba8` and `Bgra8` as (R, 0, 0, 1) | `R16` |
| `Bc4Snorm` | 8 | `R8`, `R16`, `R32f` | `R16` |
| `Bc5Unorm` | 16 | `Rg8`, `Rg16`, `Rg32f`; `Rgba8` and `Bgra8` as (R, G, 0, 1) | `Rg16` |
| `Bc5Snorm` | 16 | `Rg8`, `Rg16`, `Rg32f` | `Rg16` |
| `Bc6hUfloat`, `Bc6hSfloat` | 16 | `Rgba16f`, `Rgba32f`, alpha 1.0 | `Rgba16f` |
| `Bc7` | 16 | `Rgba8`, `Bgra8` | `Rgba8` |

`Format::pixel_format` is the pixel format that keeps all a decode with
the default profile gives. The signed formats write 8 and 16 bits in
two's complement, from -127 to 127 or from -32,767 to 32,767. Values
wider than a byte are little-endian, and no alignment is asked of a
buffer.

A caller sizes its buffers by the sums a decode checks, so buffers sized
by them always pass. `Format::blocks_len` gives an image's blocks (a
block for every four pixels across and every four down, both rounded
up), `PixelFormat::row_bytes` the least stride, and `PixelFormat::len`
the pixels at a stride. Each is `None` where the size overflows a
`usize`. `Format::pixel_formats` lists what a format decodes to.

A format comes from the file that holds the blocks: `Format::from_vk_format`
reads KTX2's `vkFormat`, `Format::from_dxgi_format` DDS's `DXGI_FORMAT`,
and `Format::from_dds_four_cc` an older DDS file's FourCC, each with its
inverse. The first two also say whether the container calls the values
sRGB (`Transfer`), which a decode leaves to the caller.

```rust
use pnblock::{Format, PixelsMut};

fn main() -> Result<(), pnblock::Error> {
    // BC4 blocks of an image of 10 by 6 pixels: three blocks across, two
    // down. Endpoints 0 and 255 and every code 0, the first endpoint.
    let format = Format::Bc4Unorm;
    let (width, height) = (10, 6);
    let blocks = [0u8, 255, 0, 0, 0, 0, 0, 0].repeat(3 * 2);
    assert_eq!(format.blocks_len(width, height), Some(blocks.len()));

    let pixels = format.pixel_format(); // R16
    let stride = pixels.row_bytes(width).unwrap();
    let mut out = vec![1u8; pixels.len(width, height, stride).unwrap()];
    pnblock::decode(format, &blocks, width, height, PixelsMut::new(&mut out, stride, pixels))?;
    assert!(out.iter().all(|&byte| byte == 0));
    Ok(())
}
```

**Rounding.** BC6H and BC7 are exact by their specifications, so a block
has one right answer, and every decoder here gives it. BC1 to BC5's
specifications give real numbers, which decoders round as they choose.
The default profile, `Profile::Exact`, gives each value's exact one,
rounded once to the output:

- BC1 to BC3's endpoints widen to eight bits by repeating their top
  bits, as graphics processors do. The colours between are the exact
  thirds and midpoint of those endpoints, rounded to nearest, halves up:
  `(2a + b + 1) / 3` and `(a + b + 1) / 2`.
- BC2's alpha is its four bits times 17.
- BC3's alpha, BC4 and BC5 are exact sevenths and fifths of the way
  between their endpoints, rounded to nearest at the output's precision,
  or to the nearest float in `R32f` and `Rg32f`.
- A signed endpoint of -128 is read as -127, both being -1.0, before
  the endpoints are compared.

**Vendor profiles.** `Profile::Intel`, `Profile::Amd` and
`Profile::Nvidia` decode BC1 to BC5 as those vendors' graphics
processors do, each at its hardware's precision; BC6H and BC7 decode the
same under every profile.

| Profile | Checked on | Through |
|---|---|---|
| `Amd` | The Radeon graphics (RDNA 2) of a Ryzen 9 9950X3D, driver 32.0.21045.29003 (Vulkan driver 26.11.2) | Vulkan and Direct3D 12 |
| `Nvidia` | A GeForce RTX 4080 (Ada), driver 621.14 | Vulkan and Direct3D 12 |
| `Intel` | Unmeasured: written from a public description of Intel's hardware, with no Intel GPU at hand to check it | |

For `Amd` and `Nvidia`, the GPU decoded blocks of BC1 to BC5, unsigned
and signed, holding every pair of endpoints with every code; each texel
was read back as a float and was equal, bit for bit, to the profile's
decode. AMD's BC4 and BC5 values lie off the 16-bit grid, so `R32f` and
`Rg32f` keep them exactly, and a signed value between the endpoints
whose exact value is 0 can come out as ±1/8128, as the hardware gives
it.

**The same bytes.** Under each profile, the fast decoder gives the
reference decoder's bytes at every instruction set, with `std` and
without, on every platform.

## Features

Rust 1.89 or later is required. The `std` feature, on by default, finds
the machine's instruction sets; without it the crate is `no_std`.
`unstable-measure` exposes measurement hooks used by this repository's
own tools, outside semantic versioning. There is no `unsafe` code, no
thread is started and nothing is allocated.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

[`EXT_texture_compression_s3tc`]: https://registry.khronos.org/OpenGL/extensions/EXT/EXT_texture_compression_s3tc.txt
[`ARB_texture_compression_rgtc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_rgtc.txt
[`ARB_texture_compression_bptc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_bptc.txt
[Khronos Data Format Specification]: https://registry.khronos.org/DataFormat/
