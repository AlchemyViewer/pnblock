# pnblock

[![crates.io](https://img.shields.io/crates/v/pnblock.svg)](https://crates.io/crates/pnblock)
[![docs.rs](https://docs.rs/pnblock/badge.svg)](https://docs.rs/pnblock)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-blue.svg)](#platforms-and-features)
[![MIT or Apache-2.0](https://img.shields.io/badge/licence-MIT%20or%20Apache--2.0-blue.svg)](#licence)

Fast, exact GPU texture blocks in safe Rust: decoders for every BC format,
BC1 to BC7, and an encoder for BC7.

BC formats (also called DXT, S3TC, RGTC and BPTC) are how desktop GPUs
keep textures compressed in memory, in blocks of four by four pixels. A
program meets them when it loads DDS or KTX2 files, streams textures for
a game or a viewer, or packs its own assets. pnblock turns those blocks
into pixels and pixels into BC7 blocks, in vector code on every modern
CPU, with the same bytes out on every machine.

## At a glance

- **Every BC format decodes:** BC1 (with alpha and without), BC2, BC3,
  BC4 and BC5 (unsigned and signed), BC6H (unsigned and signed) and BC7,
  to RGBA8, BGRA8, 8-bit, 16-bit or float pixels, at any width, height
  and stride.
- **Exact by default, or as a GPU decodes:** BC6H and BC7 have one right
  answer and every decoder gives it. BC1 to BC5 leave rounding open, so a
  `Profile` chooses: the exact value (the default), or what AMD's,
  Intel's and NVIDIA's GPUs give, bit for bit.
- **A BC7 encoder at five efforts,** from 53 ns a block for textures as
  they stream in to an exhaustive search that says what the format can
  do.
- **The same bytes everywhere:** every decoder and every effort writes the
  same output at every instruction set (AVX-512, AVX2, SSE4.2, NEON,
  WebAssembly SIMD and plain scalar code) and on every platform.
- **Safe and small:** no `unsafe` code, no allocation, no threads of its
  own, and `no_std` without its `std` feature.
- **Made for streaming and caches:** count the blocks that came out too
  far from their pixels and encode them again with a slower effort, keep
  alpha 0 and 255 exact for cutouts, make blocks smaller after Zstandard
  for a disk cache, and encode a band of rows at a time.

## Getting started

Add pnblock to `Cargo.toml`:

```toml
[dependencies]
pnblock = "0.1"
```

### Decode

`pnblock::decode` takes a `Format`, the blocks, and somewhere to put the
pixels: a `PixelsMut`, which holds the image's width and height, the
stride of its rows and their `PixelFormat`. The helpers on `Format` and
`PixelFormat` size the buffers, so buffers sized by them always pass.

```rust
use pnblock::{Format, PixelFormat, PixelsMut};

fn main() -> Result<(), pnblock::Error> {
    // BC4 blocks of an image of 10 by 6 pixels: three blocks across and
    // two down. Endpoints 0 and 255, and every code 0, the first endpoint.
    let format = Format::Bc4Unorm;
    let (width, height) = (10, 6);
    let blocks = [0u8, 255, 0, 0, 0, 0, 0, 0].repeat(3 * 2);
    assert_eq!(format.blocks_len(width, height), Some(blocks.len()));

    // To one byte a pixel, the rows packed.
    let pixels = PixelFormat::R8;
    let stride = pixels.row_bytes(width).unwrap();
    let mut out = vec![1u8; pixels.len(width, height, stride).unwrap()];
    let to = PixelsMut::new(&mut out, width, height, stride, pixels);
    pnblock::decode(format, &blocks, to)?;
    assert!(out.iter().all(|&byte| byte == 0));
    Ok(())
}
```

`pnblock::decode` decodes with the default `Decoder`. Make one to choose
the instruction set (`Decoder::at`) or the `Profile`
(`Decoder::with_profile`), or to decode by the specification's own steps,
a field at a time (`Decoder::reference`), which the fast decoder is
tested against.

### Encode

BC7's encoder and its types live in `pnblock::bc7`. An `Encoder` turns
RGBA8, BGRA8 or RGB8 pixels (`Pixels`) into BC7 blocks, sixteen bytes
for every four by four pixels, as its `Settings` say. Its `Report` says
how far the blocks decode from the pixels.

```rust
use pnblock::bc7::{Encoder, Settings};
use pnblock::{Effort, Format, PixelFormat, Pixels, PixelsMut};

fn main() -> Result<(), pnblock::Error> {
    // A gradient of 10 by 6 pixels, RGBA8, the rows packed.
    let (width, height) = (10, 6);
    let rgba: Vec<u8> = (0..width * height)
        .flat_map(|i| [(4 * i) as u8, 128, (255 - 4 * i) as u8, 255])
        .collect();
    let pixels = Pixels::rgba8(&rgba, width, height, 4 * width as usize);

    let mut blocks = vec![0u8; Format::Bc7.blocks_len(width, height).unwrap()];
    let encoder = Encoder::new(Settings::new(Effort::Fast));
    let report = encoder.encode(pixels, &mut blocks)?;
    assert_eq!(report.blocks(), 3 * 2);

    // And back, to check or to show.
    let mut decoded = vec![0u8; rgba.len()];
    let stride = 4 * width as usize;
    let out = PixelsMut::new(&mut decoded, width, height, stride, PixelFormat::Rgba8);
    pnblock::decode(Format::Bc7, &blocks, out)?;
    Ok(())
}
```

The [crate documentation](https://docs.rs/pnblock) has more examples,
and a guide for viewers and games: which effort to choose, how to make
blocks smaller for a disk cache, and what to do with alpha-tested
textures.

## Choosing an effort

| `Effort` | ns a block, AVX2 | ns a block, AVX-512 | RGB PSNR, median | For |
|---|---|---|---|---|
| `Fastest` | 82 | 53 | 50.3 dB | textures as they stream in |
| `Faster` | 123 | 84 | 50.8 dB | encoding again when there is time to spare |
| `Fast` | 156 | 100 | 51.3 dB | blocks written once and loaded many times |
| `Default` | 499 | 274 | 52.1 dB | a build step, where an asset is encoded once for everyone |
| `Reference` | milliseconds | | | measuring the others |

The figures are from one thread of a Zen 5 desktop, on 44 textures from a
virtual world's asset cache; the scores are the medians over the 26 of
them without alpha.

`Fastest` and `Faster` estimate how each block is coded from a few closed
forms of its statistics. `Fast` and `Default` predict it from them and fit
the best one or few in closed form. All four run in vector code, sixteen
blocks or planes at a time. `Reference` tries every way a block can be
coded, each fitted as well as scalar code can, and is what the others are
measured against.

What an encode counts as error is its `Metric`: every channel alike, for
data such as normal maps (`Metric::Uniform`, the default); a weight a
channel (`Metric::Weights`); or colour as it is seen, for colour textures
(`Metric::Perceptual`). `Settings` adds the rest:

- `with_threshold` counts the blocks that decode further than a threshold
  from their pixels, and `with_escalation` encodes those again with a
  slower effort.
- `with_exact_extremes` makes every alpha of 0 or 255 decode exactly, for
  alpha testing and premultiplied edges.
- `with_rdo` chooses each block again for its size after a general
  compressor, for blocks kept in a compressed cache: 4 to 14% smaller
  after Zstandard.

`Encoder::encode_as` encodes each block as a `bc7::Choice` says, and
`Encoder::encode_below` encodes a band of rows below the one above it,
so that bands write the whole image's blocks. `Encoder::encode_with`
keeps the encoder's working memory in a `Scratch` between calls
(`Scratch::boxed` makes one on the heap), where an encode otherwise sets
it up on the stack: in an optimised x86-64 build an encode then takes
about 90 KB of stack at most, against up to 240 KB without.

A block whose pixels are all opaque decodes opaque, unless the metric
gives alpha no weight, and a block of one colour decodes to that colour
exactly, with the pass for size or without.

## Decoding in detail

| `Format` | Bytes a block | Decodes to | `full_pixel_format()` |
|---|---|---|---|
| `Bc1Rgb`, `Bc1Rgba` | 8 | `Rgba8`, `Bgra8` | `Rgba8` |
| `Bc2`, `Bc3` | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
| `Bc4Unorm` | 8 | `R8`, `R16`, `R32f`; `Rgba8` and `Bgra8` as (R, 0, 0, 1) | `R16` |
| `Bc4Snorm` | 8 | `R8`, `R16`, `R32f` | `R16` |
| `Bc5Unorm` | 16 | `Rg8`, `Rg16`, `Rg32f`; `Rgba8` and `Bgra8` as (R, G, 0, 1) | `Rg16` |
| `Bc5Snorm` | 16 | `Rg8`, `Rg16`, `Rg32f` | `Rg16` |
| `Bc6hUfloat`, `Bc6hSfloat` | 16 | `Rgba16f`, `Rgba32f`, alpha 1.0 | `Rgba16f` |
| `Bc7` | 16 | `Rgba8`, `Bgra8` | `Rgba8` |

`Format::full_pixel_format` is the pixel format that keeps everything a
decode with the default profile gives. The signed formats write 8 and 16
bits in two's complement, from -127 to 127 or from -32,767 to 32,767.
Values wider than a byte are little-endian, and no alignment is asked of
a buffer. A pair of formats that does not decode is refused with
`Error::Format`, and nothing is written; blocks at the right and bottom
edges are cut to the image.

Blocks carry no mark of their format, so it comes from the file that
holds them: `Format::from_vk_format` reads KTX2's `vkFormat`,
`Format::from_dxgi_format` DDS's `DXGI_FORMAT`, and
`Format::from_dds_four_cc` an older DDS file's FourCC, each with its
inverse. The first two also say whether the file calls the values sRGB
(`Transfer`), which a decode leaves to the caller.

**Rounding.** BC1 to BC5's specifications give real numbers, which
decoders round as they choose. The default profile, `Profile::Exact`,
gives each value's exact one, rounded once to the output:

- BC1 to BC3's endpoints widen to eight bits by repeating their top
  bits, as GPUs do. The colours between are the exact thirds and midpoint
  of those endpoints, rounded to nearest, halves up: `(2a + b + 1) / 3`
  and `(a + b + 1) / 2`.
- BC2's alpha is its four bits times 17.
- BC3's alpha, BC4 and BC5 are exact sevenths and fifths of the way
  between their endpoints, rounded to nearest at the output's precision,
  or to the nearest float in `R32f` and `Rg32f`.
- A signed endpoint of -128 is read as -127, both being -1.0, before the
  endpoints are compared.

**Vendor profiles.** `Profile::Intel`, `Profile::Amd` and
`Profile::Nvidia` decode BC1 to BC5 as those vendors' GPUs do, each at its
hardware's precision; BC6H and BC7 decode the same under every profile.

| Profile | Checked on | Through |
|---|---|---|
| `Amd` | The Radeon graphics (RDNA 2) of a Ryzen 9 9950X3D, driver 32.0.21045.29003 (Vulkan driver 26.11.2) | Vulkan and Direct3D 12 |
| `Nvidia` | A GeForce RTX 4080 (Ada), driver 621.14 | Vulkan and Direct3D 12 |
| `Intel` | The Intel Graphics of an Alder Lake-N (ADL-N) and the Intel UHD Graphics of a Comet Lake (CML GT2), Mesa 25.0.7 on Linux | Vulkan |

For each profile, the GPU decoded blocks of BC1 to BC5, unsigned
and signed, holding every pair of endpoints with every code; each texel
was read back as a float and was equal, bit for bit, to the profile's
decode. AMD's BC4 and BC5 values lie off the 16-bit grid, so `R32f` and
`Rg32f` keep them exactly, and a signed value between the endpoints whose
exact value is 0 can come out as ±1/8128, as the hardware gives it. The
repository's [`gpu-check`](gpu-check/README.md) tool runs the same check
on any GPU, and says how to send in one not yet measured.

### BC7 blocks by hand

`bc7::Block` holds a BC7 block's fields, with `parse` and `pack`
between them and its sixteen bytes:

```rust
use pnblock::bc7::{Block, Mode};
use pnblock::{Format, PixelFormat, PixelsMut};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A block of mode 6 whose two endpoints are one colour: seven bits
    // a channel over a P-bit, here 1.
    let mut block = Block::new(Mode::new(6).unwrap());
    block.endpoints[0] = [[100, 50, 25, 127]; 2];
    block.p_bits[0] = [1, 1];
    let bytes = block.pack()?;

    let mut pixels = [0u8; 4 * 4 * 4];
    let out = PixelsMut::new(&mut pixels, 4, 4, 4 * 4, PixelFormat::Rgba8);
    pnblock::decode(Format::Bc7, &bytes, out)?;
    assert_eq!(pixels[..4], [201, 101, 51, 255]);
    Ok(())
}
```

## Platforms and features

pnblock needs Rust 1.89 or later and a little-endian target. It runs
vector code on x86 (AVX-512, AVX2 and SSE4.2), AArch64 (NEON) and
WebAssembly (128-bit SIMD), and scalar code elsewhere, and gives the same
bytes on all of them.

- `std`, on by default, finds the machine's instruction sets at run time.
  Without it the crate is `no_std` and uses what the build's target has,
  so build for the instruction set that is wanted.
- `unstable-measure` exposes hooks into the encoder used by this
  repository's own tools, outside semantic versioning.

## Status

This is the first release, 0.1.0. Encoders for BC4 and BC5 come next.
[CHANGELOG.md](CHANGELOG.md) lists what each release brings.

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md)
says how to run the checks, the fuzz targets and the GPU check.

The formats are written from the S3TC, RGTC and BPTC chapters of the
[Khronos Data Format Specification] and from the OpenGL extensions that
define them ([`EXT_texture_compression_s3tc`],
[`ARB_texture_compression_rgtc`] and [`ARB_texture_compression_bptc`]).

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

[`EXT_texture_compression_s3tc`]: https://registry.khronos.org/OpenGL/extensions/EXT/EXT_texture_compression_s3tc.txt
[`ARB_texture_compression_rgtc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_rgtc.txt
[`ARB_texture_compression_bptc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_bptc.txt
[Khronos Data Format Specification]: https://registry.khronos.org/DataFormat/
