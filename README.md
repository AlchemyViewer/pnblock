# pnblock

[![crates.io](https://img.shields.io/crates/v/pnblock.svg)](https://crates.io/crates/pnblock)
[![docs.rs](https://docs.rs/pnblock/badge.svg)](https://docs.rs/pnblock)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-blue.svg)](#platform-support)
[![MIT or Apache-2.0](https://img.shields.io/badge/licence-MIT%20or%20Apache--2.0-blue.svg)](#licence)

**Fast, exact BC texture decoding and encoding, in safe Rust.**

pnblock decodes and encodes every BC texture format, BC1 through BC7. It's
made for software that loads, streams or caches GPU textures, such as
viewers, game engines, asset pipelines and texture tools. It runs SIMD
code on every modern CPU, and gives the same bytes on every machine.

> **New to BC formats?** BC1 to BC7 (also known as DXT, S3TC, RGTC and
> BPTC) are the compressed texture formats that desktop GPUs read
> directly. Each one stores a 4×4 tile of pixels in 8 or 16 bytes. You'll
> find them in DDS and KTX2 files and in most game and engine asset
> caches.

## Highlights

- **Every BC format.** BC1 (with or without alpha), BC2, BC3, BC4 and BC5
  (unsigned and signed), BC6H (unsigned and signed) and BC7. Decode to
  8-bit, 16-bit or floating-point pixels at any size and row stride.
- **Exact by default, or matched to a GPU.** BC6H and BC7 have a single
  correct answer, and pnblock gives it. BC1 to BC5 leave the rounding to
  each decoder, so you choose: exact values (the default), or bit-for-bit
  what AMD, Apple, Intel or NVIDIA hardware produces.
- **Encoders for colour, HDR light, normal maps and masks.** BC7 for colour,
  BC1 for colour at half the size, BC6H for skies, lightmaps and other HDR
  images, BC5 for normal maps, and BC4 for roughness, occlusion and masks, all
  with one call. BC2 and BC3 are there for programs that need them. Each has
  five efforts, from quick ones for textures as they stream in up to an
  exhaustive reference search.
- **The same output everywhere.** Every decoder and every effort
  writes identical bytes whether it runs on AVX-512, AVX2, SSE4.2, NEON,
  WebAssembly SIMD or plain scalar code. An encode does so with the same
  version of pnblock and the same settings; a later release may write
  different, better blocks.
- **Safe and lightweight.** No `unsafe` code, no threads of its own, and
  `no_std` support. It allocates only where you ask: for a new buffer of
  blocks, a boxed `Scratch` or a thread pool.
- **Built for streaming and caching.** Spot blocks that came out too lossy
  and re-encode only those, keep alpha 0 and 255 exact for cutouts,
  shrink blocks for a compressed disk cache, encode large images a band
  of rows at a time, and spread one encode over a thread pool you
  supply.

## Getting started

Add pnblock to your `Cargo.toml`:

```toml
[dependencies]
pnblock = "0.1"
```

### Decoding

Call `pnblock::decode` with the block `Format`, the compressed blocks, and
a `PixelsMut` describing where the pixels should go: the image's width
and height, its row stride, and its `PixelFormat`. Helper methods on
`Format` and `PixelFormat` work out buffer sizes for you, and buffers sized
with them are always accepted.

```rust
use pnblock::{Format, PixelFormat, PixelsMut};

fn main() -> Result<(), pnblock::Error> {
    // A 10×6 image in BC4 takes 3 blocks across and 2 down. Here every
    // block has endpoints 0 and 255, and every pixel picks the first.
    let format = Format::Bc4Unorm;
    let (width, height) = (10, 6);
    let blocks = [0u8, 255, 0, 0, 0, 0, 0, 0].repeat(3 * 2);
    assert_eq!(format.blocks_len(width, height), Some(blocks.len()));

    // Decode to one byte per pixel, with the rows tightly packed.
    let pixels = PixelFormat::R8;
    let stride = pixels.row_bytes(width).unwrap();
    let mut out = vec![1u8; pixels.len(width, height, stride).unwrap()];
    let target = PixelsMut::new(&mut out, width, height, stride, pixels);
    pnblock::decode(format, &blocks, target)?;
    assert!(out.iter().all(|&byte| byte == 0));
    Ok(())
}
```

`pnblock::decode` uses the default `Decoder`. Create a `Decoder` yourself
to choose the instruction set (`Decoder::at`) or the rounding `Profile`
(`Decoder::with_profile`), or to use the reference decoder
(`Decoder::reference`). The reference decoder follows the specification
one field at a time, and the fast decoder is tested against it.

### Encoding

Call `pnblock::encode_to_vec` with the `Format` you want, an `Effort`, and
the image's `Pixels`:

```rust
use pnblock::{Effort, Error, Format, PixelFormat, Pixels, Transfer};

/// What a texture is for.
enum Role {
    Color,
    NormalMap,
    Roughness,
}

/// A texture ready to upload.
struct Compressed {
    dxgi_format: u32,
    blocks: Vec<u8>,
}

/// Compresses an RGBA8 image, as an image loader gives it. A roughness map
/// is grey, so its red channel is all of it.
fn compress(rgba: &[u8], width: u32, height: u32, role: Role) -> Result<Compressed, Error> {
    let (format, transfer) = match role {
        Role::Color => (Format::Bc7, Transfer::Srgb),
        Role::NormalMap => (Format::Bc5Unorm, Transfer::Linear),
        Role::Roughness => (Format::Bc4Unorm, Transfer::Linear),
    };
    let pixels = Pixels::packed(rgba, width, height, PixelFormat::Rgba8);
    Ok(Compressed {
        dxgi_format: format.to_dxgi_format(transfer).unwrap(),
        blocks: pnblock::encode_to_vec(format, Effort::Default, pixels)?,
    })
}

fn main() -> Result<(), Error> {
    // A flat normal map of 8×8 pixels: 2×2 blocks, of 16 bytes each.
    let rgba = [128u8, 128, 255, 255].repeat(8 * 8);
    let normals = compress(&rgba, 8, 8, Role::NormalMap)?;
    assert_eq!(normals.blocks.len(), 2 * 2 * 16);
    assert_eq!(normals.dxgi_format, 83); // DXGI_FORMAT_BC5_UNORM
    Ok(())
}
```

`pnblock::encode` is the same into a buffer you already have, such as
mapped GPU memory.

| `Format` | Good for | Encodes from |
|---|---|---|
| `Bc1Rgb` | Opaque colour, at half the size of BC7 | `Rgba8`, `Bgra8`, `Rgb8` |
| `Bc1Rgba` | Cut-outs, whose pixels are opaque or transparent | `Rgba8`, `Bgra8`, `Rgb8` |
| `Bc2` | Colour with 16 steps of alpha, for programs that need it | `Rgba8`, `Bgra8`, `Rgb8` |
| `Bc3` | Colour with smooth alpha, where BC7 can't be used | `Rgba8`, `Bgra8`, `Rgb8` |
| `Bc4Unorm` | Roughness, metalness, occlusion, masks, heights | `R8`, `R16`; the red of `Rgba8`, `Bgra8` or `Rgb8` |
| `Bc4Snorm` | Heights and offsets from -1 to 1 | `R8`, `R16`, signed |
| `Bc5Unorm` | Normal maps: X and Y, with Z worked out in the shader | `Rg8`, `Rg16`; the red and green of `Rgba8`, `Bgra8` or `Rgb8` |
| `Bc5Snorm` | Normal maps stored from -1 to 1 | `Rg8`, `Rg16`, signed |
| `Bc6hUfloat` | HDR colour: skies, reflections, lightmaps, emissive colour | `Rgba16f`, `Rgba32f` |
| `Bc6hSfloat` | HDR values that go below 0 | `Rgba16f`, `Rgba32f` |
| `Bc7` | Colour, with or without alpha | `Rgba8`, `Bgra8`, `Rgb8` |

`Pixels::packed` takes rows with nothing between them, and checks that the
buffer is exactly the image's size. `Pixels::new` takes rows a stride
apart. If the buffer has the image's last row first, as OpenGL does, call
`.flipped()` on either. `PixelsMut` has it too, for a decode.
`Format::encodes_from` tells you whether a format is encoded from a pixel
format.

Each format also has an encoder of its own, with settings and a report of
how closely the blocks match: [`pnblock::s3tc`](#bc1-bc2-and-bc3) for BC1,
BC2 and BC3, [`pnblock::rgtc`](#bc4-and-bc5) for BC4 and BC5,
[`pnblock::bc6h`](#bc6h) for BC6H, and [`pnblock::bc7`](#encoder-settings) for
BC7.

The [API documentation](https://docs.rs/pnblock) has more examples. It
also includes a guide for viewers and games, which covers choosing an
effort, making blocks smaller for a disk cache, and handling
alpha-tested textures.

### From C, C++ and JavaScript

- **C and C++:** `pnblock-capi` builds a static and a shared library with a
  C header. [Its guide][capi] covers linking, decoding and encoding.
- **JavaScript:** `pnblock-wasm` is an npm package for browsers and Node,
  compiled to WebAssembly, with TypeScript types. You build it from this
  repository, as [its README][wasm] shows.

Both decode and encode every format here, to the same bytes as the Rust
crate.

### Debug builds

In a debug build, the encoder is much slower than in an optimised one,
and needs more stack: its SIMD kernels aren't inlined, and every block
they make is checked against the same block fitted one at a time. To
build pnblock optimised in your debug builds, add this to your
`Cargo.toml`:

```toml
[profile.dev.package.pnblock]
opt-level = 3
debug-assertions = false
```

## Choosing an effort

Every encoder takes the same five efforts. For BC7:

| `Effort` | Per block, AVX2 | Per block, AVX-512 | 1024×1024 texture, AVX2 | Median RGB PSNR | Good for |
|---|---|---|---|---|---|
| `Fastest` | 76 ns | 53 ns | 5.0 ms | 50.6 dB | Textures as they stream in |
| `Faster` | 117 ns | 82 ns | 7.7 ms | 51.0 dB | Re-encoding when there's time to spare |
| `Fast` | 166 ns | 107 ns | 10.9 ms | 51.4 dB | Blocks written once and loaded many times |
| `Default` | 467 ns | 272 ns | 30.6 ms | 52.1 dB | Build steps, where an asset is encoded once for everyone |
| `Reference` | milliseconds | | | | Measuring the others |

Each effort ran with its default settings (`Settings::new(effort)`).
Timings are for one thread of a Ryzen 9 9950X3D (Zen 5) on Windows 11,
over 44 textures from a virtual world's asset cache. The 1024×1024 column
is the time per block times 65,536 blocks. PSNR is the median over the
26 of those textures without alpha.

The build was this repository's release profile: one codegen unit and
thin LTO, made by Rust 1.100. Cargo doesn't apply a dependency's profile
to your build, so your own release profile decides how pnblock is built
in your program, and its speed may differ.

`Fastest` and `Faster` estimate how to code each block from a few
statistics of its pixels. `Fast` and `Default` predict the best one or
few ways to code it, and fit each of those directly. All four process 16
blocks at a time in SIMD code. `Reference` tries every way a block can be
coded, and is the yardstick the other efforts are measured against.

### BC1, BC2 and BC3

For BC1:

| `Effort` | Per block, AVX2 | Per block, AVX-512 | Median RGB PSNR |
|---|---|---|---|
| `Fastest` | 6.5 ns | 3.7 ns | 41.1 dB |
| `Faster` | 17.1 ns | 10.2 ns | 41.9 dB |
| `Fast` | 45.7 ns | 22.0 ns | 42.3 dB |
| `Default` | 75.1 ns | 36.9 ns | 42.5 dB |
| `Reference` | 0.1 to 1.3 ms | | |

Times are for one thread of the same machine and build as above. The images
are 27 colour maps of materials, most of them 1024×1024 or 2048×2048. BC1
has half the bits of BC7, so its PSNR is lower: on these maps BC7's
`Default` gives 52.0 dB.

BC2 and BC3 hold a block of BC1's colours beside eight bytes of alpha: BC2 the
nearest of 16 values for each pixel, and BC3 a block of BC4. So BC3 takes about
the time of the two together, and BC2 little more than BC1. The report that
`Encoder::encode` gives adds up to 4 ns a block, and `pnblock::encode` leaves it
out. Use BC3 for smooth alpha where BC7 can't be used: BC7 takes the same room,
and is closer.

All three are encoded by `pnblock::s3tc`. Its `Settings` start from the format:
`Settings::bc1` without alpha, `Settings::bc1_alpha` with it, `Settings::bc2` or
`Settings::bc3`. They choose:

- **What counts as error** (`with_metric`). `Metric::Perceptual` suits colour
  textures, as it does for BC7.
- **Which pixels are transparent** (`with_alpha_cutoff`), in BC1 with alpha:
  those whose alpha is under 128, unless you say otherwise.
- **A quality threshold** (`with_threshold`, `with_escalation`), as BC7 has.
  Count the blocks that decode too far from their pixels, and encode those
  again at a slower effort.
- **Black for dark pixels** (`with_black`), in BC1 without alpha. It gains up
  to 5 dB on textures that mix black with other colours, such as text and
  outlines. Use it only where nothing reads the texture's alpha.
- **What becomes of alpha**, in BC2 and BC3. `with_exact_extremes` keeps every
  0 and 255 of BC3's alpha exact. `with_clear_color_ignored` leaves out the
  colour of pixels that don't show, so that those that do come out closer.

```rust
use pnblock::s3tc::{Encoder, Settings};
use pnblock::{Effort, Error, Metric, PixelFormat, Pixels};

/// Compresses a colour texture, or a cut-out such as leaves.
fn compress(rgba: &[u8], width: u32, height: u32, cutout: bool) -> Result<Vec<u8>, Error> {
    let pixels = Pixels::packed(rgba, width, height, PixelFormat::Rgba8);

    let settings = if cutout {
        Settings::bc1_alpha(Effort::Default)
    } else {
        Settings::bc1(Effort::Default)
    };
    let encoder = Encoder::new(settings.with_metric(Metric::Perceptual));
    let (blocks, report) = encoder.encode_to_vec(pixels)?;
    println!("{} blocks, {:.1} dB", report.blocks(), report.psnr());
    Ok(blocks)
}

fn main() -> Result<(), Error> {
    let rgba = [90u8, 160, 60, 255].repeat(8 * 8);
    assert_eq!(compress(&rgba, 8, 8, false)?.len(), 2 * 2 * 8);
    Ok(())
}
```

A transparent pixel of BC1 is black: the format has no room for its colour.
Where such a texture is filtered, black bleeds into its edges unless the
shader takes colours premultiplied by alpha, or its alpha test is set high.

### BC4 and BC5

| `Effort` | BC4, AVX2 | BC4, AVX-512 | BC4 PSNR | BC5, AVX2 | BC5, AVX-512 | BC5 PSNR |
|---|---|---|---|---|---|---|
| `Fastest` | 3.3 ns | 2.0 ns | 51.5 dB | 6.5 ns | 4.0 ns | 54.8 dB |
| `Faster` | 6.2 ns | 4.1 ns | 51.9 dB | 10.6 ns | 6.8 ns | 55.3 dB |
| `Fast` | 9.4 ns | 6.1 ns | 52.3 dB | 14.9 ns | 9.6 ns | 55.7 dB |
| `Default` | 18.3 ns | 11.8 ns | 52.6 dB | 28.5 ns | 18.1 ns | 56.0 dB |
| `Reference` | up to 0.3 ms | | | up to 0.6 ms | | |

Times are per block, on one thread of the same machine and build as above.
PSNR is the median. The images are the material maps of 17 surfaces, 8 bits
per channel and most of them 1024×1024: 29 maps of roughness, occlusion and
metalness to BC4, and 17 normal maps to BC5. From 16-bit pixels an encode
takes two to five times as long, and is closer to the source.

BC4 and BC5 are encoded by `pnblock::rgtc`. Its `Settings` start from the
format, and choose:

- **Which channel BC4 reads** (`with_channel`), when it isn't red. A packed
  map often holds roughness in green.
- **Exact extremes** (`with_exact_extremes`). Every value at the bottom or
  the top of the range decodes exactly, for masks and cut-outs.

```rust
use pnblock::rgtc::{Channel, Encoder, Settings};
use pnblock::{Effort, Error, PixelFormat, Pixels};

/// Compresses the roughness of a glTF map, which is its green channel.
fn compress_roughness(orm: &[u8], width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let pixels = Pixels::packed(orm, width, height, PixelFormat::Rgba8);

    let settings = Settings::bc4(Effort::Default).with_channel(Channel::Green);
    let (blocks, report) = Encoder::new(settings).encode_to_vec(pixels)?;
    println!("{} blocks, {:.1} dB", report.blocks(), report.psnr());
    Ok(blocks)
}

fn main() -> Result<(), Error> {
    let orm = [255u8, 90, 0, 255].repeat(8 * 8);
    assert_eq!(compress_roughness(&orm, 8, 8)?.len(), 2 * 2 * 8);
    Ok(())
}
```

A block of 8-bit values within seven steps of each other, as most are in
smooth areas, decodes to exactly those values at every effort. If you have
16-bit normals or heights, encode from those: BC4 and BC5 keep more of
their precision than 8 bits hold.

### BC6H

| `Effort` | Per block, AVX2 | Per block, AVX-512 | 1024×1024 texture, AVX2 | Median PSNR | Good for |
|---|---|---|---|---|---|
| `Fastest` | 55 ns | 32 ns | 3.6 ms | 65.1 dB | Textures as they load |
| `Faster` | 288 ns | 178 ns | 18.9 ms | 67.7 dB | The same, when there's time to spare |
| `Fast` | 460 ns | 283 ns | 30.1 ms | 67.8 dB | Blocks written once and loaded many times |
| `Default` | 1,045 ns | 632 ns | 68.5 ms | 67.9 dB | Build steps |
| `Reference` | about 0.15 s | | | | Measuring the others |

Times are per block, on one thread of the same machine and build as above,
from half floats. PSNR is the median over 11 HDR images: surroundings by day,
evening and night, rooms, a sky, and four lamps. It is `Report::psnr`, in
steps of a half float, so an error counts by how large it is beside its
value, in the dark and in the bright alike. Compare it only with other
encodes to BC6H.

BC6H holds the colour of HDR images, as half floats without alpha. It is
encoded by `pnblock::bc6h`. Its `Settings` are the format and the effort:

- `Settings::bc6h` for numbers from 0 up, as most HDR images have. It gives
  them one more bit than the signed format.
- `Settings::bc6h_sfloat` for numbers that go below 0. A block with numbers on
  both sides of 0 comes out poorly. If you know the least your data can be,
  subtract it, encode the result as unsigned, and add it again in the shader.

The pixels are half floats or single floats, four to a pixel, and their alpha
isn't read. Infinity and anything past 65,504, the largest half float, becomes
that. NaN becomes 0, and in the unsigned format so does anything below 0.

```rust
use pnblock::bc6h::{Encoder, Settings};
use pnblock::{Effort, Error, PixelFormat, Pixels};

/// Compresses an HDR image of single floats, as an EXR or HDR loader gives it.
fn compress_sky(rgba: &[f32], width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let bytes: Vec<u8> = rgba.iter().flat_map(|value| value.to_le_bytes()).collect();
    let pixels = Pixels::packed(&bytes, width, height, PixelFormat::Rgba32f);

    let encoder = Encoder::new(Settings::bc6h(Effort::Fast));
    let (blocks, report) = encoder.encode_to_vec(pixels)?;
    println!("{} blocks, {:.1} dB", report.blocks(), report.psnr());
    Ok(blocks)
}

fn main() -> Result<(), Error> {
    let sky = [2.5f32, 4.0, 9.0, 1.0].repeat(8 * 8);
    assert_eq!(compress_sky(&sky, 8, 8)?.len(), 2 * 2 * 16);
    Ok(())
}
```

A block of one colour decodes to exactly its half floats, at every effort.

### Encoder settings

BC7's `Settings` start from an effort, and you can add options to them:

- **Error metric** (`with_metric`). `Metric::Uniform`, the default,
  treats every channel alike, which suits data such as normal maps.
  `Metric::Perceptual` weighs colour the way people see it, for colour
  textures. `Metric::Weights` lets you set a weight for each channel.
- **Quality threshold** (`with_threshold`, `with_escalation`). Count the
  blocks that decode too far from their pixels, and re-encode only those
  at a slower effort.
- **Exact alpha extremes** (`with_exact_extremes`). Every alpha of 0 or
  255 decodes exactly, for alpha testing and premultiplied edges.
- **Rate-distortion optimisation** (`with_rdo`, with the `unstable-rdo`
  feature). Re-pick blocks so that they compress better afterwards, for
  blocks kept in a compressed cache. On the textures measured, the blocks
  came out 4 to 14% smaller in all after Zstandard, for about 2 µs more
  per block. A few textures grew instead, by up to 17%, and the guide
  shows how to keep the smaller. RDO is still being tuned, so it isn't
  covered by semantic versioning: it may change, or go, in any release.

Whatever the settings, a block whose pixels are all opaque decodes
opaque (unless the metric gives alpha no weight), and a block of a single
colour decodes to exactly that colour.

For special cases, `Encoder::job` starts an encode with options. Add
any mix of them, then call `encode`:

```rust
use pnblock::bc7::{Encoder, Scratch, Settings};
use pnblock::{Effort, Pixels};

fn main() -> Result<(), pnblock::Error> {
    let encoder = Encoder::new(Settings::new(Effort::Fast));
    let mut scratch = Scratch::boxed();

    // A 16×16 image, encoded in two bands of 8 rows: 2 rows of 4 blocks each.
    let rgba: Vec<u8> = (0..16 * 16u32)
        .flat_map(|i| [i as u8, 128, 255 - i as u8, 255])
        .collect();
    let (top, bottom) = rgba.split_at(16 * 8 * 4);
    let mut blocks = vec![0u8; 16 * 16];
    let (upper, lower) = blocks.split_at_mut(8 * 16);
    encoder
        .job(Pixels::rgba8(top, 16, 8, 16 * 4), upper)
        .scratch(&mut scratch)
        .encode()?;
    encoder
        .job(Pixels::rgba8(bottom, 16, 8, 16 * 4), lower)
        .scratch(&mut scratch)
        .below(&upper[4 * 16..]) // the last row of blocks above
        .encode()?;

    // The same blocks as encoding the image whole.
    let mut whole = vec![0u8; 16 * 16];
    encoder.encode(Pixels::rgba8(&rgba, 16, 16, 16 * 4), &mut whole)?;
    assert_eq!(blocks, whole);
    Ok(())
}
```

- `scratch` keeps the encoder's working memory in a `Scratch` between
  encodes (`Scratch::boxed` puts one on the heap). Otherwise each encode
  sets it up on the stack. In an optimised x86-64 build, an encode with a
  scratch uses about 40 KB of stack, or 50 KB with an escalation, against
  up to 230 KB without. A thread needs more than that for its own frames,
  and on Windows for the guard page: in a release build on Windows, allow
  128 KB with a scratch and 320 KB without. The `Scratch` docs give each
  effort's figures.
- `below` encodes an image in horizontal bands, one below the other.
  Give each band the last row of blocks of the band above (the last
  `Format::Bc7.blocks_len(width, 1)` bytes of its blocks), and the bands
  give the same blocks as encoding the image whole. Encode the bands in
  order from the top, and make every band but the last a multiple of 4
  rows of pixels. RDO needs this order. Without RDO, bands are
  independent, and can be encoded in any order, on separate threads.
- `choices` encodes each block the way a `bc7::Choice` you supply says.
  Its working memory is always on the stack: about 120 KB at `Fastest`
  and `Faster`, and up to 190 KB at `Fast` and `Default`.
- `parallel` and `parallel_in` spread the encode over a thread pool,
  with the `parallel` feature. See below.

### Encoding on several threads

With the `parallel` feature, one encode of any format can run on a
[rayon](https://crates.io/crates/rayon) thread pool. The blocks and the
report are the same as on one thread, with every setting, RDO included.

- `encoder.job(pixels, &mut blocks).parallel().encode()` uses the pool
  your thread is in, or rayon's global pool if it's in none. To use a
  pool of your own, call it inside `pool.install(...)`, as with any rayon
  code.
- `encoder.job(pixels, &mut blocks).parallel_in(&pool).encode()` names
  the pool, for a call from a thread outside it.

pnblock re-exports rayon as `pnblock::rayon`, so you can build a pool
with `pnblock::rayon::ThreadPoolBuilder` and need no rayon dependency of
your own.

Either way:

- Your thread works too, and the pool's threads join as they come free.
- pnblock starts no threads itself, and nothing is threaded unless you
  call one of these. A small image stays on your thread.
- Each of the pool's threads needs up to 230 KB of stack for BC7, 75 KB for
  BC6H, or 50 KB for the other formats, in an optimised x86-64 build. At
  `Effort::Reference`, BC1 to BC3 need 160 KB and BC6H 175 KB. Rayon gives
  its threads 2 MB unless you ask for less. A `Scratch` given to the job is
  used by your thread.
- RDO chooses each row of blocks after the row above, so on a narrow
  image it keeps fewer threads busy: about one for every 64 pixels of
  width.

How many times as fast as one thread BC7 is, on a 2048×2048 texture, with
each thread on its own core of a Ryzen 9 9950X3D (AVX-512):

| | 4 threads | 8 threads | 12 threads |
|---|---|---|---|
| `Fastest` | 3.8× | 6.5× | 9.3× |
| `Default` | 3.9× | 7.6× | 10.9× |
| `Default` with RDO | 3.9× | 7.6× | 11.0× |

The `encode_threads` example times this on your own images.

## Decoding in detail

### Formats

| `Format` | Bytes per block | Decodes to | `full_pixel_format()` |
|---|---|---|---|
| `Bc1Rgb`, `Bc1Rgba` | 8 | `Rgba8`, `Bgra8` | `Rgba8` |
| `Bc2`, `Bc3` | 16 | `Rgba8`, `Bgra8` | `Rgba8` |
| `Bc4Unorm` | 8 | `R8`, `R16`, `R32f`; `Rgba8` and `Bgra8` as (R, 0, 0, 255) | `R16` |
| `Bc4Snorm` | 8 | `R8`, `R16`, `R32f` | `R16` |
| `Bc5Unorm` | 16 | `Rg8`, `Rg16`, `Rg32f`; `Rgba8` and `Bgra8` as (R, G, 0, 255) | `Rg16` |
| `Bc5Snorm` | 16 | `Rg8`, `Rg16`, `Rg32f` | `Rg16` |
| `Bc6hUfloat`, `Bc6hSfloat` | 16 | `Rgba16f`, `Rgba32f`, with alpha 1.0 | `Rgba16f` |
| `Bc7` | 16 | `Rgba8`, `Bgra8` | `Rgba8` |

- `Format::full_pixel_format` is the pixel format that keeps all the detail
  the blocks have. For BC4 and BC5 it rounds each value to 16 bits, and for
  the others it keeps exactly what a decode with the default profile produces.
- Signed formats are written in two's complement, from -127 to 127 in 8
  bits, or from -32,767 to 32,767 in 16 bits.
- Values wider than a byte are little-endian, and buffers need no
  particular alignment.
- A format and pixel format that don't go together are rejected with
  `Error::Format` before anything is written.
- Blocks at the right and bottom edges are cropped to the image.

### Formats from files

Blocks don't record their own format, so it has to come from the file
that holds them:

- `Format::from_vk_format` reads the `vkFormat` of a KTX2 file.
- `Format::from_dxgi_format` reads the `DXGI_FORMAT` of a DDS file.
- `Format::from_dds_four_cc` reads the FourCC of an older DDS file.

Each has a matching `to_*` method for writing. The first two also tell
you whether the file marks the data as sRGB (`Transfer`). Decoding leaves
the sRGB curve for you to apply.

### Exact or GPU-matched rounding

The BC1 to BC5 specifications define each value as a real number, and
leave the rounding to the decoder, so different GPUs can give slightly
different results. A `Profile` chooses the rounding. BC6H and BC7 decode
the same under every profile, apart from BC7's reserved mode, which no
encoder should write.

**`Profile::Exact`**, the default, works out each exact value and rounds
it once, to the output's precision:

- BC1 to BC3's endpoints widen to 8 bits by repeating their top bits, as
  GPUs do. The colours in between are the exact thirds and midpoint of
  those endpoints, rounded to nearest with halves rounding up:
  `(2a + b + 1) / 3` and `(a + b + 1) / 2`.
- BC2's alpha is its 4 bits times 17.
- BC3's alpha, BC4 and BC5 are exact sevenths and fifths of the way
  between their endpoints. They're rounded to nearest at the output's
  precision, or to the nearest float in `R32f` and `Rg32f`.
- A signed endpoint of -128 is read as -127 (both mean -1.0) before the
  endpoints are compared.

**`Profile::Amd`, `Profile::Apple`, `Profile::Intel` and
`Profile::Nvidia`** decode BC1 to BC5 bit-for-bit as those vendors' GPUs
do, each at its hardware's own precision. They were checked on these GPUs:

| Profile | Checked on | Through |
|---|---|---|
| `Amd` | The Radeon graphics (RDNA 2) of a Ryzen 9 9950X3D, driver 32.0.21045.29003 (Vulkan driver 26.11.2) | Vulkan and Direct3D 12 |
| `Nvidia` | A GeForce RTX 4080 (Ada), driver 621.14 | Vulkan and Direct3D 12 |
| `Intel` | The Intel Graphics of an Alder Lake-N (ADL-N) and the Intel UHD Graphics of a Comet Lake (CML GT2), Mesa 25.0.7 on Linux | Vulkan |
| `Apple` | An M1 (G13G B1) and an M2 Max | Vulkan and OpenGL on the M1, Metal on the M2 Max |

For each one, the GPU decoded BC1 to BC5 blocks, unsigned and signed,
covering every pair of endpoints with every code. Each texel was read
back as a float and matched the profile's decode bit for bit.

AMD's BC4 and BC5 values fall between the steps of a 16-bit output, so
decode to `R32f` or `Rg32f` to keep them exactly. Under `Profile::Amd`, a
signed value between the endpoints whose exact value is 0 can come out as
±1/8128, as the hardware gives it.

Apple's GPUs decode BC1 to BC3 exactly as AMD's do, and mix BC4 and BC5 by
the same weights. Under `Profile::Apple`, a signed endpoint of -128 stays
-128 until the result is clamped to -1.0, and a BC7 block in the reserved
mode is opaque black, where the other profiles make it transparent.

The repository's [`gpu-check`][gpu-check] tool runs the same
check on any GPU. If you have one that hasn't been measured yet, we'd
love to hear what it reports.

### Decoding speed

Megapixels per second on one thread, decoding each format to the pixel
format in the table, with the default profile:

| `Format` | Decodes to | AVX2 | AVX-512 |
|---|---|---:|---:|
| `Bc1Rgb`, `Bc1Rgba` | `Rgba8` | 6,770 | 7,455 |
| `Bc2` | `Rgba8` | 5,014 | 6,950 |
| `Bc3` | `Rgba8` | 3,949 | 5,565 |
| `Bc4Unorm` | `R8` | 9,897 | 12,459 |
| `Bc4Snorm` | `R8` | 9,488 | 11,241 |
| `Bc5Unorm` | `Rg8` | 4,996 | 6,591 |
| `Bc5Snorm` | `Rg8` | 4,771 | 5,691 |
| `Bc6hUfloat` | `Rgba16f` | 1,223 | 1,905 |
| `Bc6hSfloat` | `Rgba16f` | 911 | 1,537 |
| `Bc7` | `Rgba8` | about 2,740 | about 2,800 |

The machine and build are the same as in
[Choosing an effort](#choosing-an-effort). BC1 to BC6H were timed on
4,096 blocks taken from real textures, few enough to stay in the cache.
BC7 was timed another way, on whole textures, so its row isn't directly
comparable with the others.

### Working with BC7 blocks directly

`bc7::Block` gives you a BC7 block's fields, with `parse` and `pack` to
convert to and from its 16 bytes:

```rust
use pnblock::bc7::{Block, Mode};
use pnblock::{Format, PixelFormat, PixelsMut};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A mode 6 block whose two endpoints are the same colour: 7 bits per
    // channel, plus a P-bit for each endpoint, here both 1.
    let mut block = Block::new(Mode::new(6).unwrap());
    block.endpoints[0] = [[100, 50, 25, 127]; 2];
    block.p_bits[0] = [1, 1];
    let bytes = block.pack()?;

    let mut pixels = [0u8; 4 * 4 * 4];
    let target = PixelsMut::new(&mut pixels, 4, 4, 4 * 4, PixelFormat::Rgba8);
    pnblock::decode(Format::Bc7, &bytes, target)?;
    assert_eq!(pixels[..4], [201, 101, 51, 255]);
    Ok(())
}
```

## Platform support

pnblock needs Rust 1.89 or later and a little-endian target. It uses SIMD
on x86 (AVX-512 on Ice Lake or later, which adds VBMI and VBMI2; AVX2;
and SSE4.2), AArch64 (NEON) and WebAssembly (128-bit SIMD, in a build
with `-C target-feature=+simd128`), and scalar code everywhere else, with
identical output on all of them.

### Cargo features

- **`std`** (on by default) detects the CPU's instruction sets at run
  time, and provides `encode_to_vec` and `Scratch::boxed`. Without it,
  the crate is `no_std` and uses only the instruction sets the build's
  target enables, so build for the instruction set you want.
- **`encode`** (on by default) adds the encoders. They are most of the
  crate and most of its build time, so if you only decode, leave them
  out:

  ```sh
  cargo add pnblock --no-default-features --features std
  ```

- **`parallel`** adds `Job::parallel` and `Job::parallel_in`, which
  spread an encode over a [rayon](https://crates.io/crates/rayon)
  thread pool: the one your thread is in, rayon's global pool, or one you
  name. It turns on `std` and `encode`, and adds rayon, re-exported
  as `pnblock::rayon`.
- **`unstable-rdo`** adds rate-distortion optimisation to the BC7
  encoder (`Settings::with_rdo`). It's still being tuned, so the feature
  isn't covered by semantic versioning: the blocks RDO writes, and its
  API, may change, or go, in any release.
- **`unstable-measure`** exposes hooks into the encoder for this
  repository's own tools, and turns on `unstable-rdo`. The feature and its
  hooks aren't covered by semantic versioning: they may change, or go, in
  any release. It also needs `RUSTFLAGS="--cfg pnblock_unstable"`.

## Examples

The repository's `examples` folder has four programs:

- `encode_quality` encodes PNG files to BC7, and prints the time, PSNR
  and the blocks of each mode, with options for most settings.
- `encode_threads` times a BC7 encode on thread pools of a few sizes
  against one thread. It needs `--features parallel`.
- `decode_speed` times the decoders on made-up blocks, at each
  instruction set the machine has.
- `levels` prints the instruction sets pnblock finds on this machine.

Run one with, for example,
`cargo run --release --example encode_quality -- texture.png`.

## Status

pnblock 0.1.0 is the first release. Coming next:

- two slower BC7 efforts, for higher quality.

See the [changelog](CHANGELOG.md) for what each release brings.

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md][contributing]
explains how to run the checks, the fuzz targets and the GPU check.

The formats are implemented from the S3TC, RGTC and BPTC chapters of the
[Khronos Data Format Specification], and from the OpenGL extensions that
define them: [`EXT_texture_compression_s3tc`],
[`ARB_texture_compression_rgtc`] and [`ARB_texture_compression_bptc`].

## Licence

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE)
or the [MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.

[`EXT_texture_compression_s3tc`]: https://registry.khronos.org/OpenGL/extensions/EXT/EXT_texture_compression_s3tc.txt
[`ARB_texture_compression_rgtc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_rgtc.txt
[`ARB_texture_compression_bptc`]: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_compression_bptc.txt
[Khronos Data Format Specification]: https://registry.khronos.org/DataFormat/
[capi]: https://github.com/AlchemyViewer/pnblock/blob/main/capi/docs/c-api.md
[wasm]: https://github.com/AlchemyViewer/pnblock/blob/main/wasm/README.md
[gpu-check]: https://github.com/AlchemyViewer/pnblock/blob/main/gpu-check/README.md
[contributing]: https://github.com/AlchemyViewer/pnblock/blob/main/CONTRIBUTING.md
