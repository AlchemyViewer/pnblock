# Changelog

Notable changes to pnblock. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

The first release, 0.1.0.

### Added

- Decoders for BC1 (with alpha and without), BC2, BC3, BC4 and BC5
  (unsigned and signed), BC6H (unsigned and signed) and BC7. `decode` and
  `Decoder::decode` turn rows of blocks of a `Format` into a `PixelsMut`,
  pixels of a `PixelFormat` at any width, height and stride, the blocks
  at the right and bottom edges cut to the image; a pair of formats that
  does not decode is refused with `Error::Format` before anything is
  written.
  `Decoder::new` is vector code at the best instruction set the machine
  has (`Level`, `Decoder::at`), and `Decoder::reference` the
  specification's decoder, a field at a time. Under every profile the
  fast decoder gives the reference decoder's bytes at every instruction
  set, with `std` and without, on every platform.
- BC1 to BC5 decode as a `Profile` rounds (`Decoder::with_profile`).
  `Profile::Exact`, the default, gives each value's exact one rounded
  once to the output: BC1 to BC3's colours between their endpoints as
  the exact thirds and midpoint, halves up; BC2's alpha as its four bits
  times 17; BC3's alpha, BC4 and BC5 as exact sevenths and fifths at the
  output's precision, or the nearest float; a signed endpoint of -128 as
  -127. `Profile::Amd` and `Profile::Nvidia` equal a Radeon (RDNA 2) and a
  GeForce RTX 4080 on every value of BC1 to BC5, floats bit for bit,
  through Vulkan and Direct3D 12, and `Profile::Intel` the integrated
  graphics of an Alder Lake-N and a Comet Lake through Vulkan on Linux.
  A three-colour BC1 block's black is opaque in `Format::Bc1Rgb` and
  transparent in `Format::Bc1Rgba`.
- BC6H and BC7 decode exactly, as their specifications' integer steps
  give, under every profile: BC6H to `Rgba16f` and `Rgba32f` with alpha
  1.0, a signed value that scales to zero being +0 as graphics hardware
  gives it, and BC7 to `Rgba8` and `Bgra8`.
- `Format::block_size` gives a format's block's width and height, four
  pixels by four for every format here, and `Format::blocks_len`,
  `PixelFormat::row_bytes` and `PixelFormat::len` size a caller's buffers
  by the sums a decode checks, and
  `Format::pixel_formats` and `Format::decodes_to` say what a format
  decodes to. `Format` reads and writes the codes containers name block
  formats by: `from_vk_format` and `to_vk_format` for Vulkan's
  `VkFormat` (KTX2), `from_dxgi_format` and `to_dxgi_format` for
  `DXGI_FORMAT` (DDS), and `from_dds_four_cc` and `to_dds_four_cc` for
  older DDS files' FourCCs, `ATI1` and `BC5U` read as BC4 and BC5
  unsigned beside the `BC4U` and `ATI2` written; `Transfer` says whether
  a code is a format's sRGB form, which a decode leaves to the caller.
- The `bc7` module holds what is BC7's alone: its encoder, `bc7::Encoder`,
  with `bc7::Settings`, `bc7::Report`, `bc7::Rdo` and `bc7::Scratch`, and
  its block types. `bc7::Block` holds a block's fields, with
  `Block::parse` and `Block::pack` between them and its sixteen bytes,
  and `bc7::Choice` says how a block is coded: its mode, and the mode's
  partition, or its rotation and index selection. What an encode of any
  format may take stays at the crate's root: `Effort`, `Metric`,
  `Pixels`, `Level` and `Error`.
- `bc7::Encoder` encodes RGBA8, BGRA8 or RGB8 pixels (`Pixels`) into BC7
  blocks at any width and height, at five efforts (`Effort`): `Fastest`
  and `Faster` estimate each block's choice from a few closed forms of
  its statistics, and `Fast` and `Default` predict it from them and fit
  the best one or few in closed form, all four in vector code, sixteen
  blocks or planes at a time; `Reference` tries every choice, each fitted
  as well as scalar code can, and is what the others are measured
  against. `Encoder::encode` decides each block's choice and
  `Encoder::encode_as` is told it. The same pixels make the same bytes at
  every instruction set and on every machine, with `std` and without;
  `Encoder::at` holds an encoder to one instruction set. An encoder is
  made from `bc7::Settings`, a `Copy` value built with its `with_*`
  methods and read with a getter for each. `Pixels::new`
  takes the pixels' `PixelFormat`, and `Pixels::rgba8`, `Pixels::bgra8`
  and `Pixels::rgb8` are short for the three the encoder reads; pixels of
  another format are refused with `Error::Source`.
- `Metric` says how an encode counts error: `Metric::Uniform`, every
  channel alike; `Metric::Weights`, by a weight a channel, read relative
  to the uniform metric; and `Metric::Perceptual`, for colour textures,
  colour in opaque blocks as it is seen, by weights each effort has tuned.
  The `Report` holds the error of the blocks as they decode, the worst
  block and the blocks of each mode, and merges across bands.
- `Settings::with_threshold` counts the blocks that decode further than
  a threshold from their pixels, `Settings::with_escalation` encodes
  those again with another effort, `Settings::with_clear_color_ignored`
  leaves the colour of clear pixels out of the threshold, and
  `Settings::with_alpha_counts` counts the pixels' alpha by class.
- `Settings::with_exact_extremes` decodes every pixel whose alpha is 0 or
  255 to exactly that, at every effort, for alpha testing, sorting by
  what is clear or opaque, or premultiplied edges. On the 53 textures
  with alpha of a set of 207, where the efforts otherwise lost 24,446 to
  76,265 pixels at 255 and 25,000 to 113,905 at 0, it lost none; colour
  PSNR fell by at most 0.03 dB at the median by effort, and alpha PSNR
  fell by 0.6 dB at most on any one texture and rose by up to 17.6.
- `Settings::with_rdo` chooses each block again, after the encode, for
  its size after a general compressor as well as its error, for blocks
  kept in a compressed cache: after Zstandard at level 3, the blocks came
  to 0.86 to 0.96 of their size without it, by set, effort and metric.
  `Rdo::Standard` takes each effort's own trade and `Rdo::NormalMap`
  `Fastest`'s at every effort, which holds more of a normal map's angles.
  A row of blocks the encode made exact is left as it is, and so is a
  block of one colour; a block with alpha is never coded in a mode that
  stores none.
- `Encoder::encode_with` keeps the vector code's working memory, which
  an encode otherwise sets up on the stack, in a `Scratch` from one
  encode to the next, for a band of rows at a time or a thread whose
  stack is small: in an optimised x86-64 build an encode then takes
  about 90 KB of stack at most, where it takes up to 240 KB without.
  `Scratch::boxed`, with `std`, makes one on the heap. `Encoder::encode_below` encodes a band of rows below the row of
  blocks above it, so that bands encoded one below another write the
  whole image's blocks and report, and refuses a row above of another
  width with `Error::Above`.
- `Pixels`, `PixelsMut` and `Encoder` print short with `{:?}`, whatever
  the image's size: `Pixels` and `PixelsMut` their width, height, stride,
  pixel format and buffer's length, never the bytes; `Encoder` its
  `Settings` and its `Level`, as `Decoder` does.
- The crate is `no_std` without its `std` feature, has no `unsafe` code,
  starts no threads and allocates nothing but the box `Scratch::boxed`
  makes. The `unstable-measure` feature exposes hooks into the encoder
  for the repository's own tools, outside semantic versioning.

[Unreleased]: https://github.com/AlchemyViewer/pnblock/commits/main
