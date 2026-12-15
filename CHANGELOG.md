# Changelog

Notable changes to pnblock. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `pnblock`'s `Format` translates the codes containers name block formats
  by: `from_vk_format` and `to_vk_format` for Vulkan's `VkFormat` (a KTX2
  file's `vkFormat`), `from_dxgi_format` and `to_dxgi_format` for
  `DXGI_FORMAT` (a DDS file's `DX10` header), and `from_dds_four_cc` and
  `to_dds_four_cc` for older DDS files' FourCCs. The new `Transfer` says
  whether a value is a format's sRGB form; a decode is the same either
  way. DXGI's typeless values read as `None`, as they do not say whether
  BC4 to BC6H are signed or whether the others are sRGB.
- `pnblock` decodes BC4 and BC5, unsigned and signed: BC4 to `R8`, `R16`
  and `R32f`, BC5 to `Rg8`, `Rg16` and `Rg32f`, and where unsigned to
  `Rgba8` and `Bgra8` as (R, 0, 0, 1) and (R, G, 0, 1). Each value is the
  exact seventh or fifth of the endpoints, rounded to the output's
  precision; a signed endpoint of -128 is read as -127 before the
  endpoints are compared. The fast decoder gives the reference's bytes at
  every instruction set.
- `pnblock` decodes BC1, with alpha and without, BC2 and BC3 to `Rgba8`
  and `Bgra8`. The endpoints widen to eight bits by repeating their top
  bits, and the colours between them are the exact thirds and midpoint,
  rounded halves up. A three-colour block's black is opaque in
  `Format::Bc1Rgb` and transparent in `Format::Bc1Rgba`; BC2's and BC3's
  colour blocks always have four colours. BC3's alpha decodes as BC4's
  channel does.
- `pnblock` decodes BC6H, unsigned and signed (`Format::Bc6hUfloat` and
  `Format::Bc6hSfloat`), to `PixelFormat::Rgba16f` and `Rgba32f`, with
  alpha 1.0: exactly, as the specification's integer steps give, at every
  instruction set and under every `Profile`. A signed value that scales to
  zero is +0, as graphics hardware gives it, where the steps taken word for
  word give -0. The single floats are each half float's exact value.
- `pnblock`'s `Profile::Intel`, `Profile::Amd` and `Profile::Nvidia`
  decode BC1 to BC5 as those vendors' graphics processors do, set with
  `Decoder::with_profile`. `Profile::Amd` and `Profile::Nvidia` equal a
  Radeon (RDNA 2) and a GeForce RTX 4080 on every value of BC1 to BC5,
  floats bit for bit, through Vulkan and Direct3D 12; `Profile::Intel` is
  written from a description of Intel's hardware and is unmeasured. BC6H
  and BC7 decode alike under every profile.
- The `blocks` fuzz target decodes any bytes as blocks of any format, to
  any pixel format it decodes to, by any profile. CI runs it with the
  other targets.
- `pnblock`'s `Settings::with_rdo(Rdo::Capped)` chooses each block again,
  after the encode, for its size after a general compressor as well as
  its error, for blocks kept in a compressed cache: after Zstandard at
  level 3, the blocks came to 0.86 to 0.96 of their size without it, by
  set, effort and metric, `Fastest` saving least. Each effort trades only
  as much error as its scores allowed, under `Metric::Uniform` and
  `Metric::Perceptual` alike. A block's error is held near its own, though
  a texture the encode made nearly lossless can fall towards 60 dB a
  block, one it made exact stays exact, and with a threshold no block
  goes over that was within it.
  `Effort::Reference` writes the same blocks with the setting as without.
  `Report::rewritten` counts the blocks it changed. `Encoder::encode_below`
  encodes a band of rows below the row of blocks above it, so that bands
  write the whole image's blocks. `decode_bc7` and `bc7::encode_image`
  take such an encoder and encode each band beside the one before it in
  its level, a level's blocks then being an encode of the whole level's.
  A flipped level's bands come from its last, so each is encoded beside
  the band below it, and its blocks differ from an encode of the flipped
  image. In the C API, `PNJ2K_BC7_RDO` in `pnj2k_bc7_params.flags` asks
  for it. Without the setting no output changes.
- `pnblock`'s `Rdo::NormalMap` is the pass for size at `Fastest`'s trade
  at every effort, for normal maps. On the 32 normal maps it was measured
  on, the margin of the mean angle over the encoders measured against
  stayed at 0.05 to 0.08 degrees, where under `Rdo::Capped` it narrowed
  to 0.03 at `Faster` and `Fast`, for blocks 0.95 to 0.96 of their size
  without the pass against 0.92. At `Fastest` it is `Rdo::Capped`. In the
  C API, `PNJ2K_BC7_RDO_NORMAL_MAP` in `pnj2k_bc7_params.flags` asks for
  it, with `PNJ2K_BC7_RDO` or without.
- `pnblock`'s `Settings::with_exact_extremes` decodes every pixel whose
  alpha is 0 or 255 to exactly that, at every effort, for alpha testing,
  sorting by what is clear or opaque, or premultiplied edges. Each effort
  pins alpha's ends to the 0 and 255 a subset holds and takes for each
  such pixel only the levels that keep it, and every effort but
  `Reference`, which tries every choice, also tries such a block in modes
  4 and 5, whose alpha has indices of its own. On the 53 textures with
  alpha of a set of 207, where the efforts lost 24,446 to 76,265 pixels
  at 255 and 25,000 to 113,905 at 0, it lost none; colour PSNR fell by
  at most 0.03 dB at the median by effort and SSIMULACRA 2 by at most
  0.03, by 4.6 dB at most on any one texture; alpha PSNR fell by 0.6 dB
  at most on any one and rose by up to 17.6. The encodes took 0.98 to
  1.07 of their time without it. Where the metric gives alpha no weight
  it does nothing. An escalation and the pass for size keep every such
  pixel. In the C API,
  `PNJ2K_BC7_EXACT_EXTREMES` in `pnj2k_bc7_params.flags` asks for it.
  Without the setting no output changes.
- `pnblock`'s `Metric::Perceptual` weighs colour as it is seen, for colour
  textures: in a block whose pixels are all opaque, red, green and blue
  each by a weight each effort has tuned for itself, green most and blue
  least; in any other block every channel alike. A grey error counts as
  under `Metric::Uniform`, and the error an encode reports is in 32nds of
  its unit, by the effort's own weights. Data maps keep `Metric::Uniform`.

### Changed

- `pnblock`'s pass for size (`Settings::with_rdo`, `PNJ2K_BC7_RDO` in the
  C API) leaves a row of blocks the encode coded exactly, every block of
  it, as the encode made it, so a level it made exact stays exact where
  the pass could take it towards 60 dB a block. Its output changes on
  such rows and on no others.
- `pnblock`'s `decode` and `Decoder::decode` take the blocks' `Format`
  first, for BC1 to BC6H's decoders beside BC7's: a call that decoded
  BC7 passes `Format::Bc7`, and its output is unchanged. A pair of block
  and pixel formats that does not decode is refused with `Error::Format`
  before anything is written. `Format` and `PixelFormat` say what a
  caller needs to size its buffers (`Format::blocks_len`,
  `PixelFormat::row_bytes` and `PixelFormat::len`, the sums a decode
  checks), and `PixelFormat` names the 8-bit, 16-bit and float layouts
  the other formats decode to. `Decoder::with_profile` sets whose
  arithmetic BC1 to BC5 follow; `Profile::Exact` is the default. The
  crate's description, docs and README cover the decoders.
- `pnblock`'s `Metric::Weights` is read relative to the uniform metric,
  which changes its output: the efforts take the weights over their
  greatest common divisor, and read them in units of the power of two
  nearest the mean weight of the colours that count, so that the
  thresholds they work to mean what they mean under `Metric::Uniform`.
  Weights all alike now encode as the uniform metric does, the same blocks
  in the same time, where large ones made the efforts search longer and
  write other blocks. The error an encode reports stays in the weights'
  own units.
