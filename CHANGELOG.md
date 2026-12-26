# Changelog

All notable changes to pnblock are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and pnblock
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Encoders for BC4 and BC5, unsigned and signed, in `pnblock::rgtc`. They
  take all five efforts. `Settings::bc4`, `bc4_snorm`, `bc5` and
  `bc5_snorm` start the settings, `with_channel` picks the channel BC4
  reads from a colour image, and `with_exact_extremes` keeps the least and
  greatest values exact. They encode 8- and 16-bit pixels of one or two
  channels, and the unsigned formats also encode from RGBA8, BGRA8 and
  RGB8. The report gives the exact error and the PSNR. With the `parallel`
  feature, an encode spreads over a thread pool as BC7's does.
- An encoder for BC1, without alpha and with it, in `pnblock::s3tc`. It takes
  all five efforts, and encodes RGBA8, BGRA8 and RGB8. `Settings::bc1` and
  `bc1_alpha` start the settings. `with_alpha_cutoff` says which pixels are
  transparent, `with_metric` what counts as error, and `with_black` lets dark
  pixels have the format's own black. `with_threshold` and `with_escalation`
  count the blocks too far from their pixels and encode them again, as BC7's
  do. The report gives the exact error, the PSNR and the transparent pixels.
- `pnblock::s3tc` encodes BC2 and BC3 too, with `Settings::bc2` and
  `Settings::bc3`: BC1's colours beside alpha, which is each pixel's nearest of
  16 values in BC2, and in BC3 what the encoder of BC4 writes.
  `with_exact_extremes` keeps every 0 and 255 of BC3's alpha exact, and
  `with_clear_color_ignored` leaves the colour of pixels whose alpha is 0 out
  of the fit, the threshold and the report.
- An encoder for BC6H, unsigned and signed, in `pnblock::bc6h`. It takes all
  five efforts, and encodes RGBA images of half floats and of single floats.
  `Settings::bc6h` and `bc6h_sfloat` start the settings. NaN is encoded as 0,
  and what is past the largest half float as that. The report gives the exact
  error, in steps of a half float, and the PSNR. With the `parallel` feature,
  an encode spreads over a thread pool.
- `pnblock::encode` encodes an image to any format with one call, and
  `pnblock::encode_to_vec` does so into a new buffer. `bc7::Encoder`,
  `bc6h::Encoder`, `rgtc::Encoder` and `s3tc::Encoder` have an
  `encode_to_vec` too, which also returns the report.
- `bc7::Report::psnr` gives a BC7 encode's peak signal-to-noise ratio, as the
  other encoders' reports do. It is of all four channels, each counted by its
  weight in the metric.
- `Pixels::packed` wraps an image whose rows have nothing between them. An
  encode refuses a buffer that isn't exactly the image's size, so an image
  given the wrong pixel format is an error.
- `Pixels::flipped` and `PixelsMut::flipped` turn an image's rows over, for a
  buffer whose first row is the image's last, as OpenGL has it. A decode
  writes each row in its place and never reads the buffer, and an encode
  copies nothing.
- `Format::encodes_from` tells you whether a format is encoded from a pixel
  format.
- `pnblock-capi`, a C API: decodes of every format by every profile,
  encodes to every format with every setting but
  `Effort::Reference`, the sizes of buffers, and the codes containers
  name formats by. Rows can be flipped in a decode and in an encode.
  `pnblock_encode` encodes to any of them with one call, and
  `pnblock_encodes_from` says which pixels a format is encoded from.
  `pnblock_s3tc_encode` has the settings of BC1 to BC3, `pnblock_rgtc_encode`
  those of BC4 and BC5, `pnblock_bc6h_encode` those of BC6H, and
  `pnblock_bc7_encode` those of BC7. The first three fail with
  `PNBLOCK_NO_ENCODER` where their settings name another format. The header
  is `include/pnblock.h`, and the guide, with an example of each task,
  is `docs/c-api.md`. Its `encode` feature, on by default, can be turned
  off for a library of the decoders alone. RDO needs its `unstable-rdo`
  feature: without it, an encode that asks for RDO fails with
  `PNBLOCK_UNSUPPORTED`. An encode given a `pnblock_pool` spreads over
  the pool's threads, and makes the same blocks and report as on one
  thread. A pool has threads where the library is built with its
  `parallel` feature, which is off by default.
- `pnblock-wasm`, a JavaScript package built for WebAssembly with
  `cargo xtask wasm`, with TypeScript types. It decodes every format, named as
  WebGPU names it, by every profile, and encodes to every format with every
  setting but `Effort::Reference`, to the native library's bytes.
  `encodeBlocks` encodes to any of them, BC6H from half or single floats. It
  holds two modules: the whole, and the decoders alone, a tenth of its size.
  The `rdo` option needs a package built with `--unstable-rdo`: without it,
  an encode given `rdo` throws a `PnblockError` of code `"unsupported"`.
- `Profile::Apple` decodes as Apple's GPUs do. It matches an M1 and an M2
  Max on every value of BC1 to BC5, floats bit for bit, through Metal,
  Vulkan and OpenGL, and gives BC7's reserved mode their opaque black. It
  is `PNBLOCK_PROFILE_APPLE` in the C API and `"apple"` in JavaScript.
- `Job::parallel` and `Job::parallel_in`, with the new `parallel`
  feature, spread a BC7 encode over a rayon thread pool: the pool your
  thread is in (or rayon's global pool), or one you name. Your thread
  works too. The blocks and the report are the same as on one thread,
  with every setting, RDO included: RDO works through the rows of blocks
  as a wavefront, each row a little behind the row above. On a 2048×2048
  texture, 8 threads encode about 7.5 times as fast as one, with RDO and
  without. pnblock still starts no threads of its own, and nothing is
  threaded unless you call one of them. The feature re-exports rayon as
  `pnblock::rayon`, for building a pool.
- The `encode_threads` example times an encode on thread pools against
  one thread.
- The `encode` feature, on by default, holds the encoders. A program that
  only decodes can leave them out with `default-features = false` and the
  `std` feature, and pnblock then builds in about a quarter of the time.

### Changed

- **Breaking:** a build with `default-features = false` has no encoders. To
  encode without `std`, turn on the new `encode` feature.
- `Effort::Default` predicts every partition into three subsets for the
  opaque blocks that need one, as `Effort::Fast` does. Until now it tried
  one for each mode, and could score below `Effort::Fast` on opaque
  textures of fine detail. Such textures gain up to 2.5 dB of PSNR, most
  others score about the same, and an encode takes about 7% longer. The
  blocks it writes differ from 0.1.0's, and so do those of an encode that
  escalates to it.
- `Effort::Default` also fits a block with alpha in mode 4 where its
  pixels take at most two colours, as `Effort::Fast` does. Textures of
  flat colours under soft alpha gain up to 3.6 dB of PSNR, and no block's
  error grows.
- `Effort::Faster` with exact extremes tries every way to code a block with
  alpha that `Effort::Fastest` tries. It could leave one out, and score
  below `Effort::Fastest` on some textures, one of them by 8.5 dB. No
  block's error grows, and encodes without exact extremes are unchanged.
- `Effort::Fastest` and `Effort::Faster` try an opaque block in every mode
  under a metric that gives alpha no weight, such as
  `Metric::Weights([1, 1, 1, 0])`. They coded it as one with alpha. At the
  median, colour textures gain 0.6 to 0.9 dB of PSNR and normal maps weighed
  `[1, 1, 0, 0]` almost 6 dB, and an encode takes 20 to 40% less time.
  Encodes that weigh alpha are unchanged.
- BC7's encoder doesn't look at alpha where the metric gives it no weight, at
  any effort: an image makes the blocks it would without its alpha. An alpha
  under 255 still kept a block out of the modes that store none. Textures
  whose alpha means nothing gain 0.4 to 1.0 dB of PSNR at the median, by
  effort, and a few lose some. `Effort::Default` takes up to 80% longer on
  them, as long as on an opaque image, and the quicker efforts take less
  time. Only blocks whose pixels are not all opaque change.
- `Effort::Fast` fits a block with alpha the three ways it predicts best,
  where it fitted two at most. It could score below `Effort::Faster` on
  textures with alpha, by up to 5.1 dB. Now it does on few, by 0.15 dB at
  most, or 0.4 dB with exact extremes. Textures with alpha gain 0.1 dB of
  PSNR at the median, and take about a third longer to encode.
- An escalation (`Settings::with_escalation`) to `Effort::Fast` or
  `Effort::Default` brings more blocks within the threshold. Where the block
  with the least error is over it, the encoder now keeps the best of the
  other ways it fitted the block that is within it, if there is one. With
  `Effort::Fastest` escalating to `Effort::Default`, 81 more of 2,898
  textures from a viewer's cache pass that viewer's check, at most 1% of the
  blocks over 16 on each larger mip level: 78.3% of them, from 75.5%. The
  two efforts can now escalate to themselves too, which used to change
  nothing. A new block is kept if it is within the threshold, or if its error
  is lower, so a block's squared error can now grow: that took at most 0.4 dB
  off a texture's PSNR, and 0.003 dB at the median. The blocks an escalation
  writes differ from 0.1.0's.
- An encode under weights that count nothing, `Metric::Weights([0, 0, 0, 0])`,
  returns the new `Error::Weights`. It used to succeed, with an error of 0 and
  blocks fitted to nothing. For BC1, red, green or blue needs a weight.
- RDO is now behind the `unstable-rdo` feature, because it's still being
  tuned: `Settings::with_rdo`, `Settings::without_rdo`, `Settings::rdo`,
  `bc7::Rdo` and `Report::rewritten` need it. The feature isn't covered by
  semantic versioning, so RDO's blocks and API may change, or go, in any
  release. Turn the feature on to keep using RDO, which writes the same
  blocks as before. Without it, the library leaves RDO's code out.
  `unstable-measure` turns it on.
- `Settings` and `Report` print `rdo` and `rewritten` with `{:?}` only
  where they are set, so turning `unstable-rdo` on changes nothing
  printed.

### Fixed

- `bc7::Block::order_anchors` keeps the pixels of every block, as it says. It
  changed them for a block of mode 5 with `index_selector` set, and for one of
  mode 1 whose two P-bits differ. `Block::parse` gives neither.

## [0.1.0] - 2026-12-18

The first release.

### Added

#### Decoding

- Decoders for BC1 (with and without alpha), BC2, BC3, BC4 and BC5
  (unsigned and signed), BC6H (unsigned and signed) and BC7.
- `decode` and `Decoder::decode` turn rows of blocks of a `Format` into
  pixels of a `PixelFormat` (`PixelsMut`), at any width, height and
  stride. Blocks at the right and bottom edges are cropped to the image.
  A pair of formats that doesn't decode is rejected with `Error::Format`
  before anything is written.
- `Decoder::new` is the fast SIMD decoder, at the best instruction set
  the machine has (`Level`, `Decoder::at`). `Decoder::reference` follows
  the specification one field at a time. Under every profile, the fast
  decoder gives the reference decoder's bytes at every instruction set,
  with `std` and without, on every platform.
- `Profile` chooses how BC1 to BC5 round (`Decoder::with_profile`):
  - `Profile::Exact`, the default, works out each exact value and rounds
    it once to the output.
  - `Profile::Amd` and `Profile::Nvidia` match a Radeon (RDNA 2) and a
    GeForce RTX 4080 on every value of BC1 to BC5, floats bit for bit,
    through Vulkan and Direct3D 12.
  - `Profile::Intel` matches the integrated graphics of an Alder Lake-N
    and a Comet Lake, through Vulkan on Linux.
- BC6H and BC7 decode exactly, as their specifications' integer steps
  give, under every profile. BC6H decodes to `Rgba16f` and `Rgba32f`
  with alpha 1.0, and a signed value that scales to zero is +0, as GPUs
  give it. BC7 decodes to `Rgba8` and `Bgra8`.
- A three-colour BC1 block's black is opaque in `Format::Bc1Rgb` and
  transparent in `Format::Bc1Rgba`.

#### Formats and buffers

- `Format::block_size` gives a format's block size, 4×4 pixels for every
  format here. `Format::blocks_len`, `PixelFormat::row_bytes` and
  `PixelFormat::len` size buffers by the same sums a decode checks.
  `Format::pixel_formats` and `Format::decodes_to` say what a format
  decodes to.
- `Format` converts to and from the codes that containers name formats
  by: `from_vk_format` and `to_vk_format` for Vulkan's `VkFormat` (KTX2),
  `from_dxgi_format` and `to_dxgi_format` for `DXGI_FORMAT` (DDS), and
  `from_dds_four_cc` and `to_dds_four_cc` for older DDS files' FourCCs.
  `ATI1` and `BC5U` are read as BC4 and BC5 unsigned, alongside the
  `BC4U` and `ATI2` that are written. `Transfer` says whether a code is a
  format's sRGB form, which a decode leaves to the caller.

#### BC7 encoding

- The `bc7` module holds what belongs to BC7 alone: the encoder,
  `bc7::Encoder`, with `bc7::Settings`, `bc7::Report`, `bc7::Rdo`,
  `bc7::Job` and `bc7::Scratch`, and the block types. `bc7::Block` holds
  a block's fields, with `Block::parse` and `Block::pack` to convert to
  and from its 16 bytes. `bc7::Choice` says how a block is coded: its
  mode, and the mode's partition, or its rotation and index selection.
  Types that any format's encoder may use are at the crate root:
  `Effort`, `Metric`, `Pixels`, `Level` and `Error`.
- `bc7::Encoder` encodes RGBA8, BGRA8 or RGB8 pixels (`Pixels`) at any
  width and height, at five efforts (`Effort`). `Fastest` and `Faster`
  estimate how to code each block from a few statistics of its pixels;
  `Fast` and `Default` predict the best one or few ways and fit each
  directly by least squares. All four run in SIMD code, 16 blocks at a
  time.
  `Reference` tries every way, each fitted as well as scalar code can,
  and is the yardstick the others are measured against.
- `Encoder::encode` chooses how to code each block itself, and
  `Job::choices` takes the choices it's given. The same pixels make
  the same bytes at every instruction set and on every machine, with
  `std` and without, with the same version of pnblock and the same
  settings; a later release may write different, better blocks.
  `Encoder::at` pins an encoder to one instruction set.
- `bc7::Settings` is a `Copy` value, built with its `with_*` methods and
  read with a getter for each. Its default is
  `Settings::new(Effort::Default)`, and `Settings::with_effort` changes
  the effort alone. `Settings::without_threshold`, `without_escalation`
  and `without_rdo` clear what their `with_*` methods set. `Effort`
  defaults to `Effort::Default`, and efforts compare in the order of the
  work they do, from `Fastest` to `Reference`. Each effort's value as an
  integer never changes: `Fastest` is 0, `Faster` 1, `Fast` 2, `Default`
  3 and `Reference` 8, which leaves room for efforts added later.
- `Pixels::new` takes the pixels' `PixelFormat`, and `Pixels::rgba8`,
  `Pixels::bgra8` and `Pixels::rgb8` are shorthands for the three the
  encoder reads. Pixels of another format are rejected with
  `Error::Source`.
- `Metric` sets how an encode counts error: `Metric::Uniform`, every
  channel alike; `Metric::Weights`, a weight for each channel, relative
  to the uniform metric; or `Metric::Perceptual`, for colour textures,
  which weighs colour in opaque blocks as it's seen, with weights tuned
  for each effort.
- The `Report` holds the error of the blocks as they decode, the worst
  block and the number of blocks in each mode, and can be merged across
  bands. The error is in the metric's own unit, and the report doesn't
  record the metric. Reports made under different metrics, different
  weights, or different efforts under `Metric::Perceptual` can't be
  compared or added up.
- `Settings::with_threshold` counts the blocks that decode further than a
  threshold from their pixels, and `Settings::with_escalation` re-encodes
  those at another effort. `Settings::with_clear_color_ignored(true)`
  leaves the colour of clear pixels out of the threshold, and
  `Settings::with_alpha_counts(true)` counts the pixels by their alpha.
  `Report::over` returns the count of blocks over, and `Report::alpha`
  the pixels by alpha as a `bc7::AlphaCounts`, with `clear`, `opaque`
  and `partial` counts. Each is `None` when the settings don't ask for
  it, so `Some(0)` always means a count was made. A merged report gives
  `None` if some of its blocks weren't counted.
- `Settings::with_exact_extremes(true)` decodes every pixel whose alpha
  is 0 or 255 to exactly that, at every effort: for alpha testing, for
  telling clear pixels from opaque ones, and for premultiplied edges.
- `Settings::with_rdo` adds a rate-distortion optimisation (RDO) pass,
  for blocks kept in a compressed cache. After Zstandard at level 3, the
  blocks came to 0.86 to 0.96 of their size without it, depending on the
  set, effort and metric. `Rdo::Standard` uses each effort's own setting,
  and `Rdo::NormalMap` uses `Fastest`'s at every effort, which keeps more
  of a normal map's angles. A row of blocks the encode made exact is left
  as it is, and so is a block of one colour. A block with alpha is never
  coded in a mode that stores none. `Report::rewritten` counts the blocks
  the pass changed, and is `None` without the pass.
- `Encoder::job` starts an encode with options, a `bc7::Job`. Its
  methods add them in any mix, and `Job::encode` runs it:
  - `Job::scratch` keeps the encoder's working memory in a `Scratch` from
    one encode to the next, instead of on the stack. In an optimised
    x86-64 build, an encode then takes about 40 KB of stack, or 50 KB
    with an escalation, against up to 230 KB without. `Scratch`'s docs
    give each effort's figures, and the thread sizes to allow.
    `Scratch::boxed`, with `std`, puts one on the heap.
  - `Job::below` encodes a band of rows below the row of blocks above it,
    so bands encoded one below another give the whole image's blocks and
    report. A row above of another width is rejected with `Error::Above`.
  - `Job::choices` codes each block as the `bc7::Choice` given for it
    says. Choices of the wrong count are rejected with `Error::Choices`.
    Its working memory is always on the stack: about 120 KB at `Fastest`
    and `Faster`, and up to 190 KB at `Fast` and `Default`.

#### General

- Needs Rust 1.89 or later and a little-endian target. Licensed under
  MIT or Apache-2.0.
- `Error` says why a decode or an encode was refused. It and each of its
  variants are `#[non_exhaustive]`, so a later release can add variants
  and fields: match a variant's fields with `..`. `Error::Stride` gives
  the length of a row in bytes, and `Error::Pixels` is the one error for
  pixels too short for the image, whether to decode into or to encode.
- Every public type is `Send`, `Sync` and `Unpin`, and all but `Job` and
  `PixelsMut` are `UnwindSafe` and `RefUnwindSafe`. Tests hold them to
  it.
- `Pixels`, `PixelsMut`, `Encoder` and `Job` print briefly with `{:?}`,
  however large the image. `Pixels` and `PixelsMut` show their width,
  height, stride, pixel format and buffer length, never the bytes.
  `Encoder` shows its `Settings` and its `Level`, as `Decoder` does, and
  `Job` its encoder, its pixels and the length of each buffer it holds.
- The crate is `no_std` without its `std` feature, has no `unsafe` code,
  starts no threads, and allocates nothing except the box
  `Scratch::boxed` makes.
- The `unstable-measure` feature exposes hooks into the encoder for the
  repository's own tools. It also needs `--cfg pnblock_unstable` in
  `RUSTFLAGS`, which a crate that depends on pnblock can't set. The
  feature and its hooks aren't covered by semantic versioning, and may
  change, or go, in any release.

[Unreleased]: https://github.com/AlchemyViewer/pnblock/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/AlchemyViewer/pnblock/releases/tag/v0.1.0
