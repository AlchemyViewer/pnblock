# pnblock-gpu-check

Decodes BC1 to BC7 blocks on every GPU it finds and holds each value the
GPU gives to pnblock's decoders. It is how pnblock's `Profile::Amd` and
`Profile::Nvidia` were checked, and how a GPU from another vendor, or a
driver or generation not yet seen, can be measured.

- **BC1 to BC5:** every endpoint pair of every channel width, with every
  code, about 13 million values. Each `Profile` decodes the same blocks, and
  the report says which profiles give every value the GPU gives, and how
  far the others are.
- **BC6H and BC7:** 131,072 random blocks each, of every mode. Every profile
  decodes them alike, to the formats' exact values, so they are held to
  that.

The GPU reads each texel with `textureLoad` in a compute shader and writes
it as a 32-bit float. pnblock's values are compared as 8-bit levels where
it gives RGBA8 (BC1 to BC3 and BC7), and bit for bit where it gives floats
(BC4 and BC5 to `R32f`/`Rg32f`, BC6H to `Rgba32f`).

## Running it

It is a workspace of its own, not part of pnblock's: it has its own
lockfile, as the fuzz targets do, so its GPU stack stays out of the main
builds. It runs through wgpu on Vulkan, Metal, Direct3D 12 and OpenGL,
wherever the adapter has BC textures and compute shaders.

```sh
cargo run --release --manifest-path gpu-check/Cargo.toml
```

- **Which adapters.** By default every adapter on every backend is checked.
  Pass some text to check only the adapters whose description holds it (any
  case), such as `intel`, `vulkan` or `"arc | dx12"`.
- **Time.** A run over the six adapters of the machine it was written on
  took about a minute, most of it on the software adapter.
- **`--dump FOLDER`** also writes, a folder an adapter, each format's blocks
  (`<format>.blocks`) and the floats the GPU gave (`<format>.f32`: four
  little-endian floats a texel, block by block, texels in rows). These are
  the raw values a new profile is fitted to, about 200 MB an adapter.

## Reading the report

The first line holds the commit the tool was built from, as
`git describe --always --dirty` gave it when it was built: a commit ending
in `-dirty` had changes not yet committed, which the report's values may
owe something to.

Each adapter's report begins with its name, backend, PCI vendor and device
IDs, and driver.

- **"equal to Amd"**: that profile gives every value of the format exactly
  as this GPU does.
- **"no profile equal"**: no profile does. The report names the nearest,
  with an example: the block's bytes, the texel and channel, the GPU's float
  and pnblock's value.
- **"values lie off the 8-bit grid"**: the GPU's BC1 to BC3 values are
  finer than 8 bits, which no RGBA8 decode can match.
- **"only in the sign of zero"**: the GPU gave +0 where pnblock gave -0, or
  the other way round.
- The last line says whether one profile gives every BC1 to BC5 value of
  this GPU, and whether every BC6H and BC7 value equals pnblock's.

The exit status says how the run went, for a script that gates on it:

- **0:** on every adapter checked, one profile gives every value the GPU
  gives, BC1 to BC5, BC6H and BC7.
- **1:** on some adapter no one profile does, even if a value differs only
  in the sign of zero; a line after the reports counts those adapters.
- **2:** the tool could not do what was asked: the arguments were wrong, a
  `--dump` folder could not be made, or no adapter was checked (none
  matched the filter, or each was skipped).

## Sending a measurement

A report for a GPU not yet measured is welcome. Run the tool and keep its
output:

```sh
cargo run --release --manifest-path gpu-check/Cargo.toml > gpu-check.txt
```

The first line holds the commit the tool was built from. Attach the output
to an issue, with the GPU's name and the operating system.

Where no profile matches, a dump of that adapter (`--dump`) shows its
arithmetic; zip it, since the floats pack well. The report and the dump
hold only the GPU's name, IDs and driver version, and values decoded from
blocks the tool makes itself: nothing from the machine's files.

## Measured so far

| GPU | Driver | Backends | BC1 to BC5 |
|---|---|---|---|
| NVIDIA GeForce RTX 4080 (Ada) | 621.14 | Vulkan, Direct3D 12, OpenGL 4.6 | `Nvidia` on every value |
| AMD Radeon integrated graphics (RDNA 2) of a Ryzen 9 9950X3D | 32.0.21045.29003 (Vulkan 26.11.2) | Vulkan, Direct3D 12 | `Amd` on every value |
| Intel Graphics (ADL-N) of an Alder Lake-N | Mesa 25.0.7 (Linux) | Vulkan | `Intel` on every value |
| Intel UHD Graphics (CML GT2) of a Comet Lake | Mesa 25.0.7 (Linux) | Vulkan | `Intel` on every value |
| Microsoft Basic Render Driver (WARP, software) | 10.0.26100.9818 | Direct3D 12 | none: it truncates where the profiles round |

On all of these, BC6H and BC7 equal pnblock on every value.

`Profile::Intel` was written from a public description of Intel's
hardware before any Intel GPU was measured; both measured since equal it.
