# pnblock-gpu-check

This tool decodes BC1 to BC7 blocks on every GPU it can find, and
compares each value the GPU gives with pnblock's decoders. It's how
pnblock's vendor profiles (`Profile::Amd`, `Profile::Apple`,
`Profile::Intel` and `Profile::Nvidia`) were checked, and how you can
measure a GPU, driver or generation we haven't seen yet.

What it checks:

- **BC1 to BC5:** every pair of endpoints at every channel width, with
  every code, about 13 million values. Each `Profile` decodes the same
  blocks, and the report says which profiles give every value the GPU
  gives, and how far off the others are.
- **BC7:** 131,072 random blocks, covering every mode and the reserved
  one. These have exact values, so the profiles differ only in the alpha
  of reserved blocks: 255 for `Apple`, and 0 for the others.
- **BC6H:** 131,072 random blocks, covering every mode, unsigned and then
  signed. Every profile decodes these the same way, to the format's exact
  values, so the GPU is compared against those.

The GPU reads each texel with `textureLoad` in a compute shader and
writes it out as a 32-bit float. Where pnblock gives RGBA8 (BC1 to BC3
and BC7), values are compared as 8-bit levels. Where it gives floats (BC4
and BC5 to `R32f` and `Rg32f`, BC6H to `Rgba32f`), they're compared bit
for bit.

## Running it

```sh
cargo run --release --manifest-path gpu-check/Cargo.toml
```

The tool is a workspace of its own, separate from pnblock's, with its own
lockfile, just like the fuzz targets. That keeps its GPU stack out of
pnblock's builds. It runs through wgpu on Vulkan, Metal, Direct3D 12 and
OpenGL, on any adapter that supports BC textures and compute shaders.

- **Choosing adapters.** By default it checks every adapter on every
  backend. To check only some, pass text to match against the adapter's
  description, in any case: for example `intel`, `vulkan` or
  `"arc | dx12"`.
- **How long it takes.** A run over the six adapters of the machine it
  was written on took about a minute, mostly on the software adapter.
- **`--dump FOLDER`** also writes each format's blocks
  (`<format>.blocks`) and the floats the GPU gave (`<format>.f32`: four
  little-endian floats per texel, block by block, with the texels in
  rows), in a folder for each adapter. These raw values are what a new
  profile would be fitted to. Expect about 200 MB per adapter.

## Reading the report

The first line shows the commit the tool was built from, as
`git describe --always --dirty` gave it at build time. A commit ending in
`-dirty` had uncommitted changes, which may have affected the results.

Each adapter's report starts with its name, backend, PCI vendor and
device IDs, and driver. Then, for each format:

- **"equal to Amd"** means that profile gives every value of the format
  exactly as this GPU does.
- **"no profile equal"** means none does. The report names the closest,
  with an example: the block's bytes, the texel and channel, the GPU's
  float and pnblock's value.
- **"values lie off the 8-bit grid"** means the GPU's BC1 to BC3 values
  are finer than 8 bits, which no RGBA8 decode can match.
- **"only in the sign of zero"** means the GPU gave +0 where pnblock gave
  -0, or the other way round.

The last line for each adapter says whether one profile gives every BC1
to BC5 and BC7 value of the GPU, and whether every BC6H value matches
pnblock's.

The exit status tells a script how the run went:

- **0:** on every adapter checked, one profile gives every value the GPU
  gives, for BC1 to BC5, BC6H and BC7.
- **1:** on at least one adapter, no single profile does, even if a value
  differs only in the sign of zero. A line after the reports counts those
  adapters.
- **2:** the tool couldn't do what was asked. The arguments were wrong, a
  `--dump` folder couldn't be created, or no adapter was checked (none
  matched the filter, or each was skipped).

## Sending a measurement

We'd love a report from any GPU that isn't in the table below. Run the
tool and save its output:

```sh
cargo run --release --manifest-path gpu-check/Cargo.toml > gpu-check.txt
```

Then attach the output to an issue, along with the GPU's name and your
operating system. The first line already records the commit the tool was
built from.

If no profile matches, a dump of that adapter (`--dump`) shows its
arithmetic. Please zip it; the floats compress well. The report and the
dump hold only the GPU's name, IDs and driver version, and values decoded
from blocks the tool makes itself. Nothing from your machine's files is
included.

## Measured so far

| GPU | Driver | Backends | BC1 to BC5 and BC7 |
|---|---|---|---|
| NVIDIA GeForce RTX 4080 (Ada) | 621.14 | Vulkan, Direct3D 12, OpenGL 4.6 | `Nvidia` on every value |
| AMD Radeon integrated graphics (RDNA 2) of a Ryzen 9 9950X3D | 32.0.21045.29003 (Vulkan 26.11.2) | Vulkan, Direct3D 12 | `Amd` on every value |
| Intel Graphics (ADL-N) of an Alder Lake-N | Mesa 25.0.7 (Linux) | Vulkan | `Intel` on every value |
| Intel UHD Graphics (CML GT2) of a Comet Lake | Mesa 25.0.7 (Linux) | Vulkan | `Intel` on every value |
| Apple M1 (G13G B1) | Not recorded | Vulkan, OpenGL | `Apple` on every value |
| Apple M2 Max | Not reported by Metal | Metal | `Apple` on every value |
| Microsoft Basic Render Driver (WARP, software) | 10.0.26100.9818 | Direct3D 12 | None: it truncates where the profiles round BC1 to BC5 |

On all of these, BC6H matches pnblock on every value, and so does BC7 in
every mode but the reserved one, which is opaque black on Apple's GPUs
and transparent black on the others.

`Profile::Intel` was written from a public description of Intel's
hardware before any Intel GPU was measured. Both Intel GPUs measured
since match it.

`Profile::Apple` was written from dumps of the two Apple GPUs, which gave
the same bytes for every format on all three backends.
