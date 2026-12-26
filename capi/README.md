# pnblock-capi

**The C and C++ API of [pnblock]:** fast, exact decoders for every BC
texture format (BC1 to BC7), and encoders for all of them. It builds a static
and a shared library, with one header, `pnblock.h`.

- **[The guide](docs/c-api.md)** shows how to build, link and use it, with
  an example of each task.
- **[The header](include/pnblock.h)** documents every function and struct.

## Building

```sh
cargo build --package pnblock-capi --release
```

This writes the static and shared libraries to `target/release`. To install
the library as `pnblock`, with its header and a pkg-config file, use
[cargo-c]:

```sh
cargo cinstall --package pnblock-capi --release --prefix /usr/local
```

The library builds for 64-bit little-endian targets. Three Cargo features
change what it holds:

| Feature | What it adds |
|---|---|
| `encode` (on by default) | The encoders: `pnblock_encode`, `pnblock_encodes_from`, and the `pnblock_s3tc_`, `pnblock_rgtc_`, `pnblock_bc6h_`, `pnblock_bc7_` and `pnblock_pool_` functions. |
| `parallel` | Threads for a `pnblock_pool`, so that one encode can run on several. Without it, a pool's encodes run on the calling thread. |
| `unstable-rdo` | RDO in the BC7 encoder (`pnblock_rdo`). It's still being tuned, so it isn't covered by the API's promises: the blocks it writes may change, or RDO may go, in any release. Without it, an encode that asks for RDO fails with `PNBLOCK_UNSUPPORTED`. |

If your program also links another Rust library's C API, build both into
one library. The guide [shows how](docs/c-api.md#beside-another-rust-library).

## A first call

```c
#include <pnblock.h>
#include <string.h>

/* Decodes a BC7 image into RGBA8 rows packed together. */
static pnblock_status decode_bc7(const uint8_t *blocks, size_t blocks_size,
                                 uint32_t width, uint32_t height,
                                 uint8_t *rgba, size_t rgba_size) {
    pnblock_pixels_mut out;
    memset(&out, 0, sizeof out);
    out.struct_size = sizeof out;
    out.data = rgba;
    out.size = rgba_size;
    out.width = width;
    out.height = height;
    out.format = PNBLOCK_PIXELS_RGBA8;
    return pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, blocks_size, &out, NULL);
}
```

## Licence

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE)
or the [MIT license](LICENSE-MIT), at your option.

[cargo-c]: https://github.com/lu-zero/cargo-c
[pnblock]: https://crates.io/crates/pnblock
