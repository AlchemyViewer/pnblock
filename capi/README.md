# pnblock-capi

The C API of [pnblock](https://crates.io/crates/pnblock): decoders for
every BC texture format (BC1 to BC7), and a BC7 encoder.

```sh
cargo build --package pnblock-capi --release
```

writes the static and shared libraries to `target/release`. The header is
[`include/pnblock.h`](include/pnblock.h), which documents every function.
To install the library as `pnblock`, with its header and a pkg-config file,
use [cargo-c]:

```sh
cargo cinstall --package pnblock-capi --release --prefix /usr/local
```

A first call, from C:

```c
#include <pnblock.h>

/* Decodes a BC7 image into RGBA8 rows packed together. */
pnblock_status decode(const uint8_t *blocks, size_t size, uint32_t width,
                      uint32_t height, uint8_t *rgba, size_t rgba_size) {
    pnblock_pixels_mut out = {0};
    out.struct_size = sizeof out;
    out.data = rgba;
    out.size = rgba_size;
    out.width = width;
    out.height = height;
    out.format = PNBLOCK_PIXELS_RGBA8;
    return pnblock_decode(PNBLOCK_FORMAT_BC7, blocks, size, &out, NULL);
}
```

An application that also links another Rust library's C API builds both
into one library, from a crate of its own that depends on each.

| Feature | What it adds |
|---|---|
| `encode` (default) | The BC7 encoder: the `pnblock_bc7_` functions. |

The library builds for 64-bit little-endian targets.

## Licence

MIT OR Apache-2.0.

[cargo-c]: https://github.com/lu-zero/cargo-c
