# pnblock-capi

The C API of [pnblock](https://crates.io/crates/pnblock): decoders for
every BC texture format (BC1 to BC7), and a BC7 encoder.

```sh
cargo build --package pnblock-capi --release
```

writes the static and shared libraries to `target/release`.

An application that also links another Rust library's C API builds both
into one library, from a crate of its own that depends on each.

| Feature | What it adds |
|---|---|
| `encode` (default) | The BC7 encoder: the `pnblock_bc7_` functions. |

The library builds for 64-bit little-endian targets.

## Licence

MIT OR Apache-2.0.
