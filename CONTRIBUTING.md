# Contributing

## Checks

The crate builds without `std` and has measuring hooks behind
`unstable-measure`, which the plain build leaves off, so it is linted four
ways. Tests build in the `ci` profile, optimised a little, with debug
assertions and overflow checks on:

```
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features unstable-measure -- -D warnings
cargo clippy --lib --no-default-features -- -D warnings
cargo clippy --lib --no-default-features --features unstable-measure -- -D warnings
cargo nextest run --cargo-profile ci
cargo test --doc --profile ci
```

The tests that hold an unoptimised build's stack frames to half a main
thread's stack run again unoptimised, as a debug build of a program that
encodes on its main thread is:

```
cargo nextest run --lib -E 'test(/fit_a_main_threads_stack$/)'
```

The long sweeps, the fast decoder against its reference on four million
blocks at every instruction set the machine has, and the reference
encoder over made-up images of every kind, run in release:

```
cargo test --release --lib _at_length -- --ignored
cargo test --release --test encode _at_length -- --ignored
```

## Fuzzing

`fuzz/` holds [cargo-fuzz] targets in a workspace of its own. Fuzzing
needs a nightly toolchain:

```
cd fuzz
cargo +nightly fuzz run -O blocks -- -timeout=20 -rss_limit_mb=4096
```

Each target reads its input as follows:

| Target | Input | Checks |
|---|---|---|
| `bc7` | Byte 0: bits 0-4 the image's width less 1, bits 5-7 the bytes a row's stride runs past it. Byte 1: bit 0 BGRA rather than RGBA, bits 1-2 the rows cut from the last row of blocks, bits 3-5 the bytes the buffer runs past the image. The rest: BC7 blocks, sixteen bytes each, as many whole rows of them as there are | `pnblock`'s fast decoder, at every instruction set the machine has, gives the pixels its reference decoder gives and writes no byte outside the image; a block's fields (`Block::parse`) pack back to its bytes and decode to its pixels, and only a first byte of 0 has none |
| `blocks` | Byte 0: the format, of the eleven in `Format`'s order, modulo 11. Byte 1: bits 0-3 the pixel format among those the format decodes to, modulo their count, bits 4-5 the profile (exact, Intel, AMD, NVIDIA). Byte 2: bits 0-4 the image's width less 1, bits 5-7 the pixels a row's stride runs past it. Byte 3: bits 0-1 the rows cut from the last row of blocks, bits 2-4 the bytes the buffer runs past the image. The rest: the blocks, as many whole rows of them as there are | `pnblock`'s fast decoder, at every instruction set the machine has, gives the pixels its reference decoder gives under the profile, for every format and pixel format, and no decode writes a byte outside the image |

Corpus directories (`fuzz/corpus/<target>`) are never committed. Any bytes
are blocks, so the targets need no seeds. On Windows, a target that panics
saves the input itself (`fuzz_targets/held.rs`), since the abort there
passes every handler libFuzzer saves a crashing input from.

[cargo-fuzz]: https://github.com/rust-fuzz/cargo-fuzz

## GPUs

`gpu-check` decodes BC1 to BC7 blocks on each GPU it finds and holds every
value to pnblock's decoders, saying which `Profile` gives the GPU's BC1 to
BC5 values exactly. It is a workspace of its own, built in CI but run by
hand, since it needs a GPU; its README says how to run it and how to send
a measurement of a GPU not yet measured:

```
cargo run --release --manifest-path gpu-check/Cargo.toml
```
