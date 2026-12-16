# Contributing

## Checks

CI runs the checks below on a pinned stable compiler, Rust 1.100.0
(`RUST_TOOLCHAIN` in `.github/workflows/ci.yml`), so that a new lint
fails only the change that moves to it; the MSRV job runs 1.89, and the
fuzz and docs.rs jobs nightly.

The crate builds without `std` and has measuring hooks behind
`unstable-measure`, which the plain build leaves off, so it is linted four
ways. Tests build in the `ci` profile, optimised a little, with debug
assertions and overflow checks on. Without `std` the tests run as the
target's instruction sets alone have them, on x86-64 the scalar code, and
their digests hold it to the same bytes; the encoder's tests run again
with the measuring hooks, which one of them checks:

```
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features unstable-measure -- -D warnings
cargo clippy --lib --no-default-features -- -D warnings
cargo clippy --lib --no-default-features --features unstable-measure -- -D warnings
cargo nextest run --cargo-profile ci
cargo nextest run --no-default-features --cargo-profile ci
cargo nextest run --cargo-profile ci --features unstable-measure --test encode
cargo test --doc --profile ci
```

It builds for a target with no operating system, and is linted for
WebAssembly without its 128-bit SIMD and with it, where the code for
other architectures is left out:

```
cargo build --lib --no-default-features --target thumbv7em-none-eabihf
cargo clippy --lib --no-default-features --target wasm32-unknown-unknown -- -D warnings
RUSTFLAGS='-C target-feature=+simd128' cargo clippy --lib --no-default-features --target wasm32-unknown-unknown -- -D warnings
```

It is linted for 32-bit x86, whose kernels are x86-64's but where only
x86-64 has an instruction, and refuses to build for a big-endian target:
the last command fails with "pnblock builds for little-endian targets
only".

```
cargo clippy --all-targets --target i686-unknown-linux-gnu -- -D warnings
cargo clippy --lib --no-default-features --target i686-unknown-linux-gnu -- -D warnings
cargo check --lib --target s390x-unknown-linux-gnu
```

The fuzz targets and the GPU check are workspaces of their own, which the
commands above do not reach. They build on stable, and are formatted and
linted on their own:

```
cargo fmt --check --manifest-path fuzz/Cargo.toml
cargo fmt --check --manifest-path gpu-check/Cargo.toml
cargo clippy --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path gpu-check/Cargo.toml --all-targets -- -D warnings
```

The tests that hold an unoptimised build's stack frames to a main
thread's stack, or half of it, run again unoptimised, as a debug build of
a program that encodes on its main thread is:

```
cargo nextest run --lib -E 'test(/main_threads_stack$/)'
```

The oldest compiler the crate supports, Rust 1.89, checks it with `std`
and without:

```
cargo +1.89 check --all-targets
cargo +1.89 check --all-targets --no-default-features
```

The long sweeps, the fast decoder against its reference on four million
blocks at every instruction set the machine has, and the reference
encoder over made-up images of every kind, run in release, in CI on
x86-64 and on AArch64:

```
cargo test --release --lib _at_length -- --ignored
cargo test --release --test encode _at_length -- --ignored
```

## Releases

The decoders and the encoder have code that runs only at AVX-512, and
CI's hosted x86-64 runners have it or not by the machine a run lands on
(its log lists the levels the tests ran at). So before each release, the
tests and the long sweeps run on a machine whose levels include `Avx512`,
which takes AVX-512 with the extensions Ice Lake brought to it: an AMD
Zen 4 or later, say, or an Intel Xeon from Ice Lake on. The first command
lists the levels:

```
cargo run --example levels
cargo nextest run --cargo-profile ci
cargo test --release --lib _at_length -- --ignored
cargo test --release --test encode _at_length -- --ignored
```

The release's annotated tag records the run: the commit, the machine's
processor, the levels printed, and that every test passed.

## Fuzzing

`fuzz/` holds [cargo-fuzz] targets in a workspace of its own. Fuzzing
needs a nightly toolchain:

```
cd fuzz
cargo +nightly fuzz run -O blocks -- -timeout=20 -rss_limit_mb=4096
```

CI runs each target for 45 seconds, from the corpus its last run to pass
left in the cache and a seed of its own, which its log prints, as here
with the seed in place of `SEED`. A failing input is kept as an artifact
of the run, which `cargo +nightly fuzz run <target> <input>` replays.

```
for target in bc7 blocks encode; do
  cargo +nightly fuzz run "$target" -- -max_total_time=45 -seed=SEED -timeout=60 -rss_limit_mb=4096
done
```

Each target reads its input as follows:

| Target | Input | Checks |
|---|---|---|
| `bc7` | Byte 0: bits 0-4 the image's width less 1, bits 5-7 the bytes a row's stride runs past it. Byte 1: bit 0 BGRA rather than RGBA, bits 1-2 the rows cut from the last row of blocks, bits 3-5 the bytes the buffer runs past the image, bit 6 sizes of the input's own. The rest: BC7 blocks, sixteen bytes each, as many whole rows of them as there are. With sizes of its own, byte 0 is not read, and the sizes follow byte 1 (below) | `pnblock`'s fast decoder, at every instruction set the machine has, gives the pixels its reference decoder gives and writes no byte outside the image; a block's fields (`Block::parse`) pack back to its bytes and decode to its pixels, and only a first byte of 0 has none |
| `blocks` | Byte 0: the format, of the eleven in `Format`'s order, modulo 11. Byte 1: bits 0-3 the pixel format among those the format decodes to, modulo their count, bits 4-5 the profile (exact, Intel, AMD, NVIDIA). Byte 2: bits 0-4 the image's width less 1, bits 5-7 what a row's stride runs past it. Byte 3: bits 0-1 the rows cut from the last row of blocks, bits 2-4 the bytes the buffer runs past the image, bit 5 the stride's excess in bytes rather than pixels, bit 6 sizes of the input's own. The rest: the blocks, as many whole rows of them as there are. With sizes of its own, byte 1's bits 0-3 choose among every pixel format, the format's or not, modulo 11, byte 2 is not read, and the sizes follow byte 3 (below) | `pnblock`'s fast decoder, at every instruction set the machine has, gives the pixels its reference decoder gives under the profile, for every format and pixel format, and no decode writes a byte outside the image |
| `encode` | Byte 0: bits 0-4 the image's width (0 to 31), bits 5-7 the bytes a row's stride runs past it. Byte 1: bits 0-4 the height (0 to 31), bits 5-6 the pixel order (RGBA, BGRA, RGB, RGBA), bit 7 the bands' block rows less 1. Byte 2: bits 0-2 the effort, in `Effort`'s order modulo 5, bits 3-4 the metric (uniform, perceptual, weights, weights), bits 5-6 the pass for size (none, `Rdo::Standard`, `Rdo::NormalMap`, none), bit 7 exact extremes. Byte 3: bit 0 a threshold, bit 1 an escalation, bits 2-4 its effort, bit 5 the alpha counts, bit 6 the clear colour ignored. Byte 4: the threshold. Byte 5: bits 0-2 the `Level` the scratch's and the bands' encodes are held to (0 the machine's best, then `Level`'s order), bits 3-5 sizes that do not agree (1 the pixels a byte short, 2 the stride a byte short, 3 a block too few, 4 a block too many), bits 6-7 the bytes the buffer runs past the image. Byte 6: a step. Byte 7: the flat blocks, block `n` where bit `n % 8` is set. Bytes 8-15: the weights, red, green, blue, alpha, two bytes each, little-endian. The rest: the pixels, repeated to fill the buffer, each copy with the step added to every byte of the copy before, and then each flat block's pixels all its top left one. The reference effort encodes only an image of one block or two; of more, the default effort does | The encode refuses sizes that do not agree with the documented `Error`, writing nothing, or writes blocks of which none is the reserved one, each packing back to its bytes (`Block::parse`, `pack`); the report gives their error by the metric as `pnblock::decode` decodes them, the worst, the pixels, the modes, the blocks over the threshold and the alpha by class; a block whose pixels are all opaque decodes opaque at each of them where alpha has weight; with exact extremes each alpha of 0 or 255 decodes exactly; without the pass for size, a block of one colour decodes to it exactly, always as the same bytes, and only a block whose pixels are all opaque is in a mode without alpha. `encode`, `encode_with` (the scratch reused from input to input, the bytes outside the image changed), bands written with `encode_below`, and every `Level` the machine has give the same blocks and report |

With sizes of its own, `bc7` and `blocks` read, after the bytes above,
the image's width and height, four bytes each, its stride, eight, and the
buffer's length, two, all little-endian, and then a byte whose bit 0 cuts
the blocks to as many as the image takes, where the input has that many;
the rest is the blocks, of any length. The sizes need not agree with each
other or with the blocks: each decode, the reference's and the fast
decoder's at every instruction set, refuses exactly where the documented
sizes do not hold (`Error::Format`, `Blocks`, `Stride`, `Output`,
`TooLarge`) and then writes nothing, and otherwise writes inside the image
alone; all give the same result and the same bytes.

Corpus directories (`fuzz/corpus/<target>`) are never committed. Any bytes
are blocks, or pixels, so the targets need no seeds. On Windows, a target
that panics saves the input itself (`fuzz_targets/held.rs`), since the
abort there passes every handler libFuzzer saves a crashing input from.

[cargo-fuzz]: https://github.com/rust-fuzz/cargo-fuzz

## GPUs

`gpu-check` decodes BC1 to BC7 blocks on each GPU it finds and holds every
value to pnblock's decoders, saying which `Profile` gives the GPU's BC1 to
BC5 values exactly. It is a workspace of its own, linted in CI but run by
hand, since it needs a GPU; its README says how to run it and how to send
a measurement of a GPU not yet measured:

```
cargo run --release --manifest-path gpu-check/Cargo.toml
```
