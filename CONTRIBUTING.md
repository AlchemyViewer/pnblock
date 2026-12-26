# Contributing

Thanks for helping with pnblock. Bug reports, GPU measurements,
documentation fixes and code are all welcome.

- **Found a bug?** Open an issue, with the smallest input that shows it
  if you can. For a fuzzing crash, attach the input file.
- **Have a GPU that hasn't been measured yet?** See [GPUs](#gpus) below.
- **Sending code?** Run the [checks](#checks) first. CI runs the same
  ones.

## Checks

CI runs the checks below on every change, and you can run the same
commands locally. They use a pinned stable compiler, Rust 1.100.0
(`RUST_TOOLCHAIN` in `.github/workflows/ci.yml`), so a new lint fails only
the change that moves to it. The MSRV job uses the `rust-version` in
`Cargo.toml`, and the Miri, AddressSanitizer, fuzz and docs.rs jobs use
nightly.

### Lints and tests

The crate builds with and without `std`, has RDO behind the
`unstable-rdo` feature and measuring hooks behind the `unstable-measure`
feature, which turns RDO on too, and spreads an encode over a thread pool
with the `parallel` feature, so clippy runs six ways. The measuring hooks
also need `--cfg pnblock_unstable` in `RUSTFLAGS`, and the crate refuses
to build without it. The tests run with `parallel` and `unstable-rdo` on,
which add the threaded encode, RDO and their tests. Tests build in the
`ci` profile: lightly optimised, with debug assertions and overflow checks
on.

Without `std`, the crate can only use the instruction sets the target
enables (on x86-64, SSE2, which every x86-64 processor has), and the
tests' digests check that it still gives the same bytes. That run is
without RDO, as is one of the doctest runs, so the code and docs that
build without it are tested too. The encoder's tests run once more with
the measuring hooks, which one of them checks.

Without the `encode` feature, the crate has its decoders alone, and takes
about a quarter of the time to build in release. `--no-default-features`
turns off both `std` and `encode`, so a command about one of them turns the
other back on. Something only the encoders use needs
`#[cfg(feature = "encode")]`, or the build without them warns that nothing
uses it.

```
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
RUSTFLAGS='--cfg pnblock_unstable' cargo clippy --all-targets --features unstable-measure -- -D warnings
cargo clippy --all-targets --features parallel -- -D warnings
cargo clippy --all-targets --features parallel,unstable-rdo -- -D warnings
cargo clippy --lib --no-default-features --features encode -- -D warnings
RUSTFLAGS='--cfg pnblock_unstable' cargo clippy --lib --no-default-features --features unstable-measure -- -D warnings
cargo clippy --all-targets --no-default-features --features std -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings
cargo nextest run --cargo-profile ci --features parallel,unstable-rdo
cargo nextest run --no-default-features --features encode --cargo-profile ci
RUSTFLAGS='--cfg pnblock_unstable' cargo nextest run --cargo-profile ci --features unstable-measure --test encode
cargo test --doc --profile ci --features parallel,unstable-rdo
cargo test --doc --profile ci --features parallel
cargo test --doc --profile ci --no-default-features --features encode
cargo test --doc --profile ci --no-default-features --features std
```

The tests that claim something of any input draw new inputs every run, so
a failure can come from code your change never touched. Both kinds say how
to repeat one:

- The integration tests' properties use [proptest], which prints the
  smallest case it found to fail and adds its seed to a
  `proptest-regressions` file. Commit that file with the fix.
- The unit tests make their inputs from a seed of the run's own, which a
  test that fails shows as `PNBLOCK_SEED=<number>`. Set it to run the same
  inputs again:

  ```
  PNBLOCK_SEED=<number> cargo nextest run --cargo-profile ci --lib <test>
  ```

  A new test takes its seed from `fresh` (`src/testing.rs`), unless what
  it checks holds only of chosen inputs.

The crate shares a workspace with its C API, `pnblock-capi` in `capi/`,
and with `xtask`, which holds the repository's development tasks (`cargo
xtask help` lists them). A command run at the root is about the crate
alone, unless it names another package. The C API builds with the
encoder, with threads for its pools and RDO too (its own `parallel` and
`unstable-rdo` features), and without the encoder:

```
cargo clippy --package pnblock-capi --all-targets -- -D warnings
cargo clippy --package pnblock-capi --all-targets --features parallel,unstable-rdo -- -D warnings
cargo clippy --package pnblock-capi --all-targets --no-default-features -- -D warnings
cargo nextest run --package pnblock-capi --cargo-profile ci
cargo nextest run --package pnblock-capi --cargo-profile ci --features parallel,unstable-rdo
cargo nextest run --package pnblock-capi --cargo-profile ci --no-default-features
cargo clippy --package xtask --all-targets -- -D warnings
cargo test --package xtask
```

pnblock itself has no `unsafe` code, and its C API has only what a C
interface needs. Each `unsafe` block there carries a `// SAFETY:` comment
that says why it holds.

The C API's header, `capi/include/pnblock.h`, is generated from its
source and committed: after a change to the C API, run `cargo xtask
header`. A C program, `capi/ctest/pnblock_test.c`, calls every function in
it and checks every struct's layout. `cargo xtask c-test` compiles it as C
and as C++ with the platform's compiler, links it to a release build of
the static library with RDO and runs it, and fails if the header declares a
function it doesn't call. `--parallel` builds the library with threads for
its pools too. `--ci` builds it in the `ci` profile, not release, and uses
the build that the C API's tests made with the same features, so after
those tests it takes seconds rather than minutes:

```
cargo xtask header --check
cargo xtask c-test --ci --parallel
cargo xtask c-test
cargo xtask c-test --parallel
cargo xtask c-test --decoders
```

`cargo xtask c-test` also runs a second program, `capi/ctest/guide.c`, which
holds the C examples of the C API's guide (`capi/docs/c-api.md`) and its
README. It fails if a page has an example that the program doesn't, so
change an example in both places. It fails too if the guide doesn't mention
a function that the header declares.

`pnblock_test.c` holds blocks and pixels to digests that the C API's Rust
tests also hold, so a change to what the encoder writes moves both. The C
API's `unsafe` code has [checks of its own](#the-c-apis-unsafe-code).

The JavaScript package, `pnblock-wasm` in `wasm/`, is built by `cargo xtask
wasm`. It builds the crate for `wasm32-unknown-unknown` in the `wasm`
profile, with 128-bit SIMD turned on, since WebAssembly can't choose at run
time. It does so twice, with the encoder and without, then writes the
package to `target/wasm/pkg` with wasm-bindgen. `--unstable-rdo` builds the
encoder with RDO, and `--test` runs its Node tests. You need:

- the target: `rustup target add wasm32-unknown-unknown`;
- `wasm-bindgen-cli` at the version of `wasm-bindgen` that `Cargo.lock`
  holds, which the command checks:
  `cargo install wasm-bindgen-cli --version <that version> --locked`;
- Node, for the tests and for `npx`, which fetches TypeScript's compiler to
  check the package's types.

```
cargo clippy --package pnblock-wasm --all-targets --target wasm32-unknown-unknown -- -D warnings
cargo clippy --package pnblock-wasm --all-targets --target wasm32-unknown-unknown --features unstable-rdo -- -D warnings
cargo clippy --package pnblock-wasm --all-targets --target wasm32-unknown-unknown --no-default-features -- -D warnings
cargo test --package pnblock-wasm --profile ci --features unstable-rdo
cargo xtask wasm --test
cargo xtask wasm --test --unstable-rdo
npx --package typescript@7.1.2 tsc --project wasm/tests/types/tsconfig.json
```

The Node tests hold the package to the digests in `wasm/tests/digests.txt`,
leaving out RDO's where the package has none, and the crate's Rust test
holds those to the Rust API. After a change to what the encoder writes,
`PNBLOCK_BLESS=1 cargo test --package pnblock-wasm --features
unstable-rdo` writes them again. Keep the names the package exports, types
included, apart from those of pnj2k's package: wasm-bindgen refuses to
build one module of two crates that share one.

They also run every JavaScript example in `wasm/README.md`, each as a module
of its own. An example that uses something neither the package nor Node has,
such as a canvas, needs a stand-in for it in `wasm/tests/readme.test.mjs`.

The measuring hooks' feature without the cfg should fail, with
"pnblock's `unstable-measure` feature also needs `--cfg pnblock_unstable`":

```
cargo check --lib --features unstable-measure
```

A few tests check that an unoptimised build's stack frames fit in a main
thread's stack, or half of one. Optimised builds have smaller frames, so
these tests run again unoptimised, the way a debug build of a program
that encodes on its main thread would:

```
cargo nextest run --lib -E 'test(/main_threads_stack$/)'
```

### Other targets

The crate builds for a target with no operating system. It is linted for
WebAssembly with and without its 128-bit SIMD, where the code for other
architectures is left out:

```
cargo build --lib --no-default-features --features encode --target thumbv7em-none-eabihf
cargo clippy --lib --no-default-features --features encode --target wasm32-unknown-unknown -- -D warnings
RUSTFLAGS='-C target-feature=+simd128' cargo clippy --lib --no-default-features --features encode --target wasm32-unknown-unknown -- -D warnings
```

It is linted for 32-bit x86, which uses x86-64's kernels except where an
instruction exists only on x86-64. It refuses to build for big-endian
targets, so the last command should fail with "pnblock builds for
little-endian targets only":

```
cargo clippy --all-targets --target i686-unknown-linux-gnu -- -D warnings
cargo clippy --lib --no-default-features --features encode --target i686-unknown-linux-gnu -- -D warnings
cargo check --lib --target s390x-unknown-linux-gnu
```

Far smaller images are too large to address on a 32-bit target, so the tests
of such sizes run on one too. Miri runs them, as it needs no 32-bit system
libraries. It takes a nightly toolchain with the `miri` and `rust-src`
components:

```
cargo +nightly miri nextest run --target i686-unknown-linux-gnu -E 'test(/addressed|wrong_size/)'
```

### The docs

CI builds the docs as docs.rs does, and then those of the private items too,
for the links between them. The first command needs a nightly toolchain:

```
RUSTDOCFLAGS='--cfg docsrs -D warnings' cargo +nightly doc --no-deps --features parallel,unstable-rdo
RUSTFLAGS='--cfg pnblock_unstable' RUSTDOCFLAGS='--cfg pnblock_unstable -D warnings -A rustdoc::redundant_explicit_links' cargo doc --no-deps --lib --document-private-items --features parallel,unstable-rdo,unstable-measure
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --lib --document-private-items --package pnblock-capi --package pnblock-wasm
```

### The C API's unsafe code

The C API is the one part of pnblock that ships `unsafe` code, so it has
three checks of its own, all of which CI runs. They need a nightly
toolchain with the `miri` and `rust-src` components:

- **Miri** runs the C API's unit tests and stops at undefined behaviour: a
  pointer used past the bytes it may reach, a write through a borrow that
  has ended, or a read of memory nobody has written. That last one holds a
  promise the header makes, that the memory a call writes can be as
  `malloc` gives it, and the tests with `fresh_memory` in their names are
  there for it. Miri takes the baseline's code unless the build turns on
  more, so they run again on AVX2's. A test that takes minutes under Miri
  is marked
  `#[cfg_attr(miri, ignore = "minutes under Miri")]`.
- **Miri on a pool** runs the tests with `pool` in their names on a pool's
  threads, with flags that rayon needs: its queues still hold a little
  memory as a test ends, which Miri would call a leak, and they keep to
  Miri's Tree Borrows rules but not to its default ones.
- **AddressSanitizer** runs the same tests and the C programs, and stops at
  a read or write past what a caller gave the library, or past what the
  library allocated. On Linux it fails a leak too. The library and the
  standard library are both built with it.
- The **`capi` fuzz target** makes calls that may be wrong in any argument
  ([Fuzzing](#fuzzing)).

```
cargo +nightly miri nextest run --package pnblock-capi --features unstable-rdo
MIRIFLAGS='-Zmiri-ignore-leaks -Zmiri-num-cpus=4 -Zmiri-tree-borrows -Zmiri-permissive-provenance' cargo +nightly miri nextest run --package pnblock-capi --features parallel,unstable-rdo pool
RUSTFLAGS='-C target-cpu=x86-64-v3' cargo +nightly miri nextest run --package pnblock-capi --features unstable-rdo fresh_memory
RUSTFLAGS='-Z sanitizer=address' cargo +nightly test -Z build-std --target x86_64-unknown-linux-gnu --profile ci --package pnblock-capi --lib --features parallel,unstable-rdo
cargo +nightly xtask c-test --asan --parallel
```

On Windows, name `x86_64-pc-windows-msvc` as the target, and put
AddressSanitizer's runtime on `PATH` for the unit tests, as
[for fuzzing](#running-the-fuzzers). `c-test --asan` finds it for itself.

### The side packages

The fuzz targets, the GPU check and the
[regret tool](tools/regret/README.md) are workspaces of their own, so the
commands above don't reach them. They build on stable and are formatted
and linted separately:

```
cargo fmt --check --manifest-path fuzz/Cargo.toml
cargo fmt --check --manifest-path fuzz/capi/Cargo.toml
cargo fmt --check --manifest-path gpu-check/Cargo.toml
cargo fmt --check --manifest-path tools/regret/Cargo.toml
cargo clippy --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path fuzz/capi/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path gpu-check/Cargo.toml --all-targets -- -D warnings
RUSTFLAGS='--cfg pnblock_unstable' cargo clippy --manifest-path tools/regret/Cargo.toml --all-targets -- -D warnings
```

They hold copies of the lint settings in the root `Cargo.toml`, since a
workspace can't share another's: change them in all five manifests.

### Every set of features

The commands above cover the sets of features that matter most.
[cargo-hack] lints the library with every set there is:

```
RUSTFLAGS='--cfg pnblock_unstable' cargo hack clippy --feature-powerset --lib --package pnblock -- -D warnings
cargo hack clippy --feature-powerset --exclude-features capi --lib --package pnblock-capi -- -D warnings
cargo hack clippy --feature-powerset --lib --package pnblock-wasm -- -D warnings
```

### Dependencies

Each package of the workspace takes its dependencies from
`[workspace.dependencies]` in the root `Cargo.toml`, where their versions
are. [cargo-machete] finds any that a manifest names and no code uses:

```
cargo machete
```

[cargo-deny] checks the dependencies against `deny.toml`: security
advisories, licences, banned or duplicated crates, and where crates come
from. The whole workspace is checked, the C API and the JavaScript package
too, with the `parallel` feature, for the thread pool's dependencies. The
side packages ship nothing, so their licences are not checked:

```
cargo deny --workspace --features parallel check
cargo deny --manifest-path fuzz/Cargo.toml check advisories bans sources
cargo deny --manifest-path fuzz/capi/Cargo.toml check advisories bans sources
cargo deny --manifest-path gpu-check/Cargo.toml check advisories bans sources
cargo deny --manifest-path tools/regret/Cargo.toml check advisories bans sources
```

### MSRV

The minimum supported Rust version (MSRV) is the `rust-version` in
`Cargo.toml`, currently 1.89. CI checks the crate with it, with `std` and
without, with RDO, and without the encoders:

```
cargo +1.89 check --all-targets
cargo +1.89 check --all-targets --features parallel,unstable-rdo
cargo +1.89 check --all-targets --no-default-features --features encode
cargo +1.89 check --all-targets --no-default-features --features std
cargo +1.89 check --package pnblock-wasm --all-targets --features unstable-rdo
```

### The long sweeps

The long sweeps check the fast decoders against the reference on
millions of blocks, of every format and at every `Level` the machine has;
the reference encoder over made-up images of every kind; and the encoder
with random settings and images. They also run the encoders' property
tests at their full release case counts, and check how near the fits of a
plane come to brute force. They take about a minute, and far too long
unoptimised. CI runs them on x86-64 and on AArch64, BC7's with RDO among
its random settings:

```
cargo test --release --test decode _at_length -- --ignored
cargo test --release --features unstable-rdo --test encode _at_length -- --ignored
cargo test --release --features unstable-rdo --test bc6h_encode --test rgtc --test s3tc -- every_encode no_effort
RUSTFLAGS='--cfg pnblock_unstable' cargo test --profile ci --features unstable-measure --test measure _at_length -- --ignored
```

The decoders' vector code also runs at two levels that `Level` doesn't
name, so the sweeps can't ask for them: the scalar fallback, and SSE2 on
x86. The unit tests check both against the reference on every run of
`cargo nextest run`: on fewer random blocks, on every mode and partition
of BC6H and BC7, and on the palettes of BC1 to BC5. CI's Windows and
macOS jobs leave the scalar fallback out, which saves much of their
build, so Linux alone checks it there.

A long test belongs in `tests/`, not beside the code it tests, because of
the memory a release build takes on x86-64, where every instruction set's
code is compiled. CI's runner has 16 GB. At its peak, rustc takes about:

| Build | Memory |
|---|---|
| The library's unit tests, in release | over 21 GB |
| The library with the measuring hooks, in release | over 21 GB |
| The library for the tests in `tests/`, in release | 21 GB |
| The same, without the scalar fallback | 10 GB |
| The library as a program that depends on pnblock builds it, in release | 6 GB |
| The library with the measuring hooks, in the `ci` profile | 6 GB |

So the plane fits' sweeps, which need the hooks, run in the `ci` profile,
where they take seconds too. The tests' library is so large because the
unit tests ask for the scalar fallback as well, which an x86-64 build
otherwise leaves out. The tests in `tests/` can't ask for it, so the job
builds them without it, by a cfg. To do the same:

```
RUSTFLAGS='--cfg pnblock_without_fallback' cargo test --release --test decode _at_length -- --ignored
```

That fits the runner, and the job still adds swap, for headroom.

The same job runs the golden digests in a release build, with `std` and
without. The `ci` profile has debug assertions on, so the tests there
never see the optimised code a program ships, where every kernel is
inlined. These runs hold that code to the same bytes, RDO's with `std`:

```
cargo test --release --features unstable-rdo --test bc6h_encode --test encode --test rgtc --test s3tc every_machine
cargo test --release --no-default-features --features encode --test bc6h_encode --test encode --test rgtc --test s3tc every_machine
```

## Continuous integration

Three workflows live in `.github/workflows`:

| Workflow | When it runs | What it does |
|---|---|---|
| `ci.yml` | Every push to `main`, every pull request, and by hand | The checks above, with tests on Linux, Windows, macOS and AArch64 Linux; cargo deny; the MSRV; the long sweeps; the docs as docs.rs builds them, and the private items' for their links; the C API under Miri and AddressSanitizer, and the tests of sizes under Miri on a 32-bit target; a short fuzz run on x86-64 and AArch64; and a lint of the workflows themselves |
| `weekly.yml` | Mondays at 04:17 UTC, and by hand | Security advisories, the newest stable and beta compilers, the C programs linked to a release build of the C API on Windows, macOS and x86-64 Linux, and a longer fuzz run that also trims the fuzz corpus |
| `codeql.yml` | Every push to `main`, every pull request, and weekly | GitHub's CodeQL scanning of the Rust code and of the workflows |

[Dependabot](.github/dependabot.yml) opens pull requests each Monday to
update the actions and the five lockfiles: the crate's, and those of
`fuzz`, `fuzz/capi`, `gpu-check` and `tools/regret`. It waits a week after
a release before offering it. Compatible updates come together in one pull
request, and a major update comes on its own, since it may need code
changes.

A few things worth knowing:

- **Actions are pinned.** Every third-party action is pinned to a commit,
  with its release in a comment, and Dependabot moves both. Rust is
  installed by `.github/actions/setup-rust`, a small local action that
  calls rustup.
- **Not every system runs every step.** Compiling the encoder takes most
  of CI's time, and each set of features and each profile is another
  build. So a check whose result doesn't depend on the system runs on
  Linux only: the encoder's tests with the measuring hooks, the C API's
  tests without threads and RDO, and the unit tests at the scalar
  fallback, which `--cfg pnblock_without_fallback` in `RUSTFLAGS` leaves
  out of a build. `cargo xtask c-test` in release runs on AArch64 Linux
  for each change and on the other systems each week. A new step that
  needs a build of its own should say why, and where it has to run.
- **Caches are saved from `main` only.** A pull request restores `main`'s
  Rust caches but does not save its own, which keeps the repository's
  cache space for `main`. The fuzz corpus is saved by the weekly run alone,
  which trims it.
- **A new advisory doesn't block a pull request.** In `ci.yml` the
  advisories job may fail without failing the run, since a new advisory is
  news about a dependency rather than a fault of the change. The weekly
  workflow does fail on one, and GitHub emails whoever last changed its
  schedule.
- **The macOS tests don't block a pull request.** GitHub runs short of
  macOS runners at times, and a job that never gets one ends without
  running a test. In `ci.yml` the macOS job may fail without failing the
  run, and merging doesn't wait for it. A green run therefore doesn't mean
  macOS passed: look at `Test (macos-latest)` itself.
- **Moving to a newer compiler** means changing `RUST_TOOLCHAIN` in
  `ci.yml` and fixing whatever new lints it brings in the same change. The
  weekly stable and beta jobs show what is coming.
- **CodeQL needs GitHub Code Security while the repository is private.**
  Without it, the CodeQL workflow fails to upload its results. It is
  separate from CI, so CI's result doesn't depend on it, and it can be
  turned off until the repository is public with
  `gh workflow disable codeql.yml`.

To check workflow changes before you push, run [actionlint] (which also
runs [shellcheck] over the scripts, if it is installed) and [zizmor] from
the repository's root, as the Workflows job does:

```
actionlint
shellcheck fuzz/run.sh
zizmor .
```

[cargo-deny]: https://github.com/EmbarkStudios/cargo-deny
[cargo-hack]: https://github.com/taiki-e/cargo-hack
[cargo-machete]: https://github.com/bnjbvr/cargo-machete
[proptest]: https://github.com/proptest-rs/proptest
[actionlint]: https://github.com/rhysd/actionlint
[shellcheck]: https://www.shellcheck.net
[zizmor]: https://docs.zizmor.sh

## Releases

Some of the decoders' and the encoder's code runs only on AVX-512.
GitHub's hosted x86-64 runners may or may not have it, depending on the
machine a run lands on, so CI can't be relied on to test it (its log
lists the levels the tests ran at).

Before each release, run the tests and the long sweeps by hand on a
machine whose levels include `Avx512`. That level needs AVX-512 with the
extensions Ice Lake added, so an AMD Zen 4 or later, or an Intel Xeon
from Ice Lake onwards, will do. The first command lists the machine's
levels:

```
cargo run --example levels
cargo nextest run --cargo-profile ci --features unstable-rdo
cargo test --release --test decode _at_length -- --ignored
cargo test --release --features unstable-rdo --test encode _at_length -- --ignored
RUSTFLAGS='--cfg pnblock_unstable' cargo test --profile ci --features unstable-measure --test measure _at_length -- --ignored
cargo test --release --features unstable-rdo --test bc6h_encode --test encode --test rgtc --test s3tc every_machine
cargo test --release --no-default-features --features encode --test bc6h_encode --test encode --test rgtc --test s3tc every_machine
```

Record the run in the release's annotated tag: the commit, the machine's
processor, the levels printed, and that every test passed.

One release carries three packages, which share a version: `pnblock` and
`pnblock-capi`, which go to crates.io, and `pnblock-wasm`, which is built
from the repository at the tag and published nowhere. Release them in this
order, with the new version in place of 0.2.0:

1. Set the version in the root `Cargo.toml`, in two places: `version` under
   `[workspace.package]`, and the `pnblock` line of
   `[workspace.dependencies]`. The lockfiles record it too, the side
   packages' among them, and CI fails on a stale one, so bring all five up
   to date:

   ```
   cargo update --workspace
   cargo update --workspace --manifest-path fuzz/Cargo.toml
   cargo update --workspace --manifest-path fuzz/capi/Cargo.toml
   cargo update --workspace --manifest-path gpu-check/Cargo.toml
   cargo update --workspace --manifest-path tools/regret/Cargo.toml
   ```

2. Date the release in `CHANGELOG.md`: move what `[Unreleased]` holds under
   a new heading, such as `## [0.2.0] - 2027-03-01`, and leave
   `[Unreleased]` empty above it. At the foot, compare `[Unreleased]` from
   the new tag, and link the new version to its tag, as the links for 0.1.0
   do. Bring the README's "Status" up to date, and the version under
   "Getting started" if it changed. Commit all of this on `main`.
3. Check the crates' packages without uploading them. The first two
   commands list the files each one holds. The third builds both as
   crates.io would, the C API against this version of `pnblock`:

   ```
   cargo package --list
   cargo package --list --package pnblock-capi
   cargo publish --dry-run --package pnblock --package pnblock-capi
   ```

4. Check the C library and the JavaScript package as a release builds them:

   ```
   cargo xtask header --check
   cargo xtask c-test
   cargo xtask c-test --parallel
   cargo xtask c-test --decoders
   cargo xtask wasm --test
   ```

5. Tag the commit with an annotated tag named for the version, holding
   the record above, and push both to GitHub:

   ```
   git tag -a v0.2.0
   git push <GitHub's remote> main v0.2.0
   ```

6. Publish both crates. Cargo uploads `pnblock` first, and waits until
   `pnblock-capi` can depend on it:

   ```
   cargo publish --package pnblock --package pnblock-capi
   ```

## Fuzzing

`fuzz/` holds [cargo-fuzz] targets, in a workspace of its own:

- **`bc7`** decodes any bytes as BC7 blocks, and checks each block's
  fields against its bytes.
- **`blocks`** decodes any bytes as blocks of every format pnblock reads,
  to every pixel format, under every vendor profile.
- **`encode`** encodes any pixels as BC7 with any settings, and holds the
  blocks to everything an encode promises.
- **`rgtc`** does the same for BC4 and BC5, **`s3tc`** for BC1, BC2 and BC3,
  and **`bc6h`** for BC6H.

Each one runs the fast code at every instruction set the machine has and
checks it against the reference, so the same target covers different code
on x86-64 and on AArch64. The encoders' targets also spread each encode
over a pool of threads. An image as small as theirs would normally stay
on one thread, so a fuzz build hands the threads one row of blocks at a
time (`Spread::rows` in `src/encode/threads.rs`).

RDO is still being tuned, so the targets are built without it, and
`capi` checks that a call asking for it is refused. To fuzz RDO too, name
its feature, `unstable-rdo`, as below.

Another target is in `fuzz/capi/`, a workspace of its own:

- **`capi`** calls the C API with structs, sizes, strides, flags and
  pointers that may be wrong, and checks each call's status, its result
  against the Rust API's, and that it writes nothing else.

### Running the fuzzers

Fuzzing needs a nightly toolchain and cargo-fuzz
(`cargo install cargo-fuzz`). The simplest way to run every target is the
script CI uses. Run it from the repository's root (in Git Bash, on
Windows):

```
bash fuzz/run.sh 60
```

It builds the targets, as many running at once as the machine has
processors. Each target first runs the inputs already in its corpus, and
then tries new ones for the number of seconds given (45 if you leave it
out). It prints the seed it used, each target's output and how many new
inputs it tried, and fails if any target failed. Arguments after the
number of seconds go straight to libFuzzer. These variables change the
rest:

| Variable | What it sets |
|---|---|
| `DECODE_SECONDS` | The seconds for `bc7` and `blocks` alone, which are quick and have found most of what they can reach |
| `FUZZ_JOBS` | How many targets run at once |
| `FUZZ_FEATURES` | Features to add to the targets' own: `unstable-rdo` |
| `SEED` | libFuzzer's seed |
| `FUZZ_TOOLCHAIN` | The toolchain, `nightly` by default |

To run a single target:

```
cargo +nightly fuzz run blocks -- -timeout=60 -rss_limit_mb=4096 -len_control=0
```

`-len_control=0` matters for the encoders. Without it, libFuzzer only
tries longer inputs once shorter ones stop finding anything new. The
encoders' targets run tens of inputs a second and never get that far, so
their inputs would stay shorter than one block's pixels.

The C API's target is named with its folder. On Windows, add
`--no-include-main-msvc`: the C API's crate builds a DLL beside its
library, and it doesn't link with the `/include:main` that cargo fuzz
otherwise hands to every link (`fuzz/capi/build.rs`):

```
cargo +nightly fuzz run --fuzz-dir fuzz/capi capi -- -timeout=60 -rss_limit_mb=4096 -len_control=0
```

On Windows, the targets need AddressSanitizer's runtime,
`clang_rt.asan_dynamic-x86_64.dll`, on `PATH`. It comes with Visual
Studio's C++ tools, in `VC\Tools\MSVC\<version>\bin\Hostx64\x64`. A
target that panics on Windows saves its input itself
(`fuzz_targets/held.rs`), because the abort there skips the handler that
would otherwise save it.

### Fuzzing in CI

On every change, `ci.yml` runs every target on x86-64 and on AArch64; the
AArch64 run is the only one that reaches the NEON code. Each week,
`weekly.yml` runs them for longer:

| Targets | Every change | Weekly |
|---|---|---|
| `bc7`, `blocks` | 45 seconds | 20 minutes |
| `bc6h`, `encode`, `rgtc`, `s3tc`, `capi` | 10 minutes | 1 hour |

That is the time spent on new inputs. Each run starts from the corpus the
last weekly run left in GitHub's cache. Running that corpus comes first and
isn't counted. The run's summary shows both, so a target that tries nothing
new stands out.

Only the weekly run saves what it finds, once it has minimised the corpus
with `cargo fuzz cmin`. The runs on every change keep nothing but an input
that fails: if they saved the rest too, the corpus would grow several times
a day, and soon take longer to run than the job is allowed.

When a target fails, the run's summary names it and the seed, and the
input it failed on is uploaded as an artifact of the run
(`fuzz-artifacts-<arch>-<attempt>`). Download the input and replay it:

```
cargo +nightly fuzz run <target> <input>
```

An input of the C API's target names its package, and on Windows adds
`--no-include-main-msvc` as above:

```
cargo +nightly fuzz run --fuzz-dir fuzz/capi capi <input>
```

### Keeping failures fixed

Once a failure is fixed, copy its input into `fuzz/regressions/<target>/`
in the same change. `fuzz/run.sh` runs every input there at the start of
each fuzzing run, so the bug can't quietly come back. See
`fuzz/regressions/README.md`.

The corpus itself (`fuzz/corpus/`) is never committed, and the targets
need no seed inputs: any bytes are valid blocks or pixels.

### How the targets read their input

Each target reads its first few bytes as settings and the rest as data.
You only need this to read a failing input by hand.

#### `bc7`

Checks that pnblock's fast decoder, at every instruction set the machine
has, gives the same pixels as its reference decoder and writes nothing
outside the image. Every block's fields (`Block::parse`) pack back to its
bytes and decode to its pixels, and only a block whose first byte is 0
has no fields.

| Byte | Bits | Meaning |
|---|---|---|
| 0 | 0-4 | The image's width, less 1 |
| 0 | 5-7 | Bytes each row's stride runs past the row |
| 1 | 0 | BGRA rather than RGBA |
| 1 | 1-2 | Rows cut from the last row of blocks |
| 1 | 3-5 | Bytes the buffer runs past the image |
| 1 | 6 | [Sizes of the input's own](#sizes-of-the-inputs-own); byte 0 is then not read |
| 2 on | | BC7 blocks, 16 bytes each, as many whole rows of them as there are |

#### `blocks`

Checks that, for every format and pixel format and under every profile,
the fast decoder at every instruction set gives the reference decoder's
pixels, and that no decode writes outside the image.

| Byte | Bits | Meaning |
|---|---|---|
| 0 | all | The format: one of the 11 in `Format`'s order, modulo 11 |
| 1 | 0-3 | The pixel format, among those the format decodes to, modulo their count. With sizes of its own, among all 11 pixel formats, so that the decode may be refused |
| 1 | 4-6 | The profile, modulo 5: exact, Intel, AMD, NVIDIA or Apple |
| 2 | 0-4 | The image's width, less 1 (not read with sizes of its own) |
| 2 | 5-7 | What each row's stride runs past the row |
| 3 | 0-1 | Rows cut from the last row of blocks |
| 3 | 2-4 | Bytes the buffer runs past the image |
| 3 | 5 | The stride's excess counts bytes rather than pixels |
| 3 | 6 | [Sizes of the input's own](#sizes-of-the-inputs-own) |
| 4 on | | The blocks, as many whole rows of them as there are |

#### Sizes of the input's own

With the bit for it set, `bc7` and `blocks` read the image's sizes from
the input, so they can try sizes that don't fit together. After the bytes
above come:

- the width and the height, 4 bytes each;
- the stride, 8 bytes;
- the buffer's length, 2 bytes;
- a byte whose bit 0 trims the blocks to as many as the image needs, if
  the input has that many.

All are little-endian, and the rest of the input is the blocks, of any
length. Each decode, by the reference and by the fast decoder at every
instruction set, must refuse exactly where the documented sizes don't
hold (`Error::Format`, `Blocks`, `Stride`, `Pixels` or `TooLarge`),
writing nothing, and otherwise write inside the image alone. All of them
must give the same result and the same bytes. The checks live in
`tests/decode/sizes.rs`, and the decoder's tests run them too.

#### `encode`

Encodes any pixels as BC7, with any settings. Where the sizes don't fit
together, the encode must refuse with the documented `Error` and write
nothing. Otherwise its blocks must keep every promise an encode makes:

- No block is the reserved one, and every block packs back to its bytes
  (`Block::parse`, `pack`).
- The report matches what the blocks decode to by `pnblock::decode`:
  their error under the metric, the worst block's, the pixel count, the
  modes, the blocks over the threshold, the alpha by class, and the blocks
  RDO rewrote.
- Wherever alpha has weight, a block whose pixels are all opaque decodes
  opaque, any other block uses a mode with alpha, and with exact extremes
  every alpha of 0 or 255 decodes exactly.
- A block of one colour decodes to exactly that colour, and always as the
  same bytes, with or without RDO.
- `encode`, an encode with a scratch (`Job::scratch`, with the scratch
  reused from input to input, and every byte outside the image changed),
  bands of block rows written with `Job::below`, an encode spread over
  threads (`Job::parallel_in`), and every `Level` the machine has all
  give the same blocks and report.
- Told how to lay out each block (`Job::choices`, one `Choice` a block),
  the encoder obeys, whatever it costs, and the report counts the blocks
  it made. Told the choices an encode made, it makes the same blocks and
  report again, except where an escalation or RDO changed blocks. Told
  one choice too few or too many, it refuses and writes nothing.

| Byte | Bits | Meaning |
|---|---|---|
| 0 | 0-4 | The image's width, 0 to 31; plus 253 for a large image |
| 0 | 5-7 | Bytes each row's stride runs past the row |
| 1 | 0-4 | The image's height, 0 to 31; for a large image, modulo 8 and plus 13 |
| 1 | 5-6 | The pixel order: RGBA, BGRA, RGB, or RGBA in a large image |
| 1 | 7 | Block rows in each band, less 1 |
| 2 | 0-2 | The effort, in `Effort`'s order, modulo 5 |
| 2 | 3-4 | The metric: uniform, perceptual, weights or weights |
| 2 | 5-6 | RDO (`Settings::with_rdo`): none, `Rdo::Standard`, `Rdo::NormalMap` or none; always none in a build without `unstable-rdo`, as the fuzz package's is unless asked |
| 2 | 7 | Exact extremes |
| 3 | 0 | A threshold |
| 3 | 1 | An escalation |
| 3 | 2-4 | The escalation's effort |
| 3 | 5 | Alpha counts |
| 3 | 6 | The clear colour ignored |
| 3 | 7 | Check `Job::choices`: with the encode's own choices, then with choices read from the pixel bytes, two bytes a block, little-endian, modulo the 285 in `Choice::all`'s order |
| 4 | all | The threshold |
| 5 | 0-2 | The `Level` for the scratch's and the bands' encodes: 0 for the machine's best, then `Level`'s order |
| 5 | 3-5 | Sizes that don't fit: 1, the pixels a byte short; 2, the stride a byte short; 3, a block too few; 4, a block too many |
| 5 | 6-7 | Bytes the buffer runs past the image |
| 6 | all | A step |
| 7 | all | The flat blocks: block `n` is flat where bit `n % 8` is set |
| 8-15 | | The weights for red, green, blue and alpha, 2 bytes each, little-endian |
| 16 on | | The pixels |

The pixels repeat to fill the buffer, each copy with the step added to
every byte of the copy before it, so even a short input gives varied
pixels (and a step of 0 repeats them as they are). Each flat block then
takes its top-left pixel throughout, so that blocks of one colour sit
beside others. The reference effort takes milliseconds a block, so it
only encodes images of one or two blocks; for larger ones, the default
effort takes its place.

A large image has 256 to 355 blocks. The encoder takes 256 at a time, and
the other images, of 64 at most, never fill one of those batches or start
a second. A large image takes several times as long, so it is encoded at
the machine's best `Level` and the chosen one, but not at every other.

The target varies its pixels itself because the fuzz build encodes
slowly: with debug assertions on, the encoder's kernels are not inlined
into their SIMD code, so libFuzzer gets few runs to vary them itself.

The checks live in `tests/encode/input.rs`. The encoder's tests run them
too, on inputs that proptest generates, so `cargo nextest run` covers them
without a fuzz build.

#### `capi`

Makes up to four calls of the C API, whose structs and buffers are each an
allocation of exactly the bytes the call is told of. AddressSanitizer then
stops at the first byte read or written past one. It can't do so between
two buffers put side by side in one allocation, where only a write shows,
by what it changed. Now and then:

- a struct is NULL, misaligned, of a `struct_size` that no header has, or
  longer than this library's, with zeros past the fields it knows or not;
- a buffer is NULL, claims more bytes than any buffer holds, is longer or
  shorter than the image needs, shares bytes with another, or starts where
  another ends;
- a size, a stride, a flag, an enumeration or a reserved field is any
  number at all.

A call must succeed where nothing is wrong with it, and give what the Rust
API gives. Otherwise it must return a status that names something that is
wrong, never `PNBLOCK_INTERNAL`, and write nothing. Either way, rows'
padding and everything the call only reads must be as they were.

About half the calls have nothing wrong with them.

Twice the first byte is how many of the bytes after it choose the calls.
They are read through `arbitrary`'s `Unstructured`, so there is no table of
them here. Where they run out, a generator seeded with the whole input goes
on choosing, so even a short input makes whole calls. The rest are the
blocks or the pixels, repeated to fill them.

[cargo-fuzz]: https://github.com/rust-fuzz/cargo-fuzz

## GPUs

`gpu-check` decodes BC1 to BC7 blocks on every GPU it finds, compares
each value with pnblock's decoders, and reports which `Profile` matches
the GPU's values exactly. It's a workspace of its own. CI lints it, but it
needs a GPU, so it only runs by hand. Its [README](gpu-check/README.md)
explains how to run it, and how to send in a measurement of a GPU we
haven't seen yet:

```
cargo run --release --manifest-path gpu-check/Cargo.toml
```
