# Security

pnblock reads untrusted input: blocks from texture files and caches of
any origin, and pixels to encode. This file says what counts as a
security bug and how to report one.

## Reporting

Report a security bug privately, not in a public issue: through GitHub's
[private vulnerability reporting][report] (the Security tab's "Report a
vulnerability"), or by email to <rye@alchemyviewer.org>. Include, if you
can:

- the blocks or pixels that trigger it, or how to make them;
- the call that was made: the `Format` and `PixelFormat`, the width,
  height and stride, and the encoder's `Settings`;
- the version or commit, the platform, the CPU, and the instruction set
  the decoder or encoder ran at (`cargo run --example levels` lists the
  ones a machine has);
- what happens: the crash, the panic message, the time taken.

## Supported versions

| Version | Fixes |
|---|---|
| 0.1.x | Yes |

Fixes go into the latest 0.1 release.

## Scope

pnblock has no `unsafe` code, starts no threads and allocates nothing but
the box `Scratch::boxed` makes. Any block's bytes decode to something and
any pixels encode to something, so a call fails only with an `Error` for
sizes that don't fit or formats that don't go together.

In scope, on any input, however malformed or hostile, through the
crate's public API with its default features or without them:

- decoding BC1 to BC7 blocks with `pnblock::decode` or a `Decoder`, at
  any profile and instruction set;
- encoding BC7 with `bc7::Encoder`, at any effort and settings;
- reading a format from a file's header (`Format::from_vk_format`,
  `Format::from_dxgi_format`, `Format::from_dds_four_cc`), and the size
  helpers on `Format` and `PixelFormat`.

Each of these is a security bug there:

- a panic, other than one the API documentation lists under "Panics";
- an abort, or a stack overflow on a stack as large as the documentation
  says the call needs;
- a hang, or work out of proportion to the image's size and the effort
  chosen;
- writing to bytes of the output outside the image's rows, such as the
  padding at the end of a row's stride.

Out of scope:

- the `unstable-measure` feature's hooks, which serve this repository's
  own tools and fall outside semantic versioning;
- `gpu-check`, the tools in `tools/` and the fuzz targets, which are
  development tools that never ship;
- the time `Effort::Reference` takes, which searches every way to code a
  block by design.

A decode or an encode that gives different bytes on two machines, or at
two instruction sets, breaks one of pnblock's promises but is not a
security bug. Please report it in a public issue.

[report]: https://github.com/AlchemyViewer/pnblock/security/advisories/new
