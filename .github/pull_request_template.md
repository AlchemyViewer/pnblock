<!--
Thank you for contributing! A few lines under each heading are plenty.
CONTRIBUTING.md has the details:
https://github.com/AlchemyViewer/pnblock/blob/main/CONTRIBUTING.md
-->

## What this changes

## Why

## Checklist

- [ ] `cargo fmt --all --check` and the four clippy runs in CONTRIBUTING.md's
      [Checks](https://github.com/AlchemyViewer/pnblock/blob/main/CONTRIBUTING.md#checks)
      are clean.
- [ ] The tests pass with and without `std`
      (`cargo nextest run --cargo-profile ci`, and again with
      `--no-default-features --features encode`), and new behaviour has a
      test.
- [ ] `CHANGELOG.md` has an entry under Unreleased, if users will notice
      the change.
- [ ] The description says whether any decode or encode now writes
      different bytes, and for which formats and efforts.
- [ ] Speed changes give the numbers before and after, and the machine
      they were measured on.
