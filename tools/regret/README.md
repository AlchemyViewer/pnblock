# pnblock-regret

What pnblock's analytical encoder decides, block by block, held against
what its reference encoder finds for the same block: the regret of each
prediction and each fit, the curves the predictor reads, whole images'
PSNR, and the ordered cluster fit plane by plane. It is how the
predictor's curves were found (its `calibrate`), and how a change to the
`Fast` and `Default` efforts is measured.

It is built on the measuring hooks, `pnblock::measure` under the
`unstable-measure` feature, which may change, or go, in any release; the
tool changes with them. The feature also needs `--cfg pnblock_unstable`
in `RUSTFLAGS`. The tool is a workspace of its own, not part of
pnblock's, with its own lockfile, as the GPU check and the fuzz targets
are.

```sh
RUSTFLAGS='--cfg pnblock_unstable' cargo run --release --manifest-path tools/regret/Cargo.toml -- COMMAND ...
```

The commands, and what each prints, are in `src/main.rs`.
