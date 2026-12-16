# Fuzz regressions

Inputs that once made a fuzz target fail, kept so that they never make it
fail again. Each target's inputs live in a folder named after it, such as
`blocks/` or `encode/`.

`fuzz/run.sh`, which CI runs, hands each target its folder here beside its
corpus, so every input here runs at the start of every fuzzing run, and
seeds the fuzzer too. To replay one target's inputs alone, from the
repository's root:

```
cargo +nightly fuzz run blocks fuzz/regressions/blocks -- -runs=0
```

When fuzzing finds a failure, fix it, then copy the failing input from
`fuzz/artifacts/<target>/` (or from the run's artifact, in CI) into the
target's folder here, in the same change as the fix. Give it a name that
says what it caught, for example `rdo-one-colour-block`.
