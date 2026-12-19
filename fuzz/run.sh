#!/usr/bin/env bash
# Fuzzes every target for a while, several at once, and fails if any of
# them failed.
#
#     fuzz/run.sh [SECONDS [LIBFUZZER_OPTION...]]
#
# Each target mutates for SECONDS (45 unless given) from its corpus,
# fuzz/corpus/<target>, which it adds to, and from the inputs kept in
# fuzz/regressions/<target>, which it runs first. Options after SECONDS go
# to libFuzzer as they are.
#
# Every target takes the same seed: SEED where it is set, otherwise a
# random one, which the output names. FUZZ_JOBS targets run at once, the
# machine's processors unless set, on the toolchain FUZZ_TOOLCHAIN names,
# nightly unless set, as fuzzing needs a nightly compiler. A
# target's output goes to fuzz/logs/<target>.log and is printed once every
# target is done; an input that fails a target is kept in
# artifacts/<target> of the target's package.
#
# There are two packages: fuzz, and fuzz/capi, the C API's target
# (fuzz/capi/Cargo.toml says why). They share fuzz/target, where the second
# finds the library as the first built it.
#
# The targets are built for the host rustc reports. cargo fuzz would
# otherwise build for the target cargo-fuzz itself was built for, which
# for a prebuilt release is musl, whose C++ compiler a Linux machine
# seldom has.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

seconds=${1:-45}
if (($# > 0)); then
  shift
fi
options=("$@")
seed=${SEED:-$(($(od -An -N4 -tu4 /dev/urandom) % 2147483646 + 1))}
parallel=${FUZZ_JOBS:-$(nproc)}
toolchain=+${FUZZ_TOOLCHAIN:-nightly}
host=$(rustc "$toolchain" -vV | sed -n 's/^host: //p')
on_github=${GITHUB_ACTIONS:-false}

targets=()
declare -A package_of
for package in fuzz fuzz/capi; do
  mapfile -t found < <(cargo "$toolchain" fuzz list --fuzz-dir "$package" | tr -d '\r')
  if ((${#found[@]} == 0)); then
    echo "cargo fuzz list found no targets in $package" >&2
    exit 1
  fi
  for target in "${found[@]}"; do
    targets+=("$target")
    package_of[$target]=$package
  done
done

# Sets `named` to the options that name a package, as anybody who runs a
# target of it gives them, and `build` to those and the script's own.
build_options() {
  named=(--fuzz-dir "$1")
  # fuzz/capi/build.rs says why.
  if [[ $1 == fuzz/capi && $host == *-msvc ]]; then
    named+=(--no-include-main-msvc)
  fi
  build=("${named[@]}" --target "$host" --target-dir fuzz/target)
}

echo "Fuzzing ${targets[*]} for $seconds s each, $parallel at once, on ${toolchain#+}, with -seed=$seed"
for package in fuzz fuzz/capi; do
  build_options "$package"
  cargo "$toolchain" fuzz build "${build[@]}"
done

logs=fuzz/logs
rm -rf "$logs"
mkdir -p "$logs"

# Fuzzes one target, leaving its output and its exit status in $logs.
fuzz() {
  local target=$1 status=0
  local corpora=("fuzz/corpus/$target")
  mkdir -p "fuzz/corpus/$target"
  if [[ -d fuzz/regressions/$target ]]; then
    corpora+=("fuzz/regressions/$target")
  fi
  build_options "${package_of[$target]}"
  cargo "$toolchain" fuzz run "${build[@]}" "$target" "${corpora[@]}" -- \
    -max_total_time="$seconds" -seed="$seed" -timeout=60 -rss_limit_mb=4096 \
    -print_final_stats=1 "${options[@]}" > "$logs/$target.log" 2>&1 || status=$?
  echo "$status" > "$logs/$target.status"
}

for target in "${targets[@]}"; do
  while (($(jobs -rp | wc -l) >= parallel)); do
    wait -n || true
  done
  fuzz "$target" &
done
wait

# The last value libFuzzer's final statistics give for `name`.
final() {
  sed -n "s/^stat::$1: *//p" "$logs/$target.log" | tail -n 1
}

failed=()
table="| Target | Result | Runs | Runs a second | New inputs | Peak memory (MB) |"$'\n'
table+="|---|---|---|---|---|---|"$'\n'
for target in "${targets[@]}"; do
  status=$(cat "$logs/$target.status" 2> /dev/null || echo "none")
  if [[ $status == 0 ]]; then
    result=passed
  else
    result="failed ($status)"
    failed+=("$target")
  fi
  if [[ $on_github == true ]]; then
    echo "::group::$target: $result"
  else
    echo "=== $target: $result"
  fi
  cat "$logs/$target.log"
  if [[ $on_github == true ]]; then
    echo "::endgroup::"
  fi
  runs=$(final number_of_executed_units)
  speed=$(final average_exec_per_sec)
  added=$(final new_units_added)
  memory=$(final peak_rss_mb)
  table+="| \`$target\` | $result | ${runs:--} | ${speed:--} | ${added:--} | ${memory:--} |"$'\n'
done

if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
  {
    echo "### Fuzzing on $host"
    echo
    echo "Each target for $seconds s with \`-seed=$seed\`."
    echo
    printf '%s' "$table"
  } >> "$GITHUB_STEP_SUMMARY"
fi

if ((${#failed[@]} > 0)); then
  for target in "${failed[@]}"; do
    package=${package_of[$target]}
    build_options "$package"
    message="The input it failed on is kept in $package/artifacts/$target (in CI, an artifact of the run); cargo +nightly fuzz run ${named[*]} $target <input> replays it."
    if [[ $on_github == true ]]; then
      echo "::error title=Fuzz target $target failed::$message"
    else
      echo "$target failed. $message" >&2
    fi
  done
  exit 1
fi
echo "Every target passed (-seed=$seed)"
