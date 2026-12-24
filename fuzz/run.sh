#!/usr/bin/env bash
# Fuzzes every target for a while, several at once, and fails if any of
# them failed.
#
#     fuzz/run.sh [SECONDS [LIBFUZZER_OPTION...]]
#
# Each target first runs the inputs it has: its corpus,
# fuzz/corpus/<target>, which it adds to, and those kept in
# fuzz/regressions/<target>. Then it mutates them for SECONDS (45 unless
# given). The decoders' targets, bc7 and blocks, take DECODE_SECONDS where
# it is set: they are quick, and have found nearly all there is to reach.
# Options after SECONDS go to libFuzzer as they are.
#
# The seconds are of new inputs alone. libFuzzer's own limit,
# -max_total_time, counts from its start, and an encoder's corpus can take
# minutes to run: a shorter limit passed with nothing new tried. So the
# script waits for the corpus to end, and stops libFuzzer itself, by a file
# it looks for (-stop_file).
#
# Every target takes the same seed: SEED where it is set, otherwise a
# random one, which the output names. FUZZ_JOBS targets run at once, the
# machine's processors unless set, on the toolchain FUZZ_TOOLCHAIN names,
# nightly unless set, as fuzzing needs a nightly compiler, with the
# packages' features FUZZ_FEATURES names besides their own: unstable-rdo. A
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
decode_seconds=${DECODE_SECONDS:-$seconds}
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
  if [[ -n ${FUZZ_FEATURES:-} ]]; then
    build+=(--features "$FUZZ_FEATURES")
  fi
}

# The seconds a target mutates for.
seconds_of() {
  case $1 in
    bc7 | blocks) echo "$decode_seconds" ;;
    *) echo "$seconds" ;;
  esac
}

echo "Fuzzing ${targets[*]} for $seconds s each, bc7 and blocks for $decode_seconds s, $parallel at once, on ${toolchain#+}, with -seed=$seed"
for package in fuzz fuzz/capi; do
  build_options "$package"
  cargo "$toolchain" fuzz build "${build[@]}"
done

logs=fuzz/logs
rm -rf "$logs"
mkdir -p "$logs"

# Fuzzes one target, leaving its output and its exit status in $logs.
#
# -len_control=0 lets inputs be as long as they may be from the first.
# libFuzzer otherwise lengthens them only once it has found nothing new for
# a while, which an encoder's target, at tens of runs a second, never comes
# to: its inputs stayed shorter than one block's pixels.
fuzz() {
  local target=$1 status=0 run end
  local log=$logs/$target.log stop=$logs/$target.stop
  local corpora=("fuzz/corpus/$target")
  mkdir -p "fuzz/corpus/$target"
  if [[ -d fuzz/regressions/$target ]]; then
    corpora+=("fuzz/regressions/$target")
  fi
  build_options "${package_of[$target]}"
  cargo "$toolchain" fuzz run "${build[@]}" "$target" "${corpora[@]}" -- \
    -stop_file="$stop" -seed="$seed" -timeout=60 -rss_limit_mb=4096 \
    -len_control=0 -print_final_stats=1 "${options[@]}" > "$log" 2>&1 &
  run=$!
  # INITED is what libFuzzer prints once it has run the corpus. It may end
  # before then, or before its time, where an input fails.
  until grep -qs $'\tINITED ' "$log" || ! kill -0 "$run" 2> /dev/null; do
    sleep 1
  done
  end=$((SECONDS + $(seconds_of "$target")))
  while ((SECONDS < end)) && kill -0 "$run" 2> /dev/null; do
    sleep 1
  done
  echo stop > "$stop"
  wait "$run" || status=$?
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
table="| Target | Result | Corpus runs | New runs | Seconds | Kept | Longest input | Peak memory (MB) |"$'\n'
table+="|---|---|---|---|---|---|---|---|"$'\n'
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
  added=$(final new_units_added)
  memory=$(final peak_rss_mb)
  # The runs the corpus took, and what came after.
  replayed=$(sed -n $'s/^#\\([0-9]*\\)\tINITED .*/\\1/p' "$logs/$target.log" | tail -n 1)
  tried=
  if [[ -n $runs && -n $replayed ]]; then
    tried=$((runs - replayed))
  fi
  longest=$(find "fuzz/corpus/$target" -type f -printf '%s\n' | sort -n | tail -n 1)
  table+="| \`$target\` | $result | ${replayed:--} | ${tried:--} | $(seconds_of "$target") | ${added:--} | ${longest:--} | ${memory:--} |"$'\n'
  echo "$target: $result, ${replayed:-no} runs of the corpus, then ${tried:-no} new ones in $(seconds_of "$target") s"
done

if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
  {
    echo "### Fuzzing on $host"
    echo
    echo "With \`-seed=$seed\`, each target for its seconds after its corpus."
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
