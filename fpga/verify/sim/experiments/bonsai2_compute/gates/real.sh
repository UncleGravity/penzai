#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 MODEL.gguf PRISM_SOURCE PRISM_INSTALL [CAPTURES]" >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-gates-real}"
mkdir -p "$work"
"${CXX:-/usr/bin/clang++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
  -I"$repo/host/llama" -I"$repo/host/engine/experimental" -I"$2/include" -I"$2/ggml/include" \
  "$here/vectors.cpp" -L"$3/lib" -Wl,-rpath,"$3/lib" -lllama -lggml -lggml-base -lggml-cpu \
  -o "$work/vectors" > "$work/vectors-build.log" 2>&1 || { cat "$work/vectors-build.log" >&2; exit 1; }
"$work/vectors" "$1" "${4:-$repo/.zig-cache/bonsai2-bounded}" "$work/vectors.hex" | tee "$work/numeric.jsonl"
WORK_DIR="$work" bash "$here/run.sh" "$work/vectors.hex"
