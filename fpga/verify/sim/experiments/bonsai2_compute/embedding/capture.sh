#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-embedding}"
: "${LLAMA_SRC:?Set LLAMA_SRC to the pinned Prism source}"
: "${LLAMA_LIB:?Set LLAMA_LIB to its library prefix (containing lib)}"
if [[ $# != 2 ]]; then echo 'usage: capture.sh model.gguf fixture.bin' >&2; exit 1; fi
mkdir -p "$work"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
  -I"$repo/host/llama" -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" "$here/capture.cpp" \
  -L"$LLAMA_LIB/lib" -Wl,-rpath,"$LLAMA_LIB/lib" -lllama -lggml -lggml-base -lggml-cpu \
  -o "$work/capture" > "$work/capture-build.log" 2>&1 || { cat "$work/capture-build.log" >&2; exit 1; }
"$work/capture" "$1" "$2" | tee "$work/capture.log"
