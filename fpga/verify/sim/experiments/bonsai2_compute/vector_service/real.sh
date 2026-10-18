#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
if [[ $# != 3 ]]; then echo "usage: $0 LLAMA_SOURCE LLAMA_INSTALL MODEL.gguf" >&2; exit 2; fi
llama_source="$(cd "$1" && pwd)";llama_install="$(cd "$2" && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-vector-service/real}"
mkdir -p "$work"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
  -I"$repo/host/llama" -I"$repo/host/engine/experimental" -I"$llama_source/include" -I"$llama_source/ggml/include" \
  "$here/real_vectors.cpp" -L"$llama_install/lib" -Wl,-rpath,"$llama_install/lib" -lllama -lggml -lggml-base -lggml-cpu \
  -o "$work/real_vectors"
"$work/real_vectors" "$3" "$work" 2> "$work/reference.log" | tee "$work/vectors.jsonl"
