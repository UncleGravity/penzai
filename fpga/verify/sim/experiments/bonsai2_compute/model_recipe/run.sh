#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 MODEL PRISM_SOURCE PRISM_INSTALL [STEPS]" >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-model-recipe}"
prism_source="$(cd "$2" && pwd)";prism_install="$(cd "$3" && pwd)"
mkdir -p "$work"
objects=()
for source in host/engine/experimental/bonsai2_recipe.cpp host/llama/bonsai2_model.cpp host/llama/bonsai2_graph.cpp host/llama/graph_capture.cpp; do
 object="$work/$(basename "$source" .cpp).o"
 "${CXX:-/usr/bin/clang++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$prism_source/include" -I"$prism_source/ggml/include" -c "$repo/$source" -o "$object"
 objects+=("$object")
done
BONSAI2_SYSTEM_TEST_SOURCE="$here/tb.cpp" \
BONSAI2_SYSTEM_CFLAGS="-ffp-contract=off -fno-fast-math -I$repo/host/llama -I$prism_source/include -I$prism_source/ggml/include" \
BONSAI2_SYSTEM_LDFLAGS="${objects[*]} -L$prism_install/lib -Wl,-rpath,$prism_install/lib -lggml -lggml-base -lggml-cpu -lllama" \
WORK_DIR="$work/build" bash "$here/../system/run.sh" "$1" "${4:-2}" | tee "$work/results.log"
