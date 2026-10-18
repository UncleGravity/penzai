#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 MODEL PRISM_SOURCE PRISM_INSTALL [CAPTURES]" >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-layer-recipe}"
prism_source="$(cd "$2" && pwd)";prism_install="$(cd "$3" && pwd)"
mkdir -p "$work"
python3 "$here/../recipe_snapshot.py" begin "$repo" "$work" "$repo/host/engine/experimental/bonsai2_recipe.cpp" "$here/tb.cpp" "$here/run.sh"
"${CXX:-/usr/bin/clang++}" -std=c++17 -O2 -Wall -Wextra -Werror -c "$repo/host/engine/experimental/bonsai2_recipe.cpp" -o "$work/recipe.o"
python3 "$here/../recipe_snapshot.py" check "$repo" "$work"
BONSAI2_SYSTEM_TEST_SOURCE="$here/tb.cpp" \
BONSAI2_SYSTEM_CFLAGS="-ffp-contract=off -fno-fast-math -I$repo/host/llama -I$prism_source/include -I$prism_source/ggml/include" \
BONSAI2_SYSTEM_LDFLAGS="$work/recipe.o -L$prism_install/lib -Wl,-rpath,$prism_install/lib -lggml -lggml-base -lggml-cpu -lllama" \
WORK_DIR="$work/build" bash "$here/../system/run.sh" "$1" "${4:-$repo/.zig-cache/bonsai2-bounded}" | tee "$work/results.log"
