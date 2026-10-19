#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 MODEL PRISM_SOURCE PRISM_INSTALL [STEPS | --batches=8,1,8]" >&2; exit 2; }
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-model-recipe}"
prism_source="$(cd "$2" && pwd)";prism_install="$(cd "$3" && pwd)"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
# Qualification can opt into the pinned macOS/Prism closure check; ordinary
# Linux/custom-library runs keep the existing build behavior.
if [[ "${BONSAI2_MODEL_PROVENANCE:-0}" == 1 ]]; then
 python3 "$here/provenance.py" prepare "$repo" "$work" "$1" "$prism_source" "$prism_install" "${4:-2}" "${CXX:-/usr/bin/clang++}"
fi
objects=()
for source in host/engine/experimental/bonsai2_recipe.cpp host/llama/bonsai2_model.cpp host/llama/bonsai2_graph.cpp host/llama/graph_capture.cpp; do
 object="$work/$(basename "$source" .cpp).o"
 args=(-std=c++17 -O2 -Wall -Wextra -Werror -MMD -MF "$object.d" -I"$prism_source/include" -I"$prism_source/ggml/include" -c "$repo/$source" -o "$object")
 printf '%s\0' "${CXX:-/usr/bin/clang++}" "${args[@]}" > "$object.argv"
 "${CXX:-/usr/bin/clang++}" "${args[@]}"
 objects+=("$object")
done
export BONSAI2_SYSTEM_TEST_SOURCE="$here/tb.cpp"
export BONSAI2_SYSTEM_CFLAGS="-ffp-contract=off -fno-fast-math -I$repo/host/llama -I$prism_source/include -I$prism_source/ggml/include"
export BONSAI2_SYSTEM_LDFLAGS="${objects[*]} -L$prism_install/lib -Wl,-rpath,$prism_install/lib -lggml -lggml-base -lggml-cpu -lllama"
BONSAI2_SYSTEM_BUILD_ONLY=1 WORK_DIR="$work/build" bash "$here/../system/run.sh"
if [[ "${BONSAI2_MODEL_PROVENANCE:-0}" == 1 ]]; then
 python3 "$here/provenance.py" seal "$repo" "$work"
fi
"$work/build/obj/Vbonsai2_system" "$1" "${4:-2}" | tee "$work/results.log"
