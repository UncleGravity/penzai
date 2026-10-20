#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-vector-service}"
mkdir -p "$work"
rtl="${RTL_DIR:-$repo/fpga/experiments/bonsai2_compute}"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math "$here/vectors.cpp" -o "$work/vectors"
"$work/vectors" "$work/vectors.hex" > "$work/numeric.json"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
  -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
  --top-module bonsai2_vector_service --Mdir "$work/obj" \
  -I"$repo/fpga/experiments/bonsai2_compute" -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/attention" \
  -CFLAGS "-std=c++17 -O2 -ffp-contract=off -fno-fast-math" \
  "$rtl/vector_service.v" "$rtl/mac4.v" \
  "$repo/fpga/experiments/bonsai2_compute/gates.v" "$repo/fpga/experiments/bonsai2_compute/nonlinear.v" \
  "$repo/fpga/rtl/lib/fmul.v" "$repo/fpga/rtl/lib/fadd.v" "$repo/fpga/rtl/lib/exp.v" \
  "$repo/fpga/rtl/lib/interp.v" "$repo/fpga/rtl/lib/cvt.v" "$here/tb.cpp" \
  > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_vector_service.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" \
  > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
if [[ "${PROFILE_ONLY:-0}" != 1 ]]; then
  "$work/obj/Vbonsai2_vector_service" "$work/vectors.hex" | tee "$work/results.log"
fi
if [[ $# == 1 ]]; then "$work/obj/Vbonsai2_vector_service" "$1" --real | tee "$work/real-results.log"; fi

"$work/obj/Vbonsai2_vector_service" "$work/vectors.hex" --profile | tee "$work/profile.log"
