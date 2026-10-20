#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-services}"
mkdir -p "$work"
sources=()
while IFS= read -r source; do sources+=("$repo/$source"); done < "$here/sources.f"
"${VERILATOR:-verilator}" --cc --exe --assert --public-flat-rw -Wall -Wno-fatal \
 -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PROCASSINIT \
 -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/vector" -I"$repo/fpga/rtl/attention" -I"$repo/fpga/experiments/bonsai2_compute" \
 --top-module bonsai2_services -GLOCAL_STREAM="${BONSAI2_LOCAL_STREAM:-1}" -GNATIVE_Q8=1 \
 --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2" \
 "${sources[@]}" "$here/tb.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2; exit 1; }
make -C "$work/obj" -f Vbonsai2_services.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2; exit 1; }
"$work/obj/Vbonsai2_services" "$@" | tee "$work/results.log"
