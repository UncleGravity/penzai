#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-plan}"
addr_w="${BONSAI2_PLAN_ADDR_W:-40}"
case "$addr_w" in 32|40|64) ;; *) echo "BONSAI2_PLAN_ADDR_W must be 32, 40, or 64" >&2;exit 2;; esac
mkdir -p "$work"
sources=("$repo/fpga/experiments/bonsai2_compute/command_decode.sv" "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" "$repo/fpga/experiments/bonsai2_compute/plan_executor.sv" "$repo/fpga/rtl/io/axi_read128.v" "$here/tb.cpp")
python3 "$here/../command/snapshot.py" begin "$repo" "$work" "${sources[@]}" "$here/run.sh" "$here/../command/axi_lite.h" "$here/../dma/axi_fixture.h"
"${VERILATOR:-verilator}" --cc --exe --assert --public-flat-rw -Wall -Wno-fatal -Wno-DECLFILENAME \
 -I"$repo/fpga/experiments/bonsai2_compute" --top-module bonsai2_command_mailbox -GADDR_W="$addr_w" \
 --Mdir "$work/obj" -CFLAGS "-std=c++17 -O2 -DTEST_ADDR_W=$addr_w" "${sources[@]}" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2;exit 1; }
make -C "$work/obj" -f Vbonsai2_command_mailbox.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2;exit 1; }
"$work/obj/Vbonsai2_command_mailbox" | tee "$work/results.log"
python3 "$here/../command/snapshot.py" end "$repo" "$work"
