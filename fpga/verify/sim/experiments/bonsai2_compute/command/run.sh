#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-command}"
mkdir -p "$work"
python3 "$here/snapshot.py" begin "$repo" "$work" \
 "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" \
 "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" "$here/tb.cpp" "$here/run.sh"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME \
 -I"$repo/fpga/experiments/bonsai2_compute" --top-module bonsai2_command_mailbox \
 --Mdir "$work/obj" -CFLAGS '-std=c++17 -O2' \
 "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" \
 "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" "$here/tb.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2;exit 1; }
make -C "$work/obj" -f Vbonsai2_command_mailbox.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2;exit 1; }
"$work/obj/Vbonsai2_command_mailbox" | tee "$work/results.log"

python3 "$here/snapshot.py" end "$repo" "$work"
