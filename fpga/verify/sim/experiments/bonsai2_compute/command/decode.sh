#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then echo "usage: $0 records.bin statuses.bin" >&2;exit 2;fi
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-command/decoder}"
mkdir -p "$work"
python3 "$here/snapshot.py" begin "$repo" "$work" "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" "$here/decode.cpp" "$here/decode.sh"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME \
 --top-module bonsai2_command_decode --Mdir "$work/obj" -CFLAGS '-std=c++17 -O2' \
 "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" "$here/decode.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2;exit 1; }
make -C "$work/obj" -f Vbonsai2_command_decode.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2;exit 1; }
"$work/obj/Vbonsai2_command_decode" "$1" "$2" | tee "$work/results.log"

python3 "$here/snapshot.py" end "$repo" "$work"
