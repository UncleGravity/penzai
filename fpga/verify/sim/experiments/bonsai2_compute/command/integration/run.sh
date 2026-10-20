#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-command/integration}"
mkdir -p "$work"
sources=();while IFS= read -r source; do sources+=("$repo/$source");done < "$here/../../system/sources.f"
sources+=("$repo/fpga/experiments/bonsai2_compute/device.sv" "$repo/fpga/experiments/bonsai2_compute/plan_executor.sv")
python3 "$here/../snapshot.py" begin "$repo" "$work" "${sources[@]}" \
 "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" \
 "$here/sim.sv" "$here/tb.cpp" "$here/run.sh" "$here/../../system/sources.f"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal \
 -Wno-DECLFILENAME -Wno-PINCONNECTEMPTY -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM -Wno-PROCASSINIT \
 -I"$repo/fpga/rtl/attention" -I"$repo/fpga/rtl/lib" -I"$repo/fpga/rtl/vector" -I"$repo/fpga/experiments/bonsai2_compute" \
 --top-module bonsai2_command_sim --Mdir "$work/obj" -CFLAGS '-std=c++17 -O2 -ffp-contract=off -fno-fast-math' \
 "${sources[@]}" "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" \
 "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" "$here/sim.sv" "$here/tb.cpp" \
 > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2;exit 1; }
make -C "$work/obj" -f Vbonsai2_command_sim.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2;exit 1; }
"$work/obj/Vbonsai2_command_sim" | tee "$work/results.log"

python3 "$here/../snapshot.py" end "$repo" "$work"
