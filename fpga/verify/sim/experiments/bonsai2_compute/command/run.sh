#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-command}"
mkdir -p "$work"
python3 - "$repo" <<'PY'
import hashlib,re,sys
from pathlib import Path
root=Path(sys.argv[1]);base=root/'fpga/experiments/bonsai2_compute'
schema=next(x[3:] for x in (base/'command_decode.sv').read_text().splitlines() if x.startswith('// bonsai2.command.'))
expected=hashlib.sha256(schema.encode('ascii')).hexdigest()[:16]
declared=re.search(r"BONSAI2_COMMAND_LAYOUT 64'h([0-9a-f]+)",(base/'command_layout.vh').read_text()).group(1)
assert declared==expected,'Command layout does not hash the declared finite schema'
PY
python3 "$here/snapshot.py" begin "$repo" "$work" \
 "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" \
 "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" \
 "$repo/fpga/experiments/bonsai2_compute/plan_executor.sv" "$repo/fpga/rtl/io/axi_read128.v" "$here/tb.cpp" "$here/run.sh"
"${VERILATOR:-verilator}" --cc --exe --assert -Wall -Wno-fatal -Wno-DECLFILENAME \
 -I"$repo/fpga/experiments/bonsai2_compute" --top-module bonsai2_command_mailbox \
 --Mdir "$work/obj" -CFLAGS '-std=c++17 -O2' \
 "$repo/fpga/experiments/bonsai2_compute/command_decode.sv" \
 "$repo/fpga/experiments/bonsai2_compute/command_mailbox.sv" \
 "$repo/fpga/experiments/bonsai2_compute/plan_executor.sv" "$repo/fpga/rtl/io/axi_read128.v" "$here/tb.cpp" > "$work/verilate.log" 2>&1 || { cat "$work/verilate.log" >&2;exit 1; }
make -C "$work/obj" -f Vbonsai2_command_mailbox.mk -j4 CXX="${CXX:-/usr/bin/clang++}" LINK="${CXX:-/usr/bin/clang++}" > "$work/build.log" 2>&1 || { cat "$work/build.log" >&2;exit 1; }
"$work/obj/Vbonsai2_command_mailbox" | tee "$work/results.log"

python3 "$here/snapshot.py" end "$repo" "$work"
