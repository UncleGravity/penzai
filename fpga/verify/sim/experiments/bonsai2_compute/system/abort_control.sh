#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
export WORK_DIR="${WORK_DIR:-$repo/.zig-cache/bonsai2-system-abort-control}"
export BONSAI2_LOCAL_STREAM=1
export BONSAI2_SYSTEM_OBSERVE_INTERNALS=1
export BONSAI2_SYSTEM_TEST_SOURCE="$here/abort_control.cpp"
export BONSAI2_SYSTEM_CFLAGS="${BONSAI2_SYSTEM_CFLAGS:-} -DBONSAI2_ABORT_REGISTERED"
bash "$here/run.sh"
"$WORK_DIR/obj/Vbonsai2_system" --fault | tee "$WORK_DIR/fault-results.log"
