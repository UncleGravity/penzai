#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
export BONSAI2_SYSTEM_ADDR_W="${BONSAI2_SYSTEM_ADDR_W:-40}"
export WORK_DIR="${WORK_DIR:-$repo/.zig-cache/bonsai2-system-admission-$BONSAI2_SYSTEM_ADDR_W}"
export BONSAI2_LOCAL_STREAM=1
export BONSAI2_SYSTEM_OBSERVE_INTERNALS=1
export BONSAI2_SYSTEM_TEST_SOURCE="$here/admission_control.cpp"
export BONSAI2_SYSTEM_CFLAGS="${BONSAI2_SYSTEM_CFLAGS:-} -DBONSAI2_ADMISSION_ADDR_W=$BONSAI2_SYSTEM_ADDR_W"
bash "$here/run.sh"
