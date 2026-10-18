#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
export WORK_DIR="${WORK_DIR:-$repo/.zig-cache/bonsai2-system-extended}"
export BONSAI2_SYSTEM_TEST_SOURCE="$here/tb.cpp"
exec bash "$here/../system/run.sh" "$@"
