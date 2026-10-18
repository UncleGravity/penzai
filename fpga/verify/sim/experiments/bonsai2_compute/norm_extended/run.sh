#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
WORK_DIR="${WORK_DIR:-$repo/.zig-cache/bonsai2-norm-expanded/focused}" \
  EXTENDED_NORM=1 BONSAI2_NORM_TEST_SOURCE="$here/tb.cpp" bash "$here/../norm/run.sh"
