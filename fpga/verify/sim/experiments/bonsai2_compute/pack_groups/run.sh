#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-pack-groups}"
BONSAI2_TEST_SOURCE="$here/tb.cpp" FWHT_TILE=1 SCRATCH_FAST=0 EXTENDED_Q8=1 EXTENDED_NORM=1 \
 WORK_DIR="$work" bash "$here/../run.sh" "$@"
