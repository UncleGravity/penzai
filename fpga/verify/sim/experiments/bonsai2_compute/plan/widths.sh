#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../../../.." && pwd)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-plan-widths}"
for width in 32 40 64; do
 BONSAI2_PLAN_ADDR_W="$width" WORK_DIR="$work/addr-$width" bash "$here/run.sh"
done
