#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
work="${WORK_DIR:-$repo/.zig-cache/bonsai2-attention-fold}"
WORK_DIR="$work/reducer" bash "$here/reducer/run.sh"
WORK_DIR="$work/attention" bash "$here/attention/run.sh" "$@"
WORK_DIR="$work/masks" bash "$here/masks/run.sh"
python3 - "$work" <<'PY'
from pathlib import Path
import hashlib,json,sys
w=Path(sys.argv[1]);parts={}
for name in ['reducer','attention','masks']:
 p=w/name/'final-manifest.json';m=json.loads(p.read_text());assert m['passed'];parts[name]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(w/'final-manifest.json').write_text(json.dumps({'passed':True,'parts':parts,'scope':'Folded reducer and attention transaction equivalence; no full-model quality or routed timing claim.'},indent=2)+'\n')
PY
