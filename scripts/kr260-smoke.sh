#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Hardware-in-the-loop (HIL) smoke test on a live AMD Kria KR260 board.
#
# Verifies:
#   1. Expected FPGA app ('penzai') is loaded in xmutil slot 0.
#   2. Standalone penzai_bench --backend fpga achieves deterministic first token (271)
#      and decode throughput >= MIN_DECODE_TPS (default 19.0 tok/s).
#   3. Stock unpatched llama-server v1.1.0 + libggml-penzai.so answers two sequential
#      /v1/chat/completions HTTP requests accurately ('4' and 'Tokyo') with KV reuse.
#
# Usage:
#   BOARD=ubuntu@192.168.1.50 PENZAI_SSH_IDENTITY=~/.ssh/id_ed25519 ./scripts/kr260-smoke.sh

set -euo pipefail

BOARD="${BOARD:-ubuntu@192.168.1.50}"
REMOTE_DIR="${PENZAI_REMOTE_DIR:-/opt/penzai}"
MODEL="${PENZAI_MODEL:-$REMOTE_DIR/models/Bonsai-1.7B-Q1_0.gguf}"
MIN_DECODE_TPS="${MIN_DECODE_TPS:-19.0}"
EXPECTED_FIRST_TOK="${EXPECTED_FIRST_TOK:-271}"
SMOKE_PORT="${SMOKE_PORT:-8081}"

SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=10)
if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
  SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
fi

echo "== [1/3] Checking KR260 FPGA bitstream slot on $BOARD =="
ssh "${SSH_ARGS[@]}" "$BOARD" "sudo xmutil listapps | grep -E 'penzai[[:space:]]+XRT_FLAT|Accel' || true"
ssh "${SSH_ARGS[@]}" "$BOARD" "sudo xmutil listapps | awk '\$1 == \"penzai\" && \$NF ~ /^0->/ { found=1 } END { exit(found ? 0 : 1) }'" || {
  echo "FAIL: 'penzai' bitstream is not loaded in slot 0 on $BOARD (run: sudo xmutil loadapp penzai)" >&2
  exit 1
}

echo "== [2/3] Running standalone penzai_bench --backend fpga =="
BENCH_OUT="$(ssh "${SSH_ARGS[@]}" "$BOARD" \
  "sudo '$REMOTE_DIR/bin/penzai_bench' --backend fpga --model '$MODEL' --prefill 8 --tokens 64")"
echo "$BENCH_OUT"

python3 - "$BENCH_OUT" "$EXPECTED_FIRST_TOK" "$MIN_DECODE_TPS" <<'PY'
import re, sys

out, exp_tok, min_tps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
m_tok = re.search(r"first_tok=(\d+)", out)
m_dec = re.search(r"Decode\s*\(\d+\s*tok\)\s*wall=[\d.]+\s*ms\s*\(([\d.]+)\s*tok/s", out)
if not m_tok or not m_dec:
    sys.exit("FAIL: could not parse first_tok or decode tok/s from penzai_bench output")
got_tok = int(m_tok.group(1))
got_tps = float(m_dec.group(1))
if got_tok != exp_tok:
    sys.exit(f"FAIL: penzai_bench first_tok={got_tok}, expected {exp_tok}")
if got_tps < min_tps:
    sys.exit(f"FAIL: penzai_bench decode={got_tps:.2f} tok/s < threshold {min_tps:.2f} tok/s")
print(f"OK: penzai_bench deterministic first_tok={got_tok}, decode={got_tps:.2f} tok/s (>= {min_tps:.2f})")
PY

echo "== [3/3] Running stock llama-server v1.1.0 + libggml-penzai.so HTTP check =="
SERVER_JSON="$(ssh "${SSH_ARGS[@]}" "$BOARD" bash -s -- "$REMOTE_DIR" "$MODEL" "$SMOKE_PORT" <<'REMOTE'
set -euo pipefail
REMOTE_DIR="$1"
MODEL="$2"
PORT="$3"

LOG="$(mktemp /tmp/penzai-smoke-server.XXXXXX.log)"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    sudo kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -f "$LOG"
}
trap cleanup EXIT

sudo env LD_LIBRARY_PATH="$REMOTE_DIR/bin" \
  PENZAI_BACKEND=fpga \
  GGML_BACKEND_PATH="$REMOTE_DIR/bin/libggml-penzai.so" \
  "$REMOTE_DIR/bin/llama-server" \
  -m "$MODEL" \
  --device PenzaiFPGA0 \
  -ngl 999 \
  --temp 0 \
  --no-warmup \
  --parallel 1 \
  --no-context-shift \
  --cache-ram 0 \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c 512 \
  >"$LOG" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "FAIL: llama-server exited prematurely:" >&2
    cat "$LOG" >&2
    exit 1
  fi
  sleep 0.5
done

curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || {
  echo "FAIL: llama-server did not become healthy in time:" >&2
  cat "$LOG" >&2
  exit 1
}

R1="$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"bonsai","messages":[{"role":"user","content":"What is 2+2? Reply with just the number."}],"max_tokens":8,"temperature":0.0}')"

R2="$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"bonsai","messages":[{"role":"user","content":"What is the capital of Japan? Reply in one word."}],"max_tokens":8,"temperature":0.0}')"

printf '%s\n%s\n' "$R1" "$R2"
REMOTE
)"

python3 - "$SERVER_JSON" "$MIN_DECODE_TPS" <<'PY'
import json, sys

lines = [l for l in sys.argv[1].splitlines() if l.strip()]
min_tps = float(sys.argv[2])
if len(lines) < 2:
    sys.exit(f"FAIL: expected 2 JSON responses from llama-server, got {len(lines)}")

r1 = json.loads(lines[0])
r2 = json.loads(lines[1])

c1 = r1["choices"][0]["message"]["content"].strip()
c2 = r2["choices"][0]["message"]["content"].strip()
t1 = r1.get("timings", {}).get("predicted_per_second", 0.0)
t2 = r2.get("timings", {}).get("predicted_per_second", 0.0)

print(f"  req1: {c1!r} ({t1:.2f} tok/s)")
print(f"  req2: {c2!r} ({t2:.2f} tok/s)")

if "4" not in c1:
    sys.exit(f"FAIL: req1 expected '4' in response, got {c1!r}")
if "tokyo" not in c2.lower():
    sys.exit(f"FAIL: req2 expected 'Tokyo' in response, got {c2!r}")
if t1 < min_tps or t2 < min_tps:
    sys.exit(f"FAIL: llama-server decode speed below {min_tps:.2f} tok/s (req1={t1:.2f}, req2={t2:.2f})")
print(f"OK: llama-server 2-request HTTP + KV reuse verified (>= {min_tps:.2f} tok/s)")
PY

echo "PASS kr260-smoke"
