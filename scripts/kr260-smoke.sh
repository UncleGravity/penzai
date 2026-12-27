#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Test an idle KR260 with the penzai image already loaded in slot 0.
# BOARD=ubuntu@kria ./scripts/kr260-smoke.sh
set -euo pipefail

: "${BOARD:?Set BOARD to the SSH destination, e.g. BOARD=ubuntu@kria}"
REMOTE_DIR="${PENZAI_REMOTE_DIR:-/opt/penzai}"
name='[a-zA-Z0-9_-][a-zA-Z0-9._-]*'
[[ "$REMOTE_DIR" =~ ^/$name(/$name)*$ ]] || { echo "Invalid remote directory" >&2; exit 2; }
MODEL="${PENZAI_MODEL:-$REMOTE_DIR/models/Bonsai-1.7B-Q1_0.gguf}"
SMOKE_PORT="${SMOKE_PORT:-8081}"
if ! [[ "$SMOKE_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( SMOKE_PORT > 65535 )); then
  echo "Invalid SMOKE_PORT" >&2
  exit 2
fi

SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=10)
if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
  SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
fi

# Feed quoted arguments directly to the remote Bash, including paths with spaces.
RESULTS="$({
  printf 'set -- %q %q %q\n' "$REMOTE_DIR" "$MODEL" "$SMOKE_PORT"
  cat <<'REMOTE'
set -euo pipefail
REMOTE_DIR=$1
MODEL=$2
PORT=$3
URL="http://127.0.0.1:$PORT"

echo "Checking the loaded image and FPGA identity" >&2
sudo -n xmutil listapps | awk '$1 == "penzai" && $NF ~ /^0->/ { found=1 } END { exit !found }' || {
  echo "Expected penzai in xmutil slot 0" >&2
  exit 1
}
listeners=$(ss -Hlt "sport = :$PORT")
if [[ -n "$listeners" ]]; then
  echo "Port $PORT is already in use" >&2
  exit 1
fi
info=$(sudo -n "$REMOTE_DIR/bin/penzai" info --json)
echo "$info" >&2
echo "Benchmarking $MODEL" >&2
bench=$(sudo -n "$REMOTE_DIR/bin/penzai" bench "$MODEL" --json --prefill 8 --tokens 64)
echo "$bench" >&2

echo "Starting llama-server with PenzaiFPGA0" >&2
log=$(mktemp)
server_pid=""
cleanup() {
  local status=$?
  if [[ -n "$server_pid" ]]; then
    sudo -n kill -TERM "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  if (( status != 0 )); then tail -n 80 "$log" >&2; fi
  rm -f "$log"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

# Bound the server lifetime even if the SSH connection is lost.
# The login user owns the temporary log and opens the redirect.
# shellcheck disable=SC2024
sudo -n timeout -k 10s 5m env LD_LIBRARY_PATH="$REMOTE_DIR/bin" \
  GGML_BACKEND_PATH="$REMOTE_DIR/bin/libggml-penzai.so" \
  "$REMOTE_DIR/bin/llama-server" -m "$MODEL" --device PenzaiFPGA0 -ngl 999 \
  --temp 0 --no-warmup --parallel 1 --no-context-shift --cache-ram 0 \
  --host 127.0.0.1 --port "$PORT" -c 512 </dev/null >"$log" 2>&1 &
server_pid=$!

for ((i=0; i<90; ++i)); do
  sudo -n kill -0 "$server_pid" 2>/dev/null || { echo "llama-server exited" >&2; exit 1; }
  if curl -q --noproxy '*' -fs --max-time 2 "$URL/health" >/dev/null; then break; fi
  sleep 0.5
done
if (( i == 90 )); then echo "llama-server startup timed out" >&2; exit 1; fi

chat() {
  curl -q --noproxy '*' -fsS --max-time 90 "$URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"bonsai","messages":[{"role":"user","content":"'"$1"'"}],"max_tokens":8,"temperature":0,"stream":false,"cache_prompt":true}'
}
first=$(chat "What is 2+2? Reply with just the number.")
second=$(chat "What is the capital of Japan? Reply in one word.")
printf '[%s,%s,%s]\n' "$bench" "$first" "$second"
REMOTE
} | ssh "${SSH_ARGS[@]}" -- "$BOARD" bash -s)"

python3 - "$RESULTS" "${EXPECTED_FIRST_TOK:-271}" "${MIN_DECODE_TPS:-19.0}" <<'PY'
import json, math, re, sys

bench, first, second = json.loads(sys.argv[1])
expected, minimum = int(sys.argv[2]), float(sys.argv[3])
if bench["first_token"] != expected:
    sys.exit(f"Expected first token {expected}, got {bench['first_token']}")

def check_rate(label, tps):
    if not math.isfinite(tps) or not tps >= minimum:
        sys.exit(f"{label}: {tps} tok/s, expected at least {minimum}")
    print(f"{label}: {tps:.2f} tok/s")

check_rate("bench", bench["tokens_per_s"])
for reply, answer in [(first, "4"), (second, "Tokyo")]:
    text = reply["choices"][0]["message"]["content"].strip()
    if not re.search(rf"\b{answer}\b", text, re.IGNORECASE):
        sys.exit(f"Expected {answer!r}, got {text!r}")
    check_rate(f"llama-server {text!r}", reply["timings"]["predicted_per_second"])
cached = second["timings"]["cache_n"]
if cached <= 0:
    sys.exit("Second request reused no prompt tokens")
print(f"PASS kr260-smoke ({cached} cached tokens)")
PY
