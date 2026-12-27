#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Exercise the deployment scripts in a disposable tree without a board or toolchain.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p scripts fpga/build/overlay tools
cp "$root"/scripts/{build-kr260,kr260-smoke}.sh scripts/
cp "$root"/fpga/build/deploy.sh fpga/build/
READLINK="$(command -v readlink)"
export READLINK
export LC_ALL=C BOARD=test-board PATH="$PWD/tools:$PATH" LLAMA_CPP_SRC="$PWD" LOG="$PWD/log"
unset PENZAI_SSH_IDENTITY PENZAI_BITSTREAM_RUN_ID APP VARIANT
cat > tools/fake <<'FAKE'
#!/usr/bin/env bash
set -eu
case "${0##*/}" in
  cmake) ;;
  zig) touch "${!#}" ;;
  ssh)
    echo "${!#}" >> "$LOG"
    case "${!#}" in
      "bash -s -- "*) bash -s -- "$PENZAI_REMOTE_DIR" ;;
      *mktemp*) echo /tmp/penzai/run.0123456789 ;;
      "rm -rf -- "*) ;;
      *) exit 1 ;;
    esac ;;
  readlink) if [[ "$1" == -m ]]; then echo "$2"; else "$READLINK" "$1"; fi ;;
  sudo) exit 1 ;; # Existing directories must require no ownership changes.
  scp) exit 23 ;; # Simulate interruption after remote staging.
  rsync) echo "$*" >> "$LOG" ;;
esac
FAKE
chmod +x tools/fake
for command in zig cmake ssh scp rsync readlink sudo; do ln -s fake "tools/$command"; done

for path in / // /./ /opt//bad /opt/../bad relative; do
  export PENZAI_REMOTE_DIR="$path"
  scripts/build-kr260.sh --deploy 2>/dev/null && exit 1
  scripts/kr260-smoke.sh 2>/dev/null && exit 1
done
[[ ! -e log && ! -e build ]]

# Simulate an upgrade from a checkout with old helpers and a stale ggml plugin.
export PENZAI_REMOTE_DIR="$PWD/board"
mkdir -p board/{bin,models} build/{kr260-bundle/bin,kr260-penzai}
touch build/kr260-bundle/bin/{_penzai,libggml-old.so}
touch build/kr260-penzai/{penzai,libggml-penzai.so}
(
  mkdir -p build/kr260-llama/bin
  cd build/kr260-llama
  touch bin/libggml{-base,-cpu,-old}.so bin/libggml.so.{0,1}
  ln -s libggml.so.1 bin/libggml.so
  mkdir -p src/CMakeFiles/llama.dir common/CMakeFiles vendor tools/mtmd/CMakeFiles \
    tools/server/CMakeFiles/{server-context,llama-server-impl,llama-server}.dir \
    ui/apps/chat/CMakeFiles/llama-ui.dir tools/cli/CMakeFiles/{llama-cli,llama-cli-impl}.dir
)
scripts/build-kr260.sh --deploy
[[ "$(cd build/kr260-bundle/bin && echo *)" == "libggml-base.so libggml-cpu.so libggml-penzai.so libggml.so libggml.so.1 llama-cli llama-server penzai" ]]
grep -q 'libggml-penzai.so' log
if grep -Eq 'chown|--delete|libggml-old|_penzai' log; then exit 1; fi

export PENZAI_FPGA_OUT="$PWD/out"
mkdir -p out/run
ln -s run out/latest
echo test > out/run/penzai-f225.bit.bin
cp out/run/penzai-f225.bit.bin out/
echo test > out/run/source_files.tsv
hash=$(python3 -c 'import hashlib; print(hashlib.sha256(b"test\n").hexdigest())')
printf '%s\t%s\n' run_id run variant f225 build_mode clean git_commit test git_dirty 0 \
  schema_version 1 source_sha256 "$hash" status vivado_pass build_intent bitstream > out/run/manifest.tsv
printf 'host_status\tcomplete\n' > out/run/driver_status.tsv
touch fpga/build/overlay/penzai.dts
echo 'BOARD_TMP=/tmp/penzai/' > fpga/build/config.env
fpga/build/deploy.sh || [[ $? == 23 ]]
[[ "$(tail -1 log)" == "rm -rf -- '/tmp/penzai/run.0123456789'" ]]
