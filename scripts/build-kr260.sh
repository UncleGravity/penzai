#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Cross-compiles Penzai v2 (and optionally stock llama.cpp v1.1.0) on macOS/Linux
# for the KR260 (aarch64-linux-gnu.2.39, Cortex-A53) using `zig cc/c++` as a
# hermetic LLVM cross-compiler — zero compilation on the KR260.
#
# Usage:
#   ./scripts/build-kr260.sh                  # cross-compile Penzai v2 + llama.cpp v1.1.0
#   ./scripts/build-kr260.sh --deploy         # cross-compile and rsync to $BOARD:/opt/penzai/bin/
#   ./scripts/build-kr260.sh --penzai-only --deploy   # ~3s incremental Penzai rebuild + deploy

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

DEPLOY=0
PENZAI_ONLY=0
BOARD="${BOARD:-ubuntu@192.168.1.50}"
REMOTE_DIR="${PENZAI_REMOTE_DIR:-/opt/penzai}"
LLAMA_SRC="${LLAMA_CPP_SRC:-}"
ZIG_BIN="${ZIG_BIN:-$(command -v zig || true)}"

while (( $# > 0 )); do
  case "$1" in
    --deploy) DEPLOY=1 ;;
    --penzai-only) PENZAI_ONLY=1 ;;
    --board) shift; BOARD="$1" ;;
    --llama-src) shift; LLAMA_SRC="$1" ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

[[ -n "$ZIG_BIN" ]] || { echo "ERROR: 'zig' not found in PATH (used as hermetic aarch64-linux-gnu C++20 cross-compiler)" >&2; exit 1; }
[[ -n "$LLAMA_SRC" && -d "$LLAMA_SRC/ggml/include" ]] || {
  echo "ERROR: set LLAMA_CPP_SRC (or --llama-src) to stock llama.cpp v1.1.0 source tree" >&2
  exit 1
}

WRAP="$REPO_ROOT/build/kr260-wrap"
LLAMA_BUILD="$REPO_ROOT/build/kr260-llama"
PENZAI_BUILD="$REPO_ROOT/build/kr260-penzai"
BUNDLE="$REPO_ROOT/build/kr260-bundle/bin"
mkdir -p "$WRAP" "$BUNDLE"

cat > "$WRAP/cc" <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do
  case "\$a" in -march=*) ;; *) args+=("\$a") ;; esac
done
exec "$ZIG_BIN" cc -target aarch64-linux-gnu.2.39 -mcpu=cortex_a53 "\${args[@]}"
EOF
cat > "$WRAP/cxx" <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do
  case "\$a" in -march=*) ;; *) args+=("\$a") ;; esac
done
exec "$ZIG_BIN" c++ -target aarch64-linux-gnu.2.39 -mcpu=cortex_a53 "\${args[@]}"
EOF
cat > "$WRAP/ar" <<EOF
#!/usr/bin/env bash
exec "$ZIG_BIN" ar "\$@"
EOF
cat > "$WRAP/ranlib" <<EOF
#!/usr/bin/env bash
exec "$ZIG_BIN" ranlib "\$@"
EOF
chmod +x "$WRAP"/{cc,cxx,ar,ranlib}

if (( ! PENZAI_ONLY )) || [[ ! -f "$LLAMA_BUILD/bin/libggml-base.so" ]]; then
  echo "== Cross-compiling stock llama.cpp v1.1.0 for KR260 (Cortex-A53) =="
  cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -G Ninja \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="$WRAP/cc" \
    -DCMAKE_CXX_COMPILER="$WRAP/cxx" \
    -DCMAKE_AR="$WRAP/ar" \
    -DCMAKE_RANLIB="$WRAP/ranlib" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF
  cmake --build "$LLAMA_BUILD" --target llama-cli llama-server ggml ggml-base ggml-cpu -j

  # Link single-libc++ stripped llama-cli and llama-server against pure-C libggml/libggml-base
  # so zig's static libc++ never duplicates across shared C++ libraries.
  COMMON_OBJS=$(find \
    "$LLAMA_BUILD/src/CMakeFiles/llama.dir" \
    "$LLAMA_BUILD/common/CMakeFiles" \
    "$LLAMA_BUILD/vendor" \
    "$LLAMA_BUILD/tools/mtmd/CMakeFiles" \
    "$LLAMA_BUILD/tools/server/CMakeFiles/server-context.dir" \
    "$LLAMA_BUILD/tools/server/CMakeFiles/llama-server-impl.dir" \
    "$LLAMA_BUILD/ui/apps/chat/CMakeFiles/llama-ui.dir" \
    -name "*.o" | sort)
  CLI_OBJS=$(find "$LLAMA_BUILD/tools/cli/CMakeFiles/llama-cli-impl.dir" "$LLAMA_BUILD/tools/cli/CMakeFiles/llama-cli.dir" -name "*.o" | sort)
  SRV_OBJS=$(find "$LLAMA_BUILD/tools/server/CMakeFiles/llama-server.dir" -name "*.o" | sort)

  "$WRAP/cxx" -O3 -Wl,-s -Wl,-rpath,'$ORIGIN' $COMMON_OBJS $CLI_OBJS -L"$LLAMA_BUILD/bin" -lggml -lggml-base -lpthread -lm -ldl -o "$BUNDLE/llama-cli"
  "$WRAP/cxx" -O3 -Wl,-s -Wl,-rpath,'$ORIGIN' $COMMON_OBJS $SRV_OBJS -L"$LLAMA_BUILD/bin" -lggml -lggml-base -lpthread -lm -ldl -o "$BUNDLE/llama-server"
  cp -P "$LLAMA_BUILD"/bin/libggml*.so* "$BUNDLE/"
fi

echo "== Cross-compiling Penzai v2 (penzai, native helpers, libggml-penzai.so) for KR260 =="
cmake -S "$REPO_ROOT" -B "$PENZAI_BUILD" -G Ninja \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="$WRAP/cc" \
  -DCMAKE_CXX_COMPILER="$WRAP/cxx" \
  -DCMAKE_AR="$WRAP/ar" \
  -DCMAKE_RANLIB="$WRAP/ranlib" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-s" \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-s" \
  -DPENZAI_SANITIZERS=OFF \
  -DPENZAI_WITH_VERILATOR=OFF \
  -DPENZAI_WITH_GGML=ON \
  -DPENZAI_LLAMA_SRC_DIR="$LLAMA_SRC" \
  -DPENZAI_GGML_LIB_DIR="$LLAMA_BUILD/bin"
cmake --build "$PENZAI_BUILD" --target penzai_project penzai_bench audio_ffn ggml-penzai -j
cmake --install "$PENZAI_BUILD" --prefix "$REPO_ROOT/build/kr260-bundle"
cp -P "$PENZAI_BUILD/libggml-penzai.so" "$BUNDLE/"
ls -lh "$BUNDLE/"

if (( DEPLOY )); then
  SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=10)
  if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
    SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
  fi
  echo "== Deploying pre-built aarch64 bundle -> $BOARD:$REMOTE_DIR/bin =="
  ssh "${SSH_ARGS[@]}" "$BOARD" "sudo mkdir -p '$REMOTE_DIR/bin' '$REMOTE_DIR/models' && sudo chown -R \$(id -un):\$(id -gn) '$REMOTE_DIR'"
  rsync -avz --delete -e "ssh ${SSH_ARGS[*]}" "$BUNDLE/" "$BOARD:$REMOTE_DIR/bin/"
  echo "== Done! Run: BOARD=$BOARD PENZAI_BACKEND=fpga nix run .#serve-kr260 -- -m $REMOTE_DIR/models/Bonsai-1.7B-Q1_0.gguf =="
fi
