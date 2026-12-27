#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the native KR260 CLI, plugin and stock llama.cpp tools on the host.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_ROOT="$PWD"
if (( $# > 1 )) || [[ -n "${1:-}" && $1 != --deploy ]]; then
  echo "Usage: $0 [--deploy]" >&2
  exit 2
fi
if [[ "${1:-}" == --deploy ]]; then
  : "${BOARD:?Set BOARD to your KR260 SSH destination}"
fi

LLAMA_SRC="${LLAMA_CPP_SRC:?Use nix develop or set LLAMA_CPP_SRC}"
ZIG_BIN="$(command -v zig)"
WRAP="$REPO_ROOT/build/kr260-wrap"
LLAMA_BUILD="$REPO_ROOT/build/kr260-llama"
PENZAI_BUILD="$REPO_ROOT/build/kr260-penzai"
BUNDLE="$REPO_ROOT/build/kr260-bundle/bin"
mkdir -p "$WRAP" "$BUNDLE"


# Zig already targets the A53. Drop host -march flags from upstream CMake.
for compiler in cc cxx; do
  driver=cc
  if [[ $compiler == cxx ]]; then driver=c++; fi
  cat > "$WRAP/$compiler" <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do
  case "\$a" in -march=*) ;; *) args+=("\$a") ;; esac
done
exec "$ZIG_BIN" $driver -target aarch64-linux-gnu.2.39 -mcpu=cortex_a53 "\${args[@]}"
EOF
done
for tool in ar ranlib; do
  printf '#!/usr/bin/env bash\nexec "%s" %s "$@"\n' "$ZIG_BIN" "$tool" > "$WRAP/$tool"
done
chmod +x "$WRAP"/{cc,cxx,ar,ranlib}

cross=(-G Ninja -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64
       -DCMAKE_CXX_COMPILER="$WRAP/cxx" -DCMAKE_AR="$WRAP/ar" -DCMAKE_RANLIB="$WRAP/ranlib"
       -DCMAKE_BUILD_TYPE=Release)
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" "${cross[@]}" -DCMAKE_C_COMPILER="$WRAP/cc" \
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$LLAMA_BUILD" --target llama-cli llama-server ggml ggml-base ggml-cpu -j "${JOBS:-6}"

# Keep one copy of Zig's static libc++ per executable. Only the C ABI
# crosses the ggml shared-library boundary. No upstream source patches.
(
  cd "$LLAMA_BUILD"
  objects() { find "$@" -name '*.o' | LC_ALL=C sort; }
  objects src/CMakeFiles/llama.dir common/CMakeFiles vendor tools/mtmd/CMakeFiles \
    tools/server/CMakeFiles/{server-context,llama-server-impl}.dir \
    ui/apps/chat/CMakeFiles/llama-ui.dir > common.rsp
  for app in cli server; do
    objects "tools/$app/CMakeFiles/llama-$app.dir" > "$app.rsp"
    if [[ $app == cli ]]; then objects tools/cli/CMakeFiles/llama-cli-impl.dir >> cli.rsp; fi
    "$WRAP/cxx" -O3 -Wl,-s -Wl,-rpath,\$ORIGIN @common.rsp "@$app.rsp" \
      -Lbin -lggml -lggml-base -lpthread -lm -ldl -o "$BUNDLE/llama-$app"
  done
  cp -P bin/libggml*.so* "$BUNDLE/"
)

cmake -S . -B "$PENZAI_BUILD" "${cross[@]}" -DBUILD_TESTING=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-s" -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-s" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DPENZAI_LLAMA_SRC_DIR="$LLAMA_SRC" -DPENZAI_GGML_LIB_DIR="$LLAMA_BUILD/bin"
cmake --build "$PENZAI_BUILD" -j "${JOBS:-6}"
cp "$PENZAI_BUILD"/{penzai,libggml-penzai.so} "$BUNDLE/"
echo "KR260 binaries in $BUNDLE"

if [[ "${1:-}" == --deploy ]]; then
  REMOTE_DIR="${PENZAI_REMOTE_DIR:-/opt/penzai}"
  [[ "$REMOTE_DIR" =~ ^/[a-zA-Z0-9._/-]+$ && "$REMOTE_DIR" != *..* ]] || { echo "Invalid remote directory" >&2; exit 2; }
  SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=10)
  if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
    SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
  fi
  ssh "${SSH_ARGS[@]}" -- "$BOARD" \
    "sudo -n mkdir -p '$REMOTE_DIR/bin' '$REMOTE_DIR/models' && sudo -n chown \$(id -u):\$(id -g) '$REMOTE_DIR/bin' '$REMOTE_DIR/models'"
  cd "$BUNDLE"
  rsync -avz -e "ssh ${SSH_ARGS[*]}" -- penzai llama-cli llama-server libggml*.so* "$BOARD:$REMOTE_DIR/bin/"
fi
