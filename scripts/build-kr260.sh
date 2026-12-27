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
  REMOTE_DIR="${PENZAI_REMOTE_DIR:-/opt/penzai}"
  name='[a-zA-Z0-9_-][a-zA-Z0-9._-]*'
  [[ "$REMOTE_DIR" =~ ^/$name(/$name)*$ ]] || { echo "Invalid remote directory" >&2; exit 2; }
fi

LLAMA_SRC="${LLAMA_CPP_SRC:?Use nix develop or set LLAMA_CPP_SRC}"
ZIG_BIN="$(command -v zig)"
WRAP="$REPO_ROOT/build/kr260-wrap"
LLAMA_BUILD="$REPO_ROOT/build/kr260-llama"
PENZAI_BUILD="$REPO_ROOT/build/kr260-penzai"
OUTPUT="$REPO_ROOT/build/kr260-bundle"
[[ ! -L "$OUTPUT" ]] || { echo "Refusing symlinked bundle directory" >&2; exit 1; }
mkdir -p "$WRAP"
stage="$(mktemp -d "$REPO_ROOT/build/.kr260.XXXXXXXXXX")"
trap 'rm -rf "$stage"' EXIT
BUNDLE="$stage/bin"
mkdir "$BUNDLE"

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
  # Follow the current SONAME links only, ignoring stale versions in the build.
  for lib in bin/libggml{,-base,-cpu}.so; do
    [[ -f "$lib" ]] || { echo "Missing $lib" >&2; exit 1; }
    cp -P "$lib" "$BUNDLE/"
    while [[ -L "$lib" ]]; do
      lib="bin/$(readlink "$lib")"
      cp -P "$lib" "$BUNDLE/"
    done
  done
)

cmake -S . -B "$PENZAI_BUILD" "${cross[@]}" -DBUILD_TESTING=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-s" -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-s" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DPENZAI_LLAMA_SRC_DIR="$LLAMA_SRC" -DPENZAI_GGML_LIB_DIR="$LLAMA_BUILD/bin"
cmake --build "$PENZAI_BUILD" -j "${JOBS:-6}"
cp "$PENZAI_BUILD"/{penzai,libggml-penzai.so} "$BUNDLE/"
# Replace only the generated bin tree. Old builds can contain retired tools.
mkdir -p "$OUTPUT"
if [[ -e "$OUTPUT/bin" || -L "$OUTPUT/bin" ]]; then mv "$OUTPUT/bin" "$stage/old"; fi
mv "$BUNDLE" "$OUTPUT/bin"
BUNDLE="$OUTPUT/bin"
echo "KR260 binaries in $BUNDLE"

if [[ "${1:-}" == --deploy ]]; then
  SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=10)
  if [[ -n "${PENZAI_SSH_IDENTITY:-}" ]]; then
    SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
  fi
  ssh "${SSH_ARGS[@]}" -- "$BOARD" "bash -s -- '$REMOTE_DIR'" <<'REMOTE'
set -euo pipefail
for dir in "$1/bin" "$1/models"; do
  [[ "$(readlink -m "$dir")" == "$dir" ]] || { echo "Refusing symlinked path $dir" >&2; exit 1; }
  if [[ ! -e "$dir" ]]; then
    sudo -n install -d -o "$(id -u)" -g "$(id -g)" "$dir"
  fi
  [[ -d "$dir" && -w "$dir" ]] || { echo "Need a writable directory at $dir" >&2; exit 1; }
done
REMOTE
  rsync -avz -e "ssh ${SSH_ARGS[*]}" -- "$BUNDLE"/* "$BOARD:$REMOTE_DIR/bin/"
fi
