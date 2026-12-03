{
  description = "Penzai v2 — Unified Modern C++20 runtime & zero-patch ggml backend for KR260 FPGA and GF180 Profile-2 Rev 2 ASIC";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    llama-cpp-src = {
      # Stock upstream llama.cpp v1.1.0 (zero patches; includes native Q1_0 and Q2_0).
      url = "github:ggml-org/llama.cpp/v1.1.0";
      flake = false;
    };
  };

  outputs = inputs@{ flake-parts, nixpkgs, llama-cpp-src, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      perSystem = { system, ... }:
        let
          pkgs = import nixpkgs { inherit system; };
          soExt = if pkgs.stdenv.hostPlatform.isDarwin then "dylib" else "so";
          libPathVar = if pkgs.stdenv.hostPlatform.isDarwin then "DYLD_LIBRARY_PATH" else "LD_LIBRARY_PATH";

          # Stock unpatched llama.cpp v1.1.0 with dynamic backend loading (GGML_BACKEND_DL=ON).
          llama-cpp = pkgs.stdenv.mkDerivation {
            pname = "llama-cpp-v1.1.0";
            version = "1.1.0";
            src = llama-cpp-src;

            nativeBuildInputs = [
              pkgs.cmake
              pkgs.ninja
            ];

            cmakeFlags = [
              "-DBUILD_SHARED_LIBS=ON"
              "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"
              "-DGGML_BACKEND_DL=ON"
              "-DGGML_METAL=OFF"
              "-DGGML_ACCELERATE=OFF"
              "-DGGML_BLAS=OFF"
              "-DLLAMA_BUILD_COMMON=ON"
              "-DLLAMA_BUILD_TOOLS=ON"
              "-DLLAMA_BUILD_SERVER=ON"
              "-DLLAMA_BUILD_TESTS=OFF"
              "-DLLAMA_BUILD_EXAMPLES=OFF"
              "-DLLAMA_CURL=OFF"
            ];

            buildPhase = ''
              runHook preBuild
              cmake --build . --target llama-cli llama-server ggml ggml-base ggml-cpu -j "$NIX_BUILD_CORES"
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              mkdir -p "$out/bin" "$out/lib" "$out/include/ggml" "$out/src/ggml"
              cp bin/llama-cli bin/llama-server "$out/bin/"
              find bin -maxdepth 1 \( -name 'lib*.so*' -o -name 'lib*.dylib*' \) \
                -exec cp -P {} "$out/lib/" \;
              cp -R "$src/ggml/include/." "$out/include/ggml/"
              cp "$src/ggml/src/ggml-backend-impl.h" "$out/src/ggml/"
              runHook postInstall
            '';
          };

          penzaiSrc = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              ./CMakeLists.txt
              ./runtime
              ./apps
              ./tests
            ];
          };

          penzai = pkgs.stdenv.mkDerivation {
            pname = "penzai";
            version = "2.0.0";
            src = penzaiSrc;

            nativeBuildInputs = [
              pkgs.cmake
              pkgs.ninja
            ];

            buildInputs = [ llama-cpp ];

            cmakeFlags = [
              "-DCMAKE_BUILD_TYPE=Release"
              "-DPENZAI_SANITIZERS=OFF"
              "-DPENZAI_WITH_VERILATOR=OFF"
              "-DPENZAI_WITH_GGML=ON"
              "-DPENZAI_GGML_INCLUDE_DIR=${llama-cpp}/include/ggml"
              "-DPENZAI_GGML_SRC_DIR=${llama-cpp}/src/ggml"
              "-DPENZAI_GGML_LIB_DIR=${llama-cpp}/lib"
            ];

            doCheck = true;
            checkPhase = ''
              runHook preCheck
              ctest --output-on-failure -j "$NIX_BUILD_CORES"
              runHook postCheck
            '';

            installPhase = ''
              runHook preInstall
              mkdir -p "$out/bin" "$out/lib"
              cp penzai_bench audio_ffn "$out/bin/"
              cp libggml-penzai.${soExt} libpenzai_runtime.a "$out/lib/"
              runHook postInstall
            '';
          };

          llama-cli-local = pkgs.writeShellApplication {
            name = "llama-cli";
            text = ''
              export GGML_BACKEND_PATH="${penzai}/lib/libggml-penzai.${soExt}"
              export PENZAI_BACKEND="''${PENZAI_BACKEND:-cpu-ref}"
              export ${libPathVar}="${llama-cpp}/lib:${penzai}/lib''${${libPathVar}:+:''${${libPathVar}}}"
              exec "${llama-cpp}/bin/llama-cli" "$@"
            '';
          };

          deploy-kr260 = pkgs.writeShellApplication {
            name = "deploy-kr260";
            runtimeInputs = [ pkgs.openssh pkgs.rsync ];
            text = ''
              set -euo pipefail
              BOARD="''${BOARD:-ubuntu@kria}"
              REMOTE_DIR="''${PENZAI_REMOTE_DIR:-/opt/penzai}"
              SSH_ARGS=(-o BatchMode=yes -o ConnectTimeout=10)
              if [ -n "''${PENZAI_SSH_IDENTITY:-}" ]; then
                SSH_ARGS+=(-o IdentityAgent=none -o IdentitiesOnly=yes -i "$PENZAI_SSH_IDENTITY")
              fi
              echo "== syncing Penzai v2 C++20 sources -> $BOARD:$REMOTE_DIR/src =="
              ssh "''${SSH_ARGS[@]}" "$BOARD" "sudo mkdir -p '$REMOTE_DIR/src' '$REMOTE_DIR/models' && sudo chown -R \$(id -un):\$(id -gn) '$REMOTE_DIR'"
              rsync -avz --delete -e "ssh ''${SSH_ARGS[*]}" \
                CMakeLists.txt runtime apps tests \
                "$BOARD:$REMOTE_DIR/src/"
              echo "== building Penzai v2 on $BOARD (parallel Ninja) =="
              ssh "''${SSH_ARGS[@]}" "$BOARD" "
                set -euo pipefail
                cd '$REMOTE_DIR/src'
                EXTRA_FLAGS=()
                if [ -d '$REMOTE_DIR/llama.cpp' ]; then
                  EXTRA_FLAGS+=(-DPENZAI_WITH_GGML=ON -DPENZAI_LLAMA_SRC_DIR='$REMOTE_DIR/llama.cpp' -DPENZAI_GGML_LIB_DIR='$REMOTE_DIR/llama.cpp/build/bin')
                fi
                cmake -B '$REMOTE_DIR/build' -G Ninja -DCMAKE_BUILD_TYPE=Release -DPENZAI_SANITIZERS=OFF -DPENZAI_WITH_VERILATOR=OFF \"''${EXTRA_FLAGS[@]}\"
                cmake --build '$REMOTE_DIR/build' -j
                ctest --test-dir '$REMOTE_DIR/build' --output-on-failure -j
              "
              echo "== deployed Penzai v2 to $BOARD:$REMOTE_DIR/build =="
            '';
          };

          sync-models = pkgs.writeShellApplication {
            name = "sync-models";
            runtimeInputs = [ pkgs.openssh pkgs.rsync ];
            text = ''
              set -euo pipefail
              BOARD="''${BOARD:-ubuntu@kria}"
              REMOTE_DIR="''${PENZAI_REMOTE_DIR:-/opt/penzai/models}"
              SRC="''${1:-./models}"
              echo "== syncing $SRC -> $BOARD:$REMOTE_DIR =="
              rsync -avP "$SRC" "$BOARD:$REMOTE_DIR/"
            '';
          };

          serve-kr260 = pkgs.writeShellApplication {
            name = "serve-kr260";
            runtimeInputs = [ pkgs.openssh ];
            text = ''
              set -euo pipefail
              BOARD="''${BOARD:-ubuntu@kria}"
              REMOTE_DIR="''${PENZAI_REMOTE_DIR:-/opt/penzai}"
              PORT="''${PENZAI_PORT:-8080}"
              BACKEND="''${PENZAI_BACKEND:-fpga}"
              echo "== forwarding http://127.0.0.1:$PORT -> $BOARD (PENZAI_BACKEND=$BACKEND) =="
              exec ssh -o ServerAliveInterval=15 -L "127.0.0.1:$PORT:127.0.0.1:$PORT" "$BOARD" \
                "sudo PENZAI_BACKEND='$BACKEND' GGML_BACKEND_PATH='$REMOTE_DIR/build/libggml-penzai.so' \
                 LD_LIBRARY_PATH='$REMOTE_DIR/llama.cpp/build/bin:$REMOTE_DIR/build' \
                 '$REMOTE_DIR/llama.cpp/build/bin/llama-server' --host 127.0.0.1 --port '$PORT' $*"
            '';
          };

          bench-kr260 = pkgs.writeShellApplication {
            name = "bench-kr260";
            runtimeInputs = [ pkgs.openssh ];
            text = ''
              set -euo pipefail
              BOARD="''${BOARD:-ubuntu@kria}"
              REMOTE_DIR="''${PENZAI_REMOTE_DIR:-/opt/penzai}"
              exec ssh "$BOARD" "sudo '$REMOTE_DIR/build/penzai_bench' --backend asic $*"
            '';
          };

          mkApp = pkg: bin: desc: {
            type = "app";
            program = "${pkg}/bin/${bin}";
            meta.description = desc;
          };
        in
        {
          packages = {
            inherit llama-cpp penzai deploy-kr260 sync-models serve-kr260 bench-kr260;
            llama-cli = llama-cli-local;
            default = penzai;
          };

          apps = {
            default = mkApp penzai "penzai_bench" "Run standalone Penzai hardware/emulator benchmark";
            penzai-bench = mkApp penzai "penzai_bench" "Run standalone Penzai hardware/emulator benchmark";
            audio-ffn = mkApp penzai "audio_ffn" "Run standalone FastConformer ternary audio FFN";
            llama-cli = mkApp llama-cli-local "llama-cli" "Stock llama.cpp v1.1.0 CLI with libggml-penzai";
            deploy-kr260 = mkApp deploy-kr260 "deploy-kr260" "Sync and build Penzai v2 on KR260 over SSH";
            sync-models = mkApp sync-models "sync-models" "Rsync GGUF models to KR260";
            serve-kr260 = mkApp serve-kr260 "serve-kr260" "Run stock llama-server on KR260 with SSH port forward";
            bench-kr260 = mkApp bench-kr260 "bench-kr260" "Run penzai_bench on KR260 over SSH";
          };

          devShells.default = pkgs.mkShell {
            nativeBuildInputs = [
              pkgs.cmake
              pkgs.ninja
              pkgs.verilator
              pkgs.python3
              pkgs.yosys
              pkgs.sby
              pkgs.openssh
              pkgs.rsync
            ];
            LLAMA_CPP_SRC = "${llama-cpp-src}";
          };
        };
    };
}
