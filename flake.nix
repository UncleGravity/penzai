{
  description = "Penzai — Bonsai inference on the KR260 FPGA";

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
          buildTools = [ pkgs.cmake pkgs.ninja ];
          # The host only needs the backend loader and its public C ABI.
          ggml = pkgs.stdenv.mkDerivation {
            pname = "ggml";
            version = "1.1.0";
            src = llama-cpp-src;
            nativeBuildInputs = buildTools;
            cmakeFlags = [
              "-DBUILD_SHARED_LIBS=ON" "-DGGML_BACKEND_DL=ON"
              "-DGGML_NATIVE=OFF" "-DGGML_OPENMP=OFF" "-DGGML_BLAS=OFF"
              "-DGGML_METAL=OFF" "-DGGML_ACCELERATE=OFF"
              "-DLLAMA_BUILD_TESTS=OFF" "-DLLAMA_BUILD_EXAMPLES=OFF"
              "-DLLAMA_BUILD_SERVER=OFF" "-DLLAMA_BUILD_TOOLS=OFF"
              "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON" "-DCMAKE_INSTALL_RPATH=${placeholder "out"}/lib"
            ];
            buildPhase = ''cmake --build . --target ggml ggml-base -j "$NIX_BUILD_CORES"'';
            installPhase = ''
              mkdir -p "$out/lib"
              cp -P bin/libggml* "$out/lib/"
            '';
          };
          penzaiSrc = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [ ./CMakeLists.txt ./runtime ./apps ./tests ];
          };
          ggmlEnv = {
            LLAMA_CPP_SRC = "${llama-cpp-src}";
            GGML_LIB_DIR = "${ggml}/lib";
          };
        in
        {
          packages.default = pkgs.stdenv.mkDerivation (ggmlEnv // {
            pname = "penzai";
            version = "2.0.0";
            src = penzaiSrc;
            nativeBuildInputs = buildTools;
            buildInputs = [ ggml ];
            cmakeFlags = [ "-DCMAKE_SKIP_RPATH=OFF" ];
            doCheck = true;
            checkPhase = "ctest --output-on-failure -L host --no-tests=error";
          });

          devShells.default = pkgs.mkShell (ggmlEnv // {
            nativeBuildInputs = buildTools ++ [
              # Nix Flex uses int on Darwin too. Match the nixpkgs fix for 5.050
              # so macOS 26 does not rewrite only the lexer definitions to size_t.
              (if pkgs.stdenv.hostPlatform.isDarwin && pkgs.verilator.version == "5.050"
               then pkgs.verilator.overrideAttrs (old: {
                 postPatch = (old.postPatch or "") + ''
                   substituteInPlace src/flexfix \
                     --replace-fail 'if platform.system() == "Darwin":' 'if False:'
                 '';
               })
               else pkgs.verilator)
              pkgs.python3 pkgs.yosys pkgs.sby pkgs.boolector
              pkgs.python3Packages.click # yosys-witness decodes failed proofs
              pkgs.openssh pkgs.rsync pkgs.zig
            ];
          });
        };
    };
}
