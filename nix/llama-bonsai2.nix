{ pkgs }:
let
  # Opt-in reference dependency. The production llama pin and packages remain
  # independent: this revision supplies Bonsai2's activation Hadamard transforms.
  revision = "0082ac24a89ae62132041b40e2c0170e278a98f4";
  archive = pkgs.fetchurl {
    url = "https://github.com/PrismML-Eng/llama.cpp/archive/${revision}.tar.gz";
    hash = "sha256-PLEZIqr82FU0sg9UbD2FuctH26xvKYZNLdhBKIfCSJc=";
  };
  inferencePatch = pkgs.runCommand "llama-bonsai2-inference.patch" {
    nativeBuildInputs = [ pkgs.patchutils ];
  } ''
    # Prism changed sampling validation and model-loading setup. Rebase those
    # two files explicitly, sharing the remaining inference-v1 changes.
    filterdiff -x '*/common/sampling.cpp' -x '*/src/llama-model.cpp' \
      ${../patches/llama-inference-v1.patch} > "$out"
  '';
  source = pkgs.stdenvNoCC.mkDerivation {
    pname = "penzai-llama-bonsai2-source";
    version = revision;
    src = archive;
    phases = [ "unpackPhase" "patchPhase" "installPhase" ];
    patches = [
      inferencePatch
      ../patches/llama-bonsai2-inference-compat.patch
      # Rebased independently because Prism adds MTP/capture APIs. Its C ABI is
      # identical to graph_executor.h; the additional APIs are denied while the
      # private graph executor owns state. No model allowlist is expanded here.
      ../patches/llama-bonsai2-graph-executor.patch
    ];
    installPhase = ''
      mkdir -p "$out"
      cp -R . "$out/"
    '';
  };
  library = pkgs.libcxxStdenv.mkDerivation {
    pname = "penzai-llama-cpp-bonsai2";
    version = revision;
    src = source;
    nativeBuildInputs = [ pkgs.cmake pkgs.ninja ];
    cmakeFlags = [
      "-DBUILD_SHARED_LIBS=ON"
      "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON"
      "-DLLAMA_BUILD_COMMON=ON"
      "-DLLAMA_BUILD_TESTS=OFF"
      "-DLLAMA_BUILD_EXAMPLES=OFF"
      "-DLLAMA_BUILD_TOOLS=OFF"
      "-DLLAMA_BUILD_SERVER=OFF"
      "-DLLAMA_CURL=OFF"
      "-DGGML_BACKEND_DL=OFF"
      "-DGGML_METAL=OFF"
      "-DGGML_ACCELERATE=OFF"
      "-DGGML_BLAS=OFF"
      "-DGGML_OPENMP=OFF"
      "-DGGML_NATIVE=OFF"
    ];
    buildPhase = ''
      runHook preBuild
      cmake --build . --target llama llama-common
      runHook postBuild
    '';
    installPhase = ''
      runHook preInstall
      mkdir -p "$out/lib" "$out/include/ggml"
      find . \( -type f -o -type l \) \
        \( -name 'lib*.so*' -o -name 'lib*.dylib' -o -name 'lib*.a' \) \
        -exec cp -P {} "$out/lib/" \;
      cp -R "$src/include/." "$out/include/"
      cp -R "$src/ggml/include/." "$out/include/ggml/"
      runHook postInstall
    '';
    passthru = { inherit revision source; };
  };
in
{ inherit revision source library; }
