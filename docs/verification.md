# Penzai v2 Verification Guide

Penzai v2 uses **CMake + CTest** (with label filtering) as the single test runner across C++20 runtime tests, GF180 Profile-2 Rev 2 ASIC Verilator co-simulations, stock `llama.cpp v1.1.0` plugin tests, and KR260 FPGA RTL lint/sim/formal/QoR suites. A thin top-level `Makefile` provides short commands.

## Quick Commands

```sh
# 1. Build & run C++20 + GF180 Profile-2 Rev 2 Verilator co-sim tests (ASan + UBSan)
make test

# 2. Verify generated register headers & LUTs (engine_regs.{hpp,vh}, flash_luts.vh, SwiGLU FNV64)
make regmap-check

# 3. Run FPGA RTL lint (production engine + ASIC bridge + source closure + regmap check)
make rtl-lint

# 4. Run all FPGA Verilator unit & integration sims in parallel
make rtl-sim

# 5. Run all SymbiYosys formal proofs in parallel
make rtl-formal

# 6. Run Yosys QoR checks in parallel
make rtl-qor
```

## Filtering Individual Suites with CTest

Any single C++ or RTL suite can be selected directly by regex without editing build files:

```sh
# List all discovered tests and their labels
ctest --test-dir build/dev -N

# Run only attention unit sims
ctest --test-dir build/dev -R attention --output-on-failure -j

# Run only formal math proofs
ctest --test-dir build/dev -L rtl-formal -R math --output-on-failure -j
```

## Zero-Patch `llama.cpp v1.1.0` Plugin Verification

```sh
cmake -B build/dev -G Ninja \
  -DPENZAI_SANITIZERS=ON -DPENZAI_WITH_VERILATOR=ON -DPENZAI_WITH_GGML=ON \
  -DPENZAI_LLAMA_SRC_DIR="$LLAMA_CPP_SRC" \
  -DPENZAI_GGML_LIB_DIR="$PWD/build/llama/bin"
cmake --build build/dev -j
ctest --test-dir build/dev -L cpp --output-on-failure -j
```

## Hardware Bring-Up on KR260

```sh
# Raw FPGA hardware benchmark (Bonsai-1.7B-Q1_0.gguf on penzai-f225)
BOARD=ubuntu@192.168.1.50 nix run .#bench-kr260 -- \
  --backend fpga --model /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf --prefill 8 --tokens 128

# Stock llama-server HTTP UI forwarded to http://127.0.0.1:8080
BOARD=ubuntu@192.168.1.50 PENZAI_BACKEND=fpga nix run .#serve-kr260 -- \
  -m /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf -c 4096
```
