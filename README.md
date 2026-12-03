# Penzai v2

Unified Modern C++20 runtime, zero-patch `llama.cpp v1.1.0` `ggml_backend` plugin, and standalone edge applications targeting **both**:

1. **KR260 FPGA Resident Command-Plan Engine (`fpga`)** — maximum tok/s accelerator on AMD Kria KR260 (`xck26`, `f225`). Claims the entire `ggml_cgraph` with a resident XRT DDR buffer type (`xrtBOSync`), compiles the graph once into a DDR-resident command plan, enforces a fail-closed split guard, and executes each token with **1 MMIO doorbell kick**.
2. **GF180 Profile-2 Rev 2 ASIC (`asic` & `asic-sim`)** — tapeout-candidate 16-lane multiplier-free Radix-4 Modified Booth FP32 matrix accelerator (`Q1_0`, `Q2_0`, `SHERRY34`, `Q4_0`, `Q8_0`). Runs bit-exact on the software emulator (`cpu-ref`), live Verilator RTL (`asic-sim`, verifying `MAX_ACTIVE_BANKS <= 1` on every rising clock edge), and the KR260 AXI-Lite ASIC bridge (`asic` at `0xA0010000`).

> Legacy Zig/RPC/patched-`llama.cpp` history is preserved at tag `checkpoint/pre-v2-reorg`.

## Repository Layout

```
penzai/
├── CMakeLists.txt             # Strict C++20 + Ninja + ASan/UBSan + Verilator + ggml plugin
├── flake.nix                  # Stock upstream llama.cpp v1.1.0 (zero patches) + Mac->KR260 apps
├── runtime/
│   ├── include/penzai/        # result.hpp, types.hpp, packing.hpp, device.hpp, fpga_engine_v9.hpp, xrt_mmio.hpp, engine_regs.hpp
│   ├── core/                  # packing.cpp (5 formats + zero-intermediate GGUF), asic_tiler.cpp (ping-pong)
│   ├── drivers/               # asic_wire.cpp (V3 CRC-32C), cpu_ref.cpp, asic_verilator.cpp, asic_kr260.cpp, fpga_engine_v9.cpp, xrt_mmio.cpp
│   └── ggml/                  # Zero-patch libggml-penzai plugin (-fvisibility=hidden, exports only ggml_backend_init/score)
├── apps/
│   ├── penzai_bench.cpp       # Standalone hardware bring-up & ping-pong benchmark (zero llama.cpp dep)
│   └── audio_ffn.cpp          # Standalone FastConformer SHERRY34/Q2_0 audio FFN runner (zero llama.cpp dep)
├── tests/                     # test_harness.hpp, test_packing, test_asic_wire, test_fpga_engine_v9, test_asic_bridge_cosim, test_ggml_plugin
└── fpga/
    ├── rtl/                   # Production KR260 LLM engine Verilog (untouched)
    ├── bridge/                # Minimal KR260 AXI-Lite TX/RX FIFO bridge for the GF180 ASIC (axi_asic_bridge.sv)
    ├── regmap/                # engine.regmap -> engine_regs.vh, engine_address_map.tcl, engine_regs.hpp
    ├── scripts/               # gen_rtl_tables.py (single-source regmap + Flash/SwiGLU LUT generator)
    └── build/                 # Parameterized build.sh / deploy.sh / build.tcl (--target engine|asic-bridge, auto-parallel Vivado)
```

## Quick Start (macOS / Linux)

### 1. Build & Test Everything with ASan + UBSan + Live Verilator RTL

```sh
cmake -B build -G Ninja \
  -DPENZAI_SANITIZERS=ON \
  -DPENZAI_WITH_VERILATOR=ON \
  -DPENZAI_WITH_GGML=ON \
  -DPENZAI_LLAMA_SRC_DIR="$LLAMA_CPP_SRC" \
  -DPENZAI_GGML_LIB_DIR="$PWD/build-llama/bin"
cmake --build build -j
ctest --test-dir build --output-on-failure -j
```

### 2. Run Standalone Benchmarks & Audio Classifier (Zero `llama.cpp` Needed)

```sh
./build/penzai_bench --backend asic-sim --format sherry --m 4 --n 128 --k 256
./build/audio_ffn --backend asic-sim --frames 4
```

### 3. Mac -> KR260 Workflow

```sh
# 1. Sync & compile Penzai v2 directly on the KR260 over SSH
BOARD=ubuntu@kria nix run .#deploy-kr260

# 2. One-time resumable GGUF model sync
BOARD=ubuntu@kria nix run .#sync-models -- ./models/Bonsai-1.7B

# 3. Start stock llama-server on the KR260 (auto-forwards http://127.0.0.1:8080 to your Mac)
BOARD=ubuntu@kria PENZAI_BACKEND=fpga nix run .#serve-kr260 -- -m /opt/penzai/models/Bonsai-1.7B/Bonsai-1.7B-Q1_0.gguf

# 4. Run ASIC bring-up benchmark on the KR260
BOARD=ubuntu@kria nix run .#bench-kr260
```

### 4. FPGA Bitstream Builds (Parameterized & Full VM Parallelism)

```sh
# Regenerate C++20 & Verilog register headers + verify LUTs
python3 fpga/scripts/gen_rtl_tables.py --check

# Build & deploy the full KR260 LLM engine (f225)
(cd fpga/build && ./build.sh --target engine f225 && ./deploy.sh --target engine f225)

# Build & deploy the minimal GF180 ASIC bridge (f100, 0xA0010000)
(cd fpga/build && ./build.sh --target asic-bridge f100 && ./deploy.sh --target asic-bridge f100)
```
