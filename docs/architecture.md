# Penzai v2 Architecture

Penzai v2 unifies the KR260 FPGA accelerator, the GF180 Profile-2 Rev 2 ASIC runtime, and standalone ML apps (`audio_ffn`, `penzai_bench`) into one Modern C++20 codebase with **zero `llama.cpp` patches** and **zero custom TCP RPC daemons**.

## Layer Stack

```
  Stock llama.cpp v1.1.0 (llama-cli / llama-server)       Standalone Apps (penzai_bench, audio_ffn)
                       │                                                    │
         dlopen("libggml-penzai")                                           │
         (C ABI only: ggml_backend_init)                                    │
                       ▼                                                    │
       ┌───────────────────────────────┐                                    │
       │  runtime/ggml/                │                                    │
       │  ggml_buffer + ggml_penzai    │                                    │
       └───────────────┬───────────────┘                                    │
                       │                                                    │
                       ▼                                                    ▼
       ┌─────────────────────────────────────────────────────────────────────────┐
       │                       libpenzai_runtime (C++20)                         │
       │                                                                         │
       │  Core:   packing.cpp (5 formats + zero-intermediate GGUF repack)        │
       │          asic_tiler.cpp (4 KiB bursts + concurrent !WBANK ping-pong)    │
       │          fpga_lower.cpp (graph hash plan cache + fail-closed split)     │
       │                                                                         │
       │  Drivers:                                                               │
       │   • cpu_ref.cpp         -> bit-exact Profile-2 Rev 2 ASIC emulator      │
       │   • asic_verilator.cpp  -> live GF180 RTL co-sim (MAX_ACTIVE_BANKS<=1)  │
       │   • asic_kr260.cpp      -> KR260 AXI-Lite FIFO bridge (0xA0010000)      │
       │   • fpga_plan.cpp       -> KR260 resident engine (0xA0000000) + XRT BO  │
       └─────────────────────────────────────────────────────────────────────────┘
```

## Two Hardware Execution Modes

### 1. KR260 FPGA Resident Command-Plan Mode (`PENZAI_BACKEND=fpga`)
- **Zero-patch whole-graph claim:** `libggml-penzai` registers a `GGML_BACKEND_DEVICE_TYPE_GPU` device with a custom `Penzai_FPGA_DDR` buffer type backed by `libxrt_coreutil.so.2` (`dlopen` at runtime, explicit `xrtBOSync` cache maintenance on Cortex-A53).
- **Fail-closed split guard:** `FpgaGraphLowerer` validates that every compute op in the `ggml_cgraph` is FPGA-supported and resident in FPGA DDR, refusing silent CPU/FPGA graph bounces.
- **1 MMIO doorbell kick/token:** Compiled 128-byte command plans are cached in DDR by structural graph hash. Supports both full DDR FP32 logits (`~594 KiB`, `<0.7%` overhead) and legacy winner-only `engine v9` bitstreams via an automatic `-INFINITY` + `logits[winner]` compatibility shim.

### 2. GF180 Profile-2 Rev 2 ASIC Mode (`PENZAI_BACKEND=asic-sim | asic | cpu-ref`)
- **Co-processor matmul offload:** Claims `GGML_OP_MUL_MAT` for `Q1_0`, `Q2_0`, `Q4_0`, and `Q8_0` weights (`K % 32 == 0`), lazily repacking GGUF blocks directly into 16-lane panel-major tiles once at load time (zero per-token repacking).
- **Concurrent `!WBANK` ping-pong:** While Bank `wbank` is being computed by the 16-lane Radix-4 Booth engine, `AsicTiler` streams the next tile into `!wbank` via 4 KiB CRC-32C bursts while keeping Bank-3 FP32 accumulators resident across K tiles.
- **Hardware power invariant:** `VerilatorAsicTransport` checks `popcount(mem_valid & mem_ready) <= 1` on every rising clock edge against live `waferspace` RTL.

## Safety & Build Discipline
- Strict C++20: `-std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -fno-exceptions -fno-rtti`.
- Explicit `[[nodiscard]] Result<T>` error propagation, `std::span` bounds safety, `std::bit_cast`, RAII move-only handles, ASan + UBSan on all unit/Verilator tests.
- Plugin symbol isolation: `-fvisibility=hidden` + explicit linker export list so `libggml-penzai` exports **only** `ggml_backend_init` and `ggml_backend_score`.
