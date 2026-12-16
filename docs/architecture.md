# How Penzai schedules work

The standalone [applications](../apps/) and [ggml plugin](../runtime/ggml/)
share a C++20 runtime. The backend determines how much work the host hands to
the device.

## ASIC matrix engine

Follow a projection through the Profile 2 Rev 3 accelerator.

1. [Packing](../runtime/core/packing.cpp) groups output columns into panels of 16
   and separates packed weights from FP16 scales. The host quantizes each group
   of 32 input values to signed INT8 with its own FP16 scale.
2. [AsicTiler](../runtime/core/asic_tiler.cpp) divides large projections into
   jobs that fit four 4 KiB banks. It writes weights to Bank 0 or 1 and inputs
   and scales to Bank 2. The accelerator accumulates in FP32 in Bank 3.
3. [AsicClient](../runtime/drivers/asic_wire.cpp) sends V3 frames protected by
   CRC-32C. `RUN` acknowledges launch. The tiler waits for a successful
   `WAIT` before writing the next weight tile to the other bank. The benchmark
   can opt into concurrent uploads with `--overlap`.
4. The tiler reuses Bank 2 only after completion in either schedule.
   It refreshes inputs and scales as required and preserves partial sums across
   K chunks. It applies a requested activation on the last chunk and reads back
   the finished outputs.

The transport can be the [software model](../runtime/drivers/cpu_ref.cpp),
[Verilator endpoint](../runtime/drivers/asic_verilator.cpp) or
[physical KR260 bridge](../runtime/drivers/asic_kr260.cpp) at `0xA0010000`.
Verilator checks SRAM grants on rising edges. Software counters are estimates.
The bridge has a 100 MHz source and forwards a 25 MHz link clock.

The [plugin](../runtime/ggml/ggml_penzai.cpp) offloads contiguous 2D
`GGML_OP_MUL_MAT` operations with FP32 inputs and results. Supported GGUF
weights require K aligned to 128 for `Q1_0`, 64 for `Q2_0`, and 32 for
`Q4_0` or `Q8_0`. It caches repacked weights. The standalone packer also
accepts `SHERRY34` with exactly one zero per four consecutive weights along K.

## Resident FPGA engine

In `fpga` mode the plugin requests the entire supported Qwen3/Bonsai graph.
It checks for an unsplit graph and uses a `Penzai_FPGA_DDR` buffer backed by
XRT. [FpgaEngineV9](../runtime/drivers/fpga_engine_v9.cpp) validates the engine
at `0xA0000000`, uploads packed weights, RoPE tables and a command plan to DDR,
and seals the configuration. Execution uses an MMIO doorbell and mailbox.
The host synchronizes buffers with `xrtBOSync` and manages prefix reuse.

## Build boundaries

[CMake](../CMakeLists.txt) enforces strict warnings, explicit errors and C++20.
The runtime uses `Result<T>` without exceptions or RTTI. The Verilator glue
enables RTTI. The plugin integrates through the upstream ggml backend ABI with
`ggml_backend_init` and `ggml_backend_score`. The [verification guide](verification.md)
covers the plugin and optional sanitizer builds.
