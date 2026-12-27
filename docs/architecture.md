# How Penzai schedules work

The standalone [applications](../apps/) and [ggml plugin](../runtime/ggml/)
share a C++20 runtime. The backend determines how much work the host hands to
the device.

## ASIC matrix engine

The [speech runner](../apps/cli/speech.py) uses the exported graph's per-row
quantizer with ties to even. The [native worker](../apps/project.cpp) sends
INT8 activations and Q2 weights with unit scales. It returns exact integer
sums and the host graph applies the original scales and bias. The standalone
FFN kernel and ggml use a different input convention, described below.

1. [Packing](../runtime/core/packing.cpp) groups output columns into panels of 16
   and separates packed weights from FP16 scales. The host quantizes each group
   of 32 input values to signed INT8. It rounds the group’s maximum absolute
   value divided by 127 to FP16. It divides each value by that stored scale,
   rounds ties away from zero and clamps to ±127. A scale that rounds to
   zero gives an all-zero group. Non-finite inputs and overflowing scales
   return errors. The on-chip conversion between layers uses its own
   16-bin approximation, mirrored by `requant_k32_block`.
2. [AsicTiler](../runtime/core/asic_tiler.cpp) divides large projections into
   jobs that fit four 4 KiB banks. It writes weights to Bank 0 or 1 and inputs
   and scales to Bank 2. The accelerator accumulates in FP32 in Bank 3.
3. [AsicClient](../runtime/drivers/asic_wire.cpp) sends V3 frames protected by
   CRC-32C. `RUN` acknowledges launch. Once a job starts, the tiler waits
   for a successful `WAIT` before the next upload. The benchmark can opt into
   concurrent uploads with `--overlap`.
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
`Q4_0` or `Q8_0`. The standalone packer also accepts `SHERRY34` with exactly
one zero per four consecutive weights along K.

### Choosing a tile depth

The audio example, benchmark and plugin use the same [packing rule](../runtime/core/packing.cpp).
For Q2 or Sherry weights with one scale per 64 values, devices advertising extended K
can use 192 or 256 values per job. Penzai picks the smaller depth that cuts
the number of K slices by at least a third relative to 128. Below 64 output
channels it only widens a tile if the entire K fits. Other cases keep the
128 limit. The low-level packer still accepts an explicit depth.

A 704-wide input takes four slices at K192 instead of six at K128. The
tradeoff is space for input rows. Bank 2 fits 16 rows at K128, 10 at K192
and 8 at K256. More row batches can mean more weight transfers.

When one tile covers all of K and the input spans several row batches, the
default schedule keeps two output panels in the two weight banks. It uses
each input batch for both, reversing panel order between batches to reuse
the last weight scales. It also reverses batch order between pairs to reuse
the last input and its scales. With `--overlap`, one bank stays available
for prefetch instead.

Within a projection, the tiler remembers the last scale upload at each of
the two Bank 2 scale addresses. It skips a write when every required byte
matches, including for a shorter final tile. Each new projection starts
with both addresses unknown.

The plugin caches one packing per base weight tensor in its Penzai buffer.
Changing the input row count reuses that packing. ASIC buffers live in RAM
but report device storage to ggml so tensor copies go through the cache
invalidation hooks. Use ggml tensor set, memset or copy to update weights,
including through views. Direct pointer writes bypass this tracking.
Resetting, clearing or freeing the buffer discards the cache. Views, compute
buffers and external host buffers are packed on demand.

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
