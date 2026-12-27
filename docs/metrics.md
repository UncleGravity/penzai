# Interpreting measurements

Use `--profile` for detail and `--json` for the complete record. The defaults
are zero warmups and one timed sample. Use several repeats on the same host
when comparing optimizations. Record a separate untimed capture for Accord.

| Field | Meaning |
| --- | --- |
| `median_ms` | Median elapsed wall time of timed iterations on the executing host |
| `rtl_cycles` | Clocks counted in simulated endpoint transactions |
| `device_ms_at_25mhz` | RTL cycles divided by 25,000, a modeled device time |
| `sent`, `received` | V3 bytes, including commands, payloads, replies and checksums during the measured work |
| `tiles` | Number of jobs launched on the accelerator |

## Complete inference

`run` measures the feature frontend through the final graph outputs. File I/O,
resampling, ONNX session creation, worker startup, reset and device discovery
are outside the timed interval. A remote run reports time on the KR260. SSH
startup and copying files are outside it.

The profile shows the actual sample nearest the median. Each projection reports
the logical shape, padded depth, native packing time, native execution time,
wire bytes and total call time including Python and pipe overhead. These times
overlap in scope. Do not add wall time to the modeled device time.

The split export is evaluated up to each requested activation and then once
for its outputs. Its host time includes repeated ONNX work. The reported host
buffer bytes count the retained INT32 projection results only. Neither this
count nor the standalone kernel's workspace measures process peak memory.

## Kernel benchmarks

`bench` prepares weights before timing. Matmul reads device counters. FFN skips
those extra transfers, includes host quantization, bias and SiLU, and checks
the result against a floating-point layer after timing. `workspace_bytes`
counts reserved INT8 codes, FP16 scales and FP32 results. `reused_buffers`
compares the storage addresses used by both projections without exporting them.

Batch matmul uses synthetic INT8 inputs, constant unit scales and sequential
execution without per-tile STATS reads. This matches the speech offload schedule
for Q2. The single matmul benchmark quantizes generated floating-point inputs
and reads hardware counters. Its traffic and cycles can differ. Scale uploads
depend on repeated values, so recheck workloads that use varying scales. Every
batch request starts with fresh tiler state in the same device session.

The independent FPGA benchmark reports prefill time, decode throughput and
the first token. `--profile --json` includes the available engine snapshots.
