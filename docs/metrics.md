# Reading a KR260 benchmark

Run on the configured board with a local model path.

```sh
penzai bench "$model" --prefill 16 --tokens 64 --kv 4096 --profile --json
```

The [benchmark](../apps/bench.cpp) uses a fixed sequence of token IDs and
feeds the FPGA's winning token into each decode step. It skips tokenization,
full-logit transfers and host sampling. Compare runs using the same model,
clock, prompt length and number of decode steps.

| JSON field | What it measures |
| --- | --- |
| `load_ms` | Opening and checking the model and device, packing, uploading and sealing |
| `ddr_bytes` | Engine allocations for the packed model, RoPE, KV cache and v10 logits buffer |
| `prefill_ms`, `first_token` | Wall time to process the prompt and the resulting first token ID |
| `decode_ms`, `tokens_per_s` | Wall time and throughput for the subsequent `--tokens` decode steps |
| `prefill_cycles`, `decode_cycles` | FPGA cycles summed across all commands in each phase |

Divide cycles by `clock_hz` for FPGA time in seconds. Wall time also includes
host command submission, polling and any profile reads. Omit `--profile`
for throughput comparisons.

## Per-command counters

`--profile` captures the last prefill command and the first and last decode
commands. A 16-token prompt uses two eight-token commands, so `prefill_last`
covers only the second half. Compare `decode_first` and `decode_last` to see
how attention cost changes as the history grows.

The [hardware counters](../fpga/rtl/engine/metrics.v) use zero-based indices.
Index 0 counts total cycles and 1 counts controller overhead. Indices 2–12
count cycles by stage, with matching call counts at 13–23. Indices 24–34
track projection activity, stalls and queue occupancy. These events can
overlap. Multiply counters 35, 38 and 39 by 16 for bytes of weight reads,
history reads and KV writes respectively. A set bit in `overflow_mask`
means the corresponding counter saturated.
