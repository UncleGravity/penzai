# KR260 inference

The [benchmark](../apps/bench.cpp) reads a GGUF file directly. The
[ggml plugin](../runtime/ggml/) takes a complete Qwen3 graph from stock
llama.cpp. Both use the same [tensor checks](../runtime/model.cpp),
[weight packing](../runtime/packing.cpp) and [engine driver](../runtime/engine.cpp).

## Supported models

| Bonsai model | Layers | Hidden width | FFN width | Query heads | KV storage per token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.7B | 28 | 2,048 | 6,144 | 16 | 112 KiB |
| 4B | 36 | 2,560 | 9,728 | 32 | 144 KiB |

Both use eight KV heads of width 128, a vocabulary of 151,669 tokens,
tied embeddings and FP32 normalization weights. All matrices must use the
same format. Each 18-byte block holds one FP16 scale and either 128
`Q1_0` weights or 64 `Q2_0` weights. For ternary Bonsai, use the
`Q2_0_g64.gguf` files. Older group-128 files can share the same type ID.
The reader checks tensor boundaries to catch this mismatch.

The model context limit is 32,768 tokens. Actual capacity depends on the
space left in the 1,500 MiB XRT buffer after packing. The default 4,096
slots fit both 1.7B formats and 4B Q1_0. For 4B Q2_0 use `--kv 2048` in
the benchmark, or `PENZAI_KV_CAPACITY=2048` and `-c 2048` with llama.cpp.
Include prompt and generated tokens when sizing the cache.

These are v10 allocation sizes including the logits buffer. They describe
the packed data in the FPGA heap, excluding llama.cpp host memory.

| Model | Q1_0 | Q2_0 |
| --- | ---: | ---: |
| 1.7B | 721.3 MiB | 926.4 MiB |
| 4B | 1,192.6 MiB | 1,384.0 MiB |

The table uses 4,096 KV slots except for 4B Q2_0, which uses 2,048.

## What runs on the board

1. [Device access](../runtime/device.cpp) checks the ID, version, layout
   hash, AXI master count and clock at `0xA0000000`. The `info` command stops
   there. Inference also opens XRT and clears the previous run.
2. The driver packs rows for four weight ports, groups Q/K/V by KV head
   and interleaves gate and up rows. It uploads weights and a YaRN RoPE
   table to DDR, reserves a page-aligned KV cache, and installs the layer
   addresses and stage program through the [register map](../fpga/regmap/engine.regmap).
   The FPGA validates and seals this configuration once per model load.
3. Each command runs one to eight consecutive tokens. The FPGA retains
   KV history in DDR and can emit a result for the last token in the
   command. The host checks the commit tag, token count and new KV length.

Use one process and one sequence per board. The plugin can reuse a prefix by
resuming at an earlier position. It rejects gaps in the history and splits
commands at requested output positions. With v10, the FPGA writes all FP32
logits to DDR for host sampling. With v9, the plugin exposes only the
winning token with a finite score. Use greedy decoding on v9.

See [benchmark metrics](metrics.md) for what the timings cover.
