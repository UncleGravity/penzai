# Penzai

Penzai runs **binary and ternary Bonsai language models** on an AMD Kria KR260.
The [Verilog engine](fpga/) executes the full transformer on the FPGA.
A [ggml backend](runtime/ggml/) lets you use the standard llama.cpp CLI
and HTTP server on the board’s Arm cores.

![Bonsai 1.7B replying to “hello” in llama.cpp](docs/assets/llama-token-generation.gif)

*Bonsai 1.7B in llama.cpp on an earlier FPGA build.*

## Performance on the KR260

| Model (GGUF) | Prefill (tok/s) | Decode (tok/s) | DDR (MiB) |
| --- | ---: | ---: | ---: |
| [1.7B binary][1b] | 55.0 | 22.8 | 497.3 |
| [1.7B ternary][1t] | 51.7 | 14.7 | 702.4 |
| [4B binary][4b] | 23.6 | 11.4 | 904.6 |
| [4B ternary][4t] | 22.3 | 7.4 | 1,384.0 |

At both sizes, the binary model processed about **6% more prompt tokens
per second** (prefill) and generated about **55% more tokens per second**
(decode) than the ternary model.

[Median of three runs](docs/metrics.md) at 225 MHz with 16 prompt tokens,
64 decode steps and a 2,048-token KV cache. DDR includes the model and cache.
`penzai bench` times the engine directly, excluding model loading and llama.cpp.

## How it works

![Arm sends prompt IDs to the FPGA, which reads weights and KV history from DDR and writes token scores back to DDR. Arm samples the next token and sends its ID directly to the FPGA.](docs/assets/architecture-loop.svg)

During prefill, the FPGA can reuse each weight read across **up to eight
prompt tokens**. During decode, each prediction depends on the previous
token, so the engine works one token at a time.

In a dot product, a binary weight tells the FPGA to add or subtract an
8-bit activation. A ternary weight can also be zero, so that term drops
out. One scale applies to 128 binary weights or 64 ternary weights.

## Try it

**On a laptop** with [Nix](https://nixos.org/) and flakes enabled, run the
host tests and simulate the Verilog without a board or model files.

```sh
nix develop
make test lint
make sim
```

**On a KR260**, [build and load the FPGA image](fpga/build/README.md), then
[install the runtime and start a chat](docs/deployment.md) with the
[1.7B binary model][1b]. Penzai handles one sequence at a time.

[Architecture and memory limits](docs/architecture.md) · [Verification](docs/verification.md) · [Benchmark counters](docs/metrics.md#per-command-counters)

[1b]: https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/blob/210a9e99f79cb184909d49595906526eb2b3dd9a/Bonsai-1.7B-Q1_0.gguf
[1t]: https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf/blob/983b5dec2ff16aab79990711ba0f828a499a7e6a/Ternary-Bonsai-1.7B-Q2_0_g64.gguf
[4b]: https://huggingface.co/prism-ml/Bonsai-4B-gguf/blob/78f2c2bacd0904ffaba24b4873ed975e5818354a/Bonsai-4B-Q1_0.gguf
[4t]: https://huggingface.co/prism-ml/Ternary-Bonsai-4B-gguf/blob/a3eb42bafe873f9686bc97486c43b72ef7d75ec8/Ternary-Bonsai-4B-Q2_0_g64.gguf
