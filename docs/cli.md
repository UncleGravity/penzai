# Penzai v2 CLI & Apps Reference

Penzai v2 removes the legacy custom `penzai` / `penzaid` RPC CLIs in favor of **stock upstream `llama.cpp v1.1.0`** (`llama-cli`, `llama-server`) plus two standalone zero-`llama.cpp` apps (`penzai_bench`, `audio_ffn`).

## 1. Stock `llama.cpp v1.1.0` with `libggml-penzai`

Select the hardware backend via `PENZAI_BACKEND` and point `GGML_BACKEND_PATH` at `libggml-penzai.{so,dylib}`:

| `PENZAI_BACKEND` | Target |
| --- | --- |
| `fpga` | KR260 resident engine v9 (`0xA0000000`, `penzai-f225`) — full-graph offload |
| `asic` | GF180 Profile-2 Rev 2 ASIC via KR260 AXI-Lite FIFO bridge (`0xA0010000`) |
| `asic-sim` | Live in-process Verilator GF180 Profile-2 Rev 2 RTL (`MAX_ACTIVE_BANKS <= 1`) |
| `cpu-ref` | Bit-exact Profile-2 Rev 2 software emulator |

```sh
# Interactive CLI on KR260 FPGA
sudo PENZAI_BACKEND=fpga GGML_BACKEND_PATH=/opt/penzai/bin/libggml-penzai.so \
  /opt/penzai/bin/llama-cli -m /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf \
  --device PenzaiFPGA0 -ngl 999 -c 4096 --temp 0 --no-warmup

# OpenAI-compatible HTTP server + Web UI from your Mac (SSH port-forwarded to :8080)
BOARD=ubuntu@192.168.1.50 PENZAI_BACKEND=fpga nix run .#serve-kr260 -- \
  -m /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf -c 4096
```

## 2. Standalone `penzai_bench` (Zero `llama.cpp` Dependency)

```sh
# KR260 FPGA end-to-end Bonsai-1.7B tok/s benchmark
penzai_bench --backend fpga --model /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf --prefill 8 --tokens 128

# GF180 Profile-2 Rev 2 ASIC ping-pong overlap & STATS benchmark (Verilator or KR260)
penzai_bench --backend asic-sim --format q4 --m 4 --n 128 --k 256
penzai_bench --backend asic --mmio 0xA0010000 --format sherry --m 4 --n 128 --k 256
```

## 3. Standalone `audio_ffn` (Zero `llama.cpp` Dependency)

Runs FastConformer ternary (`SHERRY34` / `Q2_0`) audio classifier FFN layers directly on `libpenzai_runtime`:

```sh
audio_ffn --backend asic-sim --frames 4
audio_ffn --backend asic-sim --frames 4 --layer-dir /path/to/extracted_layer_npy
```
