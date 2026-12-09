# KR260 Deployment & Operations (v2)

In Penzai v2, **everything cross-compiles on your Mac** (zero compilation on the KR260!) and **stock unpatched `llama-server` / `llama-cli` v1.1.0** run directly on the KR260's Cortex-A53 — eliminating `penzaid`, eliminating per-token TCP latency, and eliminating all `llama.cpp` patches.

## Cross-Compile & Deploy from Your Mac

```sh
# Cross-compile stock llama.cpp v1.1.0 + Penzai v2 (libggml-penzai.so, penzai_bench, audio_ffn)
# for aarch64-linux-gnu.2.39 (Cortex-A53) and rsync to /opt/penzai/bin/ on the KR260:
BOARD=ubuntu@192.168.1.50 nix run .#deploy-kr260

# Fast ~3s incremental rebuild of Penzai only (after llama-cli/llama-server are already deployed):
BOARD=ubuntu@192.168.1.50 nix run .#deploy-kr260 -- --penzai-only
```

## Sync Models (One-Time, Resumable)

```sh
BOARD=ubuntu@192.168.1.50 nix run .#sync-models -- ./models/Bonsai-1.7B/Bonsai-1.7B-Q1_0.gguf
```

## Load FPGA Bitstream (`engine` or `asic-bridge`)

```sh
# Production KR260 LLM engine (f225, 0xA0000000)
(cd fpga/build && ./deploy.sh --target engine f225)

# Only after checking that R80 is absent and U2 isolated. AB14 drives low even when disarmed.
# Minimal GF180 ASIC AXI-Lite FIFO bridge (f100, 0xA0010000)
(cd fpga/build && ./deploy.sh --target asic-bridge f100 --r80-removed)
```

## Run Inference & Benchmarks

```sh
# OpenAI-compatible HTTP server + Web UI forwarded to http://127.0.0.1:8080 on your Mac:
BOARD=ubuntu@192.168.1.50 PENZAI_BACKEND=fpga nix run .#serve-kr260 -- \
  -m /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf -c 4096

# Standalone raw FPGA benchmark (zero llama.cpp overhead):
BOARD=ubuntu@192.168.1.50 nix run .#bench-kr260 -- \
  --backend fpga --model /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf --prefill 8 --tokens 128

# Stock llama-cli directly over SSH:
ssh ubuntu@192.168.1.50 "sudo PENZAI_BACKEND=fpga GGML_BACKEND_PATH=/opt/penzai/bin/libggml-penzai.so \
  /opt/penzai/bin/llama-cli -m /opt/penzai/models/Bonsai-1.7B-Q1_0.gguf \
  --device PenzaiFPGA0 -ngl 999 -c 4096 --temp 0 --no-warmup"
```
