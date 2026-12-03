# KR260 Deployment & Operations (v2)

In Penzai v2, **stock `llama-server` / `llama-cli` and standalone apps run directly on the KR260's Cortex-A53** — eliminating the old `penzaid` TCP RPC daemon, eliminating network latency per token, and eliminating all `llama.cpp` patches.

## One-Time KR260 Setup

1. Ensure the KR260 has `cmake`, `ninja-build`, `g++`, and `rsync` installed (`sudo apt install cmake ninja-build g++ rsync`).
2. Clone and build stock `llama.cpp v1.1.0` once on the KR260 under `/opt/penzai/llama.cpp`:
   ```sh
   sudo mkdir -p /opt/penzai && sudo chown -R $USER:$USER /opt/penzai
   git clone --branch v1.1.0 --depth 1 https://github.com/ggml-org/llama.cpp /opt/penzai/llama.cpp
   cmake -S /opt/penzai/llama.cpp -B /opt/penzai/llama.cpp/build -G Ninja \
     -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DLLAMA_CURL=OFF
   cmake --build /opt/penzai/llama.cpp/build --target llama-cli llama-server ggml ggml-base ggml-cpu -j
   ```

## Daily Workflow from Your Mac

### Deploy C++20 Runtime, Plugin & Apps
```sh
BOARD=ubuntu@kria nix run .#deploy-kr260
```
This rsyncs `CMakeLists.txt`, `runtime/`, `apps/`, and `tests/` to `/opt/penzai/src`, performs an incremental parallel Ninja build on the KR260, and runs `ctest`.

### Sync Models (One-Time, Resumable)
```sh
BOARD=ubuntu@kria nix run .#sync-models -- ./models/Bonsai-1.7B
```

### Load FPGA Bitstream (`engine` or `asic-bridge`)
```sh
# Production KR260 LLM engine (f225, 0xA0000000)
(cd fpga/build && ./deploy.sh --target engine f225)

# Minimal GF180 ASIC AXI-Lite FIFO bridge (f100, 0xA0010000)
(cd fpga/build && ./deploy.sh --target asic-bridge f100)
```

### Run Inference from Your Mac Browser / API
```sh
# Full KR260 FPGA resident command-plan mode
BOARD=ubuntu@kria PENZAI_BACKEND=fpga nix run .#serve-kr260 -- \
  -m /opt/penzai/models/Bonsai-1.7B/Bonsai-1.7B-Q1_0.gguf

# GF180 Profile-2 Rev 2 ASIC co-processor mode
BOARD=ubuntu@kria PENZAI_BACKEND=asic nix run .#serve-kr260 -- \
  -m /opt/penzai/models/Bonsai-1.7B/Bonsai-1.7B-Q1_0.gguf
```
Then open `http://127.0.0.1:8080` in your Mac browser or point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

### Run Standalone Bring-Up Benchmark / Audio Classifier
```sh
BOARD=ubuntu@kria nix run .#bench-kr260 -- --format q4 --m 4 --n 128 --k 512
ssh ubuntu@kria "sudo /opt/penzai/build/audio_ffn --backend asic --frames 4"
```
