# Penzai

Run Bonsai language models on an AMD Kria KR260. The FPGA executes the
transformer, including attention and the KV cache. The ARM cores run stock
llama.cpp for tokenization, sampling and serving.

```text
prompt → llama.cpp → ggml plugin ─┐
                                  ├─→ FPGA → logits or top token
         penzai bench ────────────┘
```

Penzai supports **Bonsai 1.7B and 4B**, with binary Q1_0 (128 weights per scale)
or ternary Q2_0 (64 weights per scale). It runs one sequence at a time.
[Model files and memory limits](docs/architecture.md)

## Start on a laptop

With Nix flakes enabled, run these commands from the checkout.

```sh
nix develop
make test lint
make sim
```

The tests use mock hardware and simulate the Verilog. They need neither a
board nor model weights. See [verification](docs/verification.md) for
formal proofs, synthesis and board checks.

## Run on the KR260

[Build and load the FPGA image](fpga/build/README.md) first. With the
`penzai` image active, use the same development shell to install the ARM
software and test a local copy of the binary 1.7B model.

```sh
export BOARD=ubuntu@your-kr260
make deploy
rsync -av ./Bonsai-1.7B-Q1_0.gguf "$BOARD:/opt/penzai/models/"
make smoke
```

[Deployment](docs/deployment.md) covers prerequisites, interactive
inference and the HTTP server. [Benchmark metrics](docs/metrics.md)
explains how to separate model loading, prompt processing and decode time.

## Code

| Start here | What it does |
| --- | --- |
| [fpga/](fpga/) | Verilog, register map, Vivado build and hardware tests |
| [runtime/](runtime/) | Check GGUF tensors, pack weights, allocate DDR and drive the FPGA |
| [runtime/ggml/](runtime/ggml/) | Connect a complete llama.cpp graph to the engine |
| [apps/bench.cpp](apps/bench.cpp) | Inspect the device and measure the engine directly |
| [tests/](tests/) | Exercise the driver and plugin without a board |
