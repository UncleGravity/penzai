# Verification

Run these from `nix develop`. Only `make smoke` uses a physical board.
None of these commands loads an FPGA image.

| Command | What it checks |
| --- | --- |
| `make test` | Weight packing, model limits, register transactions, fault handling, CLI and stock ggml plugin |
| `make lint` | Generated tables, production source manifest and Verilator lint |
| `make sim` | Verilator unit and integration tests, including the installed Q8 datapath |
| `make formal` | [SymbiYosys proofs](../fpga/verify/formal/README.md) for selected blocks |
| `make synth` | [Yosys mappings](../fpga/verify/qor/README.md), including the production DSP and UltraRAM counts |
| `make bundle` | ARM cross-build and packaging with the pinned llama.cpp |
| `make smoke` | Live engine identity, first token, throughput and two HTTP requests with prompt reuse |

For a single test, use CTest after `make test`.

```sh
ctest --test-dir build/dev -N
ctest --test-dir build/dev -R 'sim/unit/attention' --output-on-failure
```

Use `make test SANITIZERS=ON BUILD_DIR=build/sanitized` on Linux for
ASan and UBSan. On macOS use Apple Clang outside the Nix compiler
environment for sanitizer builds. Use the default Nix environment for normal builds.
For changes to FPGA timing or utilization, inspect the routed
[Vivado reports](../fpga/build/README.md) as well.

## Live smoke test

Follow [deployment](deployment.md) first. Set `BOARD` and leave the board
idle. The [script](../scripts/kr260-smoke.sh) uses the 225 MHz image and
`Bonsai-1.7B-Q1_0.gguf`. The expected first token is 271. It checks for
at least 19 decode tokens/s, the answers `4` and `Tokyo`, and cached prompt
tokens on the second request. The temporary server listens on loopback
port 8081 and stops on exit.

Use the same model file, FPGA image and context length when comparing
throughput across revisions. Host tests cannot measure board performance.
