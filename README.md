# Penzai v2

Penzai is a C++20 inference runtime for two systems built around the AMD KR260.
The **resident FPGA engine** executes a supported transformer graph in programmable
logic. The **ASIC bridge** sends matrix tiles to Shohin, a GF180MCU accelerator.
They use different FPGA images. You can exercise the ASIC path locally with
generated data, without a board or a model download.

| Backend | What runs | Hardware |
| --- | --- | --- |
| `cpu-ref` | C++ reference for the ASIC command protocol and arithmetic | None |
| `asic-sim` | Profile 2 Rev 3 endpoint RTL in Verilator, with behavioral SRAM | None |
| `asic` | Same host commands over the polling AXI-Lite bridge | KR260, compatible carrier and chip |
| `fpga` | Resident transformer engine with weights and command plan in DDR | KR260 |

**Before loading a bridge image**, check the [board and reset procedure](docs/deployment.md#polling-bridge).
The bridge drives J21.11 low even when disarmed. On the Shohin carrier
**keep R80 fitted** and use the four-byte bridge staged by `penzai-silicon`.
This repository's direct FPGA build targets the historical fixture only.

## Run one tile

Use a C++20 compiler, CMake 3.22 or newer and Verilator. The Nix development
shell provides the build tools. For RTL simulation, place `penzai/` and
`penzai-silicon/` beside each other. For a different checkout location, use
`-DPENZAI_WAFERSPACE_DIR=/path/to/penzai-silicon`. If you moved an existing
checkout, pass this option once to update its cached path.
Run from the Penzai root.

```sh
nix develop
cmake -S . -B build/quick -DPENZAI_WITH_VERILATOR=ON -DPENZAI_SANITIZERS=OFF
cmake --build build/quick --parallel 3
ctest --test-dir build/quick -L cpp --output-on-failure
./build/quick/penzai_bench --backend cpu-ref  --format q2 --m 1 --n 16 --k 64
./build/quick/penzai_bench --backend asic-sim --format q2 --m 1 --n 16 --k 64
```

Look for `Penzai Verilator RTL enabled` during configuration. CMake can fall back
to a software build if Verilator or its RTL inputs are missing. For CPU-only use,
set `-DPENZAI_WITH_VERILATOR=OFF` and skip the last command.

The example maps one row of 64 inputs to 16 outputs. Two K32 dots per output
share a weight scale. Expect `layout=2 rev=3`, `tiles=1` and a `Sequential`
timing row. The host waits for completion before uploading the next weight
tile. The `test_asic_wire` test compares RTL against the C++ reference.
Use [a larger simulated projection with `--overlap`](docs/cli.md) to compare
the two schedules.

## Where to look

| Goal | Entry point |
| --- | --- |
| Trace a projection from the application to SRAM | [Architecture](docs/architecture.md), [packing](runtime/core/packing.cpp), [tiler](runtime/core/asic_tiler.cpp) |
| Run the benchmark or audio feed-forward example | [Applications and CLI](docs/cli.md), [apps](apps/) |
| Integrate stock `llama.cpp` | [ggml plugin](runtime/ggml/), [plugin test](docs/verification.md#plugin) |
| Inspect the hardware interface | [Drivers](runtime/drivers/), [ASIC bridge](fpga/bridge/), [resident engine](fpga/rtl/) |
| Check a change | [Verification](docs/verification.md), [tests](tests/) |
| Build firmware or deploy software | [KR260 deployment](docs/deployment.md), [Vivado setup](fpga/build/README.md) |

## Reviewed source pair

The physical review paired Penzai `3eb6c0a5f793e982fabd90eebc1da6063ae7050f`
with Shohin development commit `d2e01fed153ee4df17d7598537768aab918e07ab`.
The `shohin-mask05` tag in `penzai-silicon` includes the layout records and
`docs/project-status.md` describes the simulations and operating limits.
