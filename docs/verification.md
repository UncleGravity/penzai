# Verification

Start with the [local tile example](../README.md#run-one-tile). The optional
Verilator build needs the Shohin RTL from `penzai-silicon`. Check that `test_asic_bridge_cosim`
appears in `ctest --test-dir build/quick -N`. Without the RTL, CMake can
still produce a working software build.

| Check | What it establishes |
| --- | --- |
| `test_packing` | Weight formats, device limits, tile depth, scales and numerical helpers |
| `test_asic_wire` | Commands, tiling, CPU and RTL agreement when enabled, including a Rev 3 chained layer |
| `test_asic_bridge_cosim` | AXI bridge connected to the simulated accelerator |
| `test_fpga_engine_v9` | Resident engine host routines |

The physical ASIC transport still needs a bench test. The
[deployment guide](deployment.md) lists the board prerequisites.

## Public CLI regression

Run `make test-cli` with uv and the sibling RTL checkout. It requires Verilator
and checks the generated tone model, rejection, packing, traffic estimates,
CLI argument handling and CPU versus RTL execution. SSH is mocked.

CI also runs the [Accord CLI](https://github.com/UncleGravity/penzai-silicon/tree/main/verification/accord)
on each recording, compares CPU and RTL results and checks that a corrupted
payload is rejected. Set `ACCORD` to run the same test locally. It generates
a model and WAVs in a temporary directory and needs no board or private audio.

```sh
ACCORD="$PWD/../penzai-silicon/accord" make test-cli
```

## Development checks

Run from the root in `nix develop`. These Make targets use `build/dev` by
default. They leave `build/quick` separate.

| Command | Scope |
| --- | --- |
| `make test` | C++ tests with ASan and UBSan, plus available Verilator tests |
| `make regmap-check` | Generated register headers, address map and lookup tables |
| `make rtl-lint` | Source list, registers, engine and bridge lint |
| `make rtl-sim` | FPGA unit and integration simulations |
| `make rtl-formal` | SymbiYosys proofs |
| `make rtl-qor` | Yosys synthesis checks |

Select a subset directly with CTest after configuring the build.

```sh
ctest --test-dir build/dev -N
ctest --test-dir build/dev -L rtl-sim -R attention --output-on-failure
ctest --test-dir build/dev -L rtl-formal -R math --output-on-failure
```

## Check the runtime against Shohin

The [hardware job](../.github/workflows/ci.yml) checks out an exact revision of [penzai-silicon](https://github.com/UncleGravity/penzai-silicon) next to this repository. Run the same command from that checkout with `nix develop .#accord --command make accord-quick`. Accord checks host quantization, compares CPU and simulated chip outputs, and checks tile schedules in Lean. No model files or board are required.

The packing tests cover the two FP32 neighbors of each FP16 scale midpoint as well as the midpoint, including zero and overflow. The tiler checks the lengths of both buffers even when a caller supplies prequantized inputs.

## Plugin

`make test-plugin` builds the upstream ggml libraries, the Penzai backend and
the plugin test in separate build directories. The test varies the input
length while reusing weights and checks exact outputs after a view write,
a copy between views and a buffer clear. The development shell sets
`LLAMA_CPP_SRC` to the pinned stock `llama.cpp` source.
