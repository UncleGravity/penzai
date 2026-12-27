# KR260 FPGA

This tree contains the production FPGA implementation and its verification
flow. The [source manifest](build/sources.f) lists the Verilog modules and
headers included in the resident engine bitstream.

| Directory | Contents |
|---|---|
| `rtl/engine/` | Token controller, model specification, arenas, and datapath integration |
| `rtl/projection/` | Packed-weight projection pipeline and result sinks |
| `rtl/attention/` | KV storage path, attention kernel, and softmax datapath |
| `rtl/vector/` | Embedding, normalization, residual, RoPE, SwiGLU, and Q8 services |
| `rtl/io/` | Top-level AXI boundary and shared memory readers/writers |
| `rtl/lib/` | Shared arithmetic primitives |
| `regmap/` | MMIO definitions and generated language bindings |
| `scripts/` | Register and lookup table generator |
| `build/` | Manifest, Vivado bitstream flow, and device tree overlay |
| `verify/` | Simulation, formal, lint, synthesis, and routed-checkpoint analysis |

From the repository root, run lint and simulation first.

```sh
nix develop -c make lint sim
```

Use `make synth` for synthesis checks and `make formal` for the
[formal proofs](verify/formal/README.md) inside the development shell.

The qualified clock is 225 MHz (`f225`). [Build and deployment](build/README.md)
use `build/fpga/engine/` under the repository root. The
[verification scripts](verify/README.md) write reports under `build/fpga-verify/`.
