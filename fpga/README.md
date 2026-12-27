# FPGA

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
| `build/` | Manifest, Vivado bitstream flow, overlay, and table generators |
| `verify/` | Simulation, formal, lint, synthesis, and routed-checkpoint analysis |

From the repository root, run lint and simulation first.

```sh
nix develop -c make rtl-lint rtl-sim
```

Use `make rtl-qor` for synthesis checks and `make rtl-formal` for the
[formal proofs](verify/formal/README.md) inside the development shell.

The qualified routed target is `f225`. Production and verification outputs are
generated under `build/fpga/` and `build/fpga-verify/`; generated
artifacts do not belong in this source tree. See [build and deployment](build/README.md) and the
[verification guide](verify/README.md).
