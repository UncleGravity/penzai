# KR260 FPGA Bitstream Build & Deploy (`fpga/build/`)

Parameterized Vivado build and `xmutil` deployment scripts supporting both KR260 targets:
- `--target engine` (default, `f225`, `0xA0000000`): full resident LLM inference engine (`fpga/rtl/`).
- `--target asic-bridge` (`f100`, `0xA0010000`): minimal AXI-Lite TX/RX FIFO bridge (`fpga/bridge/axi_asic_bridge.sv`) for the GF180 Profile-2 Rev 3 polling motherboard. The post-route check verifies the AB14 buffer has a ground driver and saves `irq-guard.tsv` in the run directory.

**For the Shohin P4 carrier, keep R80 fitted.** Use the [carrier-specific bridge](../../docs/deployment.md#polling-bridge).
The `asic-bridge` target below is for the older single-supply fixture only.

## Setup

```sh
cp config.env.example config.env
# Edit VM, VM_DIR, BOARD, PENZAI_SSH_IDENTITY
```

The ASIC bridge expects `penzai-silicon/` beside `penzai/`. It stages
`kr260_sample_clock.sv` and `stream_link_host.sv` from that repository’s
`hardware/targets/kr260-host/rtl/` directory. The resident engine is self-contained.

## Regenerating Register & LUT Headers

Whenever `fpga/regmap/engine.regmap` changes, regenerate `engine_regs.vh`, `engine_address_map.tcl`, `runtime/include/penzai/engine_regs.hpp`, and verify the Flash/SwiGLU LUTs:

```sh
python3 ../scripts/gen_rtl_tables.py
```

## Building Bitstreams (Full VM Parallelism)

`build.bat` and `build.tcl` auto-scale `VIVADO_THREADS` and `VIVADO_JOBS` to `%NUMBER_OF_PROCESSORS%` on the Vivado VM (override via env vars if needed). Artifacts land under `build/fpga/<target>/`.

```sh
# Production KR260 LLM engine (f225)
./build.sh --target engine f225
./deploy.sh --target engine f225

# Legacy fixture only. Verify R80 is absent and U2 isolated.
# AB14 drives low even when disarmed.
./build.sh --target asic-bridge f100
./deploy.sh --target asic-bridge f100 --r80-removed
```
