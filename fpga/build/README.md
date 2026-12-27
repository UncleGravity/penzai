# Build and load the KR260 engine

The resident engine uses one fabric clock and exposes AXI-Lite control at
`0xA0000000`. The qualified clock is 225 MHz (`f225`).

From the repository root, check the generated tables and copy the configuration
once. Run `make regmap` after changing the register map or lookup tables.

```sh
make lint
cd fpga/build
cp config.env.example config.env
```

Edit `config.env` to set the Windows Vivado host (`VM`, `VM_DIR`) and the KR260
(`BOARD`, `BOARD_TMP`). Use a dedicated VM directory as the build clears its
`rtl/` subdirectory. Deployment uses a fresh temporary directory under
`BOARD_TMP` and only replaces the `penzai` firmware. Both hosts need working
non-interactive SSH with known host keys. Set `PENZAI_SSH_IDENTITY` to select
a private key. Check the Vivado settings path in [build.bat](build.bat).

With `INCREMENTAL=0`, run these commands from `fpga/build/` on the development
machine. The board needs `dtc`, `xmutil` and non-interactive `sudo`. Loading the
engine replaces the active accelerator.

```sh
./build.sh f225
./deploy.sh f225
```

The build checks the staged [RTL sources](sources.f) against their SHA-256
hashes. Each run saves the input list, Vivado manifest, metrics and reports in
`build/fpga/engine/runs/<run-id>/` under the repository root. Only a successful
clean `f225` bitstream build updates `latest` and the deployable files.
Deployment verifies the run and bitstream, then records `deployment_receipt.tsv`
locally and on the board. See [KR260 deployment](../../docs/deployment.md)
for runtime installation.

For timing experiments, `./build.sh f225 --incremental` reuses a routed
checkpoint when available. `./build.sh f200 --route-only` saves reports and
a checkpoint for another frequency. Both leave the deployed image and
`latest` unchanged.
