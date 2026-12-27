# KR260 deployment

Choose which FPGA image to load. The resident engine (`engine f225`) runs a
supported transformer graph. The carrier-specific polling bridge connects
the host to Shohin. The two images occupy the same FPGA.

**Keep the motherboard physically DISARMED during power changes and FPGA
configuration.** Identify the board in the [bridge checks](#polling-bridge)
before connecting a carrier.

## Software and firmware

If you used the Zig runtime, rebuild the host tools with [CMake](../README.md#run-one-tile)
and redeploy the ARM bundle. The C++ runtime accesses the device on the KR260
directly. It no longer needs the `penzaid` daemon. Use the [ggml plugin](verification.md#plugin)
with stock `llama.cpp` for GGUF models.

Run from the Penzai root. Replace the host below with your KR260 SSH destination.
The Nix app cross-compiles on the development machine and copies the runtime,
plugin and stock `llama.cpp` binaries to `/opt/penzai/bin`. Use
`nix run .#deploy-kr260 -- --penzai-only` for later runtime-only updates.

```sh
export BOARD=ubuntu@your-kr260
nix run .#deploy-kr260
```

Use `./penzai info --board "$BOARD"` to inspect the installed runtime. The
command uses SSH, and never loads a bitstream. The ARM bundle contains the
native programs and Python source. Supply Python 3.11 with the packages pinned
in [entry.py](../apps/entry.py), or install uv on the board's non-interactive
PATH. Kernel benchmarks and discovery need only Python 3. Use
`PENZAI_REMOTE_DIR` for a different installation prefix.

For inference with `--board`, stage the model package and WAV on the board
first. All input, report and capture paths are remote, including relative
paths. Only a requested hardware backend uses `BOARD` automatically.
Keep the model runner unprivileged. The native hardware process needs access
to `/dev/mem` and uses non-interactive `sudo` if the device exists but is
inaccessible. It fails if access is unavailable.

The [Vivado scripts](../fpga/build/README.md) also require a local
`fpga/build/config.env` based on `config.env.example`. Set the same `BOARD`
there, configure the Vivado VM and choose a dedicated scratch directory for
`BOARD_TMP`. Deployment clears that directory on the board.

## Resident FPGA engine

These commands build and load the engine at `0xA0000000`, upload a GGUF file
and benchmark it. Adjust the model path for your installation.

```sh
(cd fpga/build && ./build.sh --target engine f225 && ./deploy.sh --target engine f225)
nix run .#sync-models -- ./models/Bonsai-1.7B/Bonsai-1.7B-Q1_0.gguf
model=/opt/penzai/models/Bonsai-1.7B-Q1_0.gguf
./penzai bench fpga --board "$BOARD" --model "$model" --prefill 8 --tokens 128
```

Choose either the server forwarded to `http://127.0.0.1:8080` or the
interactive CLI on the board.

```sh
PENZAI_BACKEND=fpga nix run .#serve-kr260 -- -m "$model" -c 4096
```

```sh
ssh "$BOARD" "sudo PENZAI_BACKEND=fpga GGML_BACKEND_PATH=/opt/penzai/bin/libggml-penzai.so \
  /opt/penzai/bin/llama-cli -m '$model' --device PenzaiFPGA0 -ngl 999 -c 4096 --temp 0 --no-warmup"
```

## Polling bridge

**Shohin carrier** — Keep R80 fitted on D14. With power off, verify J7.11
is isolated from J1.26. The carrier swaps the outer write bytes and requires
a matching FPGA wrapper. Run `make host-check` in the sibling `penzai-silicon`
checkout to simulate the 12.5 and 25 MHz profiles. See
`penzai-silicon/hardware/boards/shohin/host.md` for the pin map and first
tests. Staging produces no approved programming image. Skip the fixture
commands below.

Keep the carrier disarmed while configuring the FPGA. Follow the
[carrier-specific setup](https://github.com/UncleGravity/penzai-silicon/blob/main/hardware/targets/kr260-host/README.md)
and rehearse the [silicon diagnostic](https://github.com/UncleGravity/penzai-silicon/blob/main/verification/silicon/README.md).
Begin at 12.5 MHz with one row and separate uploads. Only after validating the
physical link, supplies, reset and paired rows, use the following with an
idle, armed board and an exclusively held device.

```sh
./penzai run /opt/penzai/models/tone /opt/penzai/models/tone/high.wav \
    --backend asic --board "$BOARD" --profile
```

This command resets the endpoint and overwrites scratchpad memory. On a
failure or interruption physically disarm before troubleshooting.

### Historical single-supply fixture only

The `f100` build needs a sibling `penzai-silicon` checkout. It combines two
local RTL files with two shared KR260 host modules. Review the paired +1/+4 ns
launches and +7.5 ns return sample against the matching historical fixture and
ASIC before deploying. The 25 MHz link clock stays high for 23 ns and low
for 17 ns. The bridge uses a separate firmware directory (`BRIDGE_APP`).

```sh
(cd fpga/build && ./build.sh --target asic-bridge f100)
```

**Inspect the actual board.** Verify that R80 is absent and U2 is isolated
from the ribbon. The FPGA drives AB14 (J21.11) low continuously, even when
disarmed. After inspection, keep the switch in DISARM and run the following
command. The flag confirms inspection and the script checks the routed pin
report. STATUS bit 2 stays zero. Software polls the FIFO and link bits.

```sh
(cd fpga/build && ./deploy.sh --target asic-bridge f100 --r80-removed)
```

Keep the motherboard physically DISARMED while powering up or changing images.
The bridge starts with the socket disabled. Check power and clock readiness,
select physical ARM, then call `AsicClient::reset()` followed by `info()`.
The driver checks the bridge identity and software-enable capability before
writing. Reset requests enable and clears both FIFOs. An early request waits
for qualified power-good and the full clock phase adjustment. The eight-cycle
guard starts when the FPGA asserts `if_enable`. At 100 MHz the first forwarded
rise is 111 ns later in digital simulation. Four rising edges hold reset and
four more allow settling. Verify actual timing at the socket before use.

Once enabled, loss of qualified power or clock revokes the request even during
startup or warm reset. Restore stable power before issuing a fresh reset. A
latched clock fault also requires processor-side bridge reset and a new phase
adjustment. After recovery, verify INFO and a known-answer transaction before
resuming work. Stop transfers and close the transport before selecting DISARM.
A process crash can bypass cleanup, so always check the physical switch before
handling the boards.

For manual checks at base `0xA0010000`, write `3` to CTRL (`+0x04`) to request
enable and reset, or `1` to reset and disable. STATUS (`+0x08`) bits 7, 6, 5
and 3 indicate software-enable support, enable requested, reset in progress
and host link active. The low byte reads `0x80` when disarmed and `0xE0` while
an enable request waits for power or phase. Only a valid INFO response confirms
the ASIC is responding.

After the complete bring-up procedure and a known-answer test, the following
benchmark resets the link and writes to scratchpad memory. Run it only on
an idle, powered and armed test fixture.

```sh
./penzai bench matmul --board "$BOARD" --backend asic --format q2 --m 1 --n 16 --k 64
```
