# Penzai

Penzai runs inference on a CPU, a simulated [Shohin](https://github.com/UncleGravity/penzai-silicon)
accelerator or a chip connected to an AMD KR260. The same C++20 runtime packs weights,
splits a layer across 16 KiB of SRAM and submits the commands. A separate FPGA image
runs a supported Bonsai graph directly on the KR260.

## Run an audio classifier

From the repository root with [uv](https://docs.astral.sh/uv/) installed, generate a
small model, three WAVs and labels. This deterministic example distinguishes low
and high tones and rejects silence. It needs no private weights or hardware.
Generate the example once in a fresh directory.

```sh
uv run examples/tone.py
./penzai run build/tone build/tone/high.wav
./penzai eval build/tone --dataset build/tone/clips.csv
```

Expect `high`, two correct tones and zero false triggers on one silent clip.
This checks the inference path. It says nothing about speech accuracy.

## Run one tile

For simulated hardware put this checkout beside `penzai-silicon/`. With flakes
enabled, run `nix develop` in Penzai, then build the native helpers.

```sh
cmake -S . -B build/quick -DCMAKE_BUILD_TYPE=Release -DPENZAI_WITH_VERILATOR=ON -DPENZAI_SANITIZERS=OFF
cmake --build build/quick --parallel 3
ctest --test-dir build/quick -L cpp --output-on-failure
./penzai info
./penzai bench matmul --m 1 --n 16 --k 64 --format q2 --backend cpu-ref
./penzai bench matmul --m 1 --n 16 --k 64 --format q2 --backend asic-sim
```

Without Nix, use CMake 3.22+, a C++20 compiler, Python 3.11+ and Verilator.
Set `-DPENZAI_WAFERSPACE_DIR=/path/to/penzai-silicon` for another RTL location.
If CMake cannot find the RTL or Verilator it can still build the reference backend.
Check `./penzai info` for `asic-sim`. Use `PENZAI_BIN` to select another build.

## Compare architectures before training

With the simulator built, run `python3 examples/measure.py` to compare 20 pairs
of encoder and hidden widths. The CSV reports measured RTL cycles, tiles and
traffic for the feed-forward projections. See the [architecture search guide](docs/architecture-search.md)
to adapt the example to another model.

## Check a complete decision

```sh
./penzai inspect build/tone --input build/tone/high.wav --layers
./penzai run build/tone build/tone/high.wav --backend asic-sim --profile
./penzai run build/tone build/tone/high.wav --backend cpu-ref --capture build/ref
./penzai run build/tone build/tone/high.wav --backend asic-sim --capture build/rtl
../penzai-silicon/accord check build/rtl
../penzai-silicon/accord diff build/ref build/rtl
```

Choose fresh directories for captures. The last two commands require the companion
checkout with the Accord CLI. Ordinary inference has no Accord dependency.

| Backend | What runs |
| --- | --- |
| `cpu` | Original ONNX graph, including the model's own quantization |
| `cpu-ref` | Split model with Penzai's software implementation of Shohin commands |
| `asic-sim` | Split model with the Verilated endpoint and behavioral SRAM |
| `asic` | Split model with physical Shohin over the KR260 polling bridge |

Read the [deployment guide](docs/deployment.md) before connecting hardware.
The Shohin carrier requires its own four-byte bridge and R80 fitted. Physical
execution still needs bench validation.

## Reference

- [CLI and model packages](docs/cli.md) · [Interpreting measurements](docs/metrics.md)
- [Runtime architecture](docs/architecture.md) · [Verification](docs/verification.md)
- [ggml plugin](runtime/ggml/) · [FPGA build and deployment](fpga/build/README.md)

The [reviewed physical pairing](https://github.com/UncleGravity/penzai-silicon/tree/shohin-mask05)
used Penzai `3eb6c0a5f793e982fabd90eebc1da6063ae7050f` and Shohin
`d2e01fed153ee4df17d7598537768aab918e07ab`. New software needs its own tests.
