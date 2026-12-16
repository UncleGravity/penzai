# Applications and command line

Run these examples from the Penzai root after the [local build](../README.md#run-one-tile).
Both applications work without `llama.cpp`.

## Compare tile schedules

The benchmark, audio example and ggml plugin wait for each tile to finish
before sending the next weights. This keeps upload current separate from
compute current. Both schedules alternate weight banks. Use `--overlap` to
run the additional benchmark in simulation. Keep it off during board bring-up.

```sh
./build/quick/penzai_bench --backend asic-sim --format sherry --m 4 --n 128 --k 256 --overlap
```

The generated projection spans multiple tiles. Compare the two `rtl_cycles`
counts to see the effect of overlapping transfers. `cycles_saved` is the
percentage reduction relative to sequential execution. `wall` measures
elapsed time on the machine running the program. `bit_exact=YES` checks
identical FP32 output bits for the two schedules. `max_active_banks` should
stay at or below one.

Use `--backend cpu-ref` to run in software. For this benchmark choose K as a
multiple of 128 for `q1`, 64 for `q2`, or 32 for `sherry`, `q4` and `q8`.
The benchmark generates its own inputs and weights.

## Run a FastConformer feed-forward layer

```sh
./build/quick/audio_ffn --backend asic-sim --frames 4
./build/quick/audio_ffn --backend asic-sim --frames 4 --layer-dir /path/to/layer
```

[The example](../apps/audio_ffn.cpp) uses synthetic frame features. It sends
two linear projections to the selected backend. The host adds biases, applies
SiLU and quantizes the intermediate result. The cosine score compares the
output with a floating-point reference for this layer. It does not measure
speech recognition or intent accuracy.

The optional directory supplies `linear1` and `linear2` weights. Each needs
`.codes_int8.npy`, `.scale_fp16.npy` and `.bias_fp32.npy` appended to its name.
Each projection uses Sherry when every quartet has exactly one zero and
ordinary ternary Q2 otherwise.

## Use the optional ggml plugin

Set `GGML_BACKEND_PATH` to the built `libggml-penzai.so` or `.dylib`.
`PENZAI_BACKEND` selects `cpu-ref`, `asic-sim`, `asic` or `fpga`.
The first three expose `PenzaiASIC0`, and `fpga` exposes `PenzaiFPGA0`.
See [plugin verification](verification.md#plugin) and the
[board procedure](deployment.md) for the matching bitstream, physical bridge
checks, stock CLI, server and hardware benchmark.
