# Applications and command line

Run these examples from the Penzai root after the [local build](../README.md#run-one-tile).
Both applications work without `llama.cpp`.

## Compare tile schedules

The benchmark, audio example and ggml plugin can preload both weight banks.
After launching a tile they wait for it to finish before uploading anything
else. This keeps upload current separate from compute current. Use
`--overlap` for an extra simulation run. Keep it off during board bring-up.

```sh
./build/quick/penzai_bench --backend asic-sim --format sherry --m 4 --n 128 --k 256 --overlap
```

For single-K projections with multiple row batches, the default keeps two
panels resident while overlap uses one bank for prefetch. The comparison
then includes a change in data reuse as well as transfer timing.

The generated projection spans multiple tiles. Compare the two `rtl_cycles`
counts to see the effect of overlapping transfers. `cycles_saved` is the
percentage reduction relative to sequential execution. `wall` measures
elapsed time on the machine running the program. `bit_exact=YES` checks
identical FP32 output bits for the two schedules. `max_active_banks` should
stay at or below one.

Use `--backend cpu-ref` to run in software. For this benchmark choose K as a
multiple of 128 for `q1`, 64 for `q2`, or 32 for `sherry`, `q4` and `q8`.
The benchmark generates its own inputs and weights. Both applications print
the selected [tile depth](architecture.md#choosing-a-tile-depth) as `tile_k`.
The benchmark reads hardware counters after each tile. The audio example
and ggml plugin skip those extra transfers.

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

The two projections share three buffers for INT8 codes, FP16 scales and FP32
results. The second projection can overwrite the hidden values once the host
has quantized them. The quantizer pads each row directly in the code buffer.

`workspace_bytes` counts the reserved capacity of those three buffers, including
the result. It excludes input features, weights, tiler and transport storage,
and reference checks. `wall` measures the two projections and host processing
after weight packing. On the simulator it includes the time spent running
Verilator. Use `rtl_cycles` for the simulated device time.

The optional directory supplies `linear1` and `linear2` weights. Each needs
`.codes_int8.npy`, `.scale_fp16.npy` and `.bias_fp32.npy` appended to its name.
Each projection uses Sherry when every quartet has exactly one zero and
ordinary ternary Q2 otherwise. It shares each per-output scale across 64
weights when the padded width allows. A final unpaired group of 32 keeps
the Sherry projection on K32 scales.

The example exits unsuccessfully if cosine similarity is at most 0.99. The
built-in weights have only four distinct rows per matrix. They are sensitive
to input rounding and fall below that threshold for some lengths, including
76 frames. Compare the CPU and RTL backends on identical inputs when
investigating a low score.

## Use the optional ggml plugin

Set `GGML_BACKEND_PATH` to the built `libggml-penzai.so` or `.dylib`.
`PENZAI_BACKEND` selects `cpu-ref`, `asic-sim`, `asic` or `fpga`.
The first three expose `PenzaiASIC0`, and `fpga` exposes `PenzaiFPGA0`.
See [plugin verification](verification.md#plugin) and the
[board procedure](deployment.md) for the matching bitstream, physical bridge
checks, stock CLI, server and hardware benchmark.
