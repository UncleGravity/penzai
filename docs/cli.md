# Command line

Follow the [quickstart](../README.md) to create the tone example. These commands
also accept the original and FastConformer car-intent packages. Use `--help` at
each level. Add `--json` for a single JSON result. Errors exit nonzero.

## Models

```text
penzai info [--board HOST]
penzai inspect MODEL [--backend NAME] [--input WAV] [--layers]
penzai run MODEL WAV [--backend NAME] [--board HOST]
    [--warmup N] [--repeat N] [--profile] [--capture DIR]
penzai eval MODEL... --dataset CSV [--backend NAME] [--board HOST]
    [--limit N] [--output FILE]
```

- `info` lists build support without accessing the device. It cannot establish
  that an FPGA image, clock or physical connection is correct.
- `inspect` checks the package, selecting the split graph when present. With a
  WAV it measures the first projection's frame count. These encoders preserve
  that length across all projections. A local CPU reference build also computes
  tile and wire counts once per unique shape with the real tiler.
- `run` and `eval` default to `cpu`. Choose `cpu-ref`, `asic-sim` or `asic`
  explicitly for a split export. An unavailable backend fails. The FPGA-only
  Bonsai engine uses a different image and is separate from speech inference.
- `--board HOST` runs on the configured [KR260](deployment.md). All file paths
  in that command refer to the remote filesystem. Files are never synced implicitly.

The input is mixed to mono, resampled to 16 kHz and cropped to the first three
seconds. Use at least 20 ms. The model decides whether to accept the top class.

```sh
./penzai eval models/teacher models/original-native models/fast-native \
    --dataset clips.csv --output comparison.json
```

```csv
id,wav,label
command,clips/brakes.wav,braking_squeal
other,clips/appointment.wav,unrelated
```

IDs must be unique. WAV paths are relative to the manifest. Optional `sha256`
values are checked. Correct, wrong and rejected use known commands as their
denominator. False triggers count decisions on `unrelated` clips. Reports keep
each model's own rejection policy and list decisions in model argument order.

## Export contract

A model is a directory. The [public generator](../examples/tone.py) builds a
minimal example of the same interface as the speech exports. Only use trusted
packages. Checksums establish consistency with the supplied manifest.

| File | Role |
| --- | --- |
| `package.json` | Ordered `intents`, `policy.kind`, `model_metadata.native_ffns` (number of projections), and `artifacts` mapping file names to SHA-256 |
| `frontend.onnx` | Waveform to features and lengths |
| `full.onnx` | Entire classifier, including probabilities, gate and action |
| `host.onnx` | Split classifier with INT8 `a8_i` outputs and INT32 `rawi` inputs |
| `native-ffns.npz` | Ordered `layer_names` and each layer's `.codes_int8` ternary matrix in output-major order |

The last two files are required for offload. Host operations include quantization,
bias, scaling, nonlinearities, attention and the final decision. Each selected
projection uses the preceding live readback. A CPU-only teacher stays on CPU.
An arbitrary ONNX file needs a compatible export.

## Kernels

```text
penzai bench matmul [--m M] [--n N] [--k K] [--format q1|q2|sherry|q4|q8] [--overlap]
penzai bench ffn [--frames N] [--layer-dir DIR]
penzai bench fpga --model FILE.gguf [--tokens N] [--prefill N] [--kv N]
```

All three support `--board`, `--profile` and `--json`. Matmul and FFN also
support `--backend cpu-ref|asic-sim|asic`, `--warmup`, `--repeat` and `--capture`.
Their default is `cpu-ref`. The matmul benchmark pads K to the format's group
size. `--overlap` compares a second upload schedule in simulation only.

```sh
./penzai bench matmul --m 8 --n 704 --k 176 --format q2 --profile
./penzai bench ffn --frames 64 --backend asic-sim --profile
```

The FFN kernel uses generated frame features, K32 activation scales and seeded
Sherry weights. A layer directory can replace the weights with `linear1` and
`linear2` files ending in `.codes_int8.npy`, `.scale_fp16.npy` and
`.bias_fp32.npy`. Use `numpy.save` with little-endian, C-order arrays.
Each weight matrix is shaped `(outputs, inputs)`. Scales and biases each have
shape `(outputs,)`. The output must exceed 0.99 cosine similarity with the
floating-point layer. This kernel differs from the speech export's per-row
quantization. Use `run` with a recording to check a model decision.

The optional ggml plugin works with stock `llama-cli` and `llama-server`.
See [plugin verification](verification.md#plugin) and the [board procedure](deployment.md).

## Batch measurements

Send independent projections as JSON Lines to one native process. Replace `-`
with a filename to read a file. With `--board`, filenames refer to the remote
host and stdin still comes from the caller.

```sh
./penzai bench matmul --backend asic-sim --batch - <<'EOF'
{"id":"up","m":28,"n":704,"k":176,"format":"q2"}
{"id":"down","m":28,"n":176,"k":704,"format":"q2"}
EOF
```

Each line needs an integer or string `id` and positive integer `m`, `n`, `k`
for `[M,K] × [N,K]ᵀ`. Optional `format` defaults to `q2` and accepts `q1`, `q2`,
`sherry`, `q4` or `q8`. Set shapes and formats in the input only. Use one
measurement per request. Repetition, warmup, capture, profiling and overlapping
uploads belong to the single-kernel command.

The CLI flushes one `penzai.matmul.v1` JSON object per request in order. It
echoes the request and adds the following fields.

| Fields | Meaning |
|---|---|
| `backend`, `worker_sha256`, `layout_profile`, `revision` | Backend, native executable digest and endpoint identity from INFO |
| `padded_k`, `tile_k`, `tile_n`, `tiles` | Padded depth, chosen tile limits and actual job count |
| `cycles` | Verilated clocks on `asic-sim`, `null` on `cpu-ref` (default) and `asic` |
| `sent`, `received` | V3 wire bytes in each direction, including framing |
| `execute_ms` | Wall time in the native projection call, excluding packing and startup |

Close stdin and require a zero exit code before accepting a batch. Invalid
requests stop at the first failing line. Earlier output can already be visible.
On hardware the final check includes software disarm. See the
[architecture search guide](architecture-search.md) for aggregation.

## Captures

Use a new directory for each capture. Speech runs write a manifest and an NPZ
with the waveform, model outputs and, for offload, actual input codes, raw sums
and both wire directions for every projection. Retain the matching model and
WAV for `accord check`. Kernel captures have no source model. Use `accord diff`
for a comparison of their transmitted bytes and final FP32 bits. Captures can
contain private audio and recoverable weights. Keep them outside version control.

See [measurements](metrics.md) for timing boundaries.
