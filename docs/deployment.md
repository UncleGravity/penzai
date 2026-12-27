# Running on the KR260

The KR260 needs a 64-bit Ubuntu installation with glibc 2.39 or newer,
XRT (`libxrt_coreutil.so.2`), `xmutil` and room for a contiguous 1,500 MiB
XRT allocation. The host uses Nix, SSH and rsync. The board needs rsync,
Bash, non-interactive sudo and, for the smoke test, curl and ss.

## Install

Build the [f225 image](../fpga/build/README.md) and load it into slot 0.
Rebuilding the FPGA is only necessary when its hardware inputs change.
Check the active slot before accessing the registers at `0xA0000000`.
Leave other users' workloads alone.

```sh
nix develop
export BOARD=ubuntu@your-kr260
ssh "$BOARD" 'sudo -n xmutil listapps'  # Look for penzai in slot 0
make deploy
ssh "$BOARD" 'sudo -n /opt/penzai/bin/penzai info --json'
rsync -av ./Bonsai-1.7B-Q1_0.gguf "$BOARD:/opt/penzai/models/"
make smoke
```

`make bundle` cross-compiles the CLI, ggml plugin and stock llama.cpp tools
for the Cortex-A53 using Zig. `make deploy` builds the same bundle and
refreshes `build/kr260-bundle/bin/` and copies its contents to `/opt/penzai/bin/`.
The server exposes the HTTP API without downloading or embedding a web UI.
Deployment leaves the loaded FPGA image, models and unrelated files on the
board alone. Set `PENZAI_REMOTE_DIR` to a dedicated absolute path to change
the prefix for deployment and smoke tests. Use plain path components without
spaces, symlinks or trailing slashes. Existing `bin/` and `models/` directories
must be writable by the SSH user. Deployment preserves their ownership.

## Measure the engine

These commands run **on the board** with the image active. Run only one
client at a time. Access to the FPGA uses `/dev/mem` and XRT.

```sh
cd /opt/penzai
model=$PWD/models/Bonsai-1.7B-Q1_0.gguf
sudo bin/penzai bench "$model" --prefill 8 --tokens 64 --kv 4096
sudo bin/penzai bench "$model" --profile --json
```

The benchmark uses fixed token IDs. See [metrics](metrics.md) for how to
read the results. To use your own prompts, start llama.cpp below.

## Chat or serve

Stay in the same board shell. This configuration gives a single sequence
to the FPGA. Prefix reuse is supported. Moving the context window or
restoring a saved KV cache would invalidate the FPGA's history.

```sh
backend=(env LD_LIBRARY_PATH="$PWD/bin" GGML_BACKEND_PATH="$PWD/bin/libggml-penzai.so")
args=(-m "$model" --device PenzaiFPGA0 -ngl 999 -c 4096 --temp 0 --no-warmup --no-context-shift)
sudo "${backend[@]}" bin/llama-cli "${args[@]}" -p 'What is the capital of Japan?'
```

Exit the CLI before starting the server.

```sh
sudo "${backend[@]}" bin/llama-server "${args[@]}" --parallel 1 --cache-ram 0 --host 127.0.0.1 --port 8080
```

To connect from the host, use `ssh -N -L 8080:127.0.0.1:8080 "$BOARD"`.
Send requests to `http://127.0.0.1:8080/v1/chat/completions`.

For 4B Q2_0 set `-c 2048` and add `PENZAI_KV_CAPACITY=2048` to the
`backend` array after `env`. Use `--kv 2048` with the direct benchmark.
[Supported models](architecture.md)
