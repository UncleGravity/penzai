# SPDX-License-Identifier: Apache-2.0
"""Run kernel benchmarks in a single native session."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .device import worker

FORMATS = ("q1", "q2", "sherry", "q4", "q8")


def _positive(value):
    n = int(value)
    if not 0 < n <= 0xffffffff:
        raise argparse.ArgumentTypeError("expected a positive 32-bit integer")
    return n


def add_commands(subparsers):
    bench = subparsers.add_parser("bench", help="Benchmark a kernel or the resident FPGA engine")
    kernels = bench.add_subparsers(dest="kernel", required=True)
    mat = kernels.add_parser("matmul", help="Generated M×K inputs and N×K weights")
    mat.add_argument("--m", type=_positive, help="input rows (4)")
    mat.add_argument("--n", type=_positive, help="output columns (128)")
    mat.add_argument("--k", type=_positive, help="input width before padding (512)")
    mat.add_argument("--format", choices=FORMATS, help="weight format (q2)")
    mat.add_argument("--batch", metavar="FILE", help="measure independent projections from JSON Lines (- for stdin)")
    mat.add_argument("--overlap", action="store_true", help="also compare overlapping uploads in simulation")
    ffn = kernels.add_parser("ffn", help="Feed-forward block on generated frames, K32 activations")
    ffn.add_argument("--frames", type=_positive, default=4)
    ffn.add_argument("--layer-dir", help="directory of linear1/linear2 weights, scales and biases")
    for cmd in (mat, ffn):
        cmd.add_argument("--backend", choices=("cpu-ref", "asic-sim", "asic"), default="cpu-ref")
        cmd.add_argument("--repeat", type=_positive, default=1, help="timed iterations (median)")
        cmd.add_argument("--warmup", type=int, default=0, help="untimed iterations")
        cmd.add_argument("--capture", type=Path, help="record one kernel's raw wire traffic and FP32 output")
    fpga = kernels.add_parser("fpga", help="Resident Bonsai engine on a configured KR260")
    fpga.set_defaults(backend="fpga")
    fpga.add_argument("--model", required=True, help="GGUF file on the board")
    fpga.add_argument("--tokens", type=_positive, default=64)
    fpga.add_argument("--prefill", type=_positive, default=8)
    fpga.add_argument("--kv", type=_positive, default=4096)
    for cmd in (mat, ffn, fpga):
        cmd.add_argument("--profile", action="store_true", help="show additional counters")
        cmd.add_argument("--board", default=argparse.SUPPRESS, help="remote KR260 SSH destination")
        cmd.add_argument("--json", action="store_true", default=argparse.SUPPRESS)


def _request(line):
    row = json.loads(line)
    if not isinstance(row, dict) or row.keys() - {"id", "m", "n", "k", "format"}:
        raise ValueError("expected an object with id, m, n, k and optional format")
    if type(row.get("id")) not in (int, str):
        raise ValueError("id must be an integer or string")
    for key in ("m", "n", "k"):
        if type(row.get(key)) is not int or not 0 < row[key] <= 131072:
            raise ValueError(f"{key} must be an integer in 1..131072")
    if row.setdefault("format", "q2") not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    return row


def run_batch(args):
    """One native worker per stream, one response per independent projection."""
    if (args.m or args.n or args.k or args.format or args.capture or args.overlap
            or args.profile or args.warmup or args.repeat != 1):
        raise ValueError("--batch takes shapes from JSON Lines and supports only sequential, uninstrumented runs")
    cmd = worker("penzai_bench", args.backend)
    metadata = dict(schema="penzai.matmul.v1", backend=args.backend,
                    worker_sha256=hashlib.sha256(Path(cmd[-1]).read_bytes()).hexdigest())
    source = nullcontext(sys.stdin) if args.batch == "-" else open(args.batch, encoding="utf-8")
    with source as lines, subprocess.Popen(
        [*cmd, "--backend", args.backend, "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
    ) as proc:
        for i, line in enumerate(lines, 1):
            try:
                row = _request(line)
                print(row["m"], row["n"], row["k"], row["format"], file=proc.stdin, flush=True)
                reply = proc.stdout.readline()
                if not reply:
                    raise RuntimeError("native measurement failed")
                result = json.loads(reply)
                if any(result[key] != row[key] for key in ("m", "n", "k")):
                    raise ValueError("worker returned a different shape")
            except (ValueError, RuntimeError, BrokenPipeError) as exc:
                raise ValueError(f"batch line {i}: {exc}") from exc
            result["cycles"] = result.pop("rtl_cycles")
            result["execute_ms"] = result.pop("wall_ms")
            print(json.dumps(metadata | row | result, allow_nan=False), flush=True)
    if proc.returncode:
        raise RuntimeError(f"Batch worker exited {proc.returncode}")


def _save(folder, result, payload):
    # A kernel capture has no model or independent graph and cannot prove a speech decision.
    tx = result["sent"]
    end = tx + result["received"]
    count = result["m"] * result["n"] if result["kernel"] == "matmul" else result["frames"] * result["width"]
    if len(payload) != end + count * 4:
        raise ValueError("Invalid benchmark capture length")
    folder.mkdir(mode=0o700, parents=True)
    (folder / "tx.bin").write_bytes(payload[:tx])
    (folder / "rx.bin").write_bytes(payload[tx:end])
    (folder / "output.f32").write_bytes(payload[end:])
    manifest = {"schema": "penzai.bench.v1", **result}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(args):
    kernel = args.kernel
    options = {"backend": args.backend}
    if kernel == "fpga":
        if args.prefill + args.tokens > args.kv:
            raise ValueError("Prefill and decode exceed --kv capacity")
        options.update(model=args.model, tokens=args.tokens, prefill=args.prefill, kv=args.kv)
    else:
        if not 0 <= args.warmup <= 0xffffffff:
            raise ValueError("--warmup must be a nonnegative 32-bit integer")
        if args.capture and (args.repeat != 1 or args.warmup or getattr(args, "overlap", False)):
            raise ValueError("Capture one sequential execution without timing repetitions or warmup")
        if args.capture and args.capture.exists():
            raise ValueError(f"Capture directory already exists: {args.capture}")
        options.update(repeat=args.repeat, warmup=args.warmup)
        if kernel == "matmul":
            if args.overlap and args.backend == "asic":
                raise ValueError("--overlap is only available in simulation")
            options.update(m=args.m or 4, n=args.n or 128, k=args.k or 512, format=args.format or "q2")
        else:
            options.update(frames=args.frames)
            if args.layer_dir:
                options["layer-dir"] = args.layer_dir
    cmd = [*worker("audio_ffn" if kernel == "ffn" else "penzai_bench", args.backend), "--json"]
    for key, value in options.items():
        cmd.extend(["--" + key, str(value)])
    if kernel == "fpga" and args.profile:
        cmd.append("--metrics")
    if kernel == "matmul" and args.overlap:
        cmd.append("--overlap")
    if kernel != "fpga" and args.capture:
        cmd.append("--capture")
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace").strip() or f"Benchmark exited {proc.returncode}")
    line, _, payload = proc.stdout.partition(b"\n")
    result = dict(kernel=kernel, profile=args.profile, **options) | json.loads(line)
    if kernel != "fpga":
        wall = result.pop("wall_ms")
        if args.capture:
            _save(args.capture, result, payload)
            result["capture"] = str(args.capture)
        else:
            result["median_ms"] = wall
        for sample in (result, result.get("overlap", {})):
            if sample.get("rtl_cycles") is not None:
                sample["device_ms_at_25mhz"] = sample["rtl_cycles"] / 25_000
    return result


def display(r):
    print(f"{r['kernel']} · {r['backend']}")
    if r["kernel"] == "fpga":
        print(f"Prefill {r['prefill_ms']:.2f} ms · decode {r['tokens_per_s']:.2f} tokens/s · first token {r['first_token']}")
        if r["profile"]:
            for step in ("prefill_last", "decode_first", "decode_last"):
                if step in r:
                    total, idle = r[step]["counters"][:2]
                    print(f"  {step}: {total:,} cycles, {idle:,} idle")
        return
    if r["kernel"] == "matmul":
        print(f"{r['format']} · M={r['m']} N={r['n']} K={r['k']} (padded to {r['padded_k']})")
    else:
        print(f"{r['frames']} frames · {r['width']} → {r['hidden']} → {r['width']} · cosine {r['cosine']:.6f}")
    if "capture" in r:
        print(f"Recorded kernel traffic in {r['capture']} (instrumented)")
    else:
        print(f"Median wall {r['median_ms']:.4f} ms over {r['repeat']} run(s)")
    if r["rtl_cycles"] is not None:
        print(f"RTL {r['rtl_cycles']:,} cycles · {r['device_ms_at_25mhz']:.3f} ms at 25 MHz (device only)")
    if "overlap" in r:
        other = r["overlap"]
        cycles = f", {other['rtl_cycles']:,} cycles" if other["rtl_cycles"] is not None else ""
        print(f"Overlap {other['wall_ms']:.4f} ms{cycles} · bit-exact")
    if r["profile"]:
        print(f"  {r['tiles']} tiles · K limit {r['tile_k']} · sent {r['sent']:,} B · received {r['received']:,} B")
        if "eng_compute" in r:
            print(f"  Compute {r['eng_compute']:,} cycles · wait {r['eng_wait']:,} cycles · {r['sram_ops']:,} SRAM ops")
        if "workspace_bytes" in r:
            print(f"  Host workspace {r['workspace_bytes']:,} B · reused buffers {r['reused_buffers']}")
