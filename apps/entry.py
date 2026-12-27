# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["numpy==2.4.6", "onnxruntime==1.23.2", "scipy==1.17.1", "soundfile==0.14.0"]
# ///
"""Penzai user interface. No verification or synthesis tools are needed here."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from cli import bench, device


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)


def parser():
    p = Parser(prog="penzai", description="Run models and benchmark Shohin.")
    p.add_argument("-V", "--version", action="version", version="penzai 2.0.0")
    p.add_argument("--json", action="store_true", dest="machine", help="write one JSON object")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Classify one WAV")
    run.add_argument("model", type=Path)
    run.add_argument("input", type=Path)
    run.add_argument("--warmup", type=int, default=0, help="untimed iterations")
    run.add_argument("--repeat", type=int, default=1, help="timed iterations (report median)")
    run.add_argument("--profile", action="store_true", help="show per-projection performance")
    run.add_argument("--capture", type=Path, help="record one untimed execution for Accord")
    ev = sub.add_parser("eval", help="Compare models on labeled WAVs")
    ev.add_argument("models", nargs="+", type=Path, metavar="MODEL")
    ev.add_argument("--dataset", type=Path, required=True, help="CSV with id,wav,label")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--output", type=Path, help="new JSON report including per-clip decisions")
    bench.add_commands(sub)
    inspect = sub.add_parser("inspect", help="Inspect a package and its hardware mapping")
    inspect.add_argument("model", type=Path)
    inspect.add_argument("--input", type=Path, help="resolve the encoder length from this WAV")
    inspect.add_argument("--layers", action="store_true", help="show individual projections")
    info = sub.add_parser("info", help="Show compiled backends without opening a device")
    for cmd in (run, ev, inspect):
        cmd.add_argument("--backend", choices=("cpu", "cpu-ref", "asic-sim", "asic"),
                         default=None if cmd is inspect else "cpu",
                         help="model execution, default CPU (inspect auto-detects split exports)")
    for cmd in (run, ev, inspect, info):
        cmd.add_argument("--json", action="store_true", help="write one JSON object")
        if cmd is not inspect:
            cmd.add_argument("--board", help="SSH destination, all paths on that host")
    return p


def remote(board, argv):
    # Only explicitly staged files. Do not interpolate remote arguments into shell code.
    if not board or board.startswith("-") or any(c.isspace() for c in board):
        raise ValueError("Expected an SSH host or user@host")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if identity := os.environ.get("PENZAI_SSH_IDENTITY"):
        ssh.extend(["-o", "IdentitiesOnly=yes", "-i", identity])
    args = iter(argv)
    rest = []
    for arg in args:
        if arg == "--":
            rest.extend([arg, *args])
            break
        if arg == "--board":
            next(args)
        elif not arg.startswith("--board="):
            rest.append(arg)
    exe = Path(os.environ.get("PENZAI_REMOTE_DIR", "/opt/penzai")) / "bin/penzai"
    return subprocess.call([*ssh, "--", board, shlex.join(["env", "-u", "BOARD", str(exe), *rest])])


def execute(a):
    if a.command == "info":
        compiled = device.backends()
        return dict(penzai="2.0.0", backend_support=["cpu", *compiled],
                    native_build=str(device.binary("penzai_project").parent) if compiled else None,
                    board_probed=False)
    if a.command == "bench":
        return bench.run(a)
    from cli import speech
    if a.command == "run":
        if a.repeat < 1 or a.warmup < 0:
            raise ValueError("--repeat must be positive and --warmup nonnegative")
        return speech.run(a)
    if a.command == "eval":
        if a.limit is not None and a.limit < 1:
            raise ValueError("--limit must be positive")
        return speech.evaluate(a)
    if a.backend is None:
        a.backend = "cpu-ref" if (a.model / "host.onnx").is_file() else "cpu"
    result = speech.Model(a.model, a.backend).inspect(a.input, a.layers)
    result["backend_built"] = a.backend == "cpu" or a.backend in device.backends()
    return result


def display(command, r):
    if command == "bench":
        bench.display(r)
    elif command == "eval":
        def frac(n, d):
            return f"{n}/{d} ({n/d:.1%})" if d else "—"
        print(f"{'Model':24} {'Correct':18} {'Wrong':7} {'Rejected':10} False triggers")
        for s in r["summary"]:
            print(f"{Path(s['model']).name:24} {frac(s['correct'], s['known']):18} "
                  f"{s['wrong']:<7} {s['rejected']:<10} {frac(s['false_triggers'], s['unrelated'])}")
    elif command == "info":
        print("Penzai", r["penzai"])
        print("Configured backends  ", ", ".join(r["backend_support"]))
        print("Native build         ", r["native_build"] or "missing (build in build/quick or set PENZAI_BIN)")
        print("Hardware status has not been probed.")
    elif command == "inspect":
        print(f"{r['model']} · {r['architecture']} · {r['input']}")
        print("Classes     ", ", ".join(r["intents"]))
        print(f"{r['backend']} · {r['selected_projections']} of {r['native_projections']} projections offloaded")
        if not r["backend_built"]:
            print("Requested backend is absent from this build.")
        if "estimated_tiles" in r:
            print(f"CPU plan    {r['estimated_tiles']:,} tiles · {r['estimated_wire_bytes']:,} B on wire")
        if "activation" in r:
            print(f"{r['weights']} · {r['activation']}")
        if "frames" in r:
            print(f"{r['frames']} frames · {r['products']:,} products + {r['padded_products']:,} padding")
        for layer in r.get("layers", []):
            print(f"  {layer['name']}  {layer['k']} → {layer['n']}  (K padded to {layer['padded_k']})")
    else:
        print(f"{r['model']} · {r['backend']} · {r['action'] or 'no action'}")
        print(f"Top intent  {r['top_intent']} ({r['confidence']:.1%})")
        if r["gate_probability"] is not None:
            print(f"Gate        {r['gate_probability']:.1%}")
        if "capture" in r:
            print("Recorded for Accord:", r["capture"])
            return
        print(f"Median wall {r['median_ms']:.3f} ms over {r['repeat']} run(s)")
        if "projections" in r:
            print(f"{r['projections']} projections · {r['tiles']:,} tiles · "
                  f"sent {r['sent']:,} B · received {r['received']:,} B")
        if "rtl_cycles" in r:
            print(f"RTL {r['rtl_cycles']:,} cycles · {r['device_ms_at_25mhz']:.3f} ms at 25 MHz (device only)")
        if p := r.get("profile"):
            print(f"Frontend {p['frontend_ms']:.3f} ms · host graph {p['host_graph_ms']:.3f} ms")
            if p["projections"]:
                print(f"Host buffers {p['host_tensor_bytes']:,} B · retained raw projection results only")
            for c in p["projections"]:
                print(f"  {c['name']}  {c['m']}×{c['k']}×{c['n']}  "
                      f"{c['wall_ms']:.3f} ms wall  {c['sent']+c['received']:,} B"
                      + (f"  {c['cycles']:,} cycles" if c['cycles'] is not None else ""))


def main(argv):
    a = parser().parse_args(argv)
    board = getattr(a, "board", None)
    if a.command != "inspect" and getattr(a, "backend", None) in ("asic", "fpga"):
        board = board or os.environ.get("BOARD")
    if board is not None:
        return remote(board, argv)
    if getattr(a, "batch", None) is not None:
        bench.run_batch(a)
        return 0
    result = execute(a)
    if a.machine or getattr(a, "json", False):
        print(json.dumps(result, allow_nan=False))
    else:
        display(a.command, result)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        sys.exit(f"penzai: {exc}")
