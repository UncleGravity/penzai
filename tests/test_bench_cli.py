# SPDX-License-Identifier: Apache-2.0
"""Kernel CLI tests. No hardware, model downloads or trained weights."""
import argparse
import json
import select
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from apps.cli import bench
from apps.cli.device import Device, backends, binary


def run(*argv):
    parser = argparse.ArgumentParser()
    bench.add_commands(parser.add_subparsers())
    return bench.run(parser.parse_args(["bench", *argv]))


class Bench(unittest.TestCase):
    def test_shape_and_formats(self):
        for fmt in ("q1", "q2", "sherry", "q4", "q8"):
            r = run("matmul", "--m", "8", "--n", "17", "--k", "176", "--format", fmt,
                    "--warmup", "1", "--repeat", "2", "--overlap")
            self.assertEqual(r["padded_k"], 256 if fmt == "q1" else 192)
            self.assertIsNone(r["rtl_cycles"])
            self.assertTrue(r["overlap"]["bit_exact"])
            self.assertGreater(r["median_ms"], 0)
        with patch("subprocess.run") as invoke, self.assertRaisesRegex(ValueError, "only available in simulation"):
            run("matmul", "--backend", "asic", "--overlap")
        invoke.assert_not_called()
        for extra in (["--format", "bad"], ["--k", "-1"]):
            self.assertNotEqual(subprocess.run([binary("penzai_bench"), *extra], capture_output=True).returncode, 0)

    def test_batch(self):
        cli = Path(__file__).resolve().parents[1] / "penzai"
        up = dict(id="up", m=28, n=704, k=176)
        for backend in ("cpu-ref", "asic-sim"):
            if backend == "asic-sim" and backend not in backends():
                continue
            with subprocess.Popen([cli, "bench", "matmul", "--backend", backend, "--batch", "-"],
                                  text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                def measure(row):
                    print(json.dumps(row), file=proc.stdin, flush=True)
                    self.assertTrue(select.select([proc.stdout], [], [], 10)[0], "worker waited for EOF")
                    result = json.loads(proc.stdout.readline())
                    self.assertEqual(result["id"], row["id"])
                    self.assertEqual(result["backend"], backend)
                    self.assertEqual(result["schema"], "penzai.matmul.v1")
                    return result

                first = measure(up)
                for i, fmt in enumerate(bench.FORMATS):
                    r = measure(dict(id=i, m=2, n=17, k=176, format=fmt))
                    self.assertEqual(r["padded_k"], 256 if fmt == "q1" else 192)
                    self.assertEqual(r["format"], fmt)
                last = measure(up)
            self.assertEqual(proc.returncode, 0)
            # Match a live inference projection, including padding, scale reuse and STATS policy.
            with Device(backend) as device:
                _, stats, _, _ = device.project(np.ones((1, 28, 176), "i1"), np.ones((704, 176), "i1"))
            for key in ("tiles", "tile_k", "tile_n", "sent", "received", "cycles"):
                self.assertEqual(first[key], stats[key])
                self.assertEqual(last[key], stats[key])

    def test_batch_errors(self):
        cli = Path(__file__).resolve().parents[1] / "penzai"
        row = dict(id=1, m=1, n=16, k=64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            cmd = [cli, "bench", "matmul", "--batch", path]
            for bad in (dict(m=True), dict(n=0), dict(k=1.5), dict(format="bad"), dict(typo=1),
                        dict(n=131072, k=131072)):
                path.write_text(json.dumps(row) + "\n" + json.dumps(row | bad) + "\n")
                result = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("batch line 2", result.stderr)
                self.assertIsNone(json.loads(result.stdout)["cycles"])
            path.write_text(json.dumps(row))
            for flag in (["--m", "4"], ["--overlap"], ["--repeat", "2"]):
                self.assertNotEqual(subprocess.run([*cmd, *flag], capture_output=True).returncode, 0)

    def test_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kernel in ("matmul", "ffn"):
                for backend in ("cpu-ref", "asic-sim"):
                    if backend == "asic-sim" and backend not in backends():
                        continue
                    dest = Path(tmp) / kernel / backend
                    r = run(kernel, "--backend", backend, "--capture", str(dest))
                    if kernel == "ffn":
                        self.assertTrue(r["reused_buffers"])
                    for name, key in (("tx.bin", "sent"), ("rx.bin", "received")):
                        self.assertEqual((dest / name).stat().st_size, r[key])
                    out = (dest / "output.f32").read_bytes()
                    self.assertEqual(len(out), 4 * 4 * (176 if kernel == "ffn" else 128))
                    if backend == "asic-sim":
                        self.assertEqual(out, (dest.parent / "cpu-ref/output.f32").read_bytes())
                        self.assertGreater(r["rtl_cycles"], 0)
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        run(kernel, "--capture", str(dest))

    def test_ffn_array_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, (n, k) in enumerate(((128, 64), (64, 128)), 1):
                np.save(Path(tmp) / f"linear{i}.codes_int8.npy", np.ones((n, k), "i1"))
                np.save(Path(tmp) / f"linear{i}.scale_fp16.npy", np.full(n, 0.0625, "f2"))
                np.save(Path(tmp) / f"linear{i}.bias_fp32.npy", np.ones(n, "f4"))
            args = ("ffn", "--frames", "1", "--layer-dir", tmp)
            self.assertEqual(run(*args)["hidden"], 128)
            # Same byte count in every case. Neither lengths nor cosine detect these errors.
            codes = np.ones((128, 64), "i1")
            for bad in (codes.reshape(64, 128), codes.view("u1"), np.asfortranarray(codes)):
                np.save(Path(tmp) / "linear1.codes_int8.npy", bad)
                with self.assertRaisesRegex(RuntimeError, "failed to load"):
                    run(*args)

    def test_cosine_gate(self):
        self.assertGreater(run("ffn", "--frames", "64")["cosine"], 0.99)
        # The previous synthetic matrices have four almost-cancelling rows.
        # Keep this negative control, including its actual arrays and FP32 biases.
        with tempfile.TemporaryDirectory() as tmp:
            for i, (n, k, bias) in enumerate(((704, 176, 0.01), (176, 704, -0.005)), 1):
                row, col = np.indices((n, k))
                weights = np.where(col % 4 == (row + col // 4) % 4, 0, (row + col) % 2 * 2 - 1)
                np.save(Path(tmp) / f"linear{i}.codes_int8.npy", weights.astype("i1"))
                np.save(Path(tmp) / f"linear{i}.scale_fp16.npy", np.full(n, 0.0625, "f2"))
                np.save(Path(tmp) / f"linear{i}.bias_fp32.npy", np.full(n, bias, "f4"))
            with self.assertRaisesRegex(RuntimeError, "cosine"):
                run("ffn", "--frames", "64", "--layer-dir", tmp)
            np.save(Path(tmp) / "linear2.bias_fp32.npy", np.full(176, np.nan, "f4"))
            with self.assertRaisesRegex(RuntimeError, "failed to load"):
                run("ffn", "--layer-dir", tmp)
