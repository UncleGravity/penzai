"""Regression checks for the projection pipe. Never contact a board."""
import struct
import subprocess
import unittest

import numpy as np

from apps.cli.device import Device, backends, binary


class Projection(unittest.TestCase):
    def test_capture(self):
        reference = []
        for backend in ["cpu-ref", "asic-sim"]:
            if backend == "asic-sim" and backend not in backends():
                continue
            rng = np.random.default_rng(803)
            with Device(backend, capture=True) as device:
                # Strided tensors, K padding, tail columns, multiple K panels and alternating banks.
                for i, (m, n, k) in enumerate([(1, 16, 2), (20, 131, 176), (11, 65, 257)]):
                    x = rng.integers(-128, 128, (1, m, k), np.int8)[:, :, ::-1]
                    w = rng.integers(-1, 2, (k, n), np.int8).T
                    y, metrics, tx, rx = device.project(x, w)
                    np.testing.assert_array_equal(y, x.astype(np.int32) @ w.T, strict=True)
                    self.assertEqual((len(tx), len(rx)), (metrics["sent"], metrics["received"]))
                    self.assertEqual(tx[:4], bytes.fromhex("0002034d"))  # WRITE, no INFO
                    self.assertEqual(metrics["padded_k"], k + (-k % 64))
                    if backend == "cpu-ref":
                        self.assertIsNone(metrics["cycles"])
                        reference.append((tx, rx))
                    else:
                        self.assertGreater(metrics["cycles"], 0)
                        self.assertEqual((tx, rx), reference[i])

    def test_bad_inputs(self):
        with Device("cpu-ref") as device:
            x = np.ones((1, 2, 64), np.int8)
            for w in [x[0] * 2, x[0].astype(np.uint8), x[0, :, :63], x[0, :0]]:
                with self.assertRaises(ValueError):
                    device.project(x, w)
            y, metrics, tx, rx = device.project(x, x[0])
            self.assertTrue((y == 64).all())
            self.assertGreater(metrics["sent"], 0)
            self.assertEqual((tx, rx), (b"", b""))

    def test_bad_frame(self):
        for frame in [b"x", struct.pack("<3I", 1, 1, 64), struct.pack("<3I", 1, 1, 0xffffffc0)]:
            worker = subprocess.run([binary("penzai_project"), "cpu-ref"],
                                    input=frame, capture_output=True, timeout=5)
            self.assertEqual(worker.returncode, 1)
            self.assertEqual(worker.stdout, b"PZ1\n")
