# SPDX-License-Identifier: Apache-2.0
"""One native Shohin session for all the projections in an inference run."""
import os
import platform
from pathlib import Path
import struct
import subprocess
import sys


def binary(name):
    """Resolve workers from one build, never from a stale copy on PATH."""
    root = Path(__file__).resolve().parents[2]
    folder = Path(os.environ.get("PENZAI_BIN", root / "build/quick"))
    path = (folder / name).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Build {name} in {folder} or point PENZAI_BIN to your CMake build")
    return path


def worker(name, backend):
    program = binary(name)
    if backend in ("asic", "fpga"):
        if sys.platform != "linux" or platform.machine() != "aarch64":
            raise RuntimeError(f"{backend} requires a configured KR260. Use --board HOST")
        if os.path.exists("/dev/mem") and not os.access("/dev/mem", os.R_OK | os.W_OK):
            return ["sudo", "-n", "--", program]
    return [program]


def backends():
    """Compiled transports only. Never touch MMIO during discovery."""
    try:
        worker = binary("penzai_project")
    except FileNotFoundError:
        return []
    return subprocess.check_output([worker, "--backends"], text=True).split()


class Device:
    def __init__(self, backend, capture=False):
        if backend not in ("cpu-ref", "asic-sim", "asic"):
            raise ValueError(f"Unsupported projection backend: {backend}")
        self.backend, self.capture = backend, capture

    def __enter__(self):
        cmd = [*worker("penzai_project", self.backend), self.backend]
        if self.capture:
            cmd.append("--capture")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, start_new_session=True)
        try:
            if self.proc.stdout.readline() != b"PZ1\n":
                raise RuntimeError("Projection worker failed to start or has an incompatible version")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        # Closing stdin signals end of session. Wait for software disarm before reporting success.
        with self.proc as proc:
            proc.stdout.close()
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            error = proc.stderr.read().decode(errors="replace").strip()
        if proc.returncode:
            raise RuntimeError(error or f"Projection worker exited with status {proc.returncode}") from exc

    def _read(self, size):
        data = self.proc.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("Truncated projection response")
        return data

    def project(self, x, w):
        """Compute INT8 @ ternary.T with unit scales. The model applies its own scales."""
        import numpy as np

        if (x.ndim != 3 or x.shape[0] != 1 or w.ndim != 2 or x.shape[2] != w.shape[1]
                or not x.size or not w.size or x.dtype != np.int8 or w.dtype != np.int8):
            raise ValueError("Expected INT8 [1,M,K] activations and ternary INT8 [N,K] weights")
        m, n, k = x.shape[1], w.shape[0], x.shape[2]
        padded = (k + 63) // 64 * 64
        if (padded > 131072 or max(m, n) > 65536 or m * n * padded > 1 << 30
                or (m + n) * padded > 1 << 26):
            raise ValueError("Oversized Q2 projection")
        if w.min() < -1 or w.max() > 1:
            raise ValueError("Expected ternary weight codes {-1,0,1}")
        stream = self.proc.stdin
        stream.write(struct.pack("<3I", m, n, padded))
        for array in (x[0], w):
            if padded != k:
                array = np.pad(array, ((0, 0), (0, padded - k)))
            stream.write(np.ascontiguousarray(array).data)
        stream.flush()
        cycles, sent, received, tk, tn, tiles, pack, execute = struct.unpack("<8Q", self._read(64))
        stats = dict(cycles=cycles if self.backend == "asic-sim" else None,
                     sent=sent, received=received, tile_k=tk, tile_n=tn, tiles=tiles,
                     padded_k=padded, pack_ms=pack / 1e6, execute_ms=execute / 1e6)
        y = np.frombuffer(self._read(m * n * 4), dtype="<i4").reshape(1, m, n)
        tx, rx = (self._read(sent), self._read(received)) if self.capture else (b"", b"")
        return y, stats, tx, rx
