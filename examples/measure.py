# SPDX-License-Identifier: Apache-2.0
"""Measure Q2 feed-forward projections at 25 MHz. Run from a built Penzai checkout."""
import csv
import json
from pathlib import Path
import subprocess
import sys

PENZAI = Path(__file__).resolve().parents[1] / "penzai"
FRAMES = 28        # after subsampling
PAIRS = 11 * 2     # two feed-forward blocks per encoder layer
# (encoder width, hidden width). The first row is the baseline.
CANDIDATES = [
    (176, 704), (192, 640), (160, 768), (176, 640), (192, 576),
    (192, 512), (128, 960), (128, 512), (176, 528), (176, 512),
    (160, 640), (160, 576), (128, 768), (128, 704), (192, 704),
    (192, 768), (160, 704), (176, 768), (176, 576), (128, 640),
]


def measure(shapes):
    requests = [dict(id=i, m=m, n=n, k=k, format="q2") for i, (m, n, k) in enumerate(shapes)]
    output = subprocess.check_output(
        [PENZAI, "bench", "matmul", "--backend", "asic-sim", "--batch", "-"],
        text=True, input="".join(json.dumps(row) + "\n" for row in requests),
    )
    rows = [json.loads(line) for line in output.splitlines()]
    if [r["id"] for r in rows] != list(range(len(requests))):
        raise ValueError("Missing or out-of-order measurements")
    return dict(zip(shapes, rows))


def projections(width, hidden):
    # Logical M, N, K. Penzai pads K for each direction.
    return (FRAMES, hidden, width), (FRAMES, width, hidden)


def main():
    unique = sorted({shape for wh in CANDIDATES for shape in projections(*wh)})
    results = measure(unique)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["width", "hidden", "ffn_weights", "tiles", "sent", "received", "cycles", "ms_25mhz"])
    for width, hidden in CANDIDATES:
        up, down = (results[s] for s in projections(width, hidden))

        def total(key):
            return PAIRS * (up[key] + down[key])

        cycles = total("cycles")
        out.writerow([width, hidden, 2 * PAIRS * width * hidden, total("tiles"),
                      total("sent"), total("received"), cycles, cycles / 25_000])


if __name__ == "__main__":
    main()
