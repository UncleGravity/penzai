#!/usr/bin/env python3
"""Compare completed one-outstanding streams, without claiming clock speed."""
import json
import re
import sys
from pathlib import Path

pattern = re.compile(r"scratch_measure stream=(\w+) stalled=(\d+) commands=(\d+) elapsed_cycles=(\d+) latency_sum=(\d+)")

def read(path):
    text = path.read_text()
    summary = re.findall(r"PASS bonsai2_scratch ([^\n]+)", text)
    if len(summary) != 1:
        raise ValueError(f"incomplete contract suite: {path}")
    counts = {name: int(value) for name,value in re.findall(r"(\w+)=(\d+)",summary[0])}
    if counts.get("canceled") != 40 or counts.get("trace_commands") != 0:
        raise ValueError(f"wrong contract suite: {path}")
    rows = {}
    for name, stalled, commands, elapsed, latency in pattern.findall(text):
        key = (name, int(stalled))
        if key in rows:
            raise ValueError("duplicate measurement")
        rows[key] = dict(commands=int(commands), elapsed_cycles=int(elapsed), latency_sum=int(latency))
    if len(rows) != 24:
        raise ValueError(f"expected24 streams: {path}")
    return rows, counts

def main():
    (baseline, baseline_counts), (fast, fast_counts) = read(Path(sys.argv[1])), read(Path(sys.argv[2]))
    for field in ["commands", "native_writes", "native_reads", "canceled", "trace_commands"]:
        if baseline_counts[field] != fast_counts[field]:
            raise ValueError(f"different contract workloads: {field}")
    result = []
    for key, before in baseline.items():
        after = fast[key]
        if before["commands"] != after["commands"]:
            raise ValueError("different workloads")
        delta = before["latency_sum"] - after["latency_sum"]
        if key[1] == 0:
            expected = before["commands"] if key[0].endswith("write") else before["commands"] * 2
            if key[0].endswith("dependent"):
                expected = 65 * 2 + 64
            if delta != expected or before["elapsed_cycles"] - after["elapsed_cycles"] != expected:
                raise ValueError(f"unexpected no-stall latency change {key}: {delta} expected {expected}")
        result.append(dict(stream=key[0], stalled=bool(key[1]), baseline=before, fast=after,
                           saved_cycles=before["elapsed_cycles"]-after["elapsed_cycles"],
                           cycle_reduction_percent=100*(before["elapsed_cycles"]-after["elapsed_cycles"])/before["elapsed_cycles"]))
    report = dict(status="PASS", contract_suites=2, cancellations_per_suite=40,
                  contract_counts=dict(baseline=baseline_counts, fast=fast_counts),
                  timing_scope="simulation cycles of existing single-outstanding access pattern; no routed clock or system throughput claim",
                  no_stall_per_transaction_saving=dict(read=2,write=1), measurements=result)
    Path(sys.argv[3]).write_text(json.dumps(report,indent=2)+"\n")
    print("scratch comparison PASS:24 matched streams; no-stall savings2cycles/read,1cycle/write")

if __name__ == "__main__":
    main()
