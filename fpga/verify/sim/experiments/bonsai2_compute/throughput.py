#!/usr/bin/env python3
"""Compare measured cycles and exact RTL output bytes across bounded variants."""
import hashlib
import json
from pathlib import Path
import sys

work = Path(sys.argv[1]).resolve()
variants = {"baseline": (False, False), "fast": (False, True),
            "tile": (True, False), "combined": (True, True)}
operations = ("norm", "rotation", "pack", "projection")
expected_cases = {(layer, pos, tokens, relocated) for layer in (0, 22)
                  for pos, tokens, relocated in ((0, 1, False), (8, 8, False), (248, 8, True))}
reference_dir = work / "baseline-clean" / "outputs"
reference_files = {path.name: path.read_bytes() for path in reference_dir.iterdir() if path.is_file()}
assert len(reference_files) == 36, "expected six stage outputs per model case"
report = {
    "status": "pass", "scope": "six selected-row arithmetic slices,34 tokens,not a full model",
    "cycle_definition": "active_cycles: descriptor acceptance through first done_valid; excludes held completion and host setup/readback",
    "profile_definition": {
        "request_cycles": "no outstanding request; service presents a request (accepted or blocked)",
        "outstanding_cycles": "request already accepted; waiting for/consuming reply, including injected response stalls",
        "internal_cycles": "no outstanding/presented request; arithmetic, local tile access, weight wait or control",
        "blocked_counters": "overlapping diagnostics, not additional cycle buckets",
    },
    "outputs_bit_identical": True, "output_files_per_run": len(reference_files),
    "output_bytes_per_run": sum(map(len, reference_files.values())), "runs": {},
    "limits": ["No routed clock or board throughput claim", "Selected16-row projections omit most model arithmetic",
               "No real DDR weight scheduling", "Local tile consumes additional physical RAM; synthesis measures it separately"],
}
for variant, (tile, fast) in variants.items():
    for mode in ("clean", "stalled"):
        name = f"{variant}-{mode}"
        directory = work / name
        records = [json.loads(line) for line in (directory / "results.log").read_text().splitlines() if line.startswith("{")]
        cases = [record for record in records if "layer" in record]
        assert len(cases) == 6
        assert {(c["layer"], c["position"], c["tokens"], c["relocated"]) for c in cases} == expected_cases
        assert records[-1]["status"] == "pass" and records[-1]["model_tokens"] == 34
        assert records[0] == {"aggregate_invalid_descriptors": 8, "no_scratch_io": True}
        totals = {op: {} for op in operations}
        for case in cases:
            assert (case["fwht_tile"], case["scratch_fast"], case["injected_stalls"]) == (tile, fast, mode == "stalled")
            assert case["canaries"] and case["real_rtl_arithmetic"]
            for op in operations:
                p = case["profile"][op]
                assert p["active_cycles"] == p["request_cycles"] + p["outstanding_cycles"] + p["internal_cycles"]
                assert p["reads"] == p["native_reads"] and p["writes"] == p["native_writes"]
                for key, value in p.items():
                    totals[op][key] = totals[op].get(key, 0) + value
        files = {path.name: path.read_bytes() for path in (directory / "outputs").iterdir() if path.is_file()}
        assert files.keys() == reference_files.keys(), f"{name}: output set changed"
        for filename, expected in reference_files.items():
            assert files[filename] == expected, f"{name}: RTL result changed at {filename}"
        if mode == "clean":
            assert all(p[key] == 0 for p in totals.values()
                       for key in ("request_blocked_cycles", "response_blocked_cycles", "native_blocked_cycles"))
        report["runs"][name] = {
            "profile": totals,
            "active_cycles": sum(p["active_cycles"] for p in totals.values()),
            "scratch_commands": sum(p["reads"] + p["writes"] for p in totals.values()),
            "results_sha256": hashlib.sha256((directory / "results.log").read_bytes()).hexdigest(),
        }
for name, run in report["runs"].items():
    baseline = report["runs"]["baseline-" + name.split("-")[1]]
    run["cycle_speedup_vs_baseline"] = baseline["active_cycles"] / run["active_cycles"]
    run["operation_cycle_speedups"] = {
        op: baseline["profile"][op]["active_cycles"] / run["profile"][op]["active_cycles"] for op in operations}
    # The tile changes only rotation traffic; the adapter must change none.
    for op in operations:
        p, b = run["profile"][op], baseline["profile"][op]
        if op == "rotation" and name.startswith(("tile-", "combined-")):
            assert p["reads"] == 256 * 136 and p["writes"] == 128 * 136
        else:
            assert (p["reads"], p["writes"]) == (b["reads"], b["writes"])
report["reference_output_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(reference_files.items())}
destination = work / "comparison.json"
destination.write_text(json.dumps(report, indent=2) + "\n")
for name, run in report["runs"].items():
    print(f"{name}: {run['active_cycles']:,} active cycles, {run['scratch_commands']:,} scratch commands, "
          f"{run['cycle_speedup_vs_baseline']:.3f}x baseline cycle ratio")
print(f"PASS: all36 output files match byte-for-byte across all8 runs; {destination}")
