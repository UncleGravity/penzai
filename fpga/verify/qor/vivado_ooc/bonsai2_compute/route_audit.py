#!/usr/bin/env python3
"""Cross-check completed isolated route reports; never launches implementation."""
import argparse
import csv
import collections
import difflib
import hashlib
import json
import re
from pathlib import Path


def tsv(path):
    return dict(csv.reader(path.read_text().splitlines()[1:], delimiter="\t"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utilized(report, label):
    match = re.search(r"^\|\s*" + label + r"\s*\|\s*([0-9.]+)\s*\|", report, re.M)
    assert match, ("missing utilization row", label)
    return float(match.group(1))


def rule_summary(text):
    rows = []
    for line in text.splitlines():
        fields = [f.strip() for f in line.split("|")[1:-1]]
        if len(fields) == 4 and re.fullmatch(r"[A-Z]+-\d+", fields[0]) and fields[3].isdigit():
            rows.append(dict(zip(["rule", "severity", "description", "count"], fields)))
    for row in rows:
        row["count"] = int(row["count"])
    return rows


def audit(run):
    state = tsv(run / "driver_status.tsv")
    result = run / "result"
    metrics = tsv(result / "metrics.tsv")
    sources = json.loads((run / "resolved_sources.json").read_text())
    source_hashes = {}
    for item in sources:
        name = item["path"]
        path = run / name.removeprefix("driver/") if name.startswith("driver/") else run / "snapshot" / name
        assert digest(path) == item["sha256"], (run, name)
        source_hashes[name] = item["sha256"]
    resume = None
    if (run / "resume_provenance.json").exists():
        resume = json.loads((run / "resume_provenance.json").read_text())
        previous = Path(resume["previous_run"])
        assert digest(Path(resume["checkpoint"])) == digest(run / "resume.dcp") == resume["checkpoint_sha256"]
        assert digest(previous / "resolved_sources.json") == resume["previous_manifest_sha256"]
        assert digest(previous / "driver.log") == resume["previous_log_sha256"]
        old_sources = json.loads((previous / "resolved_sources.json").read_text())
        old_rtl = {r["path"]: r["sha256"] for r in old_sources if not r["path"].startswith("driver/")}
        assert old_rtl == {k: v for k, v in source_hashes.items() if not k.startswith("driver/")}
        if resume.get("resume_stage") == "routed":
            assert digest(run / "resume_metrics.tsv") == resume["resume_metrics_sha256"]
            for report in resume["inherited_reports"]:
                assert digest(previous / "result" / report["path"]) == report["sha256"]
        if "previous_resume_provenance_sha256" in resume:
            assert digest(previous / "resume_provenance.json") == resume["previous_resume_provenance_sha256"]
        previous_state = tsv(previous / "driver_status.tsv")
        assert previous_state["variant"] == metrics["variant"]
        assert float(previous_state["clock_target_ns"]) == float(metrics["period_ns"])
    assert metrics["intent"] == "route_only" and metrics["bitstream_generated"] == "0"
    assert metrics["top"] == "bonsai2_compute_integrated"
    assert metrics["part"] == "xck26-sfvc784-2LV-c"
    assert metrics["vivado_version"] == "2025.2.1"
    assert float(metrics["period_ns"]) == 4.444
    assert metrics["clock_site"] == "BUFGCE_X0Y48"
    assert metrics["clock_model"] == "internal_routed_bufgce"
    assert (metrics["fwht_tile"], metrics["fast_scratch"]) == {
        "baseline": ("0", "0"), "combined": ("1", "1"),
        "tile": ("1", "0"), "fast": ("0", "1"),
    }[metrics["variant"]]
    assert metrics["max_threads"] == "4"
    assert metrics["place_directive"] == "AltSpreadLogic_high"
    assert metrics["phys_opt_directive"] == "AggressiveExplore"
    assert metrics["route_directive"] == "Explore"
    assert metrics["status"] in {"pass", "fail"}
    assert "ROUTE_COMPLETE variant=" + metrics["variant"] in (run / "driver.log").read_text()
    if metrics["status"] == "pass":
        assert state["exit_code"] == "0"
    assert metrics["fully_routed"] in {"1", "true"}
    assert metrics["routed.dot_dsps"] == "512" and metrics["routed.blackboxes"] == "0"
    assert "PENZAI_XILINX_DSP48E2" in metrics["verilog_defines"]
    assert "BONSAI2_OOC_BUFGCE" in metrics["verilog_defines"]
    counts = {k: int(v) for k, v in tsv(result / "routed_primitive_counts.tsv").items()}
    actual = {
        "ff": sum(v for k, v in counts.items() if k.startswith("FD")),
        "dsp": counts.get("DSP48E2", 0),
        "bram36": counts.get("RAMB36E2", 0) + counts.get("FIFO36E2", 0),
        "bram18": counts.get("RAMB18E2", 0) + counts.get("FIFO18E2", 0),
        "uram": counts.get("URAM288", 0) + counts.get("URAM288_BASE", 0),
    }
    for name, value in actual.items():
        assert value == int(metrics["routed." + name]), (name, value, metrics)
    assert counts.get("BUFGCE", 0) >= 1 and actual["uram"] == 8
    buffers = list(csv.DictReader((result / "routed_global_buffers.tsv").read_text().splitlines(), delimiter="\t"))
    assert len(buffers) == int(metrics["routed.global_buffers"])
    clock_buffers = [b for b in buffers if b["clocks"]]
    assert len(clock_buffers) == 1
    assert clock_buffers[0]["cell"] == "u_clock" and clock_buffers[0]["clocks"] == "clk"
    assert clock_buffers[0]["primitive"] == "BUFGCE" and clock_buffers[0]["site"] == "BUFGCE_X0Y48"
    assert actual["bram36"] == 32 + 4 * int(metrics["fwht_tile"])
    report = (result / "utilization_routed.rpt").read_text()
    for name, label in {
        "lut": r"CLB LUTs\*?", "ff": "Register as Flip Flop", "dsp": "DSPs",
        "bram36": r"RAMB36/FIFO\*?", "bram18": "RAMB18", "uram": "URAM",
    }.items():
        assert utilized(report, label) == int(metrics["routed." + name]), name
    actual["lut"] = int(metrics["routed.lut"])
    checks = dict(re.findall(r"checking\s+(\w+)\s+\((\d+)\)", (result / "check_timing.rpt").read_text()))
    for name in ["no_clock", "unconstrained_internal_endpoints", "multiple_clock", "generated_clocks", "loops", "latch_loops"]:
        assert int(checks[name]) == int(metrics["constraints." + name]) == 0, name
    for stage in ["synthesized", "routed"]:
        for role in ["input", "output"]:
            assert int(metrics[f"{stage}.{role}_boundary_endpoints"]) > 0
    paths = {}
    for bus in ["scratch_req_control", "scratch_req_data", "scratch_req_valid", "scratch_rsp_data", "scratch_rsp_valid"]:
        paths[bus] = {}
        for kind in ["setup", "hold"]:
            count = int(metrics[f"routed.{bus}.{kind}_paths"])
            assert count > 0
            paths[bus][kind] = {"samples": count, "slack_ns": float(metrics[f"routed.{bus}.{kind}_slack"])}
    setup = float(metrics["setup_slack_ns"])
    hold = float(metrics["hold_slack_ns"])
    pulse = float(metrics["pulse_width_slack_ns"])
    for kind in ["setup", "hold"]:
        assert int(metrics[kind + "_path_samples"]) > 0
    assert int(metrics["pulse_width_total_endpoints"]) > 0
    # Vivado descriptions can contain literal newlines; preserve continuations.
    drc = []
    for line in (result / "drc_violations.tsv").read_text().splitlines()[1:]:
        fields = line.split("\t", 2)
        if len(fields) == 3:
            drc.append(dict(zip(["name", "severity", "description"], fields)))
        else:
            assert drc, "orphan DRC description continuation"
            drc[-1]["description"] += "\n" + line
    drc_report = (result / "drc.rpt").read_text()
    assert len(drc) == int(re.search(r"Checks found:\s*(\d+)", drc_report).group(1))
    serious = [v for v in drc if v["severity"].lower() in {"error", "critical warning"}]
    assert len(serious) == int(metrics["drc_serious"])
    qualified = setup >= 0 and hold >= 0 and pulse >= 0 and not serious and all(int(metrics[k + "_failing_endpoints"]) == 0 for k in ["setup", "hold", "pulse_width"])
    assert qualified == (metrics["status"] == "pass"), metrics
    failing = {}
    for kind in ["setup", "hold"]:
        samples = list(csv.DictReader((result / f"{kind}_failing_endpoints.tsv").read_text().splitlines(), delimiter="\t"))
        assert len(samples) == int(metrics[f"{kind}_failing_endpoints"]) == int(metrics[f"{kind}_failing_endpoint_samples"])
        assert len({r["endpoint"] for r in samples}) == len(samples)
        total = sum(float(r["slack_ns"]) for r in samples)
        # Per-path TSV slack is rounded to 1 ps, unlike the summary's TNS sum.
        assert abs(total - float(metrics[f"{kind}_total_negative_slack_ns"])) <= 0.0005 * (len(samples) + 1)
        groups = collections.defaultdict(list)
        for row in samples:
            start, end = row["startpoint"], row["endpoint"]
            assert float(row["slack_ns"]) <= 0
            if start.startswith("boundary_in_cfg_"):
                group = "paths from descriptor inputs"
            elif start.startswith("boundary_in_weight_data"):
                group = "paths from weight inputs"
            elif end.startswith("memory/adapter/"):
                group = "scratch adapter endpoints"
            elif start.startswith("memory/adapter/"):
                group = "scratch response to host boundary" if end.startswith("boundary_out_") else "scratch response to compute"
            elif end.startswith("compute/pack/"):
                group = "Q8 pack endpoints"
            elif "/u_dot/" in end:
                group = "projection dot endpoints"
            elif "/g_cell_row[" in end:
                group = "projection record-memory endpoints"
            elif end.startswith("compute/projection/"):
                group = "other projection endpoints"
            elif end.startswith("memory/arenas/"):
                group = "resident arena endpoints"
            elif end.startswith("compute/norm/"):
                group = "norm endpoints"
            elif end.startswith("compute/tiled_rotation.") or end.startswith("compute/scratch_rotation."):
                group = "FWHT endpoints"
            elif end.startswith("compute/"):
                group = "compute controller endpoints"
            elif end.startswith("boundary_out_"):
                group = "measurement boundary endpoints"
            else:
                group = "other endpoints"
            groups[group].append(row)
        failing[kind] = {
            "count": len(samples), "total_negative_slack_ns": float(metrics[f"{kind}_total_negative_slack_ns"]),
            "groups": {name: {"count": len(rows), "worst_ns": min(float(r["slack_ns"]) for r in rows),
                               "rounded_slack_sum_ns": round(sum(float(r["slack_ns"]) for r in rows), 6),
                               "worst_path": min(rows, key=lambda r: float(r["slack_ns"]))} for name, rows in groups.items()},
        }
    artifacts = {}
    for name in ["metrics.tsv", "routed.dcp", "resolved_constraints.xdc", "timing_summary.rpt", "setup_paths.rpt", "hold_paths.rpt", "pulse_width.rpt", "route_status.rpt", "drc.rpt", "methodology.rpt", "clocks.rpt", "clock_utilization.rpt", "check_timing.rpt", "exceptions_routed.rpt", "exception_coverage.rpt", "setup_failing_endpoints.tsv", "hold_failing_endpoints.tsv", "routed_global_buffers.tsv"]:
        path = result / name
        assert path.is_file() and path.stat().st_size > 0, path
        artifacts[name] = {"path": str(path), "sha256": digest(path)}
    methodology = (result / "methodology.rpt").read_text()
    methodology_rules = rule_summary(methodology)
    explanations = {
        "SYNTH-6": "Some memory output registers were not merged into RAM primitives; a real timing-quality warning retained in this measured result.",
        "TIMING-16": "Large setup violations are consistent with the failed timing qualification; these paths are reported, not waived.",
        "XDCH-2": "Intentional equal nominal I/O delays for the sampled OOC measurement boundary; only external pin/boundary-register paths are exempt.",
        "CLKC-3": "The real internal BUFGCE is deliberately fixed to the same device site for both variants.",
    }
    for row in methodology_rules:
        row["review"] = explanations.get(row["rule"], "unclassified: requires review")
    methodology_reviewed = all(row["rule"] in explanations and row["severity"] in {"Warning", "Advisory"} for row in methodology_rules)
    assert sum(row["count"] for row in methodology_rules) == int(re.search(r"Checks found:\s*(\d+)", methodology).group(1))
    methodology_critical_lines = [line.strip() for line in methodology.splitlines() if re.search(r"critical[ _]warning|\berror\b", line, re.I)]
    return {
        "variant": metrics["variant"], "timing_resource_gate": metrics["status"],
        "setup_slack_ns": setup, "hold_slack_ns": hold, "pulse_width_slack_ns": pulse,
        "resources": actual, "dsp_dot_cells": 512, "bufgce_cells": counts.get("BUFGCE", 0), "global_buffers": buffers,
        "clock_site": metrics["clock_site"], "period_ns": float(metrics["period_ns"]),
        "fully_routed": True, "check_timing": {k: int(v) for k, v in checks.items()},
        "scratch_paths": paths, "serious_drc_violations": serious,
        "methodology_requires_separate_review": not methodology_reviewed,
        "methodology_rules": methodology_rules, "drc_rules": rule_summary(drc_report),
        "methodology_critical_or_error_lines": methodology_critical_lines,
        "failing_endpoints": failing,
        "run_directory": str(run), "remote_directory": state["remote_dir"],
        "source_manifest": str(run / "resolved_sources.json"), "source_hashes": source_hashes,
        "artifacts": artifacts, "checkpoint_resume": resume,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-candidate", action="store_true",
                        help="Compare the previous baseline with tile plus projection cleanup; this is not an isolated variant comparison.")
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    rows = {row["variant"]: row for row in map(audit, args.runs)}
    assert len(rows) == len(args.runs)
    baseline = rows["baseline"]
    comparison = None
    if args.projection_candidate:
        assert rows.keys() == {"baseline", "tile"}
        candidate = rows["tile"]
        old, new = baseline["source_hashes"], candidate["source_hashes"]
        assert old.keys() == new.keys(), "candidate source set changed"
        changed = {name for name in old if old[name] != new[name]}
        projection = "fpga/experiments/bonsai2_compute/projection.v"
        assert changed == {projection, "driver/route.tcl"}, ("unexpected candidate changes", changed)
        # This old baseline predates only the explicit endpoint-count gates.
        # They strengthen reporting and do not alter implementation constraints.
        old_driver = (Path(baseline["run_directory"]) / "route.tcl").read_text().splitlines()
        new_driver = (Path(candidate["run_directory"]) / "route.tcl").read_text().splitlines()
        edits = list(difflib.ndiff(old_driver, new_driver))
        added = [line[2:] for line in edits if line.startswith("+ ")]
        removed = [line[2:] for line in edits if line.startswith("- ")]
        assert not removed and added == [
            '        if {[lindex $values 2] != 0} {lappend failures "failing setup endpoints=[lindex $values 2]"}',
            '        if {[lindex $values 6] != 0} {lappend failures "failing hold endpoints=[lindex $values 6]"}',
        ], "unexpected route driver difference"
        common_hashes = {name: old[name] for name in old if name not in changed}
        comparison = {
            "kind": "projection_cleanup_and_local_tile_candidate",
            "baseline": "baseline", "candidate": "tile",
            "isolated_causal_comparison": False,
            "changes": {name: {"baseline_sha256": old[name], "candidate_sha256": new[name]} for name in sorted(changed)},
            "variant_changes": {"fwht_tile": {"baseline": 0, "candidate": 1},
                                "fast_scratch": {"baseline": 0, "candidate": 0}},
            "driver_change": "Only explicit setup/hold failing-endpoint acceptance gates; clock constraints and implementation directives are identical.",
            "interpretation": "The candidate combines projection control-path cleanup with the local FWHT tile and retains the registered scratch adapter. Differences cannot be attributed to one change in isolation.",
        }
    else:
        assert {"baseline", "combined"} <= rows.keys()
        for row in rows.values():
            assert row["source_hashes"] == baseline["source_hashes"], "variant sources/drivers differ"
        common_hashes = baseline["source_hashes"]
    for row in rows.values():
        row.pop("source_hashes")
    result = {
        "schema_version": 2, "common_source_hashes": common_hashes, "measurement_checks": "pass",
        "timing_resource_gate": "pass" if all(r["timing_resource_gate"] == "pass" for r in rows.values()) else "fail",
        "methodology_review": "classified" if all(not r["methodology_requires_separate_review"] for r in rows.values()) else "pending", "part": "xck26-sfvc784-2LV-c", "vivado_version": "2025.2.1",
        "route_executed": True, "bitstream_generated": False, "board_executed": False,
        "rows": rows,
        "interpretation": [
            "This measures the isolated experimental compute/adapter/arena topology at its registered measurement boundary. Timing qualification is reported separately. It is not a production-shell or board result.",
            "External pins are exempt only to/from their sampled boundary registers; internal reset, clear, compute and memory paths remain timed.",
            "The actual internal BUFGCE is fixed to the recorded device site and its clock tree is routed. HD.CLK_SRC is not applied because that would model an additional external buffer. Vivado default system jitter and clock uncertainty are retained; no measured board input-jitter or PS/AXI/DDR interface model is included.",
            "Pass requires nonnegative routed setup, hold and pulse-width slack; no extra 100 ps margin is applied.",
            comparison["interpretation"] if comparison else "Baseline and combined use identical source snapshots, clock source and implementation directives; tile and fast scratch are the only variant switches.",
            "The projection engine and resident arenas are included, overlapping existing production resources. Do not add these totals wholesale to an existing production design.",
        ],
    }
    if comparison:
        result["schema_version"] = 3
        result["comparison"] = comparison
        result["candidate_timing_resource_gate"] = rows["tile"]["timing_resource_gate"]
        result["audit_tool"] = {"path": str(Path(__file__)), "sha256": digest(Path(__file__))}
        result["tile_candidate_resource_delta"] = {name: rows["tile"]["resources"][name] - baseline["resources"][name] for name in baseline["resources"]}
    else:
        result["combined_resource_delta"] = {name: rows["combined"]["resources"][name] - baseline["resources"][name] for name in baseline["resources"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    summary = {"audit": str(args.output), "timing_resource_gate": result["timing_resource_gate"], "rows": {name: {key: row[key] for key in ["timing_resource_gate", "setup_slack_ns", "hold_slack_ns", "pulse_width_slack_ns", "resources"]} for name, row in rows.items()}}
    if comparison:
        summary["candidate_timing_resource_gate"] = result["candidate_timing_resource_gate"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
