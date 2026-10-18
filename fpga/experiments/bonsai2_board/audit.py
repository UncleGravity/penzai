#!/usr/bin/env python3
"""Validate collected evidence from an isolated Bonsai2 KR260 board build."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def summary(path):
    armed = False
    for line in path.read_text().splitlines():
        if re.search(r'WNS\(ns\).*WHS\(ns\).*WPWS\(ns\)', line):
            armed = True
        elif armed and re.match(r'^\s*-?\d+\.\d+', line):
            values = re.findall(r'-?\d+(?:\.\d+)?', line)
            need(len(values) == 12, 'Unexpected timing summary width')
            return list(map(float, values))
    raise ValueError('Missing timing summary')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    result = run / 'result'
    manifest = json.loads((run / 'resolved_sources.json').read_text())
    for item in manifest:
        need(sha(run / item['path']) == item['sha256'], 'Changed frozen source: ' + item['path'])
    request = json.loads((run / 'request.json').read_text())
    need(request['source_sha256'] == sha(run / 'resolved_sources.json'), 'Request source hash mismatch')
    metrics = {r['key']: r['value'] for r in rows(result / 'metrics.tsv')}
    need(metrics['part'] == request['part'] == 'xck26-sfvc784-2LV-c', 'Part mismatch')
    need(int(metrics['requested_mhz']) == request['requested_mhz'], 'Frequency mismatch')
    need(abs(float(metrics['fabric_period_ns']) - 1000 / request['requested_mhz']) <= .002,
         'Generated fabric clock differs from requested frequency')
    need(metrics['extra_signoff_margin_ns'] == '0', 'Unexpected signoff margin')
    need(metrics['routed_fully'] == '1', 'Incomplete route')
    need(metrics['routed.blackboxes'] == '0', 'Unresolved blackbox')
    need(metrics['routed.projection_dsps'] == '512', 'Projection DSP mapping mismatch')
    primitives = {r['primitive']: int(r['count']) for r in rows(result / 'routed_primitives.tsv')}
    resource_counts = {
        'dsp': primitives.get('DSP48E2', 0),
        'bram': primitives.get('RAMB36E2', 0) + primitives.get('RAMB18E2', 0) / 2,
        'uram': primitives.get('URAM288', 0),
        'ff': sum(n for p, n in primitives.items() if p in ('FDRE', 'FDSE', 'FDCE', 'FDPE')),
    }
    for key, value in resource_counts.items():
        need(float(metrics['routed.' + key]) == value, 'Primitive/report count mismatch: ' + key)
    need(resource_counts['uram'] == 8, 'Resident arena URAM allocation changed')
    utilization = (result / 'utilization_routed.rpt').read_text()
    labels = {'lut': r'CLB LUTs\*?', 'ff': 'Register as Flip Flop', 'dsp': 'DSPs',
              'bram': 'Block RAM Tile', 'uram': 'URAM'}
    for key, label in labels.items():
        match = re.search(r'\|\s*' + label + r'\s*\|\s*([0-9.]+)\s*\|', utilization)
        need(match is not None and float(match[1]) == float(metrics['routed.' + key]),
             'Utilization/metrics mismatch: ' + key)
    checks = (result / 'check_timing.rpt').read_text()
    for key in ('no_clock', 'unconstrained_internal_endpoints', 'multiple_clock',
                'generated_clocks', 'loops', 'latch_loops'):
        match = re.search(r'checking\s+' + key + r'\s+\((\d+)\)', checks)
        need(match is not None and int(match[1]) == int(metrics['checks.' + key]) == 0,
             'Invalid timing coverage: ' + key)
    timing = summary(result / 'timing_summary.rpt')
    for index, key in [(1, 'setup_total_negative_slack_ns'), (2, 'setup_failing_endpoints'),
                       (3, 'setup_total_endpoints'), (5, 'hold_total_negative_slack_ns'),
                       (6, 'hold_failing_endpoints'), (7, 'hold_total_endpoints'),
                       (8, 'pulse_width_slack_ns'), (10, 'pulse_width_failing_endpoints'),
                       (11, 'pulse_width_total_endpoints')]:
        need(timing[index] == float(metrics[key]), 'Raw timing/metrics mismatch: ' + key)
    need(timing[3] > 0 and timing[7] > 0 and timing[11] > 0, 'Empty timing coverage')
    for index, key in [(0, 'setup_slack_ns'), (4, 'hold_slack_ns')]:
        need(abs(timing[index] - float(metrics[key])) <= .0011, 'Worst-path summary mismatch: ' + key)
    warning_classes = {}
    for kind in ('drc', 'methodology'):
        records = rows(result / (kind + '_violations.tsv'))
        classes = Counter((r['name'].split('#')[0], r['severity']) for r in records)
        warning_classes[kind] = [{'rule': k[0], 'severity': k[1], 'count': v}
                                 for k, v in sorted(classes.items())]
        critical = sum(v for (rule, severity), v in classes.items()
                       if severity == 'Error' or (severity == 'Critical Warning' and
                          not (kind == 'methodology' and rule in ('TIMING-2', 'TIMING-4'))))
        need(critical == int(metrics[kind + '_unexpected_critical']), 'Critical warning gate mismatch')
    passed = (float(metrics['setup_slack_ns']) >= 0 and float(metrics['hold_slack_ns']) >= 0
              and timing[2] == timing[6] == timing[10] == 0 and timing[8] >= 0
              and metrics['setup_failed_paths'] == metrics['hold_failed_paths'] == '0'
              and metrics['drc_unexpected_critical'] == metrics['methodology_unexpected_critical'] == '0')
    need((metrics['status'] == 'PASS') == passed, 'Signoff gate disagrees with raw reports')
    artifacts = {}
    for path in sorted(result.iterdir()):
        if path.is_file():
            artifacts[str(path.relative_to(run))] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    for name in ('driver.log', 'driver_status.tsv', 'request.json', 'resolved_sources.json', 'remote_sources.log'):
        path = run / name
        artifacts[name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    verdict = {'evidence_validation': 'PASS', 'board_timing_resource_gate': 'PASS' if passed else 'FAIL',
               'run': str(run), 'part': metrics['part'], 'vivado_version': metrics['vivado_version'],
               'fabric_mhz': request['requested_mhz'], 'fabric_period_ns': float(metrics['fabric_period_ns']),
               'setup_ns': float(metrics['setup_slack_ns']), 'hold_ns': float(metrics['hold_slack_ns']),
               'setup_failing_endpoints': int(metrics['setup_failing_endpoints']),
               'hold_failing_endpoints': int(metrics['hold_failing_endpoints']),
               'pulse_width_ns': float(metrics['pulse_width_slack_ns']),
               'extra_margin_ns': 0, 'resources': {k: float(metrics['routed.' + k]) for k in labels},
               'primitive_crosschecks': resource_counts, 'warning_classes': warning_classes,
               'bitstream_generated': metrics['bitstream_generated'] == '1',
               'methodology_warning_review_required': bool(warning_classes['methodology']),
               'scope': 'Complete opt-in KR260 shell, canonical command engine, shared arenas and PS memory fabrics',
               'limits': ['This build does not establish numerical model quality or board runtime behavior.',
                          'All warning classes remain available for independent review; vendor methodology exceptions are not timing-path waivers.'],
               'artifacts': artifacts, 'audit_script_sha256': sha(Path(__file__))}
    output = args.output or run / 'audit.json'
    output.write_text(json.dumps(verdict, indent=2) + '\n')
    print(json.dumps({k: verdict[k] for k in ('evidence_validation', 'board_timing_resource_gate',
                                            'setup_ns', 'hold_ns', 'resources')}))
    print(str(output), sha(output))


if __name__ == '__main__':
    main()
