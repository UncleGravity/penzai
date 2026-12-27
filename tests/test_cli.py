"""Exercise the public commands from a directory outside the source tree."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def command(*args, ok=True, env=None):
    proc = subprocess.run([*args, "--json"], capture_output=True, text=True, env=env, timeout=120)
    if ok:
        if proc.returncode:
            raise AssertionError(proc.stderr)
        return json.loads(proc.stdout)
    if proc.returncode == 0 or "Traceback" in proc.stderr:
        raise AssertionError(proc.stdout + proc.stderr)
    return proc.stderr


class Cli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.model = cls.folder / "tone model"
        cls.cli = ROOT / "penzai"
        subprocess.run(["uv", "run", ROOT/"examples/tone.py", cls.model], check=True)
        cls.wav = cls.model / "high.wav"

    def test_mapping_and_rejection(self):
        plan = command(self.cli, "inspect", self.model, "--layers", "--input", self.wav)
        self.assertEqual(plan["frames"], 1)
        global_json = subprocess.check_output([self.cli, "--json", "run", self.model, self.wav], cwd=self.folder)
        self.assertEqual(json.loads(global_json)["action"], "high")
        self.assertEqual(len(plan["layers"]), 2)
        result = command(self.cli, "run", self.model, self.wav, "--backend", "cpu-ref",
                         "--profile", "--repeat", "2", "--warmup", "1")
        self.assertEqual(result["tiles"], plan["estimated_tiles"])
        self.assertEqual(result["sent"] + result["received"], plan["estimated_wire_bytes"])
        self.assertNotIn("rtl_cycles", result)
        report = self.folder/"results.json"
        results = command(self.cli, "eval", self.model, "--dataset", self.model/"clips.csv", "--output", report)
        self.assertEqual(results, json.loads(report.read_text()))
        self.assertEqual(results["summary"][0]["correct"], 2)
        self.assertEqual(results["summary"][0]["false_triggers"], 0)
        command(self.cli, "run", self.model, self.wav, "--repeat", "0", ok=False)

    def test_invalid_labels_and_clip_ids(self):
        invalid = self.folder / "invalid"
        invalid.mkdir()
        manifest = json.loads((self.model / "package.json").read_text())
        for labels in ("low", ["low", " "], ["low", None]):
            (invalid / "package.json").write_text(json.dumps(dict(manifest, intents=labels)))
            self.assertIn("intent labels", command(self.cli, "inspect", invalid, ok=False))
        clips = self.folder / "blank-id.csv"
        clips.write_text("id,wav,label\n ,high.wav,high\n")
        self.assertIn("unique ids", command(self.cli, "eval", self.model, "--dataset", clips, ok=False))

    def test_captures(self):
        plans = ["cpu", "cpu-ref"]
        if "asic-sim" in command(self.cli, "info")["backend_support"]:
            plans.append("asic-sim")
        baseline = {}
        for backend in plans:
            path = self.folder/backend
            result = command(self.cli, "run", self.model, self.wav, "--backend", backend, "--capture", path)
            self.assertEqual(result["action"], "high")
            self.assertNotIn("median_ms", result)
            with np.load(path/"tensors.npz") as record:
                for name, value in baseline.items():
                    np.testing.assert_array_equal(value, record[name], strict=True)
                baseline = dict(record)
            self.assertIn("already exists", command(self.cli, "run", self.model, self.wav, "--capture", path, ok=False))
        if "ACCORD" in os.environ:
            check = os.environ["ACCORD"]
            for backend in plans:
                self.assertEqual(command(check, "check", self.folder/backend)["status"], "passed")
            command(check, "diff", self.folder/"cpu-ref", path)
            baseline["tx0"][24] ^= 1
            np.savez(path/"tensors.npz", **baseline)
            command(check, "check", path, ok=False)
            command(check, "diff", self.folder/"cpu", path)  # common outputs still agree

    def test_remote_args(self):
        # No network. Test POSIX-shell quoting, remote file names and recursion guard.
        fake = self.folder / "ssh"
        fake.write_text('#!/bin/sh\nfor last do :; done\nprintf "%s" "$last"\n')
        fake.chmod(0o755)
        env = dict(os.environ, PATH=str(self.folder)+os.pathsep+os.environ["PATH"])
        name = "my clip's $(false).wav"
        args = [self.cli, "run", self.model, name, "--backend", "asic"]
        for opt in (["--board", "board"], ["--board=board"]):
            result = subprocess.check_output([*args, *opt], env=env, text=True)
            remote = shlex.split(result)
            self.assertEqual(remote[:3], ["env", "-u", "BOARD"])
            self.assertEqual(remote[4:], [str(arg) for arg in args[1:]])
        command(*args, "--bo=board", env=env, ok=False)
        command(*args, "--board=-v", env=env, ok=False)
