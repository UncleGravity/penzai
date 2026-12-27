"""Execute a speech export. The split graph defines quantization and every host operation."""
import csv
import hashlib
import json
from contextlib import nullcontext
from math import gcd
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import onnxruntime as ort
import soundfile as sf

from .device import Device, backends


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audio(path):
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        data = f.read(3 * rate + 32 * max(1, (rate + 15999) // 16000),
                      dtype="float32", always_2d=True).mean(axis=1)
    if rate != 16000 and data.size:
        from scipy.signal import resample_poly
        g = gcd(rate, 16000)
        data = resample_poly(data, 16000 // g, rate // g)
    x = np.ascontiguousarray(data[None, :48000], dtype=np.float32)
    if x.size < 320 or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected at least 20 ms of finite audio")
    return x


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Model:
    def __init__(self, path, backend):
        self.path = path.resolve()
        self.backend = backend
        manifest = self.path / "package.json"
        self.digest = sha(manifest)
        meta = json.loads(manifest.read_text())
        self.labels = meta["intents"]
        if (not isinstance(self.labels, list) or not self.labels
                or any(not isinstance(label, str) or not label.strip() for label in self.labels)
                or len(set(self.labels)) != len(self.labels) or "unrelated" in self.labels):
            raise ValueError("Expected unique intent labels distinct from unrelated")
        self.gated = meta["policy"]["kind"] == "gate"
        self.arch = meta.get("model_metadata", {}).get("architecture", path.name)
        self.count = meta.get("model_metadata", {}).get("native_ffns", 0)
        self.layers = {}
        self.split = backend != "cpu"
        if self.split and not self.count:
            raise ValueError(f"{path.name} has no Shohin projections. Use --backend cpu")
        required = ["frontend.onnx", "full.onnx"]
        if self.split:
            required += ["native-ffns.npz", "host.onnx"]
        for name in required:
            if sha(self.path / name) != meta["artifacts"][name]:
                raise ValueError(f"Checksum mismatch for {name}")
        self.frontend = session(self.path / "frontend.onnx")
        self.graph = session(self.path / ("host.onnx" if self.split else "full.onnx"))
        if self.split:
            with np.load(self.path / "native-ffns.npz", allow_pickle=False) as data:
                for name in data["layer_names"].tolist():
                    w = data[f"{name}.codes_int8"]
                    if w.ndim != 2 or w.dtype != np.int8 or not w.size or w.min() < -1 or w.max() > 1:
                        raise ValueError(f"{name}: expected a ternary matrix")
                    self.layers[name] = w
            raw = [f"raw{i}" for i in range(self.count)]
            if len(self.layers) != self.count or [p.name for p in self.graph.get_inputs()] != ["mel", "lengths", *raw]:
                raise ValueError("Split graph and weight manifest disagree")
        self.until_tap = ort.RunOptions()
        self.until_tap.only_execute_path_to_fetches = True
        self.outputs = [p.name for p in self.graph.get_outputs() if not p.name.startswith("a8_")]
        taps = [f"a8_{i}" for i in range(len(self.layers))]
        if ([p.name for p in self.graph.get_outputs()] != self.outputs + taps
                or not {"probs", "gate_probability", "action"} <= set(self.outputs)):
            raise ValueError("Unsupported graph output ports")

    def features(self, wave):
        mel, lengths = self.frontend.run(["mel/features", "mel/features_lens"], {"audio": wave})
        feeds = {"mel": np.ascontiguousarray(mel.transpose(0, 2, 1)), "lengths": lengths}
        for i, w in enumerate(self.layers.values()):
            feeds[f"raw{i}"] = np.zeros((1, 1, len(w)), np.int32)
        return feeds

    def inspect(self, path, layers):
        rows = None
        if path and self.layers:
            rows = self.graph.run(["a8_0"], self.features(audio(path)))[0].shape[1]
        info = dict(model=self.path.name, architecture=self.arch, intents=self.labels, backend=self.backend,
                    native_projections=self.count, selected_projections=len(self.layers),
                    input="16 kHz mono, first 3 s", package_sha256=self.digest)
        if self.layers:
            notes = [dict(name=name, n=n, k=k, padded_k=k + (-k % 64))
                     for name, (n, k) in ((s, w.shape) for s, w in self.layers.items())]
            info["activation"] = "INT8 per row, FP16 scale, ties to even"
            info["weights"] = "ternary Q2"
            if layers:
                info["layers"] = notes
            if rows is not None:
                info["frames"] = rows
                info["padded_products"] = rows * sum(a["n"] * (a["padded_k"] - a["k"]) for a in notes)
                info["products"] = rows * sum(w.size for w in self.layers.values())
                # The schedule is data independent. Sample each shape once with
                # the actual CPU tiler rather than duplicating its packing rules.
                if "cpu-ref" in backends():
                    cache = {}
                    with Device("cpu-ref") as dev:
                        for w, note in zip(self.layers.values(), notes, strict=True):
                            if w.shape not in cache:
                                x = np.zeros((1, rows, w.shape[1]), dtype=np.int8)
                                cache[w.shape] = dev.project(x, w)[1]
                            stats = cache[w.shape]
                            note.update(tiles=stats["tiles"], wire_bytes=stats["sent"]+stats["received"])
                    info["estimated_tiles"] = sum(a["tiles"] for a in notes)
                    info["estimated_wire_bytes"] = sum(a["wire_bytes"] for a in notes)
        return info

    def predict(self, wave, device, capture=False):
        start = perf_counter()
        feeds = self.features(wave)
        frontend = perf_counter()
        calls, tensors = [], {}
        # Each raw result becomes an input to all subsequent operations. The ONNX
        # export provides taps, so no activation is taken from the reference model.
        for i, (name, w) in enumerate(self.layers.items()):
            x, = self.graph.run([f"a8_{i}"], feeds, self.until_tap)
            before = perf_counter()
            y, stats, tx, rx = device.project(x, w)
            elapsed = (perf_counter() - before) * 1000
            calls.append(dict(name=name, m=x.shape[1], n=w.shape[0], k=w.shape[1], wall_ms=elapsed, **stats))
            feeds[f"raw{i}"] = y
            if capture:
                tensors.update({f"x{i}": x, f"y{i}": y, f"tx{i}": np.frombuffer(tx, np.uint8),
                                f"rx{i}": np.frombuffer(rx, np.uint8)})
        outputs = dict(zip(self.outputs, self.graph.run(self.outputs, feeds), strict=True))
        end = perf_counter()
        probs = outputs["probs"]
        if probs.shape != (1, len(self.labels)) or not all(np.isfinite(v).all() for v in outputs.values()):
            raise ValueError("Invalid classifier outputs")
        top, action = int(probs[0].argmax()), outputs["action"].item()
        if action not in (top, len(self.labels)):
            raise ValueError(f"Unexpected action index {action}")
        decision = dict(action=self.labels[top] if action == top else None, top_intent=self.labels[top],
                        confidence=float(probs[0, top]),
                        gate_probability=float(outputs["gate_probability"].item()) if self.gated else None)
        if capture:
            tensors.update(waveform=wave, **outputs)
        timings = dict(wall_ms=(end-start)*1000, frontend_ms=(frontend-start)*1000,
                       host_graph_ms=(end-frontend)*1000 - sum(c["wall_ms"] for c in calls),
                       host_tensor_bytes=sum(t.nbytes for name, t in feeds.items() if name.startswith("raw")))
        return decision, timings, calls, tensors


def engine(backend, capture=False):
    return nullcontext(None) if backend == "cpu" else Device(backend, capture=capture)


def run(args):
    model = Model(args.model, args.backend)
    wave = audio(args.input)
    if args.capture and (args.repeat != 1 or args.warmup or args.profile):
        raise ValueError("Use a separate single run for --capture, without --warmup or --profile")
    if args.capture and args.capture.exists():
        raise ValueError(f"Capture already exists: {args.capture}")
    runs = []
    with engine(args.backend, bool(args.capture)) as dev:
        for _ in range(args.warmup):
            model.predict(wave, dev)
        for _ in range(args.repeat):
            decision, times, calls, tensors = model.predict(wave, dev, bool(args.capture))
            if runs and decision != runs[0][0]:
                raise ValueError("Decision changed between repeats")
            runs.append((decision, times, calls))
    result = dict(model=model.path.name, backend=args.backend, **decision)
    if args.capture:
        meta = dict(schema="penzai.run.v1", model=str(model.path), model_sha256=model.digest,
                    input=str(args.input.resolve()), input_sha256=sha(args.input), backend=args.backend,
                    runtime={"onnxruntime": ort.__version__, "numpy": np.__version__},
                    projections=calls, result=decision)
        args.capture.mkdir(parents=True, mode=0o700)
        np.savez(args.capture / "tensors.npz", **tensors)
        (args.capture / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        return dict(result, capture=str(args.capture))
    # The profile belongs to one actual iteration, closest to the median.
    wall = median(t["wall_ms"] for _, t, _ in runs)
    _, times, calls = min(runs, key=lambda r: abs(r[1]["wall_ms"] - wall))
    result.update(median_ms=wall, repeat=args.repeat)
    if calls:
        result.update(projections=len(calls), tiles=sum(c["tiles"] for c in calls),
                      sent=sum(c["sent"] for c in calls), received=sum(c["received"] for c in calls))
        if args.backend == "asic-sim":
            cycles = sum(c["cycles"] for c in calls)
            result.update(rtl_cycles=cycles, device_ms_at_25mhz=cycles/25000)
    if args.profile:
        result["profile"] = dict(**times, projections=calls)
    return result


def evaluate(args):
    models = [Model(path, args.backend) for path in args.models]
    if any(model.labels != models[0].labels for model in models):
        raise ValueError("Models must have identical intent labels and order")
    if args.output and args.output.exists():
        raise ValueError(f"Report already exists: {args.output}")
    with args.dataset.open(newline="") as stream:
        rows = list(csv.DictReader(stream))[:args.limit]
    if (not rows or any(not (row.get("id") or "").strip() for row in rows)
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("Expected a nonempty manifest with unique ids")
    counts = [dict(correct=0, wrong=0, rejected=0, false_triggers=0) for _ in models]
    results = []
    with engine(args.backend) as dev:
        for row in rows:
            path = args.dataset.parent / row["wav"]
            label = row["label"]
            if label not in [*models[0].labels, "unrelated"]:
                raise ValueError(f"Unknown label {label!r}")
            if row.get("sha256") and sha(path) != row["sha256"]:
                raise ValueError(f"Clip checksum mismatch: {row['id']}")
            wave = audio(path)
            decisions = []
            for model, score in zip(models, counts, strict=True):
                decision = model.predict(wave, dev)[0]
                action = decision["action"]
                if label == "unrelated":
                    score["false_triggers"] += int(action is not None)
                elif action is None:
                    score["rejected"] += 1
                else:
                    score["correct" if action == label else "wrong"] += 1
                decisions.append(decision)
            results.append(dict(id=row["id"], label=label, decisions=decisions))
    unrelated = sum(r["label"] == "unrelated" for r in rows)
    summary = [dict(model=str(m.path), package_sha256=m.digest, known=len(rows)-unrelated, unrelated=unrelated,
                    **s) for m, s in zip(models, counts, strict=True)]
    report = dict(backend=args.backend, summary=summary, clips=results)
    if args.output:
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    return report
