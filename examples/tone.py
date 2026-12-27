# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["onnx==1.23.2", "numpy==2.4.6"]
# ///
"""Build a tiny, deterministic WAV classifier in the same format as the speech models."""
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper, save

out = Path(sys.argv[1] if len(sys.argv) > 1 else "build/tone")
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise SystemExit(f"{out} is not empty. Choose a fresh directory to avoid overwriting a model.")
nodes, constants = [], []
port = h.make_tensor_value_info


def op(kind, dst, *src, **attrs):
    nodes.append(h.make_node(kind, list(src), [dst], **attrs))
    return dst


def const(name, value, dtype=np.float32):
    constants.append(numpy_helper.from_array(np.array(value, dtype=dtype), name))
    return name


def export(name, inputs, outputs):
    graph = h.make_graph(nodes, name, inputs, outputs, constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    checker.check_model(model)
    save(model, out / name)
    nodes.clear()
    constants.clear()


# The average first difference exceeds average amplitude for a high-frequency tone.
op("Unsqueeze", "wave", "audio", const("channel", [1], np.int64))
op("Conv", "bands", "wave", const("filter", [[[1, 0]], [[1, -1]]]))
op("Abs", "abs", "bands")
op("GlobalAveragePool", "mel/features", "abs")
op("Constant", "mel/features_lens", value=numpy_helper.from_array(np.array([1], np.int64)))
export("frontend.onnx", [port("audio", T.FLOAT, [1, "samples"])],
       [port("mel/features", T.FLOAT, [1, 2, 1]), port("mel/features_lens", T.INT64, [1])])

weights = [np.tile(np.array([[1, -1], [-1, 1]], np.int8), (8, 1)), np.eye(16, dtype=np.int8)]
np.savez(out / "native-ffns.npz", layer_names=["bands", "readout"],
         **{"bands.codes_int8": weights[0], "readout.codes_int8": weights[1]})
for split in (False, True):
    inputs = [port("mel", T.FLOAT, [1, 1, 2]), port("lengths", T.INT64, [1])]
    taps = []
    x = "mel"
    axis = const("last", [-1], np.int64)
    for i, w in enumerate(weights):
        def emit(kind, *args, **kw):
            return op(kind, f"{kind}_{i}_{len(nodes)}", *args, **kw)

        peak = emit("ReduceMax", emit("Abs", x), axis, keepdims=1)
        scale = emit("Div", peak, const(f"max{i}", 127))
        rounded = emit("Cast", emit("Cast", scale, to=T.FLOAT16), to=T.FLOAT)
        sx = emit("Clip", rounded, const(f"floor{i}", 2**-24))
        ratio = emit("Round", emit("Div", x, sx))
        q = emit("Clip", ratio, const(f"lo{i}", -127), f"max{i}")
        a = op("Cast", f"a8_{i}", q, to=T.INT8)
        if split:
            raw = f"raw{i}"
            inputs.append(port(raw, T.INT32, [1, 1, 16]))
            taps.append(port(a, T.INT8, [1, 1, w.shape[1]]))
            dot = emit("Cast", raw, to=T.FLOAT)
        else:
            dot = emit("MatMul", emit("Cast", a, to=T.FLOAT), const(f"w{i}", w.T))
        x = emit("Relu", emit("Mul", dot, sx))
    op("Flatten", "embedding", x, axis=1)
    op("MatMul", "logits", "embedding", const("head", 12 * np.eye(16, 2)))
    op("Softmax", "probs", "logits", axis=-1)
    op("ReduceMax", "gate_probability", "probs", axis, keepdims=0)
    op("ArgMax", "choice", "probs", axis=1, keepdims=0)
    op("Greater", "accept", "gate_probability", const("threshold", 0.6))
    op("Where", "action", "accept", "choice", const("reject", 2, np.int64))
    export("host.onnx" if split else "full.onnx", inputs, [
        port("logits", T.FLOAT, [1, 2]), port("probs", T.FLOAT, [1, 2]),
        port("embedding", T.FLOAT, [1, 16]), port("gate_probability", T.FLOAT, [1]),
        port("action", T.INT64, [1])] + taps)

files = ["frontend.onnx", "full.onnx", "host.onnx", "native-ffns.npz"]
metadata = {"model_metadata": {"architecture": "tone", "native_ffns": 2}, "intents": ["low", "high"],
            "policy": {"kind": "gate", "gate_threshold": 0.6},
            "artifacts": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files}}
(out / "package.json").write_text(json.dumps(metadata, indent=2) + "\n")
with (out / "clips.csv").open("w") as table:
    print("id,wav,label", file=table)
    for label, hz in (("low", 440), ("high", 5000), ("unrelated", 0)):
        with wave.open(str(out / f"{label}.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes((16000 * np.sin(2*np.pi*hz*np.arange(1600)/16000)).astype("<i2").tobytes())
        print(f"{label},{label}.wav,{label}", file=table)
print(out)
