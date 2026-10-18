#!/usr/bin/env python3
"""Freeze the local C++ source/include closure used by numerical recipe tests."""
import hashlib
import json
from pathlib import Path
import re
import sys

phase, root_arg, work_arg, *inputs = sys.argv[1:]
root, work = Path(root_arg).resolve(), Path(work_arg).resolve()
manifest_path = work / "extra-source-manifest.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if phase == "begin":
    manifest, pending = {}, [Path(name).resolve() for name in inputs]
    while pending:
        source = pending.pop()
        name = str(source.relative_to(root))
        if name in manifest:
            continue
        data = source.read_bytes()
        manifest[name] = hashlib.sha256(data).hexdigest()
        target = work / "frozen_sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        for include in re.findall(r'^#include\s+"([^"]+)"', data.decode(), re.M):
            for directory in (source.parent, root / "host/llama"):
                dependency = (directory / include).resolve()
                if dependency.is_file():
                    pending.append(dependency)
                    break
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
elif phase == "check":
    for name, expected in json.loads(manifest_path.read_text()).items():
        assert digest(root / name) == expected, "Recipe source changed during compilation: " + name
else:
    raise ValueError("phase must be begin or check")
