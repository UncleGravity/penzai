#!/usr/bin/env python3
"""Snapshot and verify the exact local source closure used by a simulation."""
import hashlib,json,re,sys
from pathlib import Path
mode,root,work,*names=sys.argv[1:]
root,work=Path(root).resolve(),Path(work).resolve()
manifest=work/'source-manifest.json'
if mode=='begin':
    include_dirs=[root/'fpga/rtl'/x for x in ['lib','vector','attention']]+[root/'fpga/experiments/bonsai2_compute',root/'fpga/verify/formal/attention/flash_kernel']
    pending=[Path(x) if Path(x).is_absolute() else root/x for x in names]+[Path(__file__).resolve()]
    hashes={}
    while pending:
        source=pending.pop().resolve();name=str(source.relative_to(root))
        if name in hashes:continue
        data=source.read_bytes();hashes[name]=hashlib.sha256(data).hexdigest()
        target=work/'frozen_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        for include in re.findall(r'^\s*(?:`include|#include)\s+"([^"]+)"',data.decode(),re.M):
            for directory in [source.parent,*include_dirs]:
                candidate=directory/include
                if candidate.is_file():pending.append(candidate);break
            else:
                if not include.startswith('Vbonsai2_') and include!='verilated.h':raise RuntimeError('Unresolved local include '+include)
    manifest.write_text(json.dumps(dict(sorted(hashes.items())),indent=2)+'\n')
elif mode=='end':
    for name,expected in json.loads(manifest.read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,'Changed during run: '+name
else:raise ValueError(mode)
