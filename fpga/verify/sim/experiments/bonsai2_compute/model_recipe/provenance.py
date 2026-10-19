#!/usr/bin/env python3
"""Bind the full-model simulation's extra C++ and Prism closure before replay."""
import hashlib, json, os, re, shlex, shutil, subprocess, sys
from pathlib import Path

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def reference(p):
    p = Path(p).absolute()
    return {'path': str(p), 'resolved': str(p.resolve()), 'sha256': digest(p)}

def unchanged(item):
    p = Path(item['path'])
    assert str(p.resolve()) == item['resolved'] and digest(p) == item['sha256'], 'Changed input: '+str(p)

def environment():
    bad = {k:v for k,v in os.environ.items() if k.startswith('DYLD_') or k in ('GGML_BACKEND_PATH','LD_PRELOAD','LD_LIBRARY_PATH')}
    assert not bad, 'Runtime library/backend overrides are not permitted'

mode, repo, work = sys.argv[1:4]
repo, work = Path(repo).resolve(), Path(work).resolve()
here = repo/'fpga/verify/sim/experiments/bonsai2_compute/model_recipe'
manifest = work/'model-source-manifest.json'
environment()
if mode == 'prepare':
    assert not manifest.exists() and not (work/'model-build.json').exists(), 'Use a fresh work directory'
    model, source, install, request, compiler = sys.argv[4:]
    model, source, install = Path(model).resolve(), Path(source).resolve(), Path(install).resolve()
    compiler = shutil.which(compiler)
    assert compiler, 'Compiler not found on PATH'
    assert sys.platform == 'darwin', 'Opt-in qualification closure currently requires the pinned macOS Prism build' 
    provenance = Path(os.environ.get('BONSAI2_PRISM_PROVENANCE', str(source.parent/'final-manifest.json'))).resolve()
    pin = json.loads(provenance.read_text())
    assert pin['passed'] and re.fullmatch('[0-9a-f]{40}', pin['source_revision']), 'Missing pinned Prism provenance'
    for name, expected in pin['patched_source_sha256'].items():
        assert digest(source/name) == expected, 'Prism patch mismatch: '+name
    for name, expected in pin['files_sha256'].items():
        if name.startswith(('nix/','patches/')):
            assert digest(repo/name) == expected, 'Prism pin/patch changed: '+name
    seeds = [here/'run.sh', here/'provenance.py', here/'tb.cpp', here.parent/'system/run.sh']
    seeds += [repo/name for name in ('host/engine/experimental/bonsai2_recipe.cpp', 'host/llama/bonsai2_model.cpp', 'host/llama/bonsai2_graph.cpp', 'host/llama/graph_capture.cpp')]
    include = [repo/'host/llama', source/'include', source/'ggml/include']
    files = {}
    def capture(p, follow=True):
        p = p.resolve()
        if str(p) in files: return
        files[str(p)] = reference(p)
        if not follow or p.suffix not in ('.h','.hpp','.cpp','.c'): return
        for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', p.read_text(), re.M):
            candidates = [p.parent/name]+[folder/name for folder in include]
            child = next((c for c in candidates if c.is_file()), None)
            if child is None:
                assert name in ('Vbonsai2_system.h','verilated.h'), 'Unresolved fixture include: '+name
            else: capture(child)
    for p in seeds: capture(p)
    # Preserve all public headers as well as the patched-source provenance;
    # compiler dependency files below independently enforce actual coverage.
    for folder in include[1:]:
        for p in folder.rglob('*.h'): capture(p)
    for name in pin['patched_source_sha256']: capture(source/name, follow=False)
    for name in pin['files_sha256']:
        if name.startswith(('nix/','patches/')): capture(repo/name)
    # This optional target currently links the four direct CPU libraries.
    # Check Mach-O dependencies, including transitive loads, instead of
    # assuming --help exercises every backend load path.
    libraries = {}
    pending = [install/'lib'/('lib'+n+'.dylib') for n in ('llama','ggml','ggml-base','ggml-cpu')]
    while pending:
        p = pending.pop(); item = reference(p)
        if str(p) in libraries: continue
        listing = subprocess.check_output(['/usr/bin/otool','-L',str(p)], text=True)
        item['load_commands'] = listing; libraries[str(p)] = item
        for dependency in [line.strip().split(' (')[0] for line in listing.splitlines()[1:]]:
            if dependency.startswith(('/usr/lib/','/System/Library/')): continue
            if dependency.startswith('@rpath/'): dep = install/'lib'/dependency.removeprefix('@rpath/')
            elif dependency.startswith('@loader_path/'): dep = p.parent/dependency.removeprefix('@loader_path/')
            else: dep = Path(dependency)
            assert dep.is_file(), 'Unresolved Prism dylib: '+dependency
            if str(dep) not in libraries: pending.append(dep)
    frozen = {}
    for p, item in files.items():
        path = Path(p)
        try: name = 'repo/'+str(path.relative_to(repo)) if not path.is_relative_to(source) else 'prism/'+str(path.relative_to(source))
        except ValueError: raise AssertionError('Unexpected external source: '+p)
        target = work/'frozen_model_sources'/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(path.read_bytes())
        assert digest(target) == item['sha256']; frozen[p] = dict(item, snapshot=str(target))
    result = {'schema':'penzai.bonsai2.model-replay-inputs','version':1,'sources':frozen,'libraries':libraries,
              'prism_provenance':reference(provenance),'source_revision':pin['source_revision'],'model':reference(model),
              'compiler':reference(compiler),'compiler_version':subprocess.check_output([compiler,'--version'],text=True),
              'request':request,'prism_source':str(source),'prism_install':str(install),'runtime_overrides':{}}
    manifest.write_text(json.dumps(result,indent=2)+'\n')
elif mode == 'seal':
    record = json.loads(manifest.read_text())
    for group in ('sources','libraries'):
        for item in record[group].values(): unchanged(item)
    for key in ('model','compiler','prism_provenance'): unchanged(record[key])
    for item in record['sources'].values(): assert digest(item['snapshot']) == item['sha256'], 'Frozen source changed'
    rtl_manifest = work/'build/source-manifest.json'
    rtl_sources = json.loads(rtl_manifest.read_text())
    for name, expected in rtl_sources.items(): assert digest(repo/name) == expected, 'RTL/fixture changed: '+name
    dependencies = set()
    for depfile in list(work.glob('*.o.d'))+list((work/'build/obj').glob('*.d')):
        words = shlex.split(depfile.read_text().replace('\\\n',' ').split(':',1)[1])
        for word in words:
            p = Path(word)
            if not p.is_absolute(): p = depfile.parent/p
            p = p.resolve()
            if str(p) in record['sources']: dependencies.add(str(p)); continue
            if p.is_relative_to(repo) and str(p.relative_to(repo)) in rtl_sources: continue
            if p.is_relative_to(repo) and not p.is_relative_to(work):
                raise AssertionError('Unfrozen C++ dependency: '+str(p))
            # Generated Verilator sources and its installed runtime are
            # separately identified by the RTL build/tool records.
            if p.is_relative_to(Path(record['prism_source'])): raise AssertionError('Unfrozen Prism header: '+str(p))
    binary = work/'build/obj/Vbonsai2_system'
    commands = [[x.decode() for x in p.read_bytes().split(b'\0') if x] for p in sorted(work.glob('*.o.argv'))]
    result = {'schema':'penzai.bonsai2.model-replay-build','version':1,'status':'COMPILED_INPUTS_VERIFIED_NOT_EXECUTED',
              'input_manifest':reference(manifest),'rtl_manifest':reference(rtl_manifest),
              'actual_rtl_dependencies':reference(work/'build/actual-rtl-dependencies.json'),
              'verilator_command':reference(work/'build/obj/Vbonsai2_system__verFiles.dat'),
              'generated_makefile':reference(work/'build/obj/Vbonsai2_system.mk'),
              'host_compile_commands':commands,'system_build_environment':{k:os.environ[k] for k in ('BONSAI2_SYSTEM_TEST_SOURCE','BONSAI2_SYSTEM_CFLAGS','BONSAI2_SYSTEM_LDFLAGS')},
              'actual_cpp_dependencies':sorted(dependencies),'objects':[reference(p) for p in sorted(work.glob('*.o'))],
              'binary':reference(binary),'binary_load_commands':subprocess.check_output(['/usr/bin/otool','-L',str(binary)],text=True),
              'argv':[str(binary),record['model']['path'],record['request']],
              'logs':[reference(work/'build'/p) for p in ('verilate.log','build.log')]}
    (work/'model-build.json').write_text(json.dumps(result,indent=2)+'\n')
else: raise AssertionError('Expected prepare or seal')
