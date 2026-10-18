#!/usr/bin/env python3
"""Pair real RTL output files; report cycles separately from host setup/readback."""
import hashlib,json,pathlib,re,sys
work,model,captures,prism=map(pathlib.Path,sys.argv[1:])
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rows(mode):
 records=[json.loads(x) for x in (work/mode/'results.log').read_text().splitlines() if x.startswith('{')]
 assert records[-1]==dict(status='pass',full_group_cases=4,tokens=18,projection_commands=512,exact_integer_values=36864)
 cases=records[:-1];assert len(cases)==4
 for row in cases:
  t=row['tokens'];assert t in (1,8) and row['projection_commands']==128 and row['commands']==130+4*t
  assert row['weight_beats']==18432 and row['weight_bytes']==1179648 and row['exact_integer_values']==2048*t
  p=row['profile'];assert p['projection']['reads']==8192*t and p['projection']['writes']==512*t
  assert p['norm']['reads']==2048*t and p['norm']['writes']==512*t
  assert p['rotation']['reads']==1024*t and p['rotation']['writes']==512*t
  assert p['pack']['reads']==512*t and p['pack']['writes']==64*t
  assert row['first_channel']==(0 if t==1 else 1536)
  assert row['injected_stalls']==(mode=='stalled') and row['canaries'] and row['resident_q8_preserved']
  assert row['weight_ready_empty_cycles']>0 if mode=='stalled' else row['weight_ready_empty_cycles']==0
  assert sum(v['request_blocked_cycles'] for v in p.values())>0 if mode=='stalled' else all(v['request_blocked_cycles']==0 for v in p.values())
  assert sum(v['response_blocked_cycles'] for v in p.values())>0 if mode=='stalled' else all(v['response_blocked_cycles']==0 for v in p.values())
  for v in p.values():
   assert v['active_cycles']==v['request_cycles']+v['outstanding_cycles']+v['internal_cycles']
   assert v['reads']==v['native_reads'] and v['writes']==v['native_writes']
 return cases
clean,stalled=rows('clean'),rows('stalled')
files=sorted((work/'clean/outputs').iterdir());assert len(files)==28
assert {p.name for p in files}=={p.name for p in (work/'stalled/outputs').iterdir()}
assert sum(p.stat().st_size for p in files)==481536
paired=[]
for p in files:
 other=work/'stalled/outputs'/p.name
 assert p.read_bytes()==other.read_bytes(),p.name
 paired.append(dict(file=p.name,bytes=p.stat().st_size,sha256=digest(p)))
for a,b in zip(clean,stalled):
 assert [(a[k],b[k]) for k in ('layer','position','tokens','first_channel','q8_region')]==[(a[k],a[k]) for k in ('layer','position','tokens','first_channel','q8_region')]
 for name in ('norm','rotation_local','rotation_chain','packing_local','packing_chain'):
  assert a[name]==b[name]
 for role in ('q','k','v','z'):
  assert a['projection'][role]['local']==b['projection'][role]['local']
  assert a['projection'][role]['chain']==b['projection'][role]['chain']
repo=pathlib.Path(__file__).resolve().parents[6]
tracked=['fpga/verify/sim/experiments/bonsai2_compute/'+s for s in ['fixture.h','sim.sv','run.sh','full_group/tb.cpp','full_group/run.sh','full_group/verify.py']]
tracked+=['host/llama/bonsai2_projection_fixture.h','host/llama/bonsai2_grouped_matmul_fixture.h']
# Every Verilator-listed source and included header is recorded by the generated
# dependency file, in addition to the explicit harness and model inputs.
deps=work/'build/obj/Vbonsai2_compute_sim__verFiles.dat'
closure=set()
for line in deps.read_text().splitlines():
 if line.startswith('S '):
  path=pathlib.Path(re.findall(r'"([^"]+)"',line)[-1]).resolve()
  if path.is_relative_to(repo):closure.add(path)
for name in ['tb.d','bonsai2_device.d']:
 for word in (work/'build/obj'/name).read_text().replace('\\\n',' ').split():
  path=pathlib.Path(word)
  if path.is_absolute() and path.is_file():
   path=path.resolve()
   if path.is_relative_to(repo) and not path.is_relative_to(repo/'.zig-cache'):closure.add(path)
result={'status':'PASS','scope':'Four-head Q/K/V/Z input projections only; no convolution/GDN/output/FFN or board execution.',
 'composition':{'fwht_tile':True,'scratch_fast':False},
 'cases_per_mode':4,'exact_integer_values_per_mode':36864,'projection_commands_per_mode':512,
 'paired_files':paired,'paired_bytes':481536,
 'stall_schedule':{'scratch_request_allowed':'cycle%7>=2','scratch_response_allowed':'cycle%11>=3','weight_offer_allowed_when_empty':'cycle%5!=2','held_weight_valid':'until accepted'},
 'weight_bytes_per_case':1179648,'weight_traffic_scope':'Accepted512-bit weight stream payload, not a DDR controller measurement.','q8_capacity_bytes':17408,'query_projection_footprint_bytes':65536,
 'qkv_layout':{'base':0,'plane_bytes':2048,'token_stride_bytes':6144},'z_layout':{'base':49152,'token_stride_bytes':2048},
 'clean':clean,'stalled':stalled,'sources':{p:digest(repo/p) for p in tracked},
 'model':{'path':str(model),'sha256':digest(model)},
 'captures':{str(captures/f'layer{l}-input.f32'):digest(captures/f'layer{l}-input.f32') for l in [0,22]},
 'verilator_source_manifest_sha256':digest(deps),
 'source_closure':{str(p.relative_to(repo)):digest(p) for p in sorted(closure)},
 'executable_sha256':digest(work/'build/obj/Vbonsai2_compute_sim'),
 'linked_prism_libraries':{str(p.resolve()):digest(p) for p in sorted((prism/'lib').glob('*.dylib'))},
 'logs':{str(work/m/'results.log'):digest(work/m/'results.log') for m in ['clean','stalled']},
 'numerical_contract':'Exact scalar signed-integer dot over raw Q2/Q8 followed by one truncated FP32 conversion. Prism CPU local and full input-chain errors separately measured; no Prism bit-exact claim.',
 'timing_scope':'Simulated accepted-command cycles include deliberate completion hold; profile active_cycles excludes held completion. Initialization, uploads and verification readback excluded; not measured DDR or board throughput.'}
(work/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':'PASS','paired_files':len(paired),'paired_bytes':481536,'exact_integer_values_per_mode':36864,'verification':str(work/'verification.json')}))
