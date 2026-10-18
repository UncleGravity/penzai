from pathlib import Path
import hashlib,json,os,subprocess,sys
root,here,work,fixture=map(lambda x:Path(x).resolve(),sys.argv[1:5]);revision=sys.argv[5]
assert fixture.is_file(),'Actual captured attention fixture is required'
commit=subprocess.check_output(['git','-C',str(root),'rev-parse',revision+'^{commit}'],text=True).strip()
sources=['fpga/experiments/bonsai2_compute/attention256.v','fpga/rtl/attention/flash_kernel.v',
 'fpga/rtl/attention/fp_dot.v','fpga/rtl/attention/fp_axpy8.v','fpga/rtl/attention/flash_softmax.v',
 'fpga/rtl/lib/exp.v','fpga/rtl/lib/interp.v','fpga/rtl/lib/fadd.v','fpga/rtl/lib/fmul.v',
 'fpga/rtl/lib/cvt.v','fpga/rtl/lib/reduce.v','fpga/rtl/lib/recip.v','fpga/rtl/lib/reduce32_folded.v']
names=sources+['fpga/rtl/lib/fmt.vh','fpga/rtl/attention/flash_luts.vh',
 'fpga/verify/sim/experiments/bonsai2_compute/attention256/tb.cpp']+[str((here/n).relative_to(root)) for n in ('tb.cpp','monitor.sv','run.sh','verify.py')]
hashes={}
for name in names:
 data=(root/name).read_bytes();p=work/'frozen'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
old={}
for name in sources[:2]:
 data=subprocess.check_output(['git','-C',str(root),'show',commit+':'+name]);p=work/'baseline'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);old[name]=hashlib.sha256(data).hexdigest()
assert b'FOLD_QK_REDUCTION32' not in (work/'baseline'/sources[1]).read_bytes(),'Baseline is already folded'
data=fixture.read_bytes();(work/'official.bin').write_bytes(data)
provenance={'baseline_commit':commit,'baseline_sha256':old,'sources_sha256':hashes,'fixture':str(fixture),'fixture_sha256':hashlib.sha256(data).hexdigest()}
(work/'source-manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
verilator=os.environ.get('VERILATOR','verilator');cxx=os.environ.get('CXX','clang++');frozen=work/'frozen';test=frozen/here.relative_to(root)
commands=[]
def invoke(command,path):
 commands.append(command)
 with path.open('w') as out:subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,check=True)
results={}
for variant in ('baseline','folded'):
 out=work/variant;out.mkdir(exist_ok=True)
 rtl=[str((work/'baseline' if variant=='baseline' and n in sources[:2] else frozen)/n) for n in sources]
 if variant=='folded':rtl.append(str(test/'monitor.sv'))
 invoke([verilator,'--cc','--exe','--assert','--public-flat-rw','-Wall','-Wno-fatal','-Wno-DECLFILENAME','-Wno-UNUSEDSIGNAL','-Wno-UNUSEDPARAM',
  '--top-module','bonsai2_attention256','--Mdir',str(out/'obj'),'-I'+str(frozen/'fpga/rtl'),'-I'+str(frozen/'fpga/rtl/lib'),'-I'+str(frozen/'fpga/rtl/attention'),
  '-CFLAGS','-std=c++17 -O2 -ffp-contract=off -fno-fast-math',*rtl,str(test/'tb.cpp')],out/'verilate.log')
 invoke(['make','-C',str(out/'obj'),'-f','Vbonsai2_attention256.mk','-j2','CXX='+cxx,'LINK='+cxx],out/'build.log')
 invoke([str(out/'obj/Vbonsai2_attention256'),str(work/'official.bin'),str(out/'outputs.bin')],out/'results.log')
 rows=[json.loads(line) for line in (out/'results.log').read_text().splitlines() if line.startswith('{')]
 summary=rows[-1];assert summary['passed'] and summary['model_cases']==6 and summary['cancellations']==14 and summary['faults']==35
 results[variant]={'summary':summary,'cases':[r for r in rows if 'case' in r],'monitor':[r for r in rows if 'folded_score_launches' in r]}
 print(json.dumps({'variant':variant,**summary}),flush=True)
assert (work/'baseline/outputs.bin').read_bytes()==(work/'folded/outputs.bin').read_bytes(),'Ordered output evidence differs'
oldrows=results['baseline']['cases'];newrows=results['folded']['cases'];assert len(oldrows)==len(newrows)
impact=[]
for a,b in zip(oldrows,newrows):
 assert {k:v for k,v in a.items() if k!='cycles'}=={k:v for k,v in b.items() if k!='cycles'}
 impact.append({**a,'baseline_cycles':a['cycles'],'folded_cycles':b['cycles'],'delta_cycles':b['cycles']-a['cycles']});impact[-1].pop('cycles')
assert len(results['folded']['monitor'])==1 and results['folded']['monitor'][0]['minimum_score_interval']==32
artifacts={}
for variant in ('baseline','folded'):
 for name in ('obj/Vbonsai2_attention256','outputs.bin','results.log','verilate.log','build.log'):
  p=work/variant/name;artifacts[str(p.relative_to(work))]=hashlib.sha256(p.read_bytes()).hexdigest()
manifest={'passed':True,'scope':'Exact service transaction equivalence against frozen pre-fold kernel and service; actual official attention inputs for layers3/23 with8,1,8 requests. No full-model rerun or routed timing claim.','provenance':provenance,'results':results,'cycle_impact':impact,'artifacts_sha256':artifacts,'commands':commands}
(work/'final-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'attention_fold_equivalence':True,'passed':True,'cases':len(impact),'exact_output_bytes':(work/'folded/outputs.bin').stat().st_size,'manifest':str(work/'final-manifest.json')}),flush=True)
