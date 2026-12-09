"""Single-scene ten-repeat P3 campaign. Fresh measurements in a separate directory.
Default q grid: 8,16,32,64,128,256,512. --posq 16 selects a separate fixed-q campaign.
--max-new-rounds 0 runs all remaining rounds.
"""
import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone

MODES=['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
Q=[8,16,32,64,128,256,512]
P3='3a13dda8b83b94629a36b54c5a0f9ae043f8ba538072079123adef2fbf912607'
SOURCES={'compress.py':'21dbe363df4805bf3cdbf6d2e822dee775b5e6245b38c3e4dc6724a8ba006efa','decompress.py':'e719b7424e81ff9c653fe8cbaeef34b20282e0c1cec05a361f46c980cc4a1333','network.py':'25a50bf3a2d1680c96e355514413908515a1b822365ac598e180497d4d1fc4c8','kit/nn.py':'578d9725603e782a699781cdc5ca9726d6da00e9cfaedfb57cb2a008c80bd0e4','kit/op.py':'c9890d59cd4fd3b850aeb44856465bb1118d45847fcb7e05d71c21d0bd0f10c5','kit/io.py':'b752a657518689468a9d296190be954ef090a5cabdd7f9cfca1b1649e4386e5e','verify_rd_geometry.py':'bd726719aad2e152dcfe9b35aa90e0ade2cae33c4f2641beededd750d83d099c','measure_energy_precision_p3.py':P3}
REFSHA='f9bd56b695697abd86c7101f1040cd196d105f1f5022d92c331fe2dd83cf63fa'
MANISHA='75346470f9b25a9209e8f777f0e7c1fe0c72867b949af66df088c157c181e708'
PLANSHA='c9600c07f7f6b8c7b3cf8085fed9e38ecbe3ab2d38b665823a3b53740b1e3db7'
SCENES=[('KITTI','000001')]
REPETITIONS=10
FIELDS=['uuid','name','driver_version','temperature.gpu','clocks.sm','clocks.mem','power.draw','power.limit','pstate']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,data):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(data,indent=2,allow_nan=False)); os.replace(t,p)
def readcsv(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))
def writecsv(p,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r)); t=p.with_suffix('.csv.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(t,p)
def key(r): return r['dataset'],r['scene'],int(r['posQ']),r['mode']
def index(rows):
    x={key(r):r for r in rows}; assert len(x)==len(rows); return x
def close(a,b): return math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-10)
def snapshot(gpu):
    x=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu='+','.join(FIELDS),'--format=csv,noheader,nounits'],text=True).strip().splitlines()
    assert len(x)==1
    v=[s.strip() for s in x[0].split(',')]; assert len(v)==len(FIELDS)
    z=dict(zip(FIELDS,v)); assert z['uuid']==gpu and 'T4' in z['name'] and float(z['power.limit'])==70
    return z

def schedule():
    # First round at q16 if available. Alternate q order; rotate all five modes.
    first=[(*SCENES[0],16 if 16 in Q else Q[0],1)]
    tail=[(d,s,q,r) for d,s in SCENES for r in range(1,REPETITIONS+1) for q in (Q if r%2 else Q[::-1]) if (d,s,q,r) not in first]
    return first+tail

def rid(d,s,q,r): return f'{d}_{s}_Q{q}_R{r:02d}'

def main():
    global Q
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True); p.add_argument('--repo',type=Path,required=True); p.add_argument('--gpu-uuid',required=True); p.add_argument('--max-new-rounds',type=int,default=1); p.add_argument('--posq',nargs='+',type=int,choices=Q,default=Q); a=p.parse_args(); assert a.max_new_rounds>=0
    Q=sorted(set(a.posq)); target_rounds=len(Q)*REPETITIONS; target_chains=target_rounds*len(MODES)
    root=a.root.resolve(); repo=a.repo.resolve(); gpu=a.gpu_uuid; base=root/'runs/FP16_10_SCENES'; out=root/'runs/SINGLE_SCENE_10_REPETITIONS'/('KITTI_000001_Q'+'-'.join(map(str,Q))); out.mkdir(parents=True,exist_ok=True)
    done=out/'COMPLETED_ROUNDS'; done.mkdir(exist_ok=True)
    # Verify P3 and every source it uses. Execute the exact local historical P3 file.
    for f,h in SOURCES.items(): assert sha(repo/f)==h,f
    audit=root/'runs/FP16_MODULAR_ENERGY/SOURCE_AUDIT/20261202_195158_473853/SOURCES'
    for f,h in SOURCES.items(): assert sha(audit/f)==h,f
    mp=base/'FINAL_10_SCENES.csv'; rp=base/'FUNCTIONAL_EXTENSION/ALL_350_FUNCTIONAL_REFERENCES.csv'; pp=base/'EXPERIMENT_PLAN/FULL_EXPERIMENT_PLAN.csv'
    assert sha(mp)==MANISHA and sha(rp)==REFSHA and sha(pp)==PLANSHA
    fr=load(rp.parent/'final_functional_report.json'); assert fr['status']=='COMPLETE' and fr['results_sha256']==REFSHA and fr['total_configurations']==350
    assert all(fr[k] is True for k in ['geometry_identity','cdf_identity','symbol_identity'])
    manifest={(r['dataset'],r['scene']):r for r in readcsv(mp)}; refs=index(readcsv(rp)); plan=index(readcsv(pp)); assert len(manifest)==10 and len(refs)==len(plan)==350 and set(refs)==set(plan)
    for k,r in refs.items():
        assert r['status']=='PASS' and all(r[f].lower()=='true' for f in ['voxel_identity','cdf_identity','symbol_identity','fp32_geometry_identity'])
        assert r['geometry_sha256']==refs[(*k[:3],'FP32')]['geometry_sha256']
        assert r['input_sha256']==plan[k]['input_sha256'] and r['checkpoint_sha256']==plan[k]['checkpoint_sha256']
        assert close(r['BPP'],int(r['bitstream_bytes'])*8/int(r['original_points']))
    for (d,s) in SCENES:
        m=manifest[d,s]; assert sha(m['path'])==m['file_sha256']; assert sha(m['checkpoint'])==plan[d,s,8,'FP32']['checkpoint_sha256']; assert m['origin']=='historical'
    # P3 NVML uses physical index 0, not CUDA logical index. Require exact match.
    physical=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines(); assert physical[0]==gpu,'P3 NVML device index 0 must match selected GPU'
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=gpu; env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,'-c',"import torch; assert torch.__version__=='2.2.1+cu118' and torch.version.cuda=='11.8' and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5)"],env=env,cwd=repo,check=True)
    snapshot(gpu)
    config={'runner_sha256':sha(__file__),'p3_sha256':P3,'sources':SOURCES,'manifest_sha256':MANISHA,'functional_sha256':REFSHA,'plan_sha256':PLANSHA,'modes':MODES,'posQ':Q,'scenes':[list(x) for x in SCENES],'repetitions':REPETITIONS,'min_block_seconds':10,'warmup':5,'energy_protocol':'P3_CPU_MEMORY_OUTPUT','round_policy':'five modes on same physical GPU/session; commit only full rounds; cyclic balanced order; exact functional bitstream and geometry references'}
    cp=out/'configuration.json'
    if cp.exists(): assert load(cp)==config,'Existing campaign configuration differs'
    else: save(cp,config)
    tasks=schedule(); assert len(tasks)==len(set(tasks))==target_rounds
    expected_ids={rid(*t) for t in tasks}; assert {x.stem for x in done.glob('*.json')}<=expected_ids
    session=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    def validate(rec,t):
        d,s,q,rep=t; ident=rid(*t); rows=rec['chains']; raw=rec['blocks']
        assert rec['configuration']==config and rec['round_id']==ident and len(rows)==5 and len(raw)==10
        assert {r['mode'] for r in rows}==set(MODES) and {r['execution_position'] for r in rows}==set(range(1,6))
        assert {(r['mode'],r['operation']) for r in raw}=={(m,o) for m in MODES for o in ['compress','decompress']}
        for r in rows+raw: assert (r['dataset'],r['scene'],r['posQ'],r['repetition'],r['round_id'],r['gpu_uuid'],r['session'],r['status'])==(d,s,q,rep,ident,rec['gpu_uuid'],rec['session'],'PASS')
        for r in rows:
            ref=refs[key(r)]; assert r['bitstream_sha256']==ref['bitstream_sha256'] and r['geometry_sha256']==ref['geometry_sha256'] and close(r['BPP'],ref['BPP']) and r['voxel_identity'] and r['bitstream_identity']
            ops={x['operation']:x for x in raw if x['mode']==r['mode']}
            for op,x in ops.items():
                assert x['precision']==r['mode'] and x['energy_protocol']=='P3_CPU_MEMORY_OUTPUT' and x['warmup_samples']==5 and x['samples']>0 and x['block_duration_s']>=10 and x['output_materialized_on_cpu'] is True and x['repeated_disk_output'] is False
                assert close(x['energy_gpu_J'],x['block_energy_J']/x['samples']) and close(x['average_power_W'],x['block_energy_J']/x['block_duration_s']) and close(x['block_latency_ms'],1000*x['block_duration_s']/x['samples'])
                assert x['power_limit_W']==70
                for k in ['energy_gpu_J','core_latency_ms','materialized_latency_ms','block_latency_ms','average_power_W','peak_memory_MiB']: assert math.isfinite(x[k]) and x[k]>0,k
            assert close(r['total_energy_J'],ops['compress']['energy_gpu_J']+ops['decompress']['energy_gpu_J']) and close(r['total_energy_J'],r['average_power_W']*r['total_block_latency_ms']/1000)
        return rows,raw
    def consolidate():
        rows=[]; raw=[]
        for t in tasks:
            f=done/(rid(*t)+'.json')
            if f.exists():
                x,y=validate(load(f),t); rows+=x; raw+=y
        writecsv(out/'chain_results.csv',rows); writecsv(out/'block_results.csv',raw)
        pairs=[]; by={}
        for r in rows: by.setdefault(r['round_id'],{})[r['mode']]=r
        for ident,z in by.items():
            b=z['FP32']
            for mode in MODES[1:]:
                r=z[mode]; item={k:r[k] for k in ['dataset','scene','posQ','mode','round_id','repetition','session','gpu_uuid']}
                for k in ['total_energy_J','encoder_energy_J','decoder_energy_J','total_core_latency_ms','total_materialized_latency_ms','total_block_latency_ms','average_power_W','peak_memory_MiB','BPP']: item[k+'_gain_percent']=100*(1-r[k]/b[k])
                pairs.append(item)
        writecsv(out/'paired_gains.csv',pairs)
        report={'status':'COMPLETE' if len(rows)==target_chains else 'PARTIAL','completed_rounds':len(rows)//5,'target_rounds':target_rounds,'chains':len(rows),'target_chains':target_chains,'energy_blocks':len(raw),'paired_comparisons':len(pairs),'gpu_uuids':sorted({r['gpu_uuid'] for r in rows}),'results_sha256':sha(out/'chain_results.csv') if rows else None,'blocks_sha256':sha(out/'block_results.csv') if raw else None,'paired_sha256':sha(out/'paired_gains.csv') if pairs else None,'configuration_sha256':sha(cp)}
        save(out/'energy_extension_report.json',report); return report
    report=consolidate(); assert not report['gpu_uuids'] or report['gpu_uuids']==[gpu], 'Different physical GPU: keep results separate; do not combine without explicit protocol change'; print('RESUME:',report['completed_rounds'],f'/{target_rounds} rounds',flush=True)
    new=0
    for t in tasks:
        d,s,q,rep=t; ident=rid(*t); marker=done/(ident+'.json')
        if marker.exists(): continue
        if a.max_new_rounds and new>=a.max_new_rounds: break
        m=manifest[d,s]; src=Path(m['path']); ckpt=Path(m['checkpoint']); assert sha(src)==m['file_sha256']; assert sha(ckpt)==plan[d,s,q,'FP32']['checkpoint_sha256']
        shift=(rep-1+SCENES.index((d,s))+Q.index(q))%5; order=MODES[shift:]+MODES[:shift]
        rows=[]; raw=[]
        for pos,mode in enumerate(order,1):
            ref=refs[d,s,q,mode]; persist=out/'ATTEMPTS'/session/ident/mode; persist.mkdir(parents=True,exist_ok=False)
            with tempfile.TemporaryDirectory(prefix='e6_p3_',dir='/content') as tmp:
                work=Path(tmp); comp=work/'compressed'; dec=work/'decoded'; comp.mkdir(); dec.mkdir(); bit=comp/(src.name+'.bin'); recon=dec/(src.name+'.bin.ply'); metrics={}
                for op in ['compress','decompress']:
                    cmd=[sys.executable,'-u',str(repo/'measure_energy_precision_p3.py'),mode,op,f'--ckpt={ckpt}',f'--input_glob={src if op=="compress" else bit}',f'--output_folder={comp if op=="compress" else dec}']
                    if op=='compress': cmd.append(f'--posQ={q}')
                    if d=='Ford': cmd.append('--is_data_pre_quantized=True')
                    before=snapshot(gpu); log=persist/(op+'.log')
                    with log.open('w') as f: proc=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
                    after=snapshot(gpu)
                    if proc.returncode: print(log.read_text(errors='replace')[-6000:]); raise RuntimeError(f'P3 failed: {log}')
                    lines=[l.split('ENERGY_JSON:',1)[1].strip() for l in log.read_text(errors='replace').splitlines() if 'ENERGY_JSON:' in l]; assert len(lines)==1,log
                    r=json.loads(lines[0]); assert r['gpu_uuid']==gpu and r['precision']==mode and r['operation']==op
                    assert sha(bit)==ref['bitstream_sha256'] and bit.stat().st_size==int(ref['bitstream_bytes']),f'Bitstream reference mismatch {ident} {mode}; round not committed'
                    r.update(dataset=d,scene=s,posQ=q,mode=mode,repetition=rep,round_id=ident,session=session,execution_position=pos,status='PASS',artifact_directory=str(persist),p3_source_sha256=P3)
                    r.update({f'gpu_before_{k}':v for k,v in before.items()}); r.update({f'gpu_after_{k}':v for k,v in after.items()})
                    save(persist/(op+'_energy.json'),r); metrics[op]=r; raw.append(r)
                v=subprocess.run([sys.executable,str(repo/'verify_rd_geometry.py'),str(src),str(recon),str(q),str(d=='Ford')],cwd=repo,env=env,capture_output=True,text=True,check=True,timeout=120)
                geo=json.loads(v.stdout.strip().splitlines()[-1]); assert geo['voxel_identity'] and geo['geometry_sha256']==ref['geometry_sha256'] and geo['original_points']==int(ref['original_points'])
                save(persist/'geometry.json',geo); e=metrics['compress']; f=metrics['decompress']; n=geo['original_points']
                row={'dataset':d,'scene':s,'posQ':q,'mode':mode,'repetition':rep,'round_id':ident,'session':session,'gpu_uuid':gpu,'execution_position':pos,'energy_protocol':'P3_CPU_MEMORY_OUTPUT','original_points':n,'decoded_points':geo['decoded_points'],'decoded_voxels':geo['decoded_voxels'],'BPP':bit.stat().st_size*8/n,'bitstream_sha256':sha(bit),'geometry_sha256':geo['geometry_sha256'],'bitstream_identity':True,'voxel_identity':True,'status':'PASS','artifact_directory':str(persist)}
                for k,field in [('energy_J','energy_gpu_J'),('core_latency_ms','core_latency_ms'),('materialized_latency_ms','materialized_latency_ms'),('block_latency_ms','block_latency_ms')]:
                    row['encoder_'+k]=e[field]; row['decoder_'+k]=f[field]; row['total_'+k]=e[field]+f[field]
                row['average_power_W']=row['total_energy_J']*1000/row['total_block_latency_ms']; row['peak_memory_MiB']=max(e['peak_memory_MiB'],f['peak_memory_MiB']); row['core_FPS']=1000/row['total_core_latency_ms']; row['materialized_FPS']=1000/row['total_materialized_latency_ms']; row['block_FPS']=1000/row['total_block_latency_ms']; row['points_per_second']=n*row['core_FPS']; row['energy_per_million_points_J']=1e6*row['total_energy_J']/n
                for x in [e,f]:
                    x.update(original_points=n,decoded_points=geo['decoded_points'],BPP=row['BPP'],bitstream_identity=True,voxel_identity=True)
                    save(persist/(x['operation']+'_energy.json'),x)
                save(persist/'chain_result.json',row); rows.append(row)
                print(f'{ident} {mode} | E={row["total_energy_J"]:.5f} J | core={row["total_core_latency_ms"]:.3f} ms | P={row["average_power_W"]:.3f} W | PASS',flush=True)
        record={'configuration':config,'round_id':ident,'gpu_uuid':gpu,'session':session,'chains':rows,'blocks':raw}; validate(record,t); save(marker,record); new+=1; report=consolidate(); print('ROUND COMMITTED',ident, '|',report['completed_rounds'],f'/{target_rounds}',flush=True)
    print(json.dumps(consolidate(),indent=2)); print('Output:',out)

if __name__=='__main__': main()
