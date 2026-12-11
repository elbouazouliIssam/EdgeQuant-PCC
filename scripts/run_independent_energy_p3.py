"""VAL.4 independent KITTI P3 energy validation. Original data and scripts preserved."""
import argparse, ast, csv, hashlib, importlib.util, json, math, os, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path('/content/drive/MyDrive/EdgeQuant-PCC/RENO-main')
MP=ROOT/'runs/FP16_MODULAR_ENERGY'
AUDIT=MP/'SOURCE_AUDIT/20261202_195158_473853'
TOOLS=MP/'TOOLS'
REPO=Path('/content/RENO-main')
PYTHON=Path('/content/reno_env/bin/python')
PROFILER=TOOLS/'measure_energy_modular_fp16.py'
PILOT=TOOLS/'int8_linear_pilot.py'
QUAL=TOOLS/'int8_codec_qualification.py'
BASE=ROOT/'runs/INDEPENDENT_VALIDATION'
FUNC=BASE/'FUNCTIONAL_VALIDATION'
OUT=BASE/'ENERGY_VALIDATION_P3'
VALIDATOR=TOOLS/'validate_independent_reno.py'
VALSHA='5159060ca1ce2eb37f7900d44582852a057ac9c91ca11ab3b5eccb784d0b99a3'
SCENES=['001000','006000']
POSQS=[8,32,512]
REPS=3
MODES=['FP32','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED','FP16_C_INT8_W8A8']
HYBRID=MODES[-1]
P3SHA='3a13dda8b83b94629a36b54c5a0f9ae043f8ba538072079123adef2fbf912607'
PILOTSHA='ea4ce742368f05a9ae22bbc7c8ac4ff077aad17779b83b97b552890ac4fc7d2c'
QUALSHA='2e60b15d3bc345f3656bf343f7fa75ee1311ab4757c3d133122b2a65af84a5a6'
PROFSHA='7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2,allow_nan=False)); os.replace(tmp,p)
def module(p):
    spec=importlib.util.spec_from_file_location(p.stem,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def patched_p3(source, hybrid):
    if hybrid:
        marker='source = _p3_patch_source(source, mode)'
        assert source.count(marker)==1
        source=source.replace(marker,marker+'\nassert source.count("net.cuda().eval()") == 1\nsource = source.replace("net.cuda().eval()", "net.cuda().eval(); install_int8(net)")',1)
    compile(source,'P3','exec'); return source

def check_files(audit=AUDIT,profiler=PROFILER,pilot=PILOT,qual=QUAL):
    assert sha(profiler)==PROFSHA and sha(pilot)==PILOTSHA and sha(qual)==QUALSHA
    m=module(profiler); m.check_sources(audit)
    p3=audit/'SOURCES/measure_energy_precision_p3.py'; assert sha(p3)==P3SHA
    for hybrid in [False,True]: patched_p3(p3.read_text(),hybrid)
    return m

def worker(a):
    audited=check_files(); pilot=module(PILOT)
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(REPO/name)==audited.HASHES[name],name
    sys.path.insert(0,str(REPO)); os.chdir(REPO)
    import torch
    import pynvml as nv
    assert torch.__version__=='2.2.1+cu118' and torch.cuda.device_count()==1
    assert os.environ['CUDA_VISIBLE_DEVICES']==a.gpu_uuid and 'T4' in torch.cuda.get_device_name(0)
    nv.nvmlInit()
    try:
        uid=nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(0)); uid=uid.decode() if isinstance(uid,bytes) else uid
        assert uid==a.gpu_uuid,'P3 NVML index 0 does not match selected GPU'
    finally: nv.nvmlShutdown()
    class LinearW8A8(torch.nn.Module):
        def __init__(self,m):
            super().__init__(); assert m.weight.dtype==torch.float32 and m.weight.is_cuda
            q,s=pilot.quant_rows(m.weight.detach(),torch)
            self.register_buffer('weight_q',q.contiguous()); self.register_buffer('weight_scale',s)
            self.register_buffer('bias_fp32',m.bias.detach().clone() if m.bias is not None else None)
        def forward(self,x):
            assert x.is_cuda and x.dtype==torch.float32 and x.ndim==2 and x.shape[1]==32 and x.shape[0]>0
            q,s=pilot.quant_rows(x,torch); m=x.shape[0]; mp=pilot.padded_m(m)
            if mp!=m: q=torch.nn.functional.pad(q,(0,0,0,mp-m),value=0)
            acc=torch._int_mm(q,self.weight_q.T)
            assert acc.is_cuda and acc.dtype==torch.int32 and acc.shape==(mp,self.weight_q.shape[0])
            y=acc[:m].float()*s*self.weight_scale.T
            if self.bias_fp32 is not None: y=y+self.bias_fp32
            return y
    def install_int8(net):
        for name in pilot.NAMES:
            head,idx=name.split('.'); seq=getattr(net,head); assert isinstance(seq[int(idx)],torch.nn.Linear)
            seq[int(idx)]=LinearW8A8(seq[int(idx)]).eval()
        print('INT8 installed:',pilot.NAMES,flush=True)
    work=a.work.resolve(); work.mkdir(parents=True,exist_ok=True)
    assert not (work/f'{a.operation}_energy.json').exists()
    scene=BASE/'DATA/KITTI_ASCII'/f'{a.scene}.ply'
    ckpt=REPO/'model/KITTIDetection/ckpt.pt'
    assert sha(scene)==a.input_sha256 and sha(ckpt)==a.checkpoint_sha256
    bit=work/'compressed'/f'{scene.name}.bin'; dec=work/'decoded'
    bit.parent.mkdir(exist_ok=True); dec.mkdir(exist_ok=True)
    mode='compress' if a.operation=='encoder' else 'decompress'
    p3mode='FP16_SELECTIVE_C' if a.mode==HYBRID else a.mode
    sys.argv=[str(REPO/'measure_energy_precision_p3.py'),p3mode,mode,f'--ckpt={ckpt}']
    if mode=='compress': sys.argv.extend([f'--input_glob={scene}',f'--output_folder={bit.parent}',f'--posQ={a.posQ}'])
    else: sys.argv.extend([f'--input_glob={bit}',f'--output_folder={dec}'])
    source=patched_p3((AUDIT/'SOURCES/measure_energy_precision_p3.py').read_text(),a.mode==HYBRID)
    ns={'__name__':'__main__','__file__':str(REPO/'measure_energy_precision_p3.py'),'install_int8':install_int8}
    exec(compile(source,ns['__file__'],'exec'),ns)
    r=ns['result']; r['precision']=a.mode; r['p3_source_sha256']=P3SHA; r['hybrid']=a.mode==HYBRID
    if isinstance(r['gpu_uuid'],bytes): r['gpu_uuid']=r['gpu_uuid'].decode()
    assert r['gpu_uuid']==a.gpu_uuid
    assert sha(scene)==a.input_sha256 and sha(ckpt)==a.checkpoint_sha256
    r['scene']=a.scene; r['posQ']=a.posQ; r['input_sha256']=a.input_sha256
    save(work/f'{a.operation}_energy.json',r)

def readcsv(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))

def writecsv(p,rows):
    if not rows: return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def schedule():
    configs=[(s,q) for s in SCENES for q in POSQS]
    # Alternate direction and rotate to mitigate temporal drift.
    return [(s,q,r) for r in range(1,REPS+1)
            for s,q in (configs[(r-1)*2:]+configs[:(r-1)*2] if r%2 else list(reversed(configs)))]

def round_id(s,q,r): return f'{s}_Q{q}_R{r:02d}'

def references():
    assert sha(VALIDATOR)==VALSHA
    report=load(FUNC/'functional_validation_report.json')
    assert report['status']=='COMPLETE' and report['completed_configurations']==6 and report['validated_chains']==24 and report['validated_operations']==48
    for k in ['geometry_identity','cdf_identity','symbol_identity']: assert report[k] is True
    assert report['results_sha256']==sha(FUNC/'functional_results.csv')
    cfg=load(FUNC/'configuration.json')
    assert cfg['script_sha256']==VALSHA and cfg['profiler_sha256']==PROFSHA and cfg['int8_pilot_sha256']==PILOTSHA
    assert cfg['posQ_values']==POSQS and cfg['modes']==MODES
    assert cfg['checkpoint_sha256']==sha(REPO/'model/KITTIDetection/ckpt.pt')
    inputs={r['scene']:r for r in cfg['scenes']}; assert set(inputs)==set(SCENES)
    for s,info in inputs.items():
        path=BASE/'DATA/KITTI_ASCII'/f'{s}.ply'
        assert Path(info['path'])==path and sha(path)==info['ascii_sha256']
        assert sha(BASE/'DATA/KITTI'/f'{s}.bin')==info['raw_sha256']
    refs={}
    for row in readcsv(FUNC/'functional_results.csv'):
        key=(row['scene'],int(row['posQ']),row['mode']); assert key not in refs
        assert row['status']=='PASS' and all(row[k]=='True' for k in ['cdf_identity','symbol_identity','voxel_identity'])
        assert int(row['original_points'])==inputs[key[0]]['points']
        assert math.isclose(float(row['BPP']),int(row['bitstream_bytes'])*8/int(row['original_points']),rel_tol=1e-10)
        refs[key]=row
    assert set(refs)=={(s,q,m) for s in SCENES for q in POSQS for m in MODES}
    for s in SCENES:
        for q in POSQS:
            assert len({refs[s,q,m]['geometry_sha256'] for m in MODES})==1
            commit=load(FUNC/'COMPLETED_CONFIGURATIONS'/f'{s}_Q{q}.json')
            assert commit['status']=='PASS' and commit['configuration']==cfg and len(commit['chains'])==4
            assert {r['mode'] for r in commit['chains']}==set(MODES)
            for r in commit['chains']:
                ref=refs[s,q,r['mode']]
                for k in ['bitstream_sha256','geometry_sha256','artifact_directory','status','gpu_uuid']:
                    assert r[k]==ref[k]
                for k in ['bitstream_bytes','original_points','decoded_voxels']:
                    assert r[k]==int(ref[k])
                assert all(r[k] is True for k in ['cdf_identity','symbol_identity','voxel_identity'])
    return cfg,inputs,refs,report

def controller(a):
    check_files()
    for name,digest in module(PROFILER).HASHES.items():
        if name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
            assert sha(REPO/name)==digest,name
    cfg,inputs,refs,qual=references()
    restore=load(load(MP/'LATEST_GPU_RESTORATION.json')['report_path']); assert restore['status']=='PASS'
    gpu=restore['gpu_uuid']; env=os.environ.copy(); env.update(restore['environment_variables']); env['CUDA_VISIBLE_DEVICES']=gpu
    assert PYTHON.is_file(); assert gpu in subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    session=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    OUT.mkdir(parents=True,exist_ok=True); completed=OUT/'COMPLETED_ROUNDS'; completed.mkdir(exist_ok=True)
    config={'runner_sha256':sha(__file__),'P3_sha256':P3SHA,'functional_sha256':qual['results_sha256'],'functional_configuration_sha256':sha(FUNC/'configuration.json'),'checkpoint_sha256':cfg['checkpoint_sha256'],'modes':MODES,'scenes':SCENES,'posQ':POSQS,'rounds':REPS,'seconds':10,'warmup':5,'gpu_policy':'qualified Tesla T4; same GPU and session within each matched round; exact functional reference hashes required'}
    cp=OUT/'configuration.json'
    if cp.exists(): assert load(cp)==config,'Existing campaign configuration differs'
    else: save(cp,config)
    def validate_round(rec,s,q,rep):
        rid=round_id(s,q,rep)
        assert rec['configuration']==config and rec['round_id']==rid and rec['scene']==s and rec['posQ']==q and rec['round']==rep and len(rec['chains'])==4
        assert {r['mode'] for r in rec['chains']}==set(MODES)
        assert {r['execution_position'] for r in rec['chains']}=={1,2,3,4}
        assert len({r['gpu_uuid'] for r in rec['chains']})==1 and len({r['session'] for r in rec['chains']})==1
        for r in rec['chains']:
            ref=refs[s,q,r['mode']]; assert r['bitstream_sha256']==ref['bitstream_sha256'] and r['geometry_sha256']==ref['geometry_sha256'] and r['gpu_uuid']==rec['gpu_uuid']
            assert r['status']=='PASS' and r['scene']==s and r['posQ']==q and r['round_id']==rid
            assert all(math.isfinite(r[k]) and r[k]>0 for k in ['encoder_energy_J','decoder_energy_J','total_energy_J','total_core_latency_ms','total_materialized_latency_ms','total_block_latency_ms','average_power_W','peak_memory_MiB'])
            assert math.isclose(r['BPP'],float(ref['BPP']),rel_tol=1e-10)
            assert math.isclose(r['total_energy_J'],r['encoder_energy_J']+r['decoder_energy_J'],rel_tol=1e-10)
            assert math.isclose(r['total_energy_J'],r['average_power_W']*r['total_block_latency_ms']/1000,rel_tol=1e-10)
        return rec['chains']
    plan=schedule(); assert len(plan)==18 and len(set(plan))==18
    assert {p.stem for p in completed.glob('*.json')}<={round_id(*x) for x in plan}
    def consolidate():
        rows=[]
        for s,q,rep in plan:
            p=completed/f'{round_id(s,q,rep)}.json'
            if p.exists(): rows.extend(validate_round(load(p),s,q,rep))
        writecsv(OUT/'chain_results.csv',rows)
        pairs=[]
        for s,q,rep in plan:
            rid=round_id(s,q,rep); by={r['mode']:r for r in rows if r['round_id']==rid}
            if not by: continue
            for i,ref in enumerate(MODES):
                for cand in MODES[i+1:]:
                    b,r=by[ref],by[cand]
                    p={'round_id':rid,'scene':s,'posQ':q,'round':rep,'reference_mode':ref,'candidate_mode':cand,'gpu_uuid':b['gpu_uuid'],'session':b['session']}
                    for k in ['total_energy_J','encoder_energy_J','decoder_energy_J','encoder_core_latency_ms','decoder_core_latency_ms','total_core_latency_ms','total_materialized_latency_ms','total_block_latency_ms','average_power_W','peak_memory_MiB','BPP']:
                        p[k+'_gain_percent']=100*(1-r[k]/b[k])
                    pairs.append(p)
        writecsv(OUT/'all_paired_gains.csv',pairs)
        writecsv(OUT/'hybrid_paired_gains.csv',[p for p in pairs if p['candidate_mode']==HYBRID])
        report={'status':'COMPLETE' if len(rows)==72 else 'PARTIAL','configuration':config,'completed_rounds':len(rows)//4,'chains':len(rows),'energy_blocks':2*len(rows),'paired_comparisons':len(pairs),'hybrid_paired_comparisons':sum(p['candidate_mode']==HYBRID for p in pairs),'gpu_uuids':sorted({r['gpu_uuid'] for r in rows}),'scope':'P3 GPU board energy; separately measured encoder and decoder; final output identity only during timed runs; prior functional CDF audit; partial INT8','results_sha256':sha(OUT/'chain_results.csv') if rows else None}
        save(OUT/'validation_energy_report.json',report)
        print('COMPLETED ROUNDS',report['completed_rounds'],'/18 | chains',len(rows),'/72',flush=True)
        return rows,report
    consolidate()
    new=0
    for s,q,rep in plan:
        rid=round_id(s,q,rep); done=completed/f'{rid}.json'
        if done.exists(): validate_round(load(done),s,q,rep); print('REUSED',rid,flush=True); continue
        if a.max_new_rounds and new>=a.max_new_rounds: break
        shift=(rep-1+SCENES.index(s)+POSQS.index(q))%4; order=MODES[shift:]+MODES[:shift]; chains=[]
        scene=BASE/'DATA/KITTI_ASCII'/f'{s}.ply'
        for position,mode in enumerate(order,1):
            work=Path('/content/VAL4_P3')/session/rid/mode; work.mkdir(parents=True)
            persist=OUT/'ATTEMPTS'/session/rid/mode; persist.mkdir(parents=True)
            ref=refs[s,q,mode]; reports={}
            bit=work/'compressed'/f'{scene.name}.bin'; decoded=work/'decoded'/f'{scene.name}.bin.ply'
            for op in ['encoder','decoder']:
                print(rid,mode,op,flush=True)
                cmd=[str(PYTHON),'-u',str(Path(__file__).resolve()),'--worker','--work',str(work),'--mode',mode,'--posQ',str(q),'--operation',op,'--gpu-uuid',gpu,'--scene',s,'--input-sha256',inputs[s]['ascii_sha256'],'--checkpoint-sha256',cfg['checkpoint_sha256']]
                log=work/f'{op}.log'
                try:
                    with log.open('w') as f: result=subprocess.run(cmd,env=env,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,timeout=600)
                finally: shutil.copytree(work,persist,dirs_exist_ok=True)
                if result.returncode: print(log.read_text(errors='replace')[-10000:]); raise RuntimeError('Worker failed')
                r=load(work/f'{op}_energy.json'); assert r['precision']==mode and r['gpu_uuid']==gpu and r['energy_protocol']=='P3_CPU_MEMORY_OUTPUT'
                assert r['scene']==s and r['posQ']==q and r['input_sha256']==inputs[s]['ascii_sha256']
                assert r['operation']==('compress' if op=='encoder' else 'decompress') and r['p3_source_sha256']==P3SHA
                assert r['samples']>0 and r['warmup_samples']==5 and r['block_duration_s']>=10 and r['repeated_disk_output'] is False and r['output_materialized_on_cpu'] is True
                for k in ['energy_gpu_J','core_latency_ms','materialized_latency_ms','block_latency_ms','average_power_W','peak_memory_MiB']:
                    assert math.isfinite(r[k]) and r[k]>0,k
                assert math.isclose(r['energy_gpu_J'],r['average_power_W']*r['block_latency_ms']/1000,rel_tol=1e-8)
                assert sha(bit)==ref['bitstream_sha256'] and bit.stat().st_size==int(ref['bitstream_bytes']),'Bitstream mismatch; do not accept round'
                reports[op]=r
            v=subprocess.run([str(PYTHON),str(REPO/'verify_rd_geometry.py'),str(scene),str(decoded),str(q),'False'],env=env,cwd=REPO,capture_output=True,text=True,check=True)
            geo=json.loads(v.stdout.strip().splitlines()[-1]); assert geo['voxel_identity'] and geo['geometry_sha256']==ref['geometry_sha256'] and geo['decoded_voxels']==int(ref['decoded_voxels']) and geo['original_points']==int(ref['original_points'])
            save(persist/'geometry.json',geo)
            e,d=reports['encoder'],reports['decoder']; n=geo['original_points']
            row={'round_id':rid,'round':rep,'scene':s,'posQ':q,'mode':mode,'session':session,'gpu_uuid':gpu,'execution_position':position,'original_points':n,'decoded_voxels':geo['decoded_voxels'],'BPP':bit.stat().st_size*8/n,'bitstream_sha256':sha(bit),'geometry_sha256':geo['geometry_sha256'],'status':'PASS','artifact_directory':str(persist)}
            for key,field in [('energy_J','energy_gpu_J'),('core_latency_ms','core_latency_ms'),('materialized_latency_ms','materialized_latency_ms'),('block_latency_ms','block_latency_ms')]:
                row['encoder_'+key]=e[field]; row['decoder_'+key]=d[field]; row['total_'+key]=e[field]+d[field]
            row['average_power_W']=row['total_energy_J']/(row['total_block_latency_ms']/1000); row['peak_memory_MiB']=max(e['peak_memory_MiB'],d['peak_memory_MiB']); row['core_FPS']=1000/row['total_core_latency_ms']; row['materialized_FPS']=1000/row['total_materialized_latency_ms']; row['block_FPS']=1000/row['total_block_latency_ms']; row['points_per_second']=n*row['core_FPS']; row['energy_per_million_points_J']=row['total_energy_J']*1e6/n; row['encoder_temp_C']=e['temperature_end_C']; row['decoder_temp_C']=d['temperature_end_C']
            chains.append(row); save(persist/'chain_result.json',row)
            print('CHAIN PASS | E(J)',round(row['total_energy_J'],6),'| core(ms)',round(row['total_core_latency_ms'],3),'| BPP',row['BPP'],flush=True)
        record={'configuration':config,'round_id':rid,'scene':s,'posQ':q,'round':rep,'gpu_uuid':gpu,'chains':chains}; validate_round(record,s,q,rep); save(done,record); new+=1; print('ROUND COMMITTED',rid,flush=True)
        consolidate()
    rows,report=consolidate()
    print(json.dumps(report,indent=2)); print('Output:',OUT)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',action='store_true'); p.add_argument('--max-new-rounds',type=int,default=1); p.add_argument('--work',type=Path); p.add_argument('--mode',choices=MODES); p.add_argument('--posQ',type=int,choices=POSQS); p.add_argument('--scene',choices=SCENES); p.add_argument('--operation',choices=['encoder','decoder']); p.add_argument('--gpu-uuid'); p.add_argument('--input-sha256'); p.add_argument('--checkpoint-sha256'); a=p.parse_args(); assert a.max_new_rounds>=0
    if a.worker: worker(a)
    else: controller(a)
if __name__=='__main__': main()
