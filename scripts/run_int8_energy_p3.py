"""Matched INT8.4a P3 pilot. Reuse audited P3; no original file changes."""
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
FUNC=ROOT/'runs/INT8_FUNCTIONAL/20261203_173939_064653'
OUT=ROOT/'runs/INT8_ENERGY_PILOT_P3'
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
    bit=work/'compressed/000001.ply.bin'; dec=work/'decoded'; ckpt=REPO/'model/KITTIDetection/ckpt.pt'
    scene=REPO/'data/kittidet_examples/000001.ply'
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
    save(work/f'{a.operation}_energy.json',r)

def readcsv(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))

def writecsv(p,rows):
    if not rows: return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def controller(a):
    check_files()
    restore=load(load(MP/'LATEST_GPU_RESTORATION.json')['report_path']); assert restore['status']=='PASS'
    gpu=restore['gpu_uuid']; env=os.environ.copy(); env.update(restore['environment_variables']); env['CUDA_VISIBLE_DEVICES']=gpu
    assert PYTHON.is_file(); assert gpu in subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    qual=load(FUNC/'functional_qualification_report.json'); assert qual['status']=='COMPLETE' and qual['validated_chains']==4 and qual['gpu_uuid']==gpu
    assert qual['script_sha256']==QUALSHA and qual['results_sha256']==sha(FUNC/'functional_results.csv')
    refs={(int(r['posQ']),r['mode']):r for r in readcsv(AUDIT/'METADATA/functional_references.csv') if r['dataset']=='KITTI' and r['scene']=='000001' and int(r['posQ']) in [8,512] and r['mode'] in MODES}
    for q in [8,512]:
        rr=[r for r in readcsv(FUNC/'functional_results.csv') if int(r['posQ'])==q]; assert len(rr)==2 and len({r['bitstream_sha256'] for r in rr})==1
        assert all(r['status']=='PASS' and r['voxel_identity']=='True' for r in rr)
        r=rr[0]; refs[q,HYBRID]={**r,'BPP':r['INT8_BPP'],'original_points':refs[q,'FP32']['original_points']}
    assert len(refs)==8
    session=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    OUT.mkdir(parents=True,exist_ok=True); completed=OUT/'COMPLETED_ROUNDS'; completed.mkdir(exist_ok=True)
    config={'gpu_uuid':gpu,'runner_sha256':sha(__file__),'P3_sha256':P3SHA,'functional_sha256':qual['results_sha256'],'modes':MODES,'posQ':[8,512],'rounds':3,'seconds':10,'warmup':5}
    cp=OUT/'configuration.json'
    if cp.exists(): assert load(cp)==config,'Existing pilot configuration/GPU differs; do not pool across GPUs'
    else: save(cp,config)
    def validate_round(rec,rid,q,rep):
        assert rec['configuration']==config and rec['round_id']==rid and rec['posQ']==q and rec['round']==rep and len(rec['chains'])==4
        assert {r['mode'] for r in rec['chains']}==set(MODES)
        for r in rec['chains']:
            ref=refs[q,r['mode']]; assert r['bitstream_sha256']==ref['bitstream_sha256'] and r['geometry_sha256']==ref['geometry_sha256'] and r['gpu_uuid']==gpu
            assert r['status']=='PASS' and all(math.isfinite(r[k]) and r[k]>0 for k in ['encoder_energy_J','decoder_energy_J','total_energy_J','total_core_latency_ms','total_materialized_latency_ms','total_block_latency_ms'])
        return rec['chains']
    schedule=[(q,rep) for rep in range(1,4) for q in ([8,512] if rep%2 else [512,8])]
    new=0
    for q,rep in schedule:
        rid=f'Q{q}_R{rep:02d}'; done=completed/f'{rid}.json'
        if done.exists(): validate_round(load(done),rid,q,rep); print('REUSED',rid,flush=True); continue
        if a.max_new_rounds and new>=a.max_new_rounds: continue
        shift=(rep-1+(q==512))%4; order=MODES[shift:]+MODES[:shift]; chains=[]
        for position,mode in enumerate(order,1):
            work=Path('/content/INT8_ENERGY_PILOT_P3')/session/rid/mode; work.mkdir(parents=True)
            persist=OUT/'ATTEMPTS'/session/rid/mode; persist.mkdir(parents=True)
            ref=refs[q,mode]; reports={}
            for op in ['encoder','decoder']:
                print(rid,mode,op,flush=True)
                cmd=[str(PYTHON),'-u',str(Path(__file__).resolve()),'--worker','--work',str(work),'--mode',mode,'--posQ',str(q),'--operation',op,'--gpu-uuid',gpu]
                log=work/f'{op}.log'
                try:
                    with log.open('w') as f: result=subprocess.run(cmd,env=env,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,timeout=600)
                finally: shutil.copytree(work,persist,dirs_exist_ok=True)
                if result.returncode: print(log.read_text(errors='replace')[-10000:]); raise RuntimeError('Worker failed')
                r=load(work/f'{op}_energy.json'); assert r['precision']==mode and r['gpu_uuid']==gpu and r['energy_protocol']=='P3_CPU_MEMORY_OUTPUT'
                assert r['operation']==('compress' if op=='encoder' else 'decompress') and r['p3_source_sha256']==P3SHA
                assert r['samples']>0 and r['warmup_samples']==5 and r['block_duration_s']>=10 and r['repeated_disk_output'] is False and r['output_materialized_on_cpu'] is True
                for k in ['energy_gpu_J','core_latency_ms','materialized_latency_ms','block_latency_ms','average_power_W','peak_memory_MiB']:
                    assert math.isfinite(r[k]) and r[k]>0,k
                assert math.isclose(r['energy_gpu_J'],r['average_power_W']*r['block_latency_ms']/1000,rel_tol=1e-8)
                bit=work/'compressed/000001.ply.bin'; assert sha(bit)==ref['bitstream_sha256'] and bit.stat().st_size==int(ref['bitstream_bytes'])
                reports[op]=r
            scene=REPO/'data/kittidet_examples/000001.ply'; decoded=work/'decoded/000001.ply.bin.ply'
            v=subprocess.run([str(PYTHON),str(REPO/'verify_rd_geometry.py'),str(scene),str(decoded),str(q),'False'],env=env,cwd=REPO,capture_output=True,text=True,check=True)
            geo=json.loads(v.stdout.strip().splitlines()[-1]); assert geo['voxel_identity'] and geo['geometry_sha256']==ref['geometry_sha256'] and geo['decoded_voxels']==int(ref['decoded_voxels'])
            save(persist/'geometry.json',geo)
            e,d=reports['encoder'],reports['decoder']; n=geo['original_points']
            row={'round_id':rid,'round':rep,'posQ':q,'mode':mode,'session':session,'gpu_uuid':gpu,'execution_position':position,'BPP':bit.stat().st_size*8/n,'bitstream_sha256':sha(bit),'geometry_sha256':geo['geometry_sha256'],'status':'PASS'}
            for key,field in [('energy_J','energy_gpu_J'),('core_latency_ms','core_latency_ms'),('materialized_latency_ms','materialized_latency_ms'),('block_latency_ms','block_latency_ms')]:
                row['encoder_'+key]=e[field]; row['decoder_'+key]=d[field]; row['total_'+key]=e[field]+d[field]
            row['average_power_W']=row['total_energy_J']/(row['total_block_latency_ms']/1000); row['peak_memory_MiB']=max(e['peak_memory_MiB'],d['peak_memory_MiB']); row['core_FPS']=1000/row['total_core_latency_ms']; row['encoder_temp_C']=e['temperature_end_C']; row['decoder_temp_C']=d['temperature_end_C']
            chains.append(row); save(persist/'chain_result.json',row)
            print('CHAIN PASS | E(J)',round(row['total_energy_J'],6),'| core(ms)',round(row['total_core_latency_ms'],3),'| BPP',row['BPP'],flush=True)
        record={'configuration':config,'round_id':rid,'posQ':q,'round':rep,'chains':chains}; validate_round(record,rid,q,rep); save(done,record); new+=1; print('ROUND COMMITTED',rid,flush=True)
    rows=[]
    for q,rep in schedule:
        rid=f'Q{q}_R{rep:02d}'; p=completed/f'{rid}.json'
        if p.exists(): rows.extend(validate_round(load(p),rid,q,rep))
    writecsv(OUT/'chain_results.csv',rows)
    paired=[]
    for r in rows:
        if r['mode']==HYBRID:
            for b in [x for x in rows if x['round_id']==r['round_id'] and x['mode']!=HYBRID]:
                p={'round_id':r['round_id'],'posQ':r['posQ'],'reference_mode':b['mode'],'gpu_uuid':gpu}
                for k in ['total_energy_J','encoder_energy_J','decoder_energy_J','total_core_latency_ms','total_materialized_latency_ms','total_block_latency_ms','average_power_W','peak_memory_MiB']:
                    p[k+'_gain_percent']=100*(1-r[k]/b[k])
                paired.append(p)
    writecsv(OUT/'hybrid_paired_gains.csv',paired)
    for q in [8,512]:
        for mode in MODES:
            group=[r for r in rows if r['posQ']==q and r['mode']==mode]
            if group: print('SUMMARY',q,mode,'n',len(group),'mean E(J)',sum(r['total_energy_J'] for r in group)/len(group),'mean core(ms)',sum(r['total_core_latency_ms'] for r in group)/len(group))
    report={'status':'COMPLETE' if len(rows)==24 else 'PARTIAL','configuration':config,'chains':len(rows),'energy_blocks':2*len(rows),'hybrid_paired_comparisons':len(paired),'scope':'P3 GPU board energy; final output identity only in timed runs; prior functional CDF audit; not full-network INT8'}
    save(OUT/'pilot_report.json',report); print(json.dumps(report,indent=2)); print('Output:',OUT)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',action='store_true'); p.add_argument('--max-new-rounds',type=int,default=1); p.add_argument('--work',type=Path); p.add_argument('--mode',choices=MODES); p.add_argument('--posQ',type=int,choices=[8,512]); p.add_argument('--operation',choices=['encoder','decoder']); p.add_argument('--gpu-uuid'); a=p.parse_args(); assert a.max_new_rounds>=0
    if a.worker: worker(a)
    else: controller(a)
if __name__=='__main__': main()
