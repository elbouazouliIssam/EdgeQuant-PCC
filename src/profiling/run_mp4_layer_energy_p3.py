"""MP.4.2: matched end-to-end single-convolution FP16 ablation, original P3 protocol."""
import argparse, csv, hashlib, importlib.util, json, math, os, random, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path('/content/drive/MyDrive/EdgeQuant-PCC/RENO-main')
MP=ROOT/'runs/FP16_MODULAR_ENERGY'
AUDIT=MP/'SOURCE_AUDIT/20261202_195158_473853'
TOOLS=MP/'TOOLS'
REPO=Path('/content/RENO-main')
PYTHON=Path('/content/reno_env/bin/python')
PROFILER=TOOLS/'measure_energy_modular_fp16.py'
QUAL=TOOLS/'mp4_layer_qualification.py'
FUNC=MP/'LAYERWISE_QUANTIZATION/FUNCTIONAL_SCREEN_Q16'
OUT=MP/'LAYERWISE_QUANTIZATION/ENERGY_SCREEN_Q16_P3'
P3SHA='3a13dda8b83b94629a36b54c5a0f9ae043f8ba538072079123adef2fbf912607'
QUALSHA='5aa9684b75fa745d2db3abecd18e54058614c3f1c63a40089ad337ec36e39c10'
PROFSHA='7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'
INPUT_SHA='4bc31e2e7357dce2ba2cf4cd7762519b6432af55d55a2e0e29f3341c2f20b997'
CKPT_SHA='bfdd9472b641d0d3135b5ea92e13c8d41fd6748eaf171a2c7c5e59fec6623811'
LAYERS=[f'{b}.{s}' for b in ['prior_resnet','target_resnet'] for s in ['0','2.conv0','2.conv1','3.conv0','3.conv1']]
LAYER_MAP={f'FP16_L{i:02d}':n for i,n in enumerate(LAYERS,1)}
MODES=['FP32','FP16_SELECTIVE_C']+list(LAYER_MAP)
SCENE=REPO/'data/kittidet_examples/000001.ply'
CKPT=REPO/'model/KITTIDetection/ckpt.pt'
Q=16; REPS=3
METRICS=['encoder_energy_J','decoder_energy_J','total_energy_J','encoder_core_latency_ms','decoder_core_latency_ms','total_core_latency_ms','total_materialized_latency_ms','total_block_latency_ms','average_power_W','peak_memory_MiB','BPP']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2,allow_nan=False)); os.replace(tmp,p)
def module(p):
    spec=importlib.util.spec_from_file_location(p.stem,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def readcsv(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))
def writecsv(p,rows):
    if not rows: return
    p=Path(p); tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)
def selected(mode): return LAYERS if mode=='FP16_SELECTIVE_C' else ([LAYER_MAP[mode]] if mode in LAYER_MAP else [])

def patched_p3(source,mode):
    # For FP32/C preserve the historical initialization exactly. For one layer,
    # start with FP32 and install the same pre/post hooks used in MP.4.1.
    if mode in LAYER_MAP:
        marker='Network.__init__ = patched_init'
        assert source.count(marker)==1
        replacement='''def mp4_init(self, *a, **kw):
    patched_init(self, *a, **kw)
    layer = dict(self.named_modules())[MP4_LAYER]
    from torchsparse import nn as spnn
    assert isinstance(layer, spnn.Conv3d)
    layer.half()
    handles.append(layer.register_forward_pre_hook(pre_hook))
    handles.append(layer.register_forward_hook(post_hook))

Network.__init__ = mp4_init'''
        source=source.replace(marker,replacement,1)
    # Weight audit once, after load_state_dict/cuda, before warmup/timing.
    marker='source = _p3_patch_source(source, mode)'
    assert source.count(marker)==1
    source=source.replace(marker,marker+'\nassert source.count("net.cuda().eval()") == 1\nsource = source.replace("net.cuda().eval()", "net.cuda().eval(); mp4_audit(net)")',1)
    compile(source,'P3','exec'); return source

def check_files(audit=AUDIT,profiler=PROFILER,qual=QUAL):
    assert sha(profiler)==PROFSHA and sha(qual)==QUALSHA
    m=module(profiler); m.check_sources(audit)
    q=module(qual); assert q.LAYER_NAMES==LAYERS and q.LAYER_MODES==LAYER_MAP and q.INPUT_SHA==INPUT_SHA and q.CHECKPOINT_SHA==CKPT_SHA
    p3=audit/'SOURCES/measure_energy_precision_p3.py'; assert sha(p3)==P3SHA
    for mode in MODES: patched_p3(p3.read_text(),mode)
    return m

def check_repo(audited):
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(REPO/name)==audited.HASHES[name],name
    assert sha(SCENE)==INPUT_SHA and sha(CKPT)==CKPT_SHA

def references():
    report=load(FUNC/'functional_screen_report.json')
    assert report['status']=='COMPLETE' and report['validated_chains']==12 and report['single_layer_candidates']==10 and report['posQ']==Q and report['scene']=='000001'
    assert report['script_sha256']==QUALSHA and report['results_sha256']==sha(FUNC/'functional_results.csv')
    assert all(report[k] is True for k in ['geometry_identity','cdf_identity','symbol_identity'])
    refs={}
    for r in readcsv(FUNC/'functional_results.csv'):
        m=r['mode']; assert m in MODES and m not in refs and int(r['posQ'])==Q
        assert r['status']=='PASS' and all(r[k]=='True' for k in ['cdf_identity','symbol_identity','voxel_identity'])
        assert int(r['FP16_layer_count'])==len(selected(m))
        path=Path(r['artifact_directory']); e=load(path/'encoder_report.json'); d=load(path/'decoder_report.json')
        for op,rec in [('encoder',e),('decoder',d)]:
            assert rec['status']=='PASS' and rec['operation']==op and rec['mode']==m and rec['scene']=='000001' and rec['posQ']==Q
            assert rec['input_sha256']==INPUT_SHA and rec['checkpoint_sha256']==CKPT_SHA and rec['script_sha256']==QUALSHA
            assert rec['selected_layers']==sorted(selected(m)) and rec['bitstream_sha256']==r['bitstream_sha256']
            assert math.isclose(rec['BPP'],float(r['BPP']),rel_tol=1e-12)
            assert rec['cdf_calls']==20
        assert e['layers']==d['layers'] and d['cdf_symbol_identity'] is True
        assert load(path/'encoder_cdf.json')==load(path/'decoder_cdf.json')
        assert d['geometry']['voxel_identity'] and d['geometry']['geometry_sha256']==r['geometry_sha256']
        assert sha(path/'compressed/000001.ply.bin')==r['bitstream_sha256']
        refs[m]={**r,'bitstream_bytes':e['bitstream_bytes'],'original_points':e['original_points'],'decoded_voxels':d['geometry']['decoded_voxels'],'layers':e['layers']}
    assert set(refs)==set(MODES) and len({r['geometry_sha256'] for r in refs.values()})==1
    return report,refs

def worker(a):
    audited=check_files(); check_repo(audited)
    sys.path.insert(0,str(REPO)); os.chdir(REPO)
    import torch
    import pynvml as nv
    from torchsparse import nn as spnn
    assert torch.__version__=='2.2.1+cu118' and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert os.environ['CUDA_VISIBLE_DEVICES']==a.gpu_uuid
    nv.nvmlInit()
    try:
        uid=nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(0)); uid=uid.decode() if isinstance(uid,bytes) else uid
        assert uid==a.gpu_uuid,'P3 NVML index 0 mismatch'
    finally: nv.nvmlShutdown()
    chosen=selected(a.mode); observed={}
    def mp4_audit(net):
        convs={n:m for n,m in net.named_modules() if isinstance(m,spnn.Conv3d)}
        assert set(convs)==set(LAYERS)|{'fog.conv'}
        for name,p in net.named_parameters():
            half=any(name.startswith(n+'.') for n in chosen)
            assert p.dtype==(torch.float16 if half else torch.float32),name
        for name in LAYERS:
            m=convs[name]; dtype=torch.float16 if name in chosen else torch.float32
            assert m.kernel.dtype==dtype and m.kernel.is_cuda
            observed[name]={'weight_dtype':str(dtype),'kernel_shape':list(m.kernel.shape),'kernel_sha256':hashlib.sha256(m.kernel.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),'parameter_count':sum(p.numel() for p in m.parameters())}
        print('MP4 weight audit PASS:',chosen,flush=True)
    work=a.work.resolve(); work.mkdir(parents=True,exist_ok=True)
    assert not (work/f'{a.operation}_energy.json').exists()
    bit=work/'compressed/000001.ply.bin'; dec=work/'decoded'; bit.parent.mkdir(exist_ok=True); dec.mkdir(exist_ok=True)
    op='compress' if a.operation=='encoder' else 'decompress'
    p3mode='FP32' if a.mode in LAYER_MAP else a.mode
    sys.argv=[str(REPO/'measure_energy_precision_p3.py'),p3mode,op,f'--ckpt={CKPT}']
    if op=='compress': sys.argv.extend([f'--input_glob={SCENE}',f'--output_folder={bit.parent}',f'--posQ={Q}'])
    else: sys.argv.extend([f'--input_glob={bit}',f'--output_folder={dec}'])
    source=patched_p3((AUDIT/'SOURCES/measure_energy_precision_p3.py').read_text(),a.mode)
    ns={'__name__':'__main__','__file__':str(REPO/'measure_energy_precision_p3.py'),'MP4_LAYER':LAYER_MAP.get(a.mode),'mp4_audit':mp4_audit}
    exec(compile(source,ns['__file__'],'exec'),ns)
    r=ns['result']; r.update(precision=a.mode,p3_source_sha256=P3SHA,selected_layers=chosen,layers=observed,input_sha256=INPUT_SHA,checkpoint_sha256=CKPT_SHA)
    if isinstance(r['gpu_uuid'],bytes): r['gpu_uuid']=r['gpu_uuid'].decode()
    assert r['gpu_uuid']==a.gpu_uuid and len(observed)==10
    save(work/f'{a.operation}_energy.json',r)

def order(rep):
    # Predefined deterministic permutation; reverse in round 2, rotate in round 3.
    a=MODES.copy(); random.Random(20261203).shuffle(a)
    return a if rep==1 else (list(reversed(a)) if rep==2 else a[6:]+a[:6])

def controller(a):
    audited=check_files(); check_repo(audited); qual,refs=references()
    restore=load(load(MP/'LATEST_GPU_RESTORATION.json')['report_path']); assert restore['status']=='PASS'
    gpu=restore['gpu_uuid']; env=os.environ.copy(); env.update(restore['environment_variables']); env['CUDA_VISIBLE_DEVICES']=gpu
    assert PYTHON.is_file() and gpu in subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    session=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    OUT.mkdir(parents=True,exist_ok=True); completed=OUT/'COMPLETED_ROUNDS'; completed.mkdir(exist_ok=True)
    config={'runner_sha256':sha(__file__),'P3_sha256':P3SHA,'functional_sha256':qual['results_sha256'],'qualification_sha256':QUALSHA,'input_sha256':INPUT_SHA,'checkpoint_sha256':CKPT_SHA,'modes':MODES,'scene':'000001','posQ':Q,'rounds':REPS,'seconds':10,'warmup':5,'orders':[order(r) for r in range(1,REPS+1)],'gpu_policy':'same GPU and session within round; qualified T4 across rounds; report UUIDs'}
    cp=OUT/'configuration.json'
    if cp.exists(): assert load(cp)==config,'Existing configuration differs'
    else: save(cp,config)
    def validate(rec,rep):
        assert rec['configuration']==config and rec['round']==rep and len(rec['chains'])==len(MODES)
        assert [r['mode'] for r in rec['chains']]==order(rep)
        assert len({r['gpu_uuid'] for r in rec['chains']})==1 and len({r['session'] for r in rec['chains']})==1
        for r in rec['chains']:
            ref=refs[r['mode']]; assert r['status']=='PASS' and r['round']==rep and r['scene']=='000001' and r['posQ']==Q
            assert r['bitstream_sha256']==ref['bitstream_sha256'] and r['geometry_sha256']==ref['geometry_sha256']
            assert math.isclose(r['BPP'],float(ref['BPP']),rel_tol=1e-12)
            assert all(math.isfinite(r[k]) and r[k]>0 for k in METRICS)
            assert math.isclose(r['total_energy_J'],r['encoder_energy_J']+r['decoder_energy_J'],rel_tol=1e-10)
        return rec['chains']
    def consolidate():
        rows=[]; pairs=[]
        for rep in range(1,REPS+1):
            p=completed/f'R{rep:02d}.json'
            if not p.exists(): continue
            group=validate(load(p),rep); rows.extend(group); by={r['mode']:r for r in group}
            for ref,candidates in [('FP32',MODES[1:]),('FP16_SELECTIVE_C',list(LAYER_MAP))]:
                for cand in candidates:
                    b,r=by[ref],by[cand]
                    p={'round':rep,'scene':'000001','posQ':Q,'gpu_uuid':b['gpu_uuid'],'session':b['session'],'reference_mode':ref,'candidate_mode':cand}
                    p.update({k+'_gain_percent':100*(1-r[k]/b[k]) for k in METRICS}); pairs.append(p)
        writecsv(OUT/'chain_results.csv',rows); writecsv(OUT/'paired_gains.csv',pairs)
        report={'status':'COMPLETE' if len(rows)==36 else 'PARTIAL','configuration':config,'completed_rounds':len(rows)//12,'chains':len(rows),'energy_blocks':2*len(rows),'paired_comparisons':len(pairs),'gpu_uuids':sorted({r['gpu_uuid'] for r in rows}),'results_sha256':sha(OUT/'chain_results.csv') if rows else None,'paired_sha256':sha(OUT/'paired_gains.csv') if pairs else None,'scope':'P3 GPU board energy per sample; encoder and decoder measured separately; final bitstream/geometry identity; prior CDF qualification; exploratory single-layer effects, not isolated layer energy'}
        save(OUT/'layer_energy_report.json',report)
        print('COMPLETED ROUNDS',report['completed_rounds'],'/3 | chains',len(rows),'/36',flush=True)
        return report
    consolidate(); new=0
    for rep in range(1,REPS+1):
        rid=f'R{rep:02d}'; done=completed/f'{rid}.json'
        if done.exists(): validate(load(done),rep); print('REUSED',rid,flush=True); continue
        if a.max_new_rounds and new>=a.max_new_rounds: break
        chains=[]
        for position,mode in enumerate(order(rep),1):
            work=Path('/content/MP4_ENERGY_P3')/session/rid/mode; work.mkdir(parents=True)
            persist=OUT/'ATTEMPTS'/session/rid/mode; persist.mkdir(parents=True)
            ref=refs[mode]; reports={}
            bit=work/'compressed/000001.ply.bin'; dec=work/'decoded/000001.ply.bin.ply'
            for op in ['encoder','decoder']:
                print(rid,position,'/12',mode,op,flush=True)
                cmd=[str(PYTHON),'-u',str(Path(__file__).resolve()),'--worker','--work',str(work),'--mode',mode,'--operation',op,'--gpu-uuid',gpu]
                log=work/f'{op}.log'
                try:
                    with log.open('w') as f: result=subprocess.run(cmd,env=env,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,timeout=600)
                finally: shutil.copytree(work,persist,dirs_exist_ok=True)
                if result.returncode: print(log.read_text(errors='replace')[-12000:]); raise RuntimeError('Worker failed')
                r=load(work/f'{op}_energy.json'); assert r['precision']==mode and r['gpu_uuid']==gpu and r['energy_protocol']=='P3_CPU_MEMORY_OUTPUT'
                assert r['operation']==('compress' if op=='encoder' else 'decompress') and r['p3_source_sha256']==P3SHA
                assert r['layers']==ref['layers'] and r['selected_layers']==selected(mode)
                assert r['samples']>0 and r['warmup_samples']==5 and r['block_duration_s']>=10 and r['repeated_disk_output'] is False and r['output_materialized_on_cpu'] is True
                for k in ['energy_gpu_J','core_latency_ms','materialized_latency_ms','block_latency_ms','average_power_W','peak_memory_MiB']:
                    assert math.isfinite(r[k]) and r[k]>0,k
                assert math.isclose(r['energy_gpu_J'],r['average_power_W']*r['block_latency_ms']/1000,rel_tol=1e-8)
                assert sha(bit)==ref['bitstream_sha256'] and bit.stat().st_size==ref['bitstream_bytes']
                reports[op]=r
            v=subprocess.run([str(PYTHON),str(REPO/'verify_rd_geometry.py'),str(SCENE),str(dec),str(Q),'False'],env=env,cwd=REPO,capture_output=True,text=True,check=True)
            geo=json.loads(v.stdout.strip().splitlines()[-1]); assert geo['voxel_identity'] and geo['geometry_sha256']==ref['geometry_sha256'] and geo['decoded_voxels']==ref['decoded_voxels'] and geo['original_points']==ref['original_points']
            save(persist/'geometry.json',geo)
            e,d=reports['encoder'],reports['decoder']; n=geo['original_points']
            row={'round_id':rid,'round':rep,'scene':'000001','posQ':Q,'mode':mode,'selected_layers':', '.join(selected(mode)),'session':session,'gpu_uuid':gpu,'execution_position':position,'BPP':bit.stat().st_size*8/n,'bitstream_sha256':sha(bit),'geometry_sha256':geo['geometry_sha256'],'status':'PASS','artifact_directory':str(persist)}
            for key,field in [('energy_J','energy_gpu_J'),('core_latency_ms','core_latency_ms'),('materialized_latency_ms','materialized_latency_ms'),('block_latency_ms','block_latency_ms')]:
                row['encoder_'+key]=e[field]; row['decoder_'+key]=d[field]; row['total_'+key]=e[field]+d[field]
            row['average_power_W']=row['total_energy_J']/(row['total_block_latency_ms']/1000); row['peak_memory_MiB']=max(e['peak_memory_MiB'],d['peak_memory_MiB']); row['core_FPS']=1000/row['total_core_latency_ms']; row['encoder_temp_C']=e['temperature_end_C']; row['decoder_temp_C']=d['temperature_end_C']
            chains.append(row); save(persist/'chain_result.json',row)
            print('CHAIN PASS | E(J)',round(row['total_energy_J'],6),'| core(ms)',round(row['total_core_latency_ms'],3),'| BPP',row['BPP'],flush=True)
        rec={'configuration':config,'round':rep,'chains':chains}; validate(rec,rep); save(done,rec); new+=1; print('ROUND COMMITTED',rid,flush=True); consolidate()
    report=consolidate(); print(json.dumps(report,indent=2)); print('Output:',OUT)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',action='store_true'); p.add_argument('--max-new-rounds',type=int,default=1); p.add_argument('--work',type=Path); p.add_argument('--mode',choices=MODES); p.add_argument('--operation',choices=['encoder','decoder']); p.add_argument('--gpu-uuid'); a=p.parse_args(); assert a.max_new_rounds>=0
    if a.worker: worker(a)
    else: controller(a)
if __name__=='__main__': main()
