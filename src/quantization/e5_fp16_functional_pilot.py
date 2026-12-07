"""E5.2 functional-only pilot, reused audited RENO precision hooks.
Run with historical reno_env interpreter. No energy or latency measurements.
"""
import argparse, copy, csv, hashlib, importlib.util, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

MODES = ['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
PROF_SHA = '7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'
PILOT_SCENES = [('KITTI','004000'),('Ford','Ford_03_vox1mm-0200')]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(d,indent=2,allow_nan=False)); os.replace(tmp,p)


def load(p): return json.loads(Path(p).read_text())


def audited_sources(root, repo):
    mp=root/'runs/FP16_MODULAR_ENERGY'
    prof=mp/'TOOLS/measure_energy_modular_fp16.py'
    audit=mp/'SOURCE_AUDIT/20261202_195158_473853'
    assert sha(prof)==PROF_SHA
    spec=importlib.util.spec_from_file_location('historical_profiler',prof)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    _,hooks,_,_=m.check_sources(audit)
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(repo/name)==m.HASHES[name],name
    return hooks


def plans(root):
    base=root/'runs/FP16_10_SCENES'
    manifest=base/'FINAL_10_SCENES.csv'
    report=load(base/'scene_selection_report.json')
    assert report['status']=='COMPLETE' and sha(manifest)==report['manifest_sha256']
    with manifest.open(newline='') as f: scenes=list(csv.DictReader(f))
    assert len(scenes)==10
    with (base/'EXPERIMENT_PLAN/FULL_EXPERIMENT_PLAN.csv').open(newline='') as f: plan=list(csv.DictReader(f))
    assert len(plan)==350
    selected=[]
    for ds,scene in PILOT_SCENES:
        for mode in MODES:
            matches=[r for r in plan if (r['dataset'],r['scene'],int(r['posQ']),r['mode'])==(ds,scene,16,mode)]
            assert len(matches)==1 and matches[0]['functional_status']=='PENDING'
            r=matches[0]; s=next(s for s in scenes if s['dataset']==ds and s['scene']==scene)
            assert r['input_sha256']==s['file_sha256'] and r['input_path']==s['path']
            assert r['checkpoint']==s['checkpoint'] and r['is_data_pre_quantized']==s['is_data_pre_quantized']
            assert (r['is_data_pre_quantized']=='True')==(ds=='Ford')
            assert sha(r['input_path'])==r['input_sha256'] and sha(r['checkpoint'])==r['checkpoint_sha256']
            r['original_points']=int(s['original_points']); selected.append(r)
    return selected


def worker(a):
    root,repo,work=a.root.resolve(),a.repo.resolve(),a.work.resolve()
    row=load(work/'configuration.json')
    assert row['script_sha256']==sha(__file__) and row['gpu_uuid']==a.gpu_uuid
    mode=row['mode']; q=int(row['posQ']); scene=Path(row['input_path']); ckpt=Path(row['checkpoint'])
    assert mode in MODES and q==16 and (row['dataset'],row['scene']) in PILOT_SCENES
    assert sha(scene)==row['input_sha256'] and sha(ckpt)==row['checkpoint_sha256']
    hooks=audited_sources(root,repo)
    sys.path.insert(0,str(repo)); os.chdir(repo)
    import torch, torchac, pynvml as nv
    from network import Network
    assert torch.__version__=='2.2.1+cu118' and torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 'T4' in torch.cuda.get_device_name(0) and os.environ.get('CUDA_VISIBLE_DEVICES')==a.gpu_uuid
    nv.nvmlInit(); uid=nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByUUID(a.gpu_uuid)); nv.nvmlShutdown()
    if isinstance(uid,bytes): uid=uid.decode()
    assert uid==a.gpu_uuid
    from torchsparse.utils.tensor_cache import get_tensor_cache_mode, TensorCacheMode
    assert get_tensor_cache_mode()==TensorCacheMode.SEPARATE_TENSOR_CACHE
    original_init=Network.__init__; handles=[]; active=False; cdfs=[]; weights={}
    ns={'torch':torch,'copy':copy,'Network':Network,'original_init':original_init,'handles':handles,'MODE':mode}
    exec(compile(hooks,'audited_precision_hooks','exec'),ns); Network.__init__=ns['patched_init']
    targets={'FP32':[], 'FP16_SELECTIVE_A':['prior_resnet'], 'FP16_SELECTIVE_B':['target_resnet'], 'FP16_SELECTIVE_C':['prior_resnet','target_resnet'], 'FP16_GLOBAL_PROTECTED':['prior_resnet','target_resnet','prior_embedding','target_embedding','pred_head_s0','pred_head_s1','pred_head_s1_emb']}[mode]
    def inspect_weights(net):
        for name,p in net.named_parameters():
            expected=torch.float16 if name.split('.')[0] in targets else torch.float32
            assert p.dtype==expected and p.is_cuda,(name,p.dtype,expected)
            weights[name]=str(p.dtype)
        assert weights
    def begin():
        nonlocal active
        assert not active; active=True
    def end():
        nonlocal active
        assert active; active=False
    def th(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    enc_orig=torchac.encode_int16_normalized_cdf; dec_orig=torchac.decode_int16_normalized_cdf
    bit=work/'compressed'/f'{scene.name}.bin'; decoded=work/'decoded'/f'{scene.name}.bin.ply'
    expected=[]
    if a.operation=='decoder':
        er=load(work/'encoder_report.json'); expected=load(work/'encoder_cdf.json')
        assert er['status']=='PASS' and er['gpu_uuid']==uid and er['mode']==mode and er['posQ']==q and er['input_sha256']==row['input_sha256'] and er['checkpoint_sha256']==row['checkpoint_sha256']
        assert sha(bit)==er['bitstream_sha256'] and len(expected)==er['cdf_calls'] and len(expected)>0
    def record(cdf):
        assert active and cdf.dtype==torch.int16 and not cdf.is_cuda
        return {'index':len(cdfs),'shape':list(cdf.shape),'dtype':str(cdf.dtype),'cdf_sha256':th(cdf)}
    def enc(cdf,symbols,*args,**kwargs):
        r=record(cdf); r['symbol_sha256']=th(symbols); out=enc_orig(cdf,symbols,*args,**kwargs); cdfs.append(r); return out
    def dec(cdf,stream,*args,**kwargs):
        r=record(cdf); i=r['index']; assert i<len(expected) and all(r[k]==expected[i][k] for k in r),('CDF mismatch before decode',i)
        out=dec_orig(cdf,stream,*args,**kwargs); r['symbol_sha256']=th(out); assert r==expected[i],('Symbol mismatch',i); cdfs.append(r); return out
    script=repo/('compress.py' if a.operation=='encoder' else 'decompress.py'); source=script.read_text(); prefix='enc' if a.operation=='encoder' else 'dec'
    changes={'net.cuda().eval()':'net.cuda().eval(); inspect_weights(net)',prefix+'_time_start = time.time()':prefix+'_time_start = time.time(); audit_begin()',prefix+'_time_end = time.time()':'audit_end(); '+prefix+'_time_end = time.time()'}
    for old,new in changes.items():
        assert source.count(old)==1,old; source=source.replace(old,new)
    bit.parent.mkdir(exist_ok=True); decoded.parent.mkdir(exist_ok=True)
    sys.argv=[str(script),f'--ckpt={ckpt}']
    if a.operation=='encoder': sys.argv += [f'--input_glob={scene}',f'--output_folder={bit.parent}',f'--posQ={q}']
    else: sys.argv += [f'--input_glob={bit}',f'--output_folder={decoded.parent}']
    # argparse type=bool in native scripts: never pass a string "False".
    if row['is_data_pre_quantized']=='True': sys.argv.append('--is_data_pre_quantized=True')
    torchac.encode_int16_normalized_cdf=enc; torchac.decode_int16_normalized_cdf=dec
    try:
        with torch.no_grad():
            exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script),'inspect_weights':inspect_weights,'audit_begin':begin,'audit_end':end})
        torch.cuda.synchronize(); assert not active and len(cdfs)>0 and len(cdfs)%2==0
        geom=None
        if a.operation=='decoder':
            assert cdfs==expected and weights==er['weights']
            check=subprocess.run([sys.executable,str(repo/'verify_rd_geometry.py'),str(scene),str(decoded),str(q),row['is_data_pre_quantized']],capture_output=True,text=True,check=True,timeout=120)
            geom=json.loads(check.stdout.strip().splitlines()[-1]); assert geom['voxel_identity'] and geom['original_points']==row['original_points']
        import kit.io as io
        n=len(io.read_points(str(scene))); assert n==row['original_points']
        assert sha(scene)==row['input_sha256'] and sha(ckpt)==row['checkpoint_sha256']
        save(work/f'{a.operation}_cdf.json',cdfs)
        report={**row,'status':'PASS','operation':a.operation,'bitstream_sha256':sha(bit),'bitstream_bytes':bit.stat().st_size,'BPP':bit.stat().st_size*8/n,'cdf_calls':len(cdfs),'cdf_symbol_identity':True if geom else None,'geometry':geom,'weights':weights,'energy_measured':False,'native_latency_measured':False}
        if geom: report['reconstruction_sha256']=sha(decoded)
        save(work/f'{a.operation}_report.json',report)
        print('FUNCTIONAL PASS',a.operation,mode,flush=True)
    finally:
        Network.__init__=original_init; torchac.encode_int16_normalized_cdf=enc_orig; torchac.decode_int16_normalized_cdf=dec_orig


def run(a):
    root,repo=a.root.resolve(),a.repo.resolve(); rows=plans(root); audited_sources(root,repo)
    base=root/'runs/FP16_10_SCENES/FUNCTIONAL_PILOT_Q16'; base.mkdir(parents=True,exist_ok=True)
    # All jobs within a pilot use one physical GPU. No mixing partial campaigns.
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=a.gpu_uuid
    config={'script_sha256':sha(__file__),'gpu_uuid':a.gpu_uuid,'rows':rows,'profiler_sha256':PROF_SHA}
    cfg=base/'configuration.json'
    if cfg.exists(): assert load(cfg)==config,'Existing pilot differs: preserve it and inspect configuration before resuming.'
    else: save(cfg,config)
    results=[]
    for row in rows:
        job=base/'JOBS'/row['dataset']/row['scene']/row['mode']
        row={**row,'script_sha256':sha(__file__),'gpu_uuid':a.gpu_uuid,'posQ':int(row['posQ'])}
        marker=job/'completed.json'
        if marker.exists():
            result=load(marker); w=Path(result['artifact_directory']); assert load(w/'configuration.json')==row
            for name,digest in result['artifact_sha256'].items(): assert sha(w/name)==digest,name
            print('REUSE',row['scene'],row['mode'],flush=True)
        else:
            w=job/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'); w.mkdir(parents=True)
            save(w/'configuration.json',row)
            for op in ('encoder','decoder'):
                cmd=[sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--repo',str(repo),'--gpu-uuid',a.gpu_uuid,'--work',str(w),'--operation',op]
                log=w/f'{op}.log'
                with log.open('w') as f:
                    proc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
                if proc.returncode:
                    print(log.read_text(errors='replace')[-5000:]); raise RuntimeError(f'Failed: {log}')
            e=load(w/'encoder_report.json'); d=load(w/'decoder_report.json'); geom=d['geometry']
            assert e['status']==d['status']=='PASS' and d['cdf_symbol_identity'] and geom['voxel_identity']
            assert e['bitstream_sha256']==d['bitstream_sha256'] and e['cdf_calls']==d['cdf_calls']
            names=['encoder_report.json','decoder_report.json','encoder_cdf.json','decoder_cdf.json',f'compressed/{Path(row["input_path"]).name}.bin',f'decoded/{Path(row["input_path"]).name}.bin.ply']
            result={**row,'status':'PASS','cdf_identity':True,'symbol_identity':True,'voxel_identity':True,'geometry_sha256':geom['geometry_sha256'],'bitstream_sha256':d['bitstream_sha256'],'bitstream_bytes':d['bitstream_bytes'],'BPP':d['BPP'],'cdf_calls':d['cdf_calls'],'artifact_directory':str(w),'artifact_sha256':{n:sha(w/n) for n in names}}
            save(marker,result)
        # Compare each mode against the FP32 pilot reference for that scene.
        baselines=[r for r in results if r['scene']==row['scene'] and r['dataset']==row['dataset'] and r['mode']=='FP32']
        if row['mode']!='FP32': assert len(baselines)==1 and result['geometry_sha256']==baselines[0]['geometry_sha256']
        results.append(result)
        print(f"[{len(results)}/10] {row['dataset']} {row['scene']} {row['mode']} | BPP={result['BPP']:.8f} | geometry/CDF/symbol PASS",flush=True)
    assert len(results)==10
    table=base/'functional_results.csv'; cols=['dataset','scene','posQ','mode','original_points','BPP','bitstream_bytes','bitstream_sha256','geometry_sha256','cdf_calls','cdf_identity','symbol_identity','voxel_identity','input_sha256','checkpoint_sha256','gpu_uuid','artifact_directory','status']
    with table.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); writer.writeheader(); writer.writerows(results)
    report={'status':'COMPLETE','validated_chains':10,'validated_operations':20,'geometry_identity':True,'cdf_identity':True,'symbol_identity':True,'gpu_uuid':a.gpu_uuid,'results_sha256':sha(table),'script_sha256':sha(__file__),'energy_measurements':0}
    save(base/'pilot_report.json',report); print(json.dumps(report,indent=2)); print('Output:',base)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--repo',type=Path,required=True); p.add_argument('--gpu-uuid',required=True); p.add_argument('--work',type=Path); p.add_argument('--operation',choices=['encoder','decoder']); a=p.parse_args()
    if a.operation: assert a.work; worker(a)
    else: run(a)
if __name__=='__main__': main()
