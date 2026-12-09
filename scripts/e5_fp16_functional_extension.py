"""E5.3 functional-only extension, reused audited RENO precision hooks.
Run with historical reno_env interpreter. No energy or latency measurements.
"""
import argparse, copy, csv, hashlib, importlib.util, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

MODES = ['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
PROF_SHA = '7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'
Q = [8,16,32,64,128,256,512]
PILOT_SHA = '3a513e48adcc88595e44c13a3005b1c7a5c36c40b16b394a41e646fa53d62608'
PILOT_RESULTS_SHA = '1edef673ab448a90fc69cd87023459bf209dde0ed6bbd9c34cb403d52691f0a3'
MAIN_SHA = '3e6d90cf0db964fc45c3cd95dfd16113c3498cb21c574df032774c75744e832f'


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


def read_csv(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))

def key(r): return (r['dataset'],r['scene'],int(r['posQ']),r['mode'])

def index(rows):
    d={key(r):r for r in rows}; assert len(d)==len(rows), 'Duplicate configuration'; return d

def plans(root):
    base=root/'runs/FP16_10_SCENES'; manifest=base/'FINAL_10_SCENES.csv'
    rep=load(base/'scene_selection_report.json'); assert rep['status']=='COMPLETE' and sha(manifest)==rep['manifest_sha256']
    scenes=read_csv(manifest); sm={(r['dataset'],r['scene']):r for r in scenes}; assert len(scenes)==len(sm)==10
    planpath=base/'EXPERIMENT_PLAN/FULL_EXPERIMENT_PLAN.csv'; plan=index(read_csv(planpath)); assert len(plan)==350
    assert set(plan)=={(d,s,q,m) for d,s in sm for q in Q for m in MODES}
    for (d,s),r in sm.items():
        assert sha(r['path'])==r['file_sha256'] and sha(r['reference_path'])==r['reference_sha256']
    for k,r in plan.items():
        scene=sm[k[:2]]
        for a,b in [('input_path','path'),('input_sha256','file_sha256'),('checkpoint','checkpoint'),('is_data_pre_quantized','is_data_pre_quantized')]: assert r[a]==scene[b],(k,a)
        assert (r['is_data_pre_quantized']=='True')==(k[0]=='Ford')
        assert sha(r['checkpoint'])==r['checkpoint_sha256']
        r['original_points']=int(scene['original_points']); r['posQ']=k[2]
    mainpath=root/'runs/FP16_ENERGY_BATCH/HARMONIZED_PROTOCOL/ALL_FP16_FUNCTIONAL_REFERENCES.csv'
    assert sha(mainpath)==MAIN_SHA; historical=read_csv(mainpath); assert len(historical)==140
    vbase=root/'runs/INDEPENDENT_VALIDATION/FUNCTIONAL_VALIDATION'; vp=vbase/'functional_results.csv'; vr=load(vbase/'functional_validation_report.json')
    assert vr['status']=='COMPLETE' and sha(vp)==vr['results_sha256']
    val=[dict(r,dataset='KITTI') for r in read_csv(vp) if r['mode'] in MODES]; assert len(val)==18
    pb=base/'FUNCTIONAL_PILOT_Q16'; pr=load(pb/'pilot_report.json'); pp=pb/'functional_results.csv'
    assert pr['status']=='COMPLETE' and pr['script_sha256']==PILOT_SHA and sha(pp)==pr['results_sha256']==PILOT_RESULTS_SHA
    pilot=read_csv(pp); assert len(pilot)==10
    pilot_keys=set(index(pilot)); refs=index(historical+val+pilot); assert len(refs)==168
    for k,r in refs.items():
        assert k in plan and r['status']=='PASS' and all(str(r[f]).lower()=='true' for f in ['cdf_identity','symbol_identity','voxel_identity'])
        if k in pilot_keys: assert plan[k]['functional_status']=='PENDING' and r['input_sha256']==plan[k]['input_sha256'] and r['checkpoint_sha256']==plan[k]['checkpoint_sha256']
        else:
            assert plan[k]['functional_status']=='REUSE'
            for f in ['geometry_sha256','bitstream_sha256']: assert r[f]==plan[k][f]
    for k,r in refs.items(): assert r['geometry_sha256']==refs[(*k[:3],'FP32')]['geometry_sha256']
    pending=[r for k,r in sorted(plan.items(),key=lambda x:(x[0][:3],MODES.index(x[0][3]))) if k not in refs]
    assert len(pending)==182 and all(r['functional_status']=='PENDING' for r in pending)
    provenance={'manifest_sha256':sha(manifest),'plan_sha256':sha(planpath),'main_reference_sha256':sha(mainpath),'independent_reference_sha256':sha(vp),'pilot_reference_sha256':sha(pp),'script_sha256':sha(__file__)}
    return pending,refs,plan,provenance


def worker(a):
    root,repo,work=a.root.resolve(),a.repo.resolve(),a.work.resolve()
    row=load(work/'configuration.json')
    assert row['script_sha256']==sha(__file__) and row['gpu_uuid']==a.gpu_uuid
    mode=row['mode']; q=int(row['posQ']); scene=Path(row['input_path']); ckpt=Path(row['checkpoint'])
    assert mode in MODES and q in Q and row['dataset'] in ('KITTI','Ford')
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


def atomic_csv(path, rows, cols):
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    os.replace(tmp,path)


def run(a):
    root,repo=a.root.resolve(),a.repo.resolve(); rows,refs,plan,prov=plans(root); audited_sources(root,repo)
    base=root/'runs/FP16_10_SCENES/FUNCTIONAL_EXTENSION'; base.mkdir(parents=True,exist_ok=True)
    cfg=base/'configuration.json'; config={**prov,'rows':rows,'profiler_sha256':PROF_SHA}
    if cfg.exists(): assert load(cfg)==config,'Existing configuration differs; preserve previous results.'
    else: save(cfg,config)
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=a.gpu_uuid; env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
    results=[]; allrefs=dict(refs); new_count=0
    cols=['dataset','scene','posQ','mode','original_points','BPP','bitstream_bytes','bitstream_sha256','geometry_sha256','cdf_calls','cdf_identity','symbol_identity','voxel_identity','fp32_geometry_identity','input_sha256','checkpoint_sha256','gpu_uuid','artifact_directory','status','reference_origin','delta_BPP_percent']
    def baseline_check(r):
        k=key(r); assert r['status']=='PASS' and all(r[f] is True for f in ['cdf_identity','symbol_identity','voxel_identity'])
        baseline=r if k[3]=='FP32' else allrefs[(*k[:3],'FP32')]
        assert r['geometry_sha256']==baseline['geometry_sha256'],('FP32 geometry mismatch',k)
        r['fp32_geometry_identity']=True; r['reference_origin']='extension'; r['delta_BPP_percent']=100*(float(r['BPP'])/float(baseline['BPP'])-1)
    def checkpoint():
        atomic_csv(base/'extension_results.csv',results,cols)
        save(base/'progress.json',{'status':'COMPLETE' if len(results)==182 else 'IN_PROGRESS','validated_extension_chains':len(results),'remaining_extension_chains':182-len(results),'total_functional_configurations':168+len(results),'results_sha256':sha(base/'extension_results.csv'),'gpu_uuids':sorted({r['gpu_uuid'] for r in results}),'energy_measurements':0})
    for row0 in rows:
        row={**row0,'script_sha256':sha(__file__),'gpu_uuid':a.gpu_uuid}
        job=base/'JOBS'/row['dataset']/row['scene']/str(row['posQ'])/row['mode']; marker=job/'completed.json'
        if marker.exists():
            result=load(marker); w=Path(result['artifact_directory']); old=load(w/'configuration.json')
            assert old=={**row,'gpu_uuid':result['gpu_uuid']} and all(result[k]==v for k,v in old.items() if k not in ('geometry_sha256','bitstream_sha256','reference_origin'))
            for name,digest in result['artifact_sha256'].items(): assert sha(w/name)==digest,name
            baseline_check(result); label='REUSE'
        else:
            if a.max_new is not None and new_count>=a.max_new: break
            if row['mode']!='FP32': assert (*key(row)[:3],'FP32') in allrefs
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
            baseline_check(result); save(marker,result); new_count+=1; label='PASS'
        results.append(result); allrefs[key(result)]=result; checkpoint()
        print(f"[{len(results)}/182] {row['dataset']} {row['scene']} q={row['posQ']} {row['mode']} | BPP={result['BPP']:.8f} | {label}",flush=True)
    checkpoint()
    if len(results)<182:
        print(json.dumps(load(base/'progress.json'),indent=2)); return
    assert set(allrefs)==set(plan) and len(allrefs)==350
    final=[]
    for k,r0 in sorted(allrefs.items()):
        r={**r0}; b=allrefs[(*k[:3],'FP32')]; assert r['geometry_sha256']==b['geometry_sha256']
        r['fp32_geometry_identity']=True; r['delta_BPP_percent']=100*(float(r['BPP'])/float(b['BPP'])-1)
        r['input_sha256']=plan[k]['input_sha256']; r['checkpoint_sha256']=plan[k]['checkpoint_sha256']
        r['reference_origin']=r.get('reference_origin') or ('historical' if plan[k]['functional_status']=='REUSE' and plan[k]['origin']=='historical' else 'previous_validation' if plan[k]['functional_status']=='REUSE' else 'pilot')
        final.append(r)
    table=base/'ALL_350_FUNCTIONAL_REFERENCES.csv'; atomic_csv(table,final,cols)
    report={**prov,'status':'COMPLETE','total_configurations':350,'historical_reused':158,'pilot_reused':10,'extension_validated':182,'geometry_identity':True,'cdf_identity':True,'symbol_identity':True,'max_abs_delta_BPP_percent':max(abs(r['delta_BPP_percent']) for r in final),'results_sha256':sha(table),'extension_results_sha256':sha(base/'extension_results.csv'),'extension_gpu_uuids':sorted({r['gpu_uuid'] for r in results}),'energy_measurements':0}
    save(base/'final_functional_report.json',report); print(json.dumps(report,indent=2)); print('Output:',base)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--repo',type=Path,required=True); p.add_argument('--gpu-uuid',required=True); p.add_argument('--work',type=Path); p.add_argument('--operation',choices=['encoder','decoder']); p.add_argument('--max-new',type=int); a=p.parse_args()
    if a.operation: assert a.work; worker(a)
    else: assert a.max_new is None or a.max_new>0; run(a)
if __name__=='__main__': main()
