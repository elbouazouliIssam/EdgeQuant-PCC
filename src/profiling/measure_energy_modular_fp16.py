"""EdgeQuant-PCC MP.1.2: capture and isolated replay of RENO modules.
Run --check-source on CPU, then qualify on the restored historical GPU environment.
No original source is modified. GPU board replay energy is NOT additive attribution.
"""
import argparse, ast, csv, hashlib, json, os, random, re, sys, time, subprocess
from pathlib import Path
from collections import defaultdict

MODES = ['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
MODULES = ['fog','fcg','prior_embedding','prior_resnet','target_embedding','target_resnet','pred_head_s0','pred_head_s1_emb','pred_head_s1']
HASHES = {
 'compress.py':'21dbe363df4805bf3cdbf6d2e822dee775b5e6245b38c3e4dc6724a8ba006efa',
 'decompress.py':'e719b7424e81ff9c653fe8cbaeef34b20282e0c1cec05a361f46c980cc4a1333',
 'network.py':'25a50bf3a2d1680c96e355514413908515a1b822365ac598e180497d4d1fc4c8',
 'kit/nn.py':'578d9725603e782a699781cdc5ca9726d6da00e9cfaedfb57cb2a008c80bd0e4',
 'kit/op.py':'c9890d59cd4fd3b850aeb44856465bb1118d45847fcb7e05d71c21d0bd0f10c5',
 'kit/io.py':'b752a657518689468a9d296190be954ef090a5cabdd7f9cfca1b1649e4386e5e',
 'verify_rd_geometry.py':'bd726719aad2e152dcfe9b35aa90e0ade2cae33c4f2641beededd750d83d099c',
 'audit_quantization_general.py':'3243688626b74191d52a05e71dba987e2806cf4c730873471f9ba991b6dc8f0a',
 'measure_energy_precision_p3.py':'3a13dda8b83b94629a36b54c5a0f9ae043f8ba538072079123adef2fbf912607',
 'measure_energy_modular_v2.py':'5a5cd07d2728f01299cf7bc1aa47284bceca8e66c1e08fe401723814de1d413f',
 'measure_energy_precision.py':'908deb6ae9f102c78b3d9fffbff2eb890b96ad6240728a808eb8e78fa4c030b9',
}
HOOK_NAMES = ['pre_hook','post_hook','cast_input_half','cast_input_float','embedding_output_float','check_half_output','patched_init']
DEFAULT_AUDIT = '/content/drive/MyDrive/EdgeQuant-PCC/RENO-main/runs/FP16_MODULAR_ENERGY/SOURCE_AUDIT/20261202_195158_473853'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def save(path, data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)); os.replace(tmp,path)

def hook_tree(source):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in HOOK_NAMES]
    assert [n.name for n in nodes]==HOOK_NAMES
    return ast.Module(body=nodes,type_ignores=[])

def patch_source(source, operation):
    prefix='enc' if operation=='encoder' else 'dec'
    changes={}
    def replace(old,new,expected=1):
        nonlocal source
        count=source.count(old); assert count==expected,(old,count,expected)
        source=source.replace(old,new); changes[old]=count
    replace(prefix+'_time_start = time.time()',prefix+'_time_start = time.time(); mp_begin()')
    replace(prefix+'_time_end = time.time()','mp_end(); '+prefix+'_time_end = time.time()')
    for name in MODULES:
        expected=2 if operation=='decoder' and name=='fcg' else (0 if operation=='decoder' and name=='fog' else 1)
        replace('net.'+name+'(',f'mp_track("{name}", net.{name}, ',expected)
    for suffix in ([''] if operation=='encoder' else ['_s0','_s1']):
        prob='x_up_O_prob'+suffix; c='x_up_O_cdf'+suffix
        replace(f'torch.cat(({prob}[:, 0:1]*0, {prob}.cumsum(dim=-1)), dim=-1)',f'mp_track("CDF_construction", mp_cdf, {prob})')
        replace(f'torch.clamp({c}, min=0, max=1)',f'mp_track("CDF_clamp", mp_clamp, {c})')
        replace(f'{c}_norm.cpu()',f'mp_track("D2H", mp_d2h, {c}_norm)')
    if operation=='encoder':
        replace('gt_x_up_O[:, 0].to(torch.int16).cpu()','mp_track("D2H", mp_d2h, mp_track("Symbol_conversion", mp_symbols, gt_x_up_O))')
    else:
        for s in ['s0','s1']:
            replace(f'torchac.decode_int16_normalized_cdf(x_up_O_cdf_{s}_norm, byte_stream_{s}).cuda()',f'mp_track("H2D", mp_h2d, torchac.decode_int16_normalized_cdf(x_up_O_cdf_{s}_norm, byte_stream_{s}))')
        replace('scan = scan[:, 1:] * posQ','scan = mp_track("Geometry", mp_geom, scan, posQ, True)')
        replace('scan = (scan[:, 1:] * posQ - 131072) * 0.001','scan = mp_track("Geometry", mp_geom, scan, posQ, False)')
    compile(source,operation,'exec')
    return source,changes

def check_sources(audit):
    src=audit/'SOURCES'
    for name,digest in HASHES.items(): assert sha(src/name)==digest,name
    hooks=hook_tree((src/'audit_quantization_general.py').read_text())
    p3_hooks=hook_tree((src/'measure_energy_precision_p3.py').read_text())
    assert ast.dump(hooks)==ast.dump(p3_hooks),'Precision hooks differ from P3'
    compile(hooks,'audited_precision_hooks','exec')
    transformations={}
    for operation,name in [('encoder','compress.py'),('decoder','decompress.py')]:
        _,changes=patch_source((src/name).read_text(),operation)
        transformations[operation]=len(changes)
    refpath=audit/'METADATA/functional_references.csv'
    assert sha(refpath)=='3e6d90cf0db964fc45c3cd95dfd16113c3498cb21c574df032774c75744e832f'
    with refpath.open() as f: refs=list(csv.DictReader(f))
    assert len(refs)==140 and len({(r['dataset'],r['scene'],r['posQ'],r['mode']) for r in refs})==140
    print('Source SHA256: 11/11 PASS; reference CSV SHA256: PASS; P3 hook AST identity: PASS')
    print('Patched source compilation:',transformations)
    return src,hooks,refs,transformations

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-audit',type=Path,default=Path(DEFAULT_AUDIT))
    p.add_argument('--repo',type=Path,default=Path('/content/RENO-main'))
    p.add_argument('--check-source',action='store_true')
    p.add_argument('--mode',choices=MODES)
    p.add_argument('--operation',choices=['encoder','decoder'])
    p.add_argument('--dataset',choices=['KITTI','Ford'],default='KITTI')
    p.add_argument('--scene',default='000001'); p.add_argument('--posQ',type=int,default=16)
    p.add_argument('--work',type=Path); p.add_argument('--gpu-uuid')
    p.add_argument('--capture-only',action='store_true')
    p.add_argument('--seconds',type=float,default=10); p.add_argument('--reps',type=int,default=5)
    p.add_argument('--modules',default='all',help='Comma separated names or all; affects replay energy only')
    p.add_argument('--policies',default='fresh,prep',help='fresh,prep or subset; warm intentionally deferred')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); src,hooks,refs,transforms=check_sources(a.source_audit)
    if a.check_source:
        print('MP.1.2 STATIC CHECK: PASS (no torch import, no GPU execution)'); return
    assert a.mode and a.operation and a.work and a.gpu_uuid
    assert a.seconds>=2 and a.reps>=1
    policies=a.policies.split(','); assert policies and len(set(policies))==len(policies) and set(policies)<={'fresh','prep'}
    repo=a.repo.resolve(); work=a.work.resolve(); work.mkdir(parents=True,exist_ok=True)
    final=work/f'{a.operation}_report.json'; assert not final.exists(),'Use a new attempt directory'
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(repo/name)==HASHES[name],name
    ref=[r for r in refs if (r['dataset'],r['scene'],int(r['posQ']),r['mode'])==(a.dataset,a.scene,a.posQ,a.mode)]
    assert len(ref)==1 and ref[0]['status']=='PASS'; ref=ref[0]
    sys.path.insert(0,str(repo)); os.chdir(repo)
    import torch, torchac, copy
    import pynvml as nv
    from torchsparse import SparseTensor
    from torchsparse.utils.tensor_cache import get_tensor_cache_mode, TensorCacheMode
    from network import Network
    import kit.op as op
    assert torch.cuda.is_available() and torch.cuda.device_count()==1,'Expose exactly one GPU'
    assert 'T4' in torch.cuda.get_device_name(0)
    assert get_tensor_cache_mode()==TensorCacheMode.SEPARATE_TENSOR_CACHE
    nv.nvmlInit()
    handle=nv.nvmlDeviceGetHandleByUUID(a.gpu_uuid)
    gpu_uuid=nv.nvmlDeviceGetUUID(handle)
    if isinstance(gpu_uuid,bytes): gpu_uuid=gpu_uuid.decode()
    assert gpu_uuid==a.gpu_uuid
    # Match NVML device to CUDA: single physical GPU, or explicit UUID visibility.
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert nv.nvmlDeviceGetCount()==1 or visible==a.gpu_uuid,'Use CUDA_VISIBLE_DEVICES=<GPU UUID> on multi-GPU hosts'
    if nv.nvmlDeviceGetCount()==1:
        assert nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(0)) in (gpu_uuid,gpu_uuid.encode())
    sync=torch.cuda.synchronize
    records=defaultdict(list); times=defaultdict(float); calls=[]; cdfs=[]
    active=False; started=None; total=None
    original_init=Network.__init__; handles=[]
    hook_ns={'torch':torch,'copy':copy,'Network':Network,'original_init':original_init,'handles':handles,'MODE':a.mode}
    exec(compile(hooks,'audited_precision_hooks','exec'),hook_ns)
    Network.__init__=hook_ns['patched_init']
    def snap(x):
        if isinstance(x,SparseTensor): return ('s',x.coords.detach().clone(),x.feats.detach().clone(),x.stride,x.spatial_range)
        if isinstance(x,torch.Tensor): return ('t',x.detach().clone())
        if isinstance(x,list): return ('l',[snap(v) for v in x])
        if isinstance(x,tuple): return ('q',[snap(v) for v in x])
        return ('v',x)
    def restore(s):
        if s[0]=='s': return SparseTensor(coords=s[1].clone(),feats=s[2].clone(),stride=s[3],spatial_range=s[4])
        if s[0]=='t': return s[1].clone()
        if s[0]=='l': return [restore(v) for v in s[1]]
        if s[0]=='q': return tuple(restore(v) for v in s[1])
        return s[1]
    def teq(a,b): return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    def equal(a,b):
        if a[0]!=b[0]: return False
        if a[0]=='s': return teq(a[1],b[1]) and teq(a[2],b[2]) and a[3:]==b[3:]
        if a[0]=='t': return teq(a[1],b[1])
        if a[0] in ('l','q'): return len(a[1])==len(b[1]) and all(equal(x,y) for x,y in zip(a[1],b[1]))
        return a[1]==b[1]
    def describe(x):
        if isinstance(x,SparseTensor): return {'type':'SparseTensor','points':int(x.coords.shape[0]),'feature_shape':list(x.feats.shape),'feature_dtype':str(x.feats.dtype)}
        if isinstance(x,torch.Tensor): return {'type':'Tensor','shape':list(x.shape),'dtype':str(x.dtype),'device':str(x.device)}
        if isinstance(x,(tuple,list)): return [describe(v) for v in x]
        return {'type':type(x).__name__}
    def track(name,fn,*args,**kwargs):
        if not active: return fn(*args,**kwargs)
        sa=snap(args); sk={k:snap(v) for k,v in kwargs.items()}; desc=describe(args)
        sync(); t=time.perf_counter(); out=fn(*args,**kwargs); sync(); dt=time.perf_counter()-t
        times[name]+=dt; records[name].append((fn,sa,sk,snap(out)))
        calls.append({'module':name,'call_index':len(records[name])-1,'capture_ms':dt*1000,'input':desc,'output':describe(out)})
        return out
    def begin():
        nonlocal active,started
        assert not active and started is None
        sync(); started=time.perf_counter(); active=True
    def end():
        nonlocal active,total
        assert active
        sync(); total=time.perf_counter()-started; active=False
    def wrap(fn,name): return lambda *x,**k: track(name,fn,*x,**k)
    original_ops={n:getattr(op,n) for n in ['sort_CF','sort_C','_convert_to_int_and_normalize','pack_byte_stream_ls','unpack_byte_stream']}
    original_encode=torchac.encode_int16_normalized_cdf; original_decode=torchac.decode_int16_normalized_cdf
    def normalize(cdf,*x,**k):
        if active:
            assert cdf.dtype==torch.float32 and torch.isfinite(cdf).all() and (cdf[:,1:]>=cdf[:,:-1]).all()
        return track('CDF_normalization',original_ops['_convert_to_int_and_normalize'],cdf,*x,**k)
    def tensor_hash(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    expected=[]
    if a.operation=='decoder':
        enc_report=json.loads((work/'encoder_report.json').read_text())
        assert enc_report['status']=='PASS' and enc_report['gpu_uuid']==gpu_uuid
        assert (enc_report['dataset'],enc_report['scene'],enc_report['posQ'],enc_report['mode'])==(a.dataset,a.scene,a.posQ,a.mode)
        expected=json.loads((work/'encoder_cdf.json').read_text())
    def cdf_record(cdf):
        assert cdf.dtype==torch.int16
        return {'index':len(cdfs),'shape':list(cdf.shape),'dtype':str(cdf.dtype),'cdf_sha256':tensor_hash(cdf)}
    def enc(cdf,symbols,*x,**k):
        r=cdf_record(cdf); r['symbol_sha256']=tensor_hash(symbols)
        result=track('AE',original_encode,cdf,symbols,*x,**k); cdfs.append(r); return result
    def dec(cdf,stream,*x,**k):
        r=cdf_record(cdf); i=r['index']; assert i<len(expected)
        assert r['shape']==expected[i]['shape'] and r['cdf_sha256']==expected[i]['cdf_sha256'],('CDF mismatch',i)
        result=track('AD',original_decode,cdf,stream,*x,**k)
        r['symbol_sha256']=tensor_hash(result); assert r['symbol_sha256']==expected[i]['symbol_sha256'],('symbol mismatch',i)
        cdfs.append(r); return result
    def prepare(r):
        fn,x,k,y=r; return fn,restore(x),{key:restore(v) for key,v in k.items()},y
    def cycle(samples,policy):
        for r in samples:
            fn,x,k,_=prepare(r)
            if policy=='fresh': out=fn(*x,**k); del out
            del x,k
        sync()
    def energy(): return nv.nvmlDeviceGetTotalEnergyConsumption(handle)/1000.0
    def telemetry():
        return {'temp_C':nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU),'graphics_MHz':nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_GRAPHICS),'memory_MHz':nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_MEM),'power_W':nv.nvmlDeviceGetPowerUsage(handle)/1000}
    folder='kittidet_examples' if a.dataset=='KITTI' else 'ford_vox1mm_examples'
    ckpt=repo/'model'/('KITTIDetection' if a.dataset=='KITTI' else 'Ford')/'ckpt.pt'
    scene=repo/'data'/folder/(a.scene+'.ply'); assert scene.is_file() and ckpt.is_file()
    compressed=work/'compressed'; decoded=work/'decoded'; compressed.mkdir(exist_ok=True); decoded.mkdir(exist_ok=True)
    bitstream=compressed/(a.scene+'.ply.bin'); reconstructed=decoded/(a.scene+'.ply.bin.ply')
    fpname='compress.py' if a.operation=='encoder' else 'decompress.py'
    script=repo/fpname
    code,changes=patch_source(script.read_text(),a.operation)
    original_argv=sys.argv[:]
    try:
        for n,cat in [('sort_CF','Sorting'),('sort_C','Sorting'),('pack_byte_stream_ls','Packing'),('unpack_byte_stream','Unpacking')]: setattr(op,n,wrap(original_ops[n],cat))
        op._convert_to_int_and_normalize=normalize
        torchac.encode_int16_normalized_cdf=enc; torchac.decode_int16_normalized_cdf=dec
        if a.operation=='encoder':
            sys.argv=[str(script),f'--input_glob={scene}',f'--output_folder={compressed}',f'--ckpt={ckpt}',f'--posQ={a.posQ}']
        else:
            assert sha(bitstream)==ref['bitstream_sha256']
            sys.argv=[str(script),f'--input_glob={bitstream}',f'--output_folder={decoded}',f'--ckpt={ckpt}']
        if a.dataset=='Ford': sys.argv.append('--is_data_pre_quantized=True')
        ns={'__name__':'__main__','__file__':str(script),'mp_begin':begin,'mp_end':end,'mp_track':track,
            'mp_cdf':lambda p:torch.cat((p[:,0:1]*0,p.cumsum(dim=-1)),dim=-1),
            'mp_clamp':lambda x:torch.clamp(x,min=0,max=1),'mp_d2h':lambda x:x.cpu(),
            'mp_symbols':lambda x:x[:,0].to(torch.int16),'mp_h2d':lambda x:x.cuda(),
            'mp_geom':lambda x,q,pre:x[:,1:]*q if pre else (x[:,1:]*q-131072)*0.001}
        exec(compile(code,str(script),'exec'),ns)
        assert total is not None and not active and records
        assert len(cdfs)==int(ref['cdf_calls']), (len(cdfs),ref['cdf_calls'])
        if a.operation=='decoder': assert len(cdfs)==len(expected)
        assert bitstream.stat().st_size==int(ref['bitstream_bytes']) and sha(bitstream)==ref['bitstream_sha256'],'Historical bitstream mismatch'
        save(work/f'{a.operation}_cdf.json',cdfs)
        geometry=None
        if a.operation=='decoder':
            result=subprocess.run([sys.executable,str(repo/'verify_rd_geometry.py'),str(scene),str(reconstructed),str(a.posQ),str(a.dataset=='Ford')],capture_output=True,text=True,check=True)
            geometry=json.loads(result.stdout.strip().splitlines()[-1]); assert geometry['voxel_identity'] and geometry['geometry_sha256']==ref['geometry_sha256']
            for field in ('original_points','decoded_points','expected_voxels','decoded_voxels'): assert geometry[field]==int(ref[field]),field
        save(work/f'{a.operation}_capture.json',{'instrumented_core_ms':total*1000,'module_ms':{k:v*1000 for k,v in times.items()},'residual_including_capture_audit_sync_ms':(total-sum(times.values()))*1000,'calls':calls,'geometry':geometry})
        print('CAPTURE FUNCTIONAL: PASS',a.mode,a.operation,'CDF calls',len(cdfs),flush=True)
        validation=[]; rows=[]
        with torch.no_grad():
            for name,samples in records.items():
                for r in samples:
                    fn,x,k,y=prepare(r); out=fn(*x,**k); sync(); assert equal(snap(out),y),f'Fresh replay mismatch: {name}'; del out,x,k
                validation.append({'module':name,'calls':len(samples),'fresh_replay_exact':True})
                print('REPLAY EXACT |',name,len(samples),flush=True)
            save(work/f'{a.operation}_replay_validation.json',validation)
            if not a.capture_only:
                chosen=list(records) if a.modules=='all' else a.modules.split(',')
                assert len(set(chosen))==len(chosen) and set(chosen)<=set(records)
                jobs=[(name,policy) for name in chosen for policy in policies]
                # Check counter before measurement; no idle subtraction.
                e0=energy(); time.sleep(1); assert energy()>e0,'GPU energy counter unavailable/non-increasing'
                logfile=work/f'{a.operation}_measurements.jsonl'
                assert not logfile.exists(),'Use a new work directory after an interrupted measurement'
                for rep in range(1,a.reps+1):
                    order=jobs.copy(); random.Random(a.seed+rep).shuffle(order)
                    for name,policy in order:
                        samples=records[name]
                        for _ in range(5): cycle(samples,policy)
                        sync(); before=telemetry(); e0=energy(); t0=time.perf_counter(); n=0
                        while True:
                            cycle(samples,policy); n+=1
                            if time.perf_counter()-t0>=a.seconds: break
                        e1=energy(); dt=time.perf_counter()-t0; after=telemetry(); joules=e1-e0
                        assert joules>0 and n>0
                        row={'dataset':a.dataset,'scene':a.scene,'posQ':a.posQ,'mode':a.mode,'operation':a.operation,'module':name,'policy':policy,'repetition':rep,'calls_per_cycle':len(samples),'cycles':n,'duration_s':dt,'energy_per_cycle_J':joules/n,'average_power_W':joules/dt,'replay_ms':dt*1000/n,'capture_ms':times[name]*1000,'gpu_uuid':gpu_uuid,'before':before,'after':after}
                        rows.append(row)
                        with logfile.open('a') as f: f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())
                        print('MODULE_JSON:',json.dumps(row),flush=True)
        report={'status':'PASS','dataset':a.dataset,'scene':a.scene,'posQ':a.posQ,'mode':a.mode,'operation':a.operation,'gpu_uuid':gpu_uuid,'capture_only':a.capture_only,'bitstream_sha256':sha(bitstream),'geometry':geometry,'cdf_calls':len(cdfs),'cdf_symbol_identity':True if a.operation=='decoder' else None,'replay_modules_validated':len(validation),'measurements':len(rows),'seconds':a.seconds,'repetitions':a.reps,'policies':policies,'source_hashes':HASHES,'profiler_sha256':sha(Path(__file__).resolve()),'energy_scope':'GPU board, isolated replay including input cloning, not additive; prep measured separately','capture_scope':'original core boundaries with synchronization/snapshot/audit overhead; not native P3 latency'}
        save(final,report); print('MP MODULAR:',json.dumps(report),flush=True)
    finally:
        sys.argv=original_argv; Network.__init__=original_init
        for h in handles: h.remove()
        for n,fn in original_ops.items(): setattr(op,n,fn)
        torchac.encode_int16_normalized_cdf=original_encode; torchac.decode_int16_normalized_cdf=original_decode
        nv.nvmlShutdown()

if __name__=='__main__': main()
