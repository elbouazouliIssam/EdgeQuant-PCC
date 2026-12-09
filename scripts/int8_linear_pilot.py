"""INT8.2a: real RENO FP16-C inputs, W8A8 isolated Linear feasibility.
Original codec is run unmodified numerically; candidate only evaluated in replay.
"""
import argparse, csv, hashlib, importlib.util, json, os, random, statistics, sys, time
from pathlib import Path

NAMES = ['pred_head_s0.0','pred_head_s0.2','pred_head_s1.0','pred_head_s1.2']
MODES = ['FP32','FP16','INT8_W8A8']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def quant_rows(x, torch):
    assert x.ndim == 2 and x.dtype == torch.float32
    scale = x.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return (x / scale).round().clamp(-127,127).to(torch.int8), scale

def padded_m(m): return max(32, ((m+7)//8)*8)

def self_test():
    import torch
    x=torch.tensor([[0.,0.,0.],[-3.,1.,3.]])
    q,s=quant_rows(x,torch)
    assert q.dtype==torch.int8 and q.tolist()==[[0,0,0],[-127,42,127]]
    assert (q.float()*s-x).abs().max()<=s.max()/2+1e-6
    assert [padded_m(m) for m in [1,8,16,17,32,33,513]]==[32,32,32,32,32,40,520]
    print('CPU quantization/padding self-test: PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--repo',type=Path,default=Path('/content/RENO-main'))
    p.add_argument('--audit',type=Path)
    p.add_argument('--profiler',type=Path)
    p.add_argument('--work',type=Path)
    p.add_argument('--posQ',type=int,choices=[8,512])
    p.add_argument('--gpu-uuid')
    a=p.parse_args()
    if a.self_test: self_test(); return
    assert a.audit and a.profiler and a.work and a.posQ and a.gpu_uuid
    work=a.work.resolve(); work.mkdir(parents=True,exist_ok=True)
    assert not (work/'pilot_report.json').exists()
    spec=importlib.util.spec_from_file_location('audited_profiler',a.profiler)
    audit=importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
    assert sha(a.profiler)=='7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'
    src,hooks,refs,_=audit.check_sources(a.audit)
    repo=a.repo.resolve()
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(repo/name)==audit.HASHES[name],name
    ref=next(r for r in refs if (r['dataset'],r['scene'],int(r['posQ']),r['mode'])==('KITTI','000001',a.posQ,'FP16_SELECTIVE_C'))
    assert ref['status']=='PASS'
    sys.path.insert(0,str(repo)); os.chdir(repo)
    import torch, copy
    import torch.nn.functional as F
    import pynvml as nv
    from network import Network
    assert torch.__version__=='2.2.1+cu118'
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 'T4' in torch.cuda.get_device_name(0)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==a.gpu_uuid
    nv.nvmlInit(); h=nv.nvmlDeviceGetHandleByUUID(a.gpu_uuid)
    uuid=nv.nvmlDeviceGetUUID(h); uuid=uuid.decode() if isinstance(uuid,bytes) else uuid
    assert uuid==a.gpu_uuid
    sync=torch.cuda.synchronize
    active=False; handles=[]; samples={n:[] for n in NAMES}; weights={}
    original_init=Network.__init__
    ns={'torch':torch,'copy':copy,'Network':Network,'original_init':original_init,'handles':handles,'MODE':'FP16_SELECTIVE_C'}
    exec(compile(hooks,'audited_hooks','exec'),ns)
    def observe(name):
        def pre(m,args):
            if active:
                x=args[0]
                assert x.is_cuda and x.dtype==torch.float32 and x.ndim==2 and x.shape[1]==32 and x.shape[0]>0
                samples[name].append(x.detach().clone())
                if name not in weights:
                    weights[name]=(m.weight.detach().clone(),m.bias.detach().clone() if m.bias is not None else None)
        return pre
    def init(self,*args,**kwargs):
        ns['patched_init'](self,*args,**kwargs)
        named=dict(self.named_modules())
        for name in NAMES:
            assert isinstance(named[name],torch.nn.Linear)
            handles.append(named[name].register_forward_pre_hook(observe(name)))
    Network.__init__=init
    def begin():
        nonlocal active
        active=True
    def end():
        nonlocal active
        active=False
    source=(src/'compress.py').read_text()
    assert source.count('enc_time_start = time.time()')==source.count('enc_time_end = time.time()')==1
    source=source.replace('enc_time_start = time.time()','enc_time_start = time.time(); pilot_begin()').replace('enc_time_end = time.time()','pilot_end(); enc_time_end = time.time()')
    out=work/'compressed'; out.mkdir(exist_ok=True)
    sys.argv=['compress.py','--input_glob',str(repo/'data/kittidet_examples/000001.ply'),'--output_folder',str(out),'--ckpt',str(repo/'model/KITTIDetection/ckpt.pt'),'--posQ',str(a.posQ)]
    try: exec(compile(source,str(repo/'compress.py'),'exec'),{'__name__':'__main__','pilot_begin':begin,'pilot_end':end})
    finally: Network.__init__=original_init
    bit=out/'000001.ply.bin'
    assert sha(bit)==ref['bitstream_sha256'] and bit.stat().st_size==int(ref['bitstream_bytes'])
    assert all(samples[n] for n in NAMES)
    print('Historical FP16-C bitstream: PASS',flush=True)
    allrows=[]; shapes=[]; errors=[]; kernels={}
    rng=random.Random(42+a.posQ)
    with torch.no_grad():
        for name in NAMES:
            xs=samples[name]; w,b=weights[name]
            assert w.dtype==torch.float32 and w.shape[1]==32 and w.shape[0] in [16,32]
            qw,sw=quant_rows(w,torch); w16=w.half(); b16=b.half() if b is not None else None
            assert qw.dtype==torch.int8 and qw.is_cuda
            def qinput(x):
                q,s=quant_rows(x,torch); m=x.shape[0]; mp=padded_m(m)
                if mp!=m:
                    q=F.pad(q,(0,0,0,mp-m),value=0)
                return q,s,m
            def int8(x):
                q,s,m=qinput(x)
                acc=torch._int_mm(q,qw.T)
                assert acc.dtype==torch.int32 and acc.is_cuda
                y=acc[:m].float()*s*sw.T
                if b is not None: y=y+b
                return y
            funcs={'FP32':lambda x:F.linear(x,w,b), 'FP16':lambda x:F.linear(x.half(),w16,b16).float(), 'INT8_W8A8':int8}
            totals={m:{'abs':0.,'sq':0.,'max':0.,'n':0} for m in MODES[1:]}; refsq=0.
            for i,x in enumerate(xs):
                q,s,m=qinput(x); acc=torch._int_mm(q,qw.T)
                assert acc.dtype==torch.int32 and acc.is_cuda
                # Exact integer arithmetic check on up to 32 deterministic rows per captured call.
                ix=torch.linspace(0,m-1,min(32,m),device=x.device).long()
                expected=(q[ix].cpu().double()@qw.cpu().double().T).to(torch.int32)
                assert torch.equal(acc[ix].cpu(),expected),(name,i)
                y=funcs['FP32'](x); refsq+=float(y.double().square().sum().item())
                assert torch.isfinite(y).all()
                for mode in MODES[1:]:
                    z=funcs[mode](x)
                    assert z.dtype==torch.float32 and z.shape==y.shape and torch.isfinite(z).all()
                    d=(z-y).double(); v=totals[mode]; v['abs']+=float(d.abs().sum().item()); v['sq']+=float(d.square().sum().item()); v['max']=max(v['max'],float(d.abs().max().item())); v['n']+=d.numel()
                shapes.append(dict(posQ=a.posQ,module=name,call=i,M=m,K=32,N=int(w.shape[0]),M_padded=int(q.shape[0]),checked_rows=int(ix.numel()),integer_exact=True))
            for mode,v in totals.items():
                errors.append(dict(posQ=a.posQ,module=name,mode=mode,MAE=v['abs']/v['n'],RMSE=(v['sq']/v['n'])**.5,max_error=v['max'],relative_L2=(v['sq']/max(refsq,1e-30))**.5))
            # Separate trace of actual integer GEMM from the quantization/dequantization operations.
            x=max(xs,key=lambda t:t.shape[0]); q,s,m=qinput(x); sync()
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    torch._int_mm(q,qw.T); sync()
                kernels[name]=sorted({e.name for e in prof.events() if str(e.device_type).upper().endswith('CUDA')})
            except Exception as e: kernels[name]=['PROFILER_ERROR: '+str(e)]
            def cycle(fn):
                for x in xs: fn(x)
            # Each cycle visits every actual captured layer invocation. All implementations return FP32.
            # Include runtime activation quantization, padding, GEMM, scale application, bias.
            for rep in range(1,4):
                order=MODES.copy(); rng.shuffle(order)
                for position,mode in enumerate(order,1):
                    fn=funcs[mode]
                    for _ in range(3): cycle(fn)
                    sync(); start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
                    wall=time.perf_counter(); start.record()
                    for _ in range(10): cycle(fn)
                    end.record(); sync(); wall_ms=(time.perf_counter()-wall)*1000/10
                    cuda_ms=start.elapsed_time(end)/10
                    assert cuda_ms>0 and wall_ms>0
                    allrows.append(dict(posQ=a.posQ,module=name,mode=mode,repetition=rep,execution_position=position,calls_per_cycle=len(xs),cycles=10,cuda_ms=cuda_ms,wall_ms=wall_ms,gpu_uuid=uuid,temperature_C=nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU),graphics_MHz=nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_GRAPHICS)))
            print(name,'| calls',len(xs),'| rows',sum(x.shape[0] for x in xs),'| PASS',flush=True)
            for mode in MODES:
                sub=[r for r in allrows if r['module']==name and r['mode']==mode]
                print(' ',mode,'median CUDA ms:',round(statistics.median(r['cuda_ms'] for r in sub),6),flush=True)
    def write_csv(name,rows):
        with (work/name).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    assert len(allrows)==36 and len(errors)==8 and all(r['integer_exact'] for r in shapes)
    write_csv('timings.csv',allrows); write_csv('errors.csv',errors); write_csv('shapes.csv',shapes)
    (work/'integer_kernels.json').write_text(json.dumps(kernels,indent=2))
    report=dict(status='PASS',posQ=a.posQ,gpu_uuid=uuid,baseline='FP16_SELECTIVE_C',baseline_bitstream_identity=True,integer_reference_samples_exact=True,layer_count=4,timing_rows=len(allrows),captured_calls=len(shapes),quantization='W8A8 symmetric: per-output-channel weights, dynamic per-row activations, INT32 accumulation, FP32 scale/bias/output',codec_int8_executed=False,energy_measured=False,scope='isolated Linear replay, shared FP32 input/output boundary, not native codec timing',profiler_sha256=sha(a.profiler),script_sha256=sha(Path(__file__).resolve()))
    (work/'pilot_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
