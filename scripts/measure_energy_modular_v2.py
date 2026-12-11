"""RENO FP32 modular pilot. Isolated replay, not additive energy attribution."""
import ast, sys, time, json, random, os, hashlib
from pathlib import Path
from collections import defaultdict
import torch
import torchac
import pynvml as nv
from torchsparse import SparseTensor
from torchsparse.utils.tensor_cache import get_tensor_cache_mode, TensorCacheMode
from network import Network
import kit.op as op

DURATION=float(os.getenv('MODULAR_SECONDS','10'))
REPS=int(os.getenv('MODULAR_REPS','5'))
SEED=int(os.getenv('MODULAR_SEED','42'))
records=defaultdict(list); times=defaultdict(float)
active=False; total=0
sync=torch.cuda.synchronize
assert get_tensor_cache_mode()==TensorCacheMode.SEPARATE_TENSOR_CACHE

def snapshot(x):
    if isinstance(x,SparseTensor):
        return ('s',x.coords.detach().clone(),x.feats.detach().clone(),x.stride,x.spatial_range)
    if isinstance(x,torch.Tensor): return ('t',x.detach().clone())
    if isinstance(x,list): return ('l',[snapshot(v) for v in x])
    if isinstance(x,tuple): return ('q',[snapshot(v) for v in x])
    return ('v',x)

def restore(s):
    if s[0]=='s': return SparseTensor(coords=s[1].clone(),feats=s[2].clone(),stride=s[3],spatial_range=s[4])
    if s[0]=='t': return s[1].clone()
    if s[0]=='l': return [restore(v) for v in s[1]]
    if s[0]=='q': return tuple(restore(v) for v in s[1])
    return s[1]

def equal(a,b):
    if a[0]!=b[0]: return False
    if a[0]=='s': return torch.equal(a[1],b[1]) and torch.equal(a[2],b[2])
    if a[0]=='t': return torch.equal(a[1],b[1])
    if a[0] in ('l','q'): return len(a[1])==len(b[1]) and all(equal(x,y) for x,y in zip(a[1],b[1]))
    return a[1]==b[1]

def tracked(name,fn,*args,**kwargs):
    if not active: return fn(*args,**kwargs)
    a=snapshot(args); k={key:snapshot(v) for key,v in kwargs.items()}
    sync(); t=time.perf_counter(); out=fn(*args,**kwargs); sync()
    times[name]+=time.perf_counter()-t
    records[name].append((fn,a,k,snapshot(out)))
    return out

def wrap(fn,name):
    return lambda *a,**k: tracked(name,fn,*a,**k)

orig=Network.__init__
def init(self,*a,**k):
    orig(self,*a,**k)
    for name in ['fog','fcg','prior_embedding','prior_resnet','target_embedding','target_resnet','pred_head_s0','pred_head_s1_emb','pred_head_s1']:
        m=getattr(self,name); m.forward=wrap(m.forward,name)
Network.__init__=init
for n,cat in [('sort_CF','Sorting'),('sort_C','Sorting'),('_convert_to_int_and_normalize','CDF_normalization'),('pack_byte_stream_ls','Packing'),('unpack_byte_stream','Unpacking')]:
    setattr(op,n,wrap(getattr(op,n),cat))
for n,cat in [('encode_int16_normalized_cdf','AE'),('decode_int16_normalized_cdf','AD')]:
    setattr(torchac,n,wrap(getattr(torchac,n),cat))

def cdf(p): return torch.cat((p[:,0:1]*0,p.cumsum(dim=-1)),dim=-1)
def clamp(x): return torch.clamp(x,min=0,max=1)
def d2h(x): return x.cpu()
def symbols(x): return x[:,0].to(torch.int16)
def h2d(x): return x.cuda()
def geom(x,q,pre): return x[:,1:]*q if pre else (x[:,1:]*q-131072)*0.001

def begin():
    global active, start
    sync(); start=time.perf_counter(); active=True

def end():
    global active,total
    sync(); total=time.perf_counter()-start; active=False

mode=sys.argv.pop(1); assert mode in ('compress','decompress')
p=Path(__file__).parent/(mode+'.py'); source=p.read_text(); prefix='enc' if mode=='compress' else 'dec'
def replace(old,new,expected=1):
    global source
    assert source.count(old)==expected,(old,source.count(old))
    source=source.replace(old,new)
replace(prefix+'_time_start = time.time()',prefix+'_time_start = time.time(); begin()')
replace(prefix+'_time_end = time.time()','end(); '+prefix+'_time_end = time.time()')
for suffix in ([''] if mode=='compress' else ['_s0','_s1']):
    prob='x_up_O_prob'+suffix; c='x_up_O_cdf'+suffix
    replace(f'torch.cat(({prob}[:, 0:1]*0, {prob}.cumsum(dim=-1)), dim=-1)',f'tracked("CDF_construction", cdf, {prob})')
    replace(f'torch.clamp({c}, min=0, max=1)',f'tracked("CDF_clamp", clamp, {c})')
    replace(f'{c}_norm.cpu()',f'tracked("D2H", d2h, {c}_norm)')
if mode=='compress':
    replace('gt_x_up_O[:, 0].to(torch.int16).cpu()','tracked("D2H", d2h, tracked("Symbol_conversion", symbols, gt_x_up_O))')
else:
    for s in ['s0','s1']:
        replace(f'torchac.decode_int16_normalized_cdf(x_up_O_cdf_{s}_norm, byte_stream_{s}).cuda()',f'tracked("H2D", h2d, torchac.decode_int16_normalized_cdf(x_up_O_cdf_{s}_norm, byte_stream_{s}))')
    replace('scan = scan[:, 1:] * posQ','scan = tracked("Geometry", geom, scan, posQ, True)')
    replace('scan = (scan[:, 1:] * posQ - 131072) * 0.001','scan = tracked("Geometry", geom, scan, posQ, False)')
sys.argv[0]=str(p)
exec(compile(source,str(p),'exec'),globals())
# Capture includes snapshots and sync overhead: residual is deliberately not attributed.
print('CAPTURE_JSON:',json.dumps({'total_instrumented_ms':total*1000,'module_ms':{k:v*1000 for k,v in times.items()},'residual_including_capture_overhead_ms':(total-sum(times.values()))*1000}),flush=True)

nv.nvmlInit(); handle=nv.nvmlDeviceGetHandleByIndex(0)
def energy(): return nv.nvmlDeviceGetTotalEnergyConsumption(handle)/1000
def telemetry():
    return {'temp_C':nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU),'graphics_MHz':nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_GRAPHICS),'memory_MHz':nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_MEM),'util_pct':nv.nvmlDeviceGetUtilizationRates(handle).gpu,'power_W':nv.nvmlDeviceGetPowerUsage(handle)/1000}
def idle():
    sync(); t=time.perf_counter(); e=energy(); before=telemetry(); time.sleep(10); after=telemetry(); dt=time.perf_counter()-t
    return {'power_W':(energy()-e)/dt,'before':before,'after':after}

def prepare(rec):
    fn,a,k,expected=rec
    return fn,restore(a),{key:restore(v) for key,v in k.items()},expected

def cycle(samples,policy,warm=None):
    for i,r in enumerate(samples):
        if policy=='warm':
            fn,a,k,expected=warm[i]
            # Same coordinates, preserved convolution maps; reset input features.
            a[0].feats.copy_(r[1][1][0][2])
        else: fn,a,k,expected=prepare(r)
        if policy!='prep':
            out=fn(*a,**k); del out
    sync()

results=[]
try:
    with torch.no_grad():
        idle_before=idle()
        jobs=[]; validation=[]
        for name,samples in records.items():
            for r in samples:
                fn,a,k,expected=prepare(r); out=fn(*a,**k); sync()
                assert equal(snapshot(out),expected), f'Fresh replay output mismatch: {name}'
            policies=['fresh','prep']
            if name in ('fog','prior_resnet','target_resnet'):
                warm=[prepare(r) for r in samples]
                for _ in range(2):
                    for i,(fn,a,k,expected) in enumerate(warm):
                        a[0].feats.copy_(samples[i][1][1][0][2]); out=fn(*a,**k); sync()
                        assert equal(snapshot(out),expected),f'Warm replay output mismatch: {name}'
                policies.append('warm')
                del warm
            validation.append({'module':name,'calls':len(samples),'fresh_output_exact':True,'warm_output_exact': 'warm' in policies})
            jobs.extend((name,policy) for policy in policies)
        print('REPLAY_VALIDATION_JSON:',json.dumps(validation),flush=True)
        for rep in range(1,REPS+1):
            order=jobs.copy(); random.Random(SEED+rep).shuffle(order)
            for name,policy in order:
                samples=records[name]; warm=[prepare(r) for r in samples] if policy=='warm' else None
                for _ in range(5): cycle(samples,policy,warm)
                sync(); before=telemetry(); e0=energy(); t0=time.perf_counter(); n=0; traces=[]; next_trace=t0+1
                while True:
                    cycle(samples,policy,warm); n+=1; now=time.perf_counter()
                    if now-t0>=DURATION: break
                    if now>=next_trace:
                        traces.append(telemetry()); next_trace=now+1
                dt=time.perf_counter()-t0; joules=energy()-e0; after=telemetry()
                assert joules>0
                row={'module':name,'policy':policy,'repetition':rep,'calls_per_cycle':len(samples),'cycles':n,'duration_s':dt,'energy_per_cycle_J':joules/n,'average_power_W':joules/dt,'replay_ms':dt*1000/n,'capture_ms':times[name]*1000,'gpu_uuid':nv.nvmlDeviceGetUUID(handle),'before':before,'after':after,'telemetry':traces}
                results.append(row); print('MODULE_JSON:',json.dumps(row),flush=True)
                del warm
        idle_after=idle()
    print('IDLE_JSON:',json.dumps({'before':idle_before,'after':idle_after}),flush=True)
    print('MODULAR_JSON:',json.dumps(results),flush=True)
finally: nv.nvmlShutdown()
