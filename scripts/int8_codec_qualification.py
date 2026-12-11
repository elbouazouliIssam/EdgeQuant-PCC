"""INT8.2b/3: matched RENO W8A8 hybrid functional qualification.
FP16-C audited hooks + four true INT8 Linear modules. No source files changed.
CDF identity checked before every entropy decode. No performance/energy measurement.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

PROFILER_SHA = '7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'
PILOT_SHA = 'ea4ce742368f05a9ae22bbc7c8ac4ff077aad17779b83b97b552890ac4fc7d2c'
MODE = 'FP16_C_INT8_W8A8'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--profiler', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--posQ', type=int, choices=[8,512], required=True)
    p.add_argument('--operation', choices=['encoder','decoder'], required=True)
    p.add_argument('--gpu-uuid', required=True)
    a = p.parse_args()
    repo, work = a.repo.resolve(), a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    assert not (work/f'{a.operation}_report.json').exists(), 'Use a new work directory'
    assert sha(a.profiler) == PROFILER_SHA and sha(a.pilot) == PILOT_SHA
    audited = load_module('audited_profiler', a.profiler)
    pilot = load_module('audited_int8_pilot', a.pilot)
    _, hooks, refs, _ = audited.check_sources(a.audit)
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(repo/name) == audited.HASHES[name], name
    refs = {r['mode']:r for r in refs if (r['dataset'],r['scene'],int(r['posQ'])) == ('KITTI','000001',a.posQ)}
    ref = refs['FP16_SELECTIVE_C']; fp32 = refs['FP32']
    assert ref['status'] == fp32['status'] == 'PASS'
    assert ref['geometry_sha256'] == fp32['geometry_sha256']
    sys.path.insert(0,str(repo)); os.chdir(repo)
    import torch
    import torch.nn.functional as F
    import torchac
    import pynvml as nv
    from network import Network
    assert torch.__version__ == '2.2.1+cu118'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'T4' in torch.cuda.get_device_name(0)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == a.gpu_uuid
    nv.nvmlInit(); handle = nv.nvmlDeviceGetHandleByUUID(a.gpu_uuid)
    uuid = nv.nvmlDeviceGetUUID(handle)
    if isinstance(uuid, bytes): uuid = uuid.decode()
    assert uuid == a.gpu_uuid
    active = False; cdfs = []; layers = {}; layer_calls = {n:[] for n in pilot.NAMES}
    handles = []; original_init = Network.__init__
    ns = {'torch':torch,'copy':copy,'Network':Network,'original_init':original_init,'handles':handles,'MODE':'FP16_SELECTIVE_C'}
    exec(compile(hooks,'audited_hooks','exec'),ns)
    Network.__init__ = ns['patched_init']
    def tensor_hash(t):
        return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    class LinearW8A8(torch.nn.Module):
        def __init__(self, name, m):
            super().__init__()
            self.name = name
            assert m.weight.dtype == torch.float32 and m.weight.is_cuda
            assert m.weight.shape[1] == 32 and m.weight.shape[0] in (16,32)
            q, s = pilot.quant_rows(m.weight.detach(),torch)
            self.register_buffer('weight_q',q.contiguous())
            self.register_buffer('weight_scale',s)
            self.register_buffer('bias_fp32',m.bias.detach().clone() if m.bias is not None else None)
            layers[name] = {'weight_shape':list(q.shape),'weight_dtype':str(q.dtype),'weight_sha256':tensor_hash(q),'scale_sha256':tensor_hash(s),'bias_sha256':tensor_hash(self.bias_fp32) if self.bias_fp32 is not None else None}
        def forward(self,x):
            assert x.is_cuda and x.dtype == torch.float32 and x.ndim == 2 and x.shape[1] == 32 and x.shape[0]>0
            q,s = pilot.quant_rows(x,torch)
            m = x.shape[0]; mp = pilot.padded_m(m)
            if mp != m: q = F.pad(q,(0,0,0,mp-m),value=0)
            acc = torch._int_mm(q,self.weight_q.T)
            assert acc.is_cuda and acc.dtype == torch.int32 and acc.shape == (mp,self.weight_q.shape[0])
            y = acc[:m].float()*s*self.weight_scale.T
            if self.bias_fp32 is not None: y = y+self.bias_fp32
            if active:
                assert torch.isfinite(y).all().item(), self.name
                layer_calls[self.name].append({'M':m,'M_padded':mp,'K':32,'N':int(self.weight_q.shape[0]),'acc_dtype':str(acc.dtype),'output_dtype':str(y.dtype)})
            return y
    def install_int8(net):
        assert not layers
        for name in pilot.NAMES:
            head, idx = name.split('.')
            seq = getattr(net,head)
            assert isinstance(seq[int(idx)],torch.nn.Linear)
            seq[int(idx)] = LinearW8A8(name,seq[int(idx)]).eval()
        assert set(layers) == set(pilot.NAMES)
        print('W8A8 installed:', sorted(layers),flush=True)
    def begin():
        nonlocal active
        assert not active
        active = True
    def end():
        nonlocal active
        assert active
        active = False
    enc_original = torchac.encode_int16_normalized_cdf
    dec_original = torchac.decode_int16_normalized_cdf
    bit = work/'compressed/000001.ply.bin'
    reconstructed = work/'decoded/000001.ply.bin.ply'
    expected = []
    if a.operation == 'decoder':
        enc_report = json.loads((work/'encoder_report.json').read_text())
        assert enc_report['status']=='PASS' and enc_report['gpu_uuid']==uuid and enc_report['posQ']==a.posQ and enc_report['mode']==MODE
        assert sha(bit)==enc_report['bitstream_sha256']
        expected = json.loads((work/'encoder_cdf.json').read_text())
        assert len(expected)==int(ref['cdf_calls'])
    def cdf_record(cdf):
        assert active and cdf.dtype==torch.int16 and not cdf.is_cuda
        return {'index':len(cdfs),'shape':list(cdf.shape),'dtype':str(cdf.dtype),'cdf_sha256':tensor_hash(cdf)}
    def enc(cdf,symbols,*args,**kwargs):
        r = cdf_record(cdf); r['symbol_sha256'] = tensor_hash(symbols)
        out = enc_original(cdf,symbols,*args,**kwargs)
        cdfs.append(r); return out
    def dec(cdf,stream,*args,**kwargs):
        r = cdf_record(cdf); i = r['index']; assert i<len(expected)
        for key in ('index','shape','dtype','cdf_sha256'):
            assert r[key]==expected[i][key], ('CDF mismatch before decoding',i,key)
        out = dec_original(cdf,stream,*args,**kwargs)
        r['symbol_sha256'] = tensor_hash(out)
        assert r['symbol_sha256']==expected[i]['symbol_sha256'], ('Symbol mismatch',i)
        cdfs.append(r); return out
    script = repo/('compress.py' if a.operation=='encoder' else 'decompress.py')
    source = script.read_text(); prefix = 'enc' if a.operation=='encoder' else 'dec'
    replacements = {'net.cuda().eval()':'net.cuda().eval(); install_int8(net)',
                    prefix+'_time_start = time.time()':prefix+'_time_start = time.time(); audit_begin()',
                    prefix+'_time_end = time.time()':'audit_end(); '+prefix+'_time_end = time.time()'}
    for old,new in replacements.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    scene=repo/'data/kittidet_examples/000001.ply'; ckpt=repo/'model/KITTIDetection/ckpt.pt'
    bit.parent.mkdir(exist_ok=True); reconstructed.parent.mkdir(exist_ok=True)
    if a.operation=='encoder':
        sys.argv=[str(script),f'--input_glob={scene}',f'--output_folder={bit.parent}',f'--ckpt={ckpt}',f'--posQ={a.posQ}']
    else:
        sys.argv=[str(script),f'--input_glob={bit}',f'--output_folder={reconstructed.parent}',f'--ckpt={ckpt}']
    torchac.encode_int16_normalized_cdf=enc; torchac.decode_int16_normalized_cdf=dec
    try:
        with torch.no_grad():
            exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script),'install_int8':install_int8,'audit_begin':begin,'audit_end':end})
        torch.cuda.synchronize()
        assert not active and len(cdfs)==int(ref['cdf_calls'])
        assert all(len(v)==len(cdfs)//2 for v in layer_calls.values())
        if a.operation=='decoder':
            assert cdfs==expected
            assert layers==enc_report['layers'],'Quantized weight mismatch'
        audited.save(work/f'{a.operation}_cdf.json',cdfs)
        geometry=None
        if a.operation=='decoder':
            check=subprocess.run([sys.executable,str(repo/'verify_rd_geometry.py'),str(scene),str(reconstructed),str(a.posQ),'False'],capture_output=True,text=True,check=True)
            geometry=json.loads(check.stdout.strip().splitlines()[-1])
            assert geometry['voxel_identity'] and geometry['geometry_sha256']==fp32['geometry_sha256']
            for field in ('original_points','decoded_points','expected_voxels','decoded_voxels'):
                assert geometry[field]==int(fp32[field]),field
        nbytes=bit.stat().st_size; bpp=nbytes*8/int(fp32['original_points'])
        report={'status':'PASS','mode':MODE,'operation':a.operation,'posQ':a.posQ,'gpu_uuid':uuid,
                'bitstream_sha256':sha(bit),'bitstream_bytes':nbytes,'BPP':bpp,
                'FP32_BPP':float(fp32['BPP']),'FP16_C_BPP':float(ref['BPP']),
                'delta_BPP_vs_FP32_percent':100*(bpp/float(fp32['BPP'])-1),
                'delta_BPP_vs_FP16_C_percent':100*(bpp/float(ref['BPP'])-1),
                'cdf_calls':len(cdfs),'cdf_symbol_identity':True if a.operation=='decoder' else None,
                'geometry':geometry,'layers':layers,'layer_calls':layer_calls,
                'script_sha256':sha(__file__),'profiler_sha256':PROFILER_SHA,'pilot_sha256':PILOT_SHA,
                'energy_measured':False,'native_latency_measured':False}
        audited.save(work/f'{a.operation}_report.json',report)
        print('FUNCTIONAL PASS',a.operation,'| posQ',a.posQ,'| BPP',bpp,'| CDF calls',len(cdfs),flush=True)
    except BaseException as exc:
        audited.save(work/f'{a.operation}_failure.json',{'status':'FAILED','error':repr(exc),'completed_cdf_calls':len(cdfs),'layer_calls':layer_calls})
        raise
    finally:
        Network.__init__=original_init
        torchac.encode_int16_normalized_cdf=enc_original; torchac.decode_int16_normalized_cdf=dec_original

if __name__=='__main__': main()
