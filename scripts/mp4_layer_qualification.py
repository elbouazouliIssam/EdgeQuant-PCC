"""MP.4.1: single sparse-convolution FP16 functional qualification; no timing."""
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
LAYER_NAMES = [f"{block}.{suffix}" for block in ("prior_resnet", "target_resnet")
               for suffix in ("0", "2.conv0", "2.conv1", "3.conv0", "3.conv1")]
LAYER_MODES = {f"FP16_L{i:02d}": name for i, name in enumerate(LAYER_NAMES, 1)}
MODES = ['FP32','FP16_SELECTIVE_C'] + list(LAYER_MODES)
INPUT_SHA = '4bc31e2e7357dce2ba2cf4cd7762519b6432af55d55a2e0e29f3341c2f20b997'
CHECKPOINT_SHA = 'bfdd9472b641d0d3135b5ea92e13c8d41fd6748eaf171a2c7c5e59fec6623811'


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
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--posQ', type=int, choices=[8,16,32,512], required=True)
    p.add_argument('--scene-path', type=Path, required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--operation', choices=['encoder','decoder'], required=True)
    p.add_argument('--gpu-uuid', required=True)
    a = p.parse_args()
    repo, work = a.repo.resolve(), a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    assert not (work/f'{a.operation}_report.json').exists(), 'Use a new work directory'
    assert sha(a.profiler) == PROFILER_SHA
    audited = load_module('audited_profiler', a.profiler)
    _, hooks, refs, _ = audited.check_sources(a.audit)
    for name in ['compress.py','decompress.py','network.py','kit/nn.py','kit/op.py','kit/io.py','verify_rd_geometry.py']:
        assert sha(repo/name) == audited.HASHES[name], name
    scene = a.scene_path.resolve()
    assert scene.is_file() and scene.suffix == '.ply' and scene.stem == '000001'
    assert scene.read_bytes().startswith(b'ply\nformat ascii 1.0\n')
    mode = a.mode
    chosen = LAYER_MODES.get(mode)
    selected = set(LAYER_NAMES if mode == "FP16_SELECTIVE_C" else ([chosen] if chosen else []))
    input_sha = sha(scene)
    assert input_sha == INPUT_SHA
    assert sha(repo/"model/KITTIDetection/ckpt.pt") == CHECKPOINT_SHA
    reference = next(r for r in refs if r["dataset"]=="KITTI" and r["scene"]==scene.stem and int(r["posQ"])==a.posQ and r["mode"]=="FP32")
    sys.path.insert(0,str(repo)); os.chdir(repo)
    import torch
    import torchac
    import pynvml as nv
    from network import Network
    from torchsparse import nn as spnn
    assert torch.__version__ == '2.2.1+cu118'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 'T4' in torch.cuda.get_device_name(0)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == a.gpu_uuid
    nv.nvmlInit(); handle = nv.nvmlDeviceGetHandleByUUID(a.gpu_uuid)
    uuid = nv.nvmlDeviceGetUUID(handle)
    if isinstance(uuid, bytes): uuid = uuid.decode()
    assert uuid == a.gpu_uuid
    active = False; cdfs = []; layers = {}; layer_calls = {n:[] for n in LAYER_NAMES}
    handles = []; original_init = Network.__init__
    ns = {'torch':torch,'copy':copy,'Network':Network,'original_init':original_init,'handles':handles,'MODE':mode if mode in ('FP32','FP16_SELECTIVE_C') else 'FP32'}
    exec(compile(hooks,'audited_hooks','exec'),ns)
    def init_selected(net, *args, **kwargs):
        ns['patched_init'](net, *args, **kwargs)
        if chosen:
            m = dict(net.named_modules())[chosen]
            assert isinstance(m, spnn.Conv3d)
            m.half()
            handles.append(m.register_forward_pre_hook(ns['pre_hook']))
            handles.append(m.register_forward_hook(ns['post_hook']))
    Network.__init__ = init_selected
    def tensor_hash(t):
        return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    def install_layer_audit(net):
        convs = {name: m for name, m in net.named_modules() if isinstance(m, spnn.Conv3d)}
        assert set(convs) == set(LAYER_NAMES) | {'fog.conv'}, sorted(convs)
        assert not convs['fog.conv'].kernel.requires_grad
        for name, p in net.named_parameters():
            half = any(name.startswith(n + '.') for n in selected)
            assert p.dtype == (torch.float16 if half else torch.float32), (name, str(p.dtype))
        for name in LAYER_NAMES:
            m = convs[name]
            dtype = torch.float16 if name in selected else torch.float32
            assert m.kernel.dtype == dtype and m.kernel.is_cuda
            layers[name] = {'weight_dtype':str(dtype),'kernel_shape':list(m.kernel.shape),
                            'kernel_sha256':tensor_hash(m.kernel),
                            'parameter_count':sum(p.numel() for p in m.parameters())}
            def pre(module, inputs, name=name, dtype=dtype):
                x = inputs[0]
                assert x.feats.dtype == dtype and x.feats.is_cuda, (name, str(x.feats.dtype))
                assert x.coords.dtype == torch.int32
            def post(module, inputs, output, name=name, dtype=dtype):
                assert output.feats.dtype == dtype and output.feats.is_cuda, (name, str(output.feats.dtype))
                if active:
                    layer_calls[name].append({'input_dtype':str(inputs[0].feats.dtype),
                        'output_dtype':str(output.feats.dtype), 'rows':int(output.feats.shape[0])})
            # Audit sees actual convolution precision, before the FP32 return hook.
            handles.append(m.register_forward_pre_hook(pre))
            handles.append(m.register_forward_hook(post, prepend=True))
        print('Selected convolution layers:', sorted(selected), flush=True)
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
    bit = work/'compressed'/f'{scene.name}.bin'
    reconstructed = work/'decoded'/f'{scene.name}.bin.ply'
    expected = []
    if a.operation == 'decoder':
        enc_report = json.loads((work/'encoder_report.json').read_text())
        assert enc_report['status']=='PASS' and enc_report['gpu_uuid']==uuid and enc_report['posQ']==a.posQ and enc_report['mode']==mode and enc_report['input_sha256']==input_sha
        assert sha(bit)==enc_report['bitstream_sha256']
        expected = json.loads((work/'encoder_cdf.json').read_text())
        assert len(expected)==enc_report['cdf_calls'] and len(expected)>0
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
    replacements = {'net.cuda().eval()':'net.cuda().eval(); install_layer_audit(net)',
                    prefix+'_time_start = time.time()':prefix+'_time_start = time.time(); audit_begin()',
                    prefix+'_time_end = time.time()':'audit_end(); '+prefix+'_time_end = time.time()'}
    for old,new in replacements.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    ckpt=repo/'model/KITTIDetection/ckpt.pt'
    bit.parent.mkdir(exist_ok=True); reconstructed.parent.mkdir(exist_ok=True)
    if a.operation=='encoder':
        sys.argv=[str(script),f'--input_glob={scene}',f'--output_folder={bit.parent}',f'--ckpt={ckpt}',f'--posQ={a.posQ}']
    else:
        sys.argv=[str(script),f'--input_glob={bit}',f'--output_folder={reconstructed.parent}',f'--ckpt={ckpt}']
    torchac.encode_int16_normalized_cdf=enc; torchac.decode_int16_normalized_cdf=dec
    try:
        with torch.no_grad():
            exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script),'install_layer_audit':install_layer_audit,'audit_begin':begin,'audit_end':end})
        torch.cuda.synchronize()
        assert not active and len(cdfs)>0 and len(cdfs)%2==0
        assert set(layers) == set(LAYER_NAMES)
        assert all(len(v)==len(cdfs)//2 for v in layer_calls.values()), {k:len(v) for k,v in layer_calls.items()}
        if a.operation=='decoder':
            assert cdfs==expected
            assert layers==enc_report['layers'],'Quantized weight mismatch'
        audited.save(work/f'{a.operation}_cdf.json',cdfs)
        geometry=None
        if a.operation=='decoder':
            check=subprocess.run([sys.executable,str(repo/'verify_rd_geometry.py'),str(scene),str(reconstructed),str(a.posQ),'False'],capture_output=True,text=True,check=True)
            geometry=json.loads(check.stdout.strip().splitlines()[-1])
            assert geometry['voxel_identity']
            assert geometry['geometry_sha256']==reference['geometry_sha256']
        import kit.io as io
        npoints=len(io.read_points(str(scene)))
        assert npoints>0
        if geometry is not None: assert geometry['original_points']==npoints
        nbytes=bit.stat().st_size; bpp=nbytes*8/npoints
        if mode in ('FP32','FP16_SELECTIVE_C'):
            old = next(r for r in refs if r['dataset']=='KITTI' and r['scene']==scene.stem and int(r['posQ'])==a.posQ and r['mode']==mode)
            assert sha(bit)==old['bitstream_sha256'] and nbytes==int(old['bitstream_bytes'])
        report={'status':'PASS','mode':mode,'operation':a.operation,'posQ':a.posQ,'gpu_uuid':uuid,
                'scene':scene.stem,'input_sha256':input_sha,'original_points':npoints,
                'bitstream_sha256':sha(bit),'bitstream_bytes':nbytes,'BPP':bpp,
                'cdf_calls':len(cdfs),'cdf_symbol_identity':True if a.operation=='decoder' else None,
                'geometry':geometry,'layers':layers,'layer_calls':layer_calls,
                'script_sha256':sha(__file__),'profiler_sha256':PROFILER_SHA,'selected_layers':sorted(selected),'checkpoint_sha256':CHECKPOINT_SHA,
                'FP32_BPP':float(reference['BPP']),'delta_BPP_percent':100*(bpp/float(reference['BPP'])-1),'energy_measured':False,'native_latency_measured':False}
        assert sha(scene)==input_sha
        audited.save(work/f'{a.operation}_report.json',report)
        print('FUNCTIONAL PASS',a.operation,'| posQ',a.posQ,'| BPP',bpp,'| CDF calls',len(cdfs),flush=True)
    except BaseException as exc:
        audited.save(work/f'{a.operation}_failure.json',{'status':'FAILED','error':repr(exc),'completed_cdf_calls':len(cdfs),'layer_calls':layer_calls})
        raise
    finally:
        Network.__init__=original_init
        torchac.encode_int16_normalized_cdf=enc_original; torchac.decode_int16_normalized_cdf=dec_original

if __name__=='__main__': main()
