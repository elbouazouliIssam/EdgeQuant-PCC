"""New orchestration only: call the unmodified historical P3 twice per mode."""
import argparse, csv, hashlib, json, math, os, subprocess, sys
from pathlib import Path
from importlib import metadata
HERE=Path(__file__).resolve().parent

def require(condition,message):
    if not condition: raise RuntimeError(message)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def command(args, cwd, log):
    print('RUN', ' '.join(map(str,args)),flush=True)
    with log.open('w') as f:
        ret=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
    require(ret.returncode==0,f'Failed, see {log}')
    return log.read_text()
def extract(text,prefix):
    matches=[line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    require(len(matches)==1,f'Expected exactly one {prefix} record')
    return json.loads(matches[0])
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--work',required=True,type=Path);parser.add_argument('--commit',required=True,help='Full EdgeQuant-PCC git commit SHA');args=parser.parse_args()
    require(len(args.commit)==40 and all(c in '0123456789abcdef' for c in args.commit),'Expected full git SHA')
    # The bundle must be committed in the checkout whose revision is supplied.
    head=subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip()
    require(head==args.commit,'Commit does not match current checkout')
    dirty=subprocess.check_output(['git','-C',str(HERE),'status','--porcelain','--untracked-files=no'],text=True)
    require(not dirty.strip(),'Tracked checkout modifications: commit or restore before running')
    for f in HERE.rglob('*'):
        if f.is_file() and '__pycache__' not in f.parts:
            subprocess.run(['git','-C',str(HERE),'ls-files','--error-unmatch',str(f)],check=True,stdout=subprocess.DEVNULL)
    root=args.work.resolve();m=json.loads((HERE/'manifest.json').read_text());refs=json.loads((HERE/'reference.json').read_text())
    for group in ('sources','assets'):
        for name,expected in m[group].items(): require(sha(root/name)==expected,f'SHA mismatch: {name}')
    import torch, torchsparse, pynvml as nv, numpy, open3d
    require(sys.version_info[:3]==(3,10,22),'Historical Python required: 3.10.22')
    require(torch.__version__=='2.2.1+cu118' and torch.version.cuda=='11.8','Historical PyTorch/CUDA required')
    require(torchsparse.__version__=='2.1.0','TorchSparse 2.1.0 required')
    require(numpy.__version__=='1.26.4' and open3d.__version__=='0.20.0','Historical NumPy/Open3D required')
    require(metadata.version('torchac')=='0.9.3','TorchAC 0.9.3 required')
    require(metadata.version('nvidia-ml-py')=='13.615.71','Historical NVML Python binding required')
    nv.nvmlInit()
    try:
        require(nv.nvmlDeviceGetCount()==1 and torch.cuda.device_count()==1,'P3 reads NVML physical index 0; use a single-GPU host')
        require('T4' in torch.cuda.get_device_name(0),'Use Tesla T4')
        h=nv.nvmlDeviceGetHandleByIndex(0);gpu=nv.nvmlDeviceGetUUID(h);power_limit=nv.nvmlDeviceGetPowerManagementLimit(h)/1000
        require(power_limit==70.0,'Historical T4 qualification power limit: 70 W')
        nv.nvmlDeviceGetTotalEnergyConsumption(h)
    finally: nv.nvmlShutdown()
    out=root/'minimal_output';out.mkdir(exist_ok=False)
    (out/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    (out/'nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi','-q'],text=True))
    report={'status':'RUNNING','commit':head,'gpu_uuid':gpu,'power_limit_W':power_limit,'posQ':16,'scene':'KITTI 000001','repetitions':1,'p3_sha256':m['sources']['measure_energy_precision_p3.py'],'modes':{}}
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    save()
    try:
        for mode,ref in refs.items():
            d=out/mode;d.mkdir();enc=d/'encoded';dec=d/'decoded';enc.mkdir();dec.mkdir()
            common=['--ckpt',str(root/'model/KITTIDetection/ckpt.pt'),'--channels','32','--kernel_size','3']
            original=root/'data/kittidet_examples/000001.ply';bit=enc/'000001.ply.bin';ply=dec/'000001.ply.bin.ply'
            base=[sys.executable,str(root/'measure_energy_precision_p3.py'),mode]
            phases={}
            for op,extra in [('compress',['--input_glob',str(original),'--output_folder',str(enc),'--posQ','16']),('decompress',['--input_glob',str(bit),'--output_folder',str(dec)])]:
                if op=='decompress': require(bit.is_file(),'Missing encoded file')
                data=extract(command(base+[op]+extra+common,root,d/(op+'.log')),'ENERGY_JSON: ')
                require(data['precision']==mode and data['operation']==op and data['energy_protocol']=='P3_CPU_MEMORY_OUTPUT','Protocol/mode mismatch')
                require(data['gpu_uuid']==gpu and data['samples']>0 and data['warmup_samples']==5 and data['block_duration_s']>=10,'Hardware or duration mismatch')
                require(data['block_energy_J']>0 and math.isclose(data['energy_gpu_J'],data['block_energy_J']/data['samples'],rel_tol=1e-9),'Energy mismatch')
                require(math.isclose(data['average_power_W'],data['block_energy_J']/data['block_duration_s'],rel_tol=1e-9),'Power mismatch')
                require(data['output_materialized_on_cpu'] and not data['repeated_disk_output'],'Output policy mismatch')
                phases[op]=data
            raw=command([sys.executable,str(root/'verify_rd_geometry.py'),str(original),str(ply),'16','False'],root,d/'geometry.log')
            geo=json.loads(raw.strip().splitlines()[-1]); bpp=bit.stat().st_size*8/geo['original_points']
            checks={'bitstream_hash':sha(bit)==ref['bitstream_sha256'],'bitstream_size':bit.stat().st_size==int(ref['bitstream_bytes']),'geometry_hash':geo['geometry_sha256']==ref['geometry_sha256'],'voxel_identity':geo['voxel_identity'],'point_counts':all(geo[k]==int(ref[k]) for k in ('original_points','decoded_points','expected_voxels','decoded_voxels')),'BPP':math.isclose(bpp,float(ref['BPP']),rel_tol=1e-12)}
            report['modes'][mode]={'phases':phases,'geometry':geo,'bitstream_sha256':sha(bit),'BPP':bpp,'checks':checks,'energy_J':sum(x['energy_gpu_J'] for x in phases.values()),'core_latency_ms':sum(x['core_latency_ms'] for x in phases.values())};save()
            require(all(checks.values()),f'Historical functional checks failed for {mode}: {checks}')
        a,b=(report['modes'][mode] for mode in ('FP32','FP16_SELECTIVE_C'))
        report['paired_savings_percent']={k:100*(1-b[k]/a[k]) for k in ('energy_J','core_latency_ms')}
        report['status']='PASS';save()
        with (out/'summary.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['mode','energy_J','core_latency_ms','BPP','bitstream_sha256','geometry_sha256'])
            for mode,v in report['modes'].items():w.writerow([mode,v['energy_J'],v['core_latency_ms'],v['BPP'],v['bitstream_sha256'],v['geometry']['geometry_sha256']])
        print('PASS:',out/'report.json')
    except Exception as e:
        report['status']='FAIL';report['error']=str(e);save();raise
if __name__=='__main__': main()
