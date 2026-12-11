"""MP.2 — Isolated GPU board energy of the ten learned RENO sparse convolutions.
Uses the audited modular profiler; no modification of original RENO sources.
Fresh-cache replay includes input reconstruction/cloning; not additive attribution.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path('/content/drive/MyDrive/EdgeQuant-PCC/RENO-main')
NAMES = [f'{block}.{suffix}' for block in ('prior_resnet','target_resnet')
         for suffix in ('0','2.conv0','2.conv1','3.conv0','3.conv1')]
PROFILER_SHA = '7c0f05eddcedd67a17d282ac151df7e64777be66622edef3e9c8ef824ae07397'
INPUT_SHA = '4bc31e2e7357dce2ba2cf4cd7762519b6432af55d55a2e0e29f3341c2f20b997'
CHECKPOINT_SHA = 'bfdd9472b641d0d3135b5ea92e13c8d41fd6748eaf171a2c7c5e59fec6623811'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def derive(source):
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1, old
        source=source.replace(old,new)
    replace('MODES = [', 'LAYER_NAMES = '+repr(NAMES)+'\nMODES = [')
    replace('if not active: return fn(*args,**kwargs)',
            'if not active or name not in LAYER_NAMES: return fn(*args,**kwargs)')
    # Wrap the internal convolution forward, after the historical precision hooks
    # are installed on the parent modules. FP16-C uses half features internally.
    replace('    original_ops={n:', '''    precision_init = Network.__init__
    def layer_init(net, *args, **kwargs):
        precision_init(net, *args, **kwargs)
        from torchsparse import nn as spnn
        convs = {name: m for name, m in net.named_modules() if isinstance(m, spnn.Conv3d)}
        assert set(convs) == set(LAYER_NAMES) | {'fog.conv'}
        for name in LAYER_NAMES:
            m = convs[name]
            dtype = torch.float16 if a.mode == 'FP16_SELECTIVE_C' else torch.float32
            assert m.kernel.dtype == dtype
            original_forward = m.forward
            def measured(*args, _fn=original_forward, _name=name, _m=m, _dtype=dtype, **kwargs):
                if active:
                    assert _m.kernel.dtype == _dtype and args[0].feats.dtype == _dtype
                    out = track(_name, _fn, *args, **kwargs)
                    assert out.feats.dtype == _dtype
                    return out
                return _fn(*args, **kwargs)
            m.forward = measured
    Network.__init__ = layer_init
    original_ops={n:''')
    replace('assert total is not None and not active and records',
            'assert total is not None and not active and set(records)==set(LAYER_NAMES)\n        assert all(len(v)==len(cdfs)//2 for v in records.values())')
    replace("'energy_scope':'GPU board, isolated replay including input cloning, not additive; prep measured separately'", "'energy_scope':'GPU board, isolated convolution forward replay, fresh cache, including input cloning; not additive; optional prep measured separately'")
    compile(source,'derived_layer_profiler.py','exec')
    return source

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--repo',type=Path,default=Path('/content/RENO-main'))
    p.add_argument('--python',type=Path,default=Path('/content/reno_env/bin/python'))
    p.add_argument('--modes',default='FP32',help='FP32 or FP32,FP16_SELECTIVE_C')
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--prep',action='store_true',help='Also measure input preparation only (not subtracted)')
    p.add_argument('--check-source',action='store_true')
    a=p.parse_args()
    mp=a.root/'runs/FP16_MODULAR_ENERGY'; tools=mp/'TOOLS'
    audit=mp/'SOURCE_AUDIT/20261202_195158_473853'
    profiler=tools/'measure_energy_modular_fp16.py'
    assert sha(profiler)==PROFILER_SHA
    source=derive(profiler.read_text())
    if a.check_source:
        with tempfile.TemporaryDirectory() as d:
            worker=Path(d)/'derived_layer_profiler.py'; worker.write_text(source)
            subprocess.run([sys.executable,str(worker),'--source-audit',str(audit),'--check-source'],check=True)
        print('Layer profiler static check PASS'); return
    assert a.seconds>=10 and a.reps>=2
    modes=a.modes.split(','); assert len(modes)==len(set(modes)) and set(modes)<={'FP32','FP16_SELECTIVE_C'}
    assert sha(a.repo/'data/kittidet_examples/000001.ply')==INPUT_SHA
    assert sha(a.repo/'model/KITTIDetection/ckpt.pt')==CHECKPOINT_SHA
    ptr=json.loads((mp/'LATEST_GPU_RESTORATION.json').read_text())
    restoration=json.loads(Path(ptr['report_path']).read_text()); assert restoration['status']=='PASS'
    uuid=restoration['gpu_uuid']; env=os.environ.copy(); env.update(restoration['environment_variables']); env['CUDA_VISIBLE_DEVICES']=uuid
    available=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert uuid in available,'Restore GPU environment first'
    session=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=mp/'RESNET_LAYER_PROFILING'/session; out.mkdir(parents=True)
    worker=out/'derived_layer_profiler.py'; worker.write_text(source)
    policies='fresh,prep' if a.prep else 'fresh'
    (out/'configuration.json').write_text(json.dumps({'gpu_uuid':uuid,'modes':modes,'scene':'000001','posQ':16,'seconds':a.seconds,'reps':a.reps,'policies':policies,'source_profiler_sha256':PROFILER_SHA,'worker_sha256':sha(worker),'runner_sha256':sha(__file__),'input_sha256':INPUT_SHA,'checkpoint_sha256':CHECKPOINT_SHA},indent=2))
    rows=[]
    for mode in modes:
        work=out/mode; work.mkdir()
        for op in ('encoder','decoder'):
            print(f'\n{mode} | {op}',flush=True)
            cmd=[str(a.python),'-u',str(worker),'--source-audit',str(audit),'--repo',str(a.repo),'--mode',mode,'--operation',op,'--dataset','KITTI','--scene','000001','--posQ','16','--work',str(work),'--gpu-uuid',uuid,'--seconds',str(a.seconds),'--reps',str(a.reps),'--modules',','.join(NAMES),'--policies',policies]
            with (work/f'{op}.log').open('w') as log:
                with subprocess.Popen(cmd,env=env,cwd=a.repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                    for line in proc.stdout:
                        log.write(line); log.flush()
                        if line.startswith('MODULE_JSON:'):
                            row=json.loads(line.split(':',1)[1]); print(f"{row['module']} | {row['policy']} | rep {row['repetition']} | {row['energy_per_cycle_J']:.6f} J",flush=True)
                        else: print(line,end='',flush=True)
                    assert proc.wait()==0, f'Worker failed, see {log.name}'
            report=json.loads((work/f'{op}_report.json').read_text()); assert report['status']=='PASS' and report['gpu_uuid']==uuid
            assert report['replay_modules_validated']==10
            if op=='decoder': assert report['geometry']['voxel_identity'] and report['cdf_symbol_identity']
            data=[json.loads(line) for line in (work/f'{op}_measurements.jsonl').read_text().splitlines()]
            assert len(data)==10*a.reps*len(policies.split(','))
            rows.extend(data)
    import pandas as pd
    import matplotlib.pyplot as plt
    df=pd.DataFrame(rows)
    keys=['mode','operation','module','policy']
    assert len(df)==len(modes)*2*10*a.reps*len(policies.split(','))
    assert not df.duplicated(keys+['repetition']).any()
    assert df.groupby(keys).size().eq(a.reps).all()
    df.to_csv(out/'raw_layer_energy.csv',index=False)
    stats=df.groupby(keys,as_index=False).agg(mean_energy_J=('energy_per_cycle_J','mean'),std_energy_J=('energy_per_cycle_J','std'),mean_replay_ms=('replay_ms','mean'),mean_power_W=('average_power_W','mean'),min_cycles=('cycles','min'),calls_per_cycle=('calls_per_cycle','first'),repetitions=('repetition','count'))
    stats['cv_percent']=100*stats.std_energy_J/stats.mean_energy_J
    stats.to_csv(out/'layer_energy_summary.csv',index=False)
    fresh=stats[stats.policy=='fresh']; max_x=float((fresh.mean_energy_J+fresh.std_energy_J).max())*1.25
    for mode in modes:
        fig,axes=plt.subplots(1,2,figsize=(15,6),sharex=True)
        for ax,op,color in zip(axes,['encoder','decoder'],['#377eb8','#e68642']):
            sub=fresh[(fresh['mode']==mode)&(fresh.operation==op)].sort_values('mean_energy_J')
            ax.barh(sub.module,sub.mean_energy_J,xerr=sub.std_energy_J,color=color,capsize=3)
            for y,(_,r) in enumerate(sub.iterrows()): ax.text(r.mean_energy_J+r.std_energy_J+max_x*.01,y,f'{r.mean_energy_J:.3f}',va='center',fontsize=9)
            ax.set_title(op.capitalize()); ax.set_xlim(0,max_x); ax.set_xlabel('GPU energy per isolated replay cycle (J)'); ax.grid(axis='x',alpha=.35); ax.set_axisbelow(True)
        fig.suptitle(f'RENO {mode} | KITTI 000001 | posQ=16 | fresh cache | mean ± SD ({a.reps} repetitions)')
        fig.tight_layout()
        for ext in ['png','pdf']: fig.savefig(out/f'RESNET_LAYER_ENERGY_{mode}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    print(fresh.to_string(index=False))
    (out/'report.json').write_text(json.dumps({'status':'COMPLETE','rows':len(df),'gpu_uuid':uuid,'raw_sha256':sha(out/'raw_layer_energy.csv'),'summary_sha256':sha(out/'layer_energy_summary.csv'),'scope':'Fresh-cache isolated convolution replay, includes input preparation; not additive or native attribution','high_cv_groups':int((fresh.cv_percent>10).sum()),'low_cycle_groups':int((fresh.min_cycles<10).sum())},indent=2))
    print('\nRESNET LAYER PROFILING COMPLETE | Output:',out,flush=True)

if __name__=='__main__': main()
