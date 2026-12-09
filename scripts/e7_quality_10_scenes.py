"""CPU-only evaluation of saved RENO reconstructions. Historical 140 + 210 new."""
import argparse, hashlib, json, os, re, shutil, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

KEY=['dataset','scene','posQ','mode']
MODES=['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
EVAL_SHA='758e1d7a744bfae3094d7781a4c1c9d15810b054d9a866785ace6c96a1ff5f96'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(t,p)
def table(p): return pd.read_csv(p,dtype={'scene':str})
def checked(p,digest):
    assert sha(p)==digest, f'Checksum mismatch: {p}'; return table(p)
def resolve(root,p):
    p=Path(str(p))
    if not p.exists() and '/RENO-main/' in str(p): p=root/str(p).split('/RENO-main/',1)[1]
    assert p.exists(),p; return p

def xyz(p):
    with Path(p).open('rb') as f:
        assert f.readline().strip()==b'ply' and f.readline().strip()==b'format ascii 1.0',p
        n=None; props=[]; vertex=False
        for _ in range(200):
            line=f.readline(); assert line,p
            w=line.decode('ascii').split()
            if not w: continue
            if w[0]=='end_header': break
            if w[0]=='element':
                vertex=w[1]=='vertex'
                if vertex: n=int(w[2])
            if vertex and w[0]=='property': props.append(w[-1])
        else: raise ValueError(f'Invalid PLY header: {p}')
        assert n is not None and n>0
        x=np.loadtxt(f,usecols=[props.index(k) for k in ('x','y','z')],max_rows=n,ndmin=2)
    assert x.shape==(n,3) and np.isfinite(x).all(),p
    return x

def voxels(x,q,d):
    a=x if d=='Ford' else x/0.001+131072
    return np.unique(np.rint(a/q).astype('<i4'),axis=0)

def parse(log):
    assert 'version 0.13.4' in log and 'Job done!' in log, 'Incomplete MPEG evaluation'
    out={}
    for field,kind,metric in [('D1_PSNR','PSNR','p2point'),('D2_PSNR','PSNR','p2plane'),('D1_MSE','MSE','p2point'),('D2_MSE','MSE','p2plane')]:
        prefix=r'mseF,PSNR' if kind=='PSNR' else r'mseF'
        hits=re.findall(r'^\s*'+prefix+r'\s*\('+metric+r'\)\s*:\s*([^\s]+)',log,re.M)
        assert len(hits)==1,(field,hits)
        out[field]=float(hits[0]); assert np.isfinite(out[field]),(field,hits)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--all',action='store_true'); a=p.parse_args()
    root=a.root; runs=root/'runs'; base=runs/'FP16_10_SCENES'; out=base/'QUALITY_10_SCENES'; cache=out/'EVALUATIONS'; cache.mkdir(parents=True,exist_ok=True)
    mr=load(out/'normal_preparation_report.json'); assert mr['status']=='COMPLETE'
    manifest=checked(out/'QUALITY_REFERENCE_MANIFEST.csv',mr['manifest_sha256']); assert len(manifest)==10
    fr=base/'FUNCTIONAL_EXTENSION'; frep=load(fr/'final_functional_report.json'); assert frep['status']=='COMPLETE'
    refs=checked(fr/'ALL_350_FUNCTIONAL_REFERENCES.csv',frep['results_sha256']); assert len(refs)==350 and not refs.duplicated(KEY).any() and refs.status.eq('PASS').all()
    assert refs.groupby(['dataset','scene','posQ']).geometry_sha256.nunique().eq(1).all()
    hist=runs/'FP16_QUALITY_EVALUATION/FULL_QUALITY_EVALUATION'; hr=load(hist/'full_quality_report.json'); assert hr['measurement_status']=='COMPLETE' and hr['evaluator_sha256']==EVAL_SHA
    old=checked(hist/'full_quality_results.csv',hr['quality_results_sha256']); assert len(old)==140 and not old.duplicated(KEY).any()
    old=old.merge(refs[KEY+['bitstream_sha256','geometry_sha256','BPP']],on=KEY,suffixes=('','_ref'),validate='one_to_one')
    assert len(old)==140
    for c in ['bitstream_sha256','geometry_sha256']: assert old[c].eq(old[c+'_ref']).all(),c
    assert np.allclose(old.BPP,old.BPP_ref,rtol=1e-10,atol=1e-10)
    old=old.drop(columns=['BPP_ref','bitstream_sha256_ref','geometry_sha256_ref'])
    old=old.merge(manifest[['dataset','scene','file_sha256','quality_normals_sha256','quality_normal_method']],on=['dataset','scene'],validate='many_to_one')
    assert old.original_sha256.eq(old.file_sha256).all() and old.file_sha256.eq(old.quality_normals_sha256).all()
    old['quality_origin']='historical_MPEG'; old['quality_status']='PASS'
    assert np.isfinite(old[['D1_PSNR','D2_PSNR','D1_MSE','D2_MSE']]).all().all()
    pending=refs.merge(old[KEY],on=KEY,how='left',indicator=True,validate='one_to_one'); pending=pending[pending._merge=='left_only'].drop(columns='_merge'); assert len(pending)==210
    exe_source=root/'third_party/pc_error_d'; assert sha(exe_source)==EVAL_SHA
    exe=Path('/content/e7_pc_error_d'); shutil.copyfile(exe_source,exe); exe.chmod(0o755); assert sha(exe)==EVAL_SHA
    print('[1] Historical quality / functional references / evaluator: PASS',flush=True)
    # Verify inputs once. Original coordinates and normal references must match at PLY-declared precision.
    scenes={}
    for r in manifest.to_dict('records'):
        src=resolve(root,r['path']); norm=resolve(root,r['quality_normals_path']); assert sha(src)==r['file_sha256'] and sha(norm)==r['quality_normals_sha256']
        scenes[r['dataset'],r['scene']]=(r,src,norm)
    jobs=[]; missing=[]
    # Read actual reconstruction from the persistent functional artifacts, not P3 temporary output.
    for r in pending.to_dict('records'):
        d,s,q,mode=(r[k] for k in KEY); q=int(q); m,src,norm=scenes[d,s]
        try:
            w=resolve(root,r['artifact_directory']); rec=w/'decoded'/(src.name+'.bin.ply'); bit=w/'compressed'/(src.name+'.bin')
            assert rec.is_file() and bit.is_file(),w
        except (AssertionError,ValueError) as e:
            missing.append({**{k:r[k] for k in KEY},'problem':str(e)}); continue
        assert sha(bit)==r['bitstream_sha256'],bit
        assert np.isclose(bit.stat().st_size*8/int(r['original_points']),r['BPP'],rtol=1e-10,atol=1e-10)
        dr=load(w/'decoder_report.json'); assert dr['status']=='PASS' and dr['geometry']['geometry_sha256']==r['geometry_sha256'] and dr['bitstream_sha256']==r['bitstream_sha256']
        recsha=sha(rec)
        if dr.get('reconstruction_sha256'): assert recsha==dr['reconstruction_sha256'],rec
        x=xyz(rec); v=voxels(x,q,d); assert hashlib.sha256(v.tobytes()).hexdigest()==r['geometry_sha256'],rec
        assert len(v)==dr['geometry']['decoded_voxels']
        j={**{k:r[k] for k in KEY},'original_sha256':sha(src),'normals_sha256':sha(norm),'quality_normal_method':m['quality_normal_method'],'resolution':float(m['resolution']),'evaluator_sha256':EVAL_SHA,'evaluator_version':'0.13.4','bitstream_sha256':r['bitstream_sha256'],'geometry_sha256':r['geometry_sha256'],'reconstructed_file_sha256':recsha,'prior_reconstruction_file_hash_verified':bool(dr.get('reconstruction_sha256')),'BPP':float(r['BPP']),'original_points':int(r['original_points']),'decoded_points':len(x),'original_path':str(src),'normals_path':str(norm),'reconstruction_path':str(rec)}
        jobs.append(j)
    pd.DataFrame(jobs).to_csv(out/'E7_RECONSTRUCTION_INVENTORY.csv',index=False)
    if missing:
        pd.DataFrame(missing).to_csv(out/'E7_MISSING_RECONSTRUCTIONS.csv',index=False); print(pd.DataFrame(missing).to_string(index=False)); raise RuntimeError('Missing persistent artifacts; no reconstruction regenerated.')
    assert len(jobs)==210
    # Exact decoded coordinate-set equality (not merely voxel hash equality), before measuring quality.
    for (_,_,_), group in pd.DataFrame(jobs).groupby(['dataset','scene','posQ']):
        assert len(group)==5
        fp=group[group['mode']=='FP32'].iloc[0]; v0=np.unique(xyz(fp.reconstruction_path),axis=0)
        for rec in group.reconstruction_path: assert np.array_equal(v0,np.unique(xyz(rec),axis=0)),rec
    print('[2] 210 reconstruction references + exact FP32 coordinate sets: PASS',flush=True)
    pilot=lambda j: j['posQ']==16 and j['scene'] in ['004000','Ford_03_vox1mm-0200']
    jobs.sort(key=lambda j:(not pilot(j),j['dataset'],j['scene'],j['posQ'],MODES.index(j['mode'])))
    records=[]
    for j in jobs:
        d,s,q,m=(j[k] for k in KEY); name=f'{d}_{s}_Q{q}_{m}'; result=cache/(name+'.json'); log=cache/(name+'.log')
        # Provenance is checked again on resume. Never accept cache without its log.
        if result.exists():
            r=load(result); assert r['configuration']==j and r['log_sha256']==sha(log); values=parse(log.read_text()); assert values==r['metrics']; label='REUSE'
        elif a.all or pilot(j):
            cmd=[str(exe),f'--fileA={j["original_path"]}',f'--fileB={j["reconstruction_path"]}',f'--inputNorm={j["normals_path"]}',f'--resolution={j["resolution"]:g}','--singlePass=0','--hausdorff=0','--color=0','--lidar=0','--dropdups=2','--neighborsProc=1','--averageNormals=1','--nbThreads=1']
            proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600); log.write_text(proc.stdout); assert proc.returncode==0,log
            values=parse(proc.stdout); save(result,{'configuration':j,'metrics':values,'command':cmd,'log_sha256':sha(log)}); label='PASS'
        else: continue
        records.append({**j,**values,'quality_origin':'new_MPEG','quality_status':'PASS','metrics_log_sha256':sha(log)})
        print(f'[{len(records)}/210] {d} {s} Q{q} {m} | D1={values["D1_PSNR"]:.4f} D2={values["D2_PSNR"]:.4f} | {label}',flush=True)
    new=pd.DataFrame(records); assert len(new)>=10
    new.to_csv(out/'NEW_QUALITY_RESULTS.csv',index=False)
    combined=pd.concat([old,new],ignore_index=True,sort=False); assert not combined.duplicated(KEY).any()
    fp=combined[combined['mode']=='FP32'][['dataset','scene','posQ','D1_PSNR','D2_PSNR','D1_MSE','D2_MSE','BPP']].rename(columns={c:c+'_baseline' for c in ['D1_PSNR','D2_PSNR','D1_MSE','D2_MSE','BPP']})
    combined=combined.merge(fp,on=['dataset','scene','posQ'],validate='many_to_one'); assert len(combined)==140+len(new)
    for c in ['D1_PSNR','D2_PSNR','D1_MSE','D2_MSE']: combined['delta_'+c]=combined[c]-combined[c+'_baseline']
    combined['delta_BPP_percent']=100*(combined.BPP/combined.BPP_baseline-1)
    final=out/('ALL_350_QUALITY_RESULTS.csv' if len(combined)==350 else 'PARTIAL_QUALITY_RESULTS.csv'); combined.to_csv(final,index=False)
    rep={'status':'COMPLETE' if len(combined)==350 else 'PARTIAL','historical_reused':140,'new_evaluations':len(new),'total_configurations':len(combined),'evaluator_sha256':EVAL_SHA,'max_abs_D1_delta_dB':float(combined.delta_D1_PSNR.abs().max()),'max_abs_D2_delta_dB':float(combined.delta_D2_PSNR.abs().max()),'max_abs_BPP_delta_percent':float(combined.delta_BPP_percent.abs().max()),'results_file':str(final),'results_sha256':sha(final),'GPU_computation':False}
    save(out/'E7_quality_report.json',rep); print(json.dumps(rep,indent=2),flush=True)
if __name__=='__main__': main()
