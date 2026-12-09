"""QV.5: all seven spatial quantization settings, exact numeric-precision audit.
CPU only; reads existing reconstructions; never regenerates missing data.
Run beside qv3_reno_qualitative.py.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
import qv3_reno_qualitative as qv3

Q=(8,16,32,64,128,256,512)
KEY=qv3.KEY
MODES=qv3.MODES

def directory(root, value):
    p=Path(str(value))
    if not p.is_dir() and '/RENO-main/' in str(p):
        p=root/str(p).split('/RENO-main/',1)[1]
    return p

def locate(root, row, energy, previous, digest_cache):
    key=tuple(row[k] for k in KEY)
    expected=row.reconstructed_file_sha256
    candidates=[]
    if key in previous:
        try: candidates.append(qv3.resolve(root,previous[key]))
        except AssertionError: pass
    # Search only the corresponding historical experiment folders.
    sub=energy
    for k,v in zip(KEY,key): sub=sub[sub[k].eq(v)]
    for value in sub.artifact_directory.dropna().unique():
        p=directory(root,value)
        if p.is_dir():
            candidates.extend(sorted(p.rglob(f'{row.scene}.ply.bin.ply')))
            candidates.extend(sorted(p.rglob('*.ply')))
    for p in dict.fromkeys(candidates):
        if not p.is_file(): continue
        if p not in digest_cache: digest_cache[p]=qv3.sha(p)
        if digest_cache[p]==expected: return p
    return None

def distance(a,b):
    return cKDTree(b).query(a,k=1,eps=0,workers=1)[0]*1000

def stats(e):
    return dict(n=len(e),rmse_mm=float(np.sqrt(np.mean(e**2))),mean_mm=float(e.mean()),p95_mm=float(np.percentile(e,95)),max_mm=float(e.max()),nonzero=int(np.count_nonzero(e))) if len(e) else dict(n=0,rmse_mm=None,mean_mm=None,p95_mm=None,max_mm=None,nonzero=0)

def roi_mask(p,b):
    return (p[:,0]>=b[0])&(p[:,0]<=b[1])&(p[:,1]>=b[2])&(p[:,1]<=b[3])

def save(fig,out,name,dpi):
    for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',dpi=dpi,facecolor='white',bbox_inches='tight')
    plt.close(fig)

def render_scene(out,d,s,gt,recs,errs,df,identities,norm,dpi):
    v=qv3.VIEWS[d,s]; b=v['roi']; pg=qv3.project(gt,v['yaw'],v['elevation'])
    fig,axs=plt.subplots(2,4,figsize=(13,7.4),facecolor='white')
    for ax,q in zip(axs.flat,[None,*Q]):
        p=pg if q is None else qv3.project(recs[q],v['yaw'],v['elevation'])
        n=qv3.draw(ax,p,b,1.5)
        for sp in ax.spines.values(): sp.set_visible(True);sp.set_linewidth(.5)
        if q is None: title=f'Original | ROI: {n:,} points'
        else:
            m=df[(df.posQ==q)&(df['mode']=='FP32')].iloc[0]
            title=f'posQ={q} | {m.BPP:.3f} BPP\nD1 {m.D1_PSNR:.2f} dB | ROI {n:,}'
        ax.set_title(title,fontsize=10,pad=6)
    fig.suptitle(f'{d} {s} — spatial quantization (same ROI)',fontsize=15,fontweight='bold')
    fig.subplots_adjust(top=.86,bottom=.16,hspace=.33,wspace=.12)
    c=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*qv3.ZLIM),cmap='turbo'),cax=fig.add_axes([.35,.08,.3,.017]),orientation='horizontal',extend='both');c.set_label('Sensor-frame Z (m), clipped',fontsize=9)
    nvalid=sum(identities)
    fig.text(.5,.025,f'FP32 reconstructions shown. Exact coordinate-set comparisons vs four FP16 modes: {nvalid}/28 pass. Same view and crop.',ha='center',fontsize=9)
    save(fig,out,f'QV05_{d}_ROI_All_posQ',dpi)
    # Error color on original source points, distance computed against entire FP32 cloud.
    fig,axs=plt.subplots(2,4,figsize=(13,7.4),facecolor='white')
    mask=roi_mask(pg,b); order=np.argsort(-pg[mask,2],kind='stable'); pp=pg[mask][order]
    for ax,q in zip(axs.flat,Q):
        e=errs[q][mask][order]
        ax.scatter(pp[:,0],pp[:,1],c=e,s=1.5,cmap='viridis',norm=norm,linewidths=0,rasterized=True)
        ax.set(xlim=b[:2],ylim=b[2:],xticks=[],yticks=[]);ax.set_aspect('equal',adjustable='box')
        rmse=stats(errs[q])['rmse_mm']; local=stats(e)['rmse_mm']
        ax.set_title(f'posQ={q}\nFull RMSE {rmse:.2f} | ROI {local:.2f} mm',fontsize=10)
    ax=axs.flat[-1];ax.axis('off');ax.text(.5,.55,'FP32 ↔ FP16\n'+f'{nvalid}/28 exact comparisons\n(on full coordinate sets)',ha='center',va='center',fontsize=12,transform=ax.transAxes)
    fig.suptitle(f'{d} {s} — original-to-FP32 local geometric error',fontsize=15,fontweight='bold')
    fig.subplots_adjust(top=.86,bottom=.16,hspace=.33,wspace=.12)
    c=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis'),cax=fig.add_axes([.31,.08,.38,.017]),orientation='horizontal');c.set_label('3D nearest-neighbor distance (mm), common symlog scale',fontsize=9)
    fig.text(.5,.025,'Colors on original points. ROI selected on original only; target search uses full reconstruction. No clipping of distances.',ha='center',fontsize=8.5)
    save(fig,out,f'QV05_{d}_ROI_Error_All_posQ',dpi)

def main(root,dpi=200):
    root=Path(root);runs=root/'runs';base=runs/'QUALITATIVE_VISUALIZATION';out=base/'V5';out.mkdir(parents=True,exist_ok=True)
    qdir=runs/'FP16_QUALITY_EVALUATION/FULL_QUALITY_EVALUATION';mdir=runs/'FP16_ENERGY_BATCH/HARMONIZED_PROTOCOL'
    quality=qv3.verified_csv(qdir/'full_quality_results.csv',qv3.load_json(qdir/'full_quality_report.json'),'quality_results_sha256')
    energy=qv3.verified_csv(mdir/'ALL_P3_CHAIN_RESULTS.csv',qv3.load_json(mdir/'FINAL_CAMPAIGN_REPORT.json'),'chain_results_sha256')
    manifest=qv3.csv(base/'qualitative_manifest.csv'); previous={tuple(r[k] for k in KEY):r.reconstruction_path for _,r in manifest.iterrows()}
    quality=quality[quality.apply(lambda r:(r.dataset,r.scene) in qv3.SCENES,axis=1)].copy()
    assert len(quality)==70 and not quality.duplicated(KEY).any()
    assert set(map(tuple,quality[KEY].to_numpy()))=={(d,s,q,m) for d,s in qv3.SCENES for q in Q for m in MODES}
    paths=[];cache={}
    for _,row in quality.iterrows():
        p=locate(root,row,energy,previous,cache)
        paths.append(str(p) if p else '')
    quality['verified_path']=paths
    quality[KEY+['reconstructed_file_sha256','verified_path']].to_csv(out/'QV05_reconstruction_inventory.csv',index=False)
    missing=quality[quality.verified_path.eq('')]
    print('Verified reconstruction references:',len(quality)-len(missing),'/70',flush=True)
    if len(missing):
        print('Missing hash-matched files:\n'+missing[KEY].to_string(index=False),flush=True)
        (out/'QV05_report.json').write_text(json.dumps(dict(status='MISSING_FILES',missing=len(missing),gpu_runs=0),indent=2))
        raise SystemExit('No figures generated: locate exact historical files before continuing.')
    audit=[];rows=[];payload={};global_max=0
    for d,s in qv3.SCENES:
        df=quality[(quality.dataset==d)&(quality.scene==s)]
        gtpath=root/'data'/('kittidet_examples' if d=='KITTI' else 'ford_vox1mm_examples')/f'{s}.ply'
        assert df.original_sha256.eq(qv3.sha(gtpath)).all()
        factor=.001 if d=='Ford' else 1.
        gt=np.unique(qv3.xyz(gtpath),axis=0)*factor
        v=qv3.VIEWS[d,s];gm=roi_mask(qv3.project(gt,v['yaw'],v['elevation']),v['roi'])
        recs={};errs={};identities=[]
        for q in Q:
            clouds={}
            for mode in MODES:
                r=df[(df.posQ==q)&(df['mode']==mode)].iloc[0]
                p=Path(r.verified_path); raw=qv3.xyz(p)
                assert qv3.sha(p)==r.reconstructed_file_sha256 and qv3.geometry_hash(raw,q,d)==r.geometry_sha256,(d,s,q,mode)
                clouds[mode]=np.unique(raw,axis=0)
            fp=clouds['FP32'];rec=fp*factor;recs[q]=rec
            for mode in MODES[1:]:
                a=clouds[mode];same=np.array_equal(fp,a);identities.append(bool(same))
                audit.append(dict(dataset=d,scene=s,posQ=q,mode=mode,fp32_points=len(fp),fp16_points=len(a),exact_coordinate_set_identity=bool(same)))
            for direction,a,b,mask in [('Original → FP32',gt,rec,gm),('FP32 → Original',rec,gt,roi_mask(qv3.project(rec,v['yaw'],v['elevation']),v['roi']))]:
                e=distance(a,b);assert np.isfinite(e).all()
                if direction=='Original → FP32': errs[q]=e;global_max=max(global_max,float(e.max()))
                for region,x in [('full',e),('ROI',e[mask])]: rows.append(dict(dataset=d,scene=s,posQ=q,direction=direction,region=region,**stats(x)))
            print(d,s,q,'exact FP16:',sum(identities[-4:]),'/4','RMSE',round(stats(errs[q])['rmse_mm'],4),'mm',flush=True)
        payload[d]=(s,gt,recs,errs,df,identities)
    a=pd.DataFrame(audit);a.to_csv(out/'QV05_exact_identity.csv',index=False);r=pd.DataFrame(rows);r.to_csv(out/'QV05_distances.csv',index=False)
    norm=SymLogNorm(linthresh=1,linscale=1,vmin=0,vmax=max(1,global_max),base=10)
    for d,(s,gt,recs,errs,df,identities) in payload.items():render_scene(out,d,s,gt,recs,errs,df,identities,norm,dpi)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,d in zip(axs,['KITTI','Ford']):
        for (direction,region),g in r[r.dataset.eq(d)].groupby(['direction','region']):
            g=g.sort_values('posQ');ax.plot(g.posQ,g.rmse_mm,marker='o',ls='-' if region=='full' else '--',label=f'{direction} | {region}')
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(Q);ax.set_xticklabels(Q);ax.set(xlabel='posQ',ylabel='RMSE (mm)',title=d);ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.suptitle('Spatial quantization error across seven operating points',fontweight='bold');fig.tight_layout();save(fig,out,'QV05_RMSE_vs_posQ',dpi)
    report=dict(status='COMPLETE',verified_files=70,exact_fp16_comparisons=int(a.exact_coordinate_set_identity.sum()),target_fp16_comparisons=56,common_error_color_max_mm=global_max,roi_definition='projected fixed rectangle selected from GT',gpu_runs=0)
    (out/'QV05_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print('Output:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--dpi',type=int,default=200);a=p.parse_args();main(a.root,a.dpi)
