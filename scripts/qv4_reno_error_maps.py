"""QV.4 — exact nearest-neighbor geometric error maps, CPU only.
Run alongside the previously validated qv3_reno_qualitative.py.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import qv3_reno_qualitative as qv3

KEY=qv3.KEY
ROWS=[(d,s,q) for d,s in qv3.SCENES for q in (64,16)]
MODES=['FP32','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
NAMES=['Original → FP32','FP32 → Original','FP32 → FP16-C','FP32 → FP16-G']

def distance(a,b):
    # Directed Euclidean point-to-nearest-point distances in millimetres.
    e=cKDTree(b).query(a,k=1,eps=0,workers=1)[0]*1000
    assert np.isfinite(e).all() and (e>=0).all()
    return e

def info(a,e):
    return dict(points=len(a),mean_mm=float(e.mean()),rmse_mm=float(np.sqrt(np.mean(e**2))),median_mm=float(np.median(e)),p95_mm=float(np.percentile(e,95)),p99_mm=float(np.percentile(e,99)),max_mm=float(e.max()),nonzero_points=int(np.count_nonzero(e)))

def render(maps, vmax, out, roi=False, dpi=180):
    fig,axes=plt.subplots(4,4,figsize=(14,11),facecolor='white')
    for i,(d,s,q) in enumerate(ROWS):
        v=qv3.VIEWS[d,s]; bounds=v['roi'] if roi else v['bounds']; x0,x1,y0,y1=bounds
        for j,name in enumerate(NAMES):
            a,e=maps[(d,s,q,j)]; p=qv3.project(a,v['yaw'],v['elevation']); mask=(p[:,0]>=x0)&(p[:,0]<=x1)&(p[:,1]>=y0)&(p[:,1]<=y1)
            assert mask.any(),(d,s,q,name)
            p,eview=p[mask],e[mask]; order=np.argsort(-p[:,2],kind='stable'); p,eview=p[order],eview[order]
            ax=axes[i,j]; ax.scatter(p[:,0],p[:,1],c=eview,s=2.2 if roi else .65,cmap='cividis',norm=Normalize(0,vmax[d],clip=True),linewidths=0,rasterized=True)
            ax.set(xlim=(x0,x1),ylim=(y0,y1),xticks=[],yticks=[]); ax.set_aspect('equal',adjustable='box')
            for sp in ax.spines.values():sp.set_visible(False)
            if i==0: ax.set_title(name,fontsize=11,fontweight='bold',pad=8)
            if j==0: ax.text(-.07,.5,f'{d} | Q={q}',transform=ax.transAxes,rotation=90,ha='center',va='center',fontweight='bold',fontsize=10)
            ax.text(.5,-.06,f'Full cloud: RMSE {np.sqrt(np.mean(e**2)):.3f} mm | max {e.max():.3f} mm',transform=ax.transAxes,ha='center',va='top',fontsize=8)
            if j>=2: ax.text(.5,-.19,f'Nonzero distances: {np.count_nonzero(e):,}/{len(e):,}',transform=ax.transAxes,ha='center',va='top',fontsize=8,fontweight='bold')
    fig.subplots_adjust(left=.08,right=.985,top=.90,bottom=.16,wspace=.12,hspace=.58)
    fig.suptitle('Local geometric error — '+('identical regions of interest' if roi else 'matched scene views'),fontsize=16,fontweight='bold',y=.98)
    for d,x in [('KITTI',.18),('Ford',.58)]:
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,vmax[d]),cmap='cividis'),cax=fig.add_axes([x,.085,.25,.014]),orientation='horizontal',extend='max');cb.set_label(f'{d}: nearest-neighbor distance (mm)',fontsize=9);cb.ax.tick_params(labelsize=8)
    fig.text(.5,.025,'Distances computed in 3D on full point sets before projection. Color limits per dataset: pooled 99th percentile of both GT/FP32 directions at Q16 and Q64; saturation above limit.\nRMSE and maximum use all points, without clipping. FP16 panels use FP32 as the reference. No additional GPU runs.',ha='center',fontsize=8)
    name='QV04_Error_ROI' if roi else 'QV04_Error_Scene'
    for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=dpi,facecolor='white')
    plt.close(fig)

def main(root,dpi=180):
    root=Path(root); runs=root/'runs'; base=runs/'QUALITATIVE_VISUALIZATION';out=base/'V4';out.mkdir(parents=True,exist_ok=True)
    quality_dir=runs/'FP16_QUALITY_EVALUATION/FULL_QUALITY_EVALUATION'
    quality=qv3.verified_csv(quality_dir/'full_quality_results.csv',qv3.load_json(quality_dir/'full_quality_report.json'),'quality_results_sha256')
    manifest=qv3.csv(base/'qualitative_manifest.csv'); assert len(manifest)==20 and not manifest.duplicated(KEY).any()
    refs=manifest[KEY+['reconstruction_path']].merge(quality,on=KEY,validate='one_to_one').set_index(KEY)
    maps={};stats=[];pool={d:[] for d,s in qv3.SCENES}; audit=[]
    for d,s,q in ROWS:
        factor=.001 if d=='Ford' else 1.
        gtpath=root/'data'/('kittidet_examples' if d=='KITTI' else 'ford_vox1mm_examples')/f'{s}.ply'
        gt=np.unique(qv3.xyz(gtpath),axis=0)*factor
        clouds={}
        for mode in MODES:
            row=refs.loc[(d,s,q,mode)]; assert qv3.sha(gtpath)==row.original_sha256
            path=qv3.resolve(root,row.reconstruction_path); assert qv3.sha(path)==row.reconstructed_file_sha256
            raw=qv3.xyz(path); assert qv3.geometry_hash(raw,q,d)==row.geometry_sha256
            clouds[mode]=np.unique(raw,axis=0)*factor
        fp=clouds['FP32']
        comparisons=[(gt,fp),(fp,gt),(fp,clouds[MODES[1]]),(fp,clouds[MODES[2]])]
        for j,(a,b) in enumerate(comparisons):
            e=distance(a,b); maps[d,s,q,j]=(a,e)
            stats.append(dict(dataset=d,scene=s,posQ=q,comparison=NAMES[j],direction='source_to_target',**info(a,e)))
            if j<2: pool[d].append(e)
            else:
                reverse=distance(b,a)
                stats.append(dict(dataset=d,scene=s,posQ=q,comparison=NAMES[j],direction='target_to_source',**info(b,reverse)))
                same=bool(np.array_equal(a,b));audit.append(dict(dataset=d,scene=s,posQ=q,mode=MODES[j-1],exact_coordinate_set_identity=same,forward_nonzero=int(np.count_nonzero(e)),reverse_nonzero=int(np.count_nonzero(reverse))))
                assert same and not np.count_nonzero(e) and not np.count_nonzero(reverse),(d,s,q,MODES[j-1])
        print(f'{d} {s} Q{q}: GT→FP32 RMSE {np.sqrt(np.mean(maps[d,s,q,0][1]**2)):.6f} mm; FP32↔C/G exact PASS',flush=True)
    vmax={d:max(float(np.percentile(np.concatenate(v),99)),1e-9) for d,v in pool.items()}
    pd.DataFrame(stats).to_csv(out/'QV04_distance_statistics.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'QV04_exact_identity.csv',index=False)
    for roi in (False,True):render(maps,vmax,out,roi,dpi)
    report=dict(status='COMPLETE',verified_reconstructions=12,exact_fp16_comparisons=len(audit),all_exact=True,color_max_mm=vmax,unique_coordinate_sets=True,distance='directed 3D Euclidean nearest-neighbor distance; not MPEG D1 PSNR or paper Chamfer Distance',gpu_runs=0)
    (out/'QV04_report.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(stats).round(4).to_string(index=False));print(json.dumps(report,indent=2));print('Output:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--dpi',type=int,default=180);a=p.parse_args();main(a.root,a.dpi)
