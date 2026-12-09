"""QV.2: render verified RENO reconstructions; CPU only. No model execution."""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, ConnectionPatch

MODES = ['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
LABELS = ['Original (GT)','FP32','FP16-A','FP16-B','FP16-C','FP16-G']
SCENES = [('KITTI','000001'),('Ford','Ford_02_vox1mm-0100')]
KEY = ['dataset','scene','posQ','mode']
METRICS = ['encoder_core_latency_ms','decoder_core_latency_ms','encoder_energy_J','decoder_energy_J']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csv(p): return pd.read_csv(p,dtype={'scene':str})
def load_json(p): return json.loads(Path(p).read_text())
def verified_csv(path, report, field):
    assert sha(path) == report[field], f'Hash mismatch: {path}'
    return csv(path)
def resolve(root, value):
    path = Path(str(value))
    if not path.is_file() and '/RENO-main/' in str(path):
        path = root / str(path).split('/RENO-main/',1)[1]
    assert path.is_file(), path
    return path

def xyz(path):
    # The audited original and reconstructed files use ASCII PLY.
    with open(path,'rb') as f:
        assert f.readline().strip() == b'ply', path
        assert f.readline().strip() == b'format ascii 1.0', path
        n = None; props=[]; vertex=False
        for _ in range(200):
            line=f.readline().decode('ascii').strip().split()
            if not line: continue
            if line[0]=='end_header': break
            if line[0]=='element':
                vertex=line[1]=='vertex'
                if vertex: n=int(line[2])
            if vertex and line[0]=='property': props.append(line[-1])
        else: raise ValueError(f'Missing end_header: {path}')
        assert n is not None and n>0
        a=np.loadtxt(f,usecols=[props.index(k) for k in ('x','y','z')],max_rows=n,ndmin=2)
    assert a.shape==(n,3) and np.isfinite(a).all(), path
    return a

def geometry_hash(a,q,dataset):
    # Same voxel definition as the audited verify_rd_geometry.py.
    scaled = a if dataset=='Ford' else a/0.001+131072
    v=np.unique(np.rint(scaled/q).astype('<i4'),axis=0)
    return hashlib.sha256(v.tobytes()).hexdigest()

def project(a, yaw=25., elevation=60.):
    yaw,elev=np.deg2rad([yaw,elevation]); x,y,z=a.T
    u=np.cos(yaw)*x+np.sin(yaw)*y
    v0=-np.sin(yaw)*x+np.cos(yaw)*y
    v=np.sin(elev)*v0+np.cos(elev)*z
    depth=np.cos(elev)*v0-np.sin(elev)*z
    return np.column_stack((u,v,depth,z))

def select_view(a):
    # Deterministic GT-only crop and inset; no FP16 results used for selection.
    p=project(a)
    # Common 54 x 37 m main view for both datasets, centered on LiDAR origin.
    bounds=(-27.,27.,-18.5,18.5)
    x0,x1,y0,y1=bounds
    w,h=8.,5.5
    options=[]
    for cx in np.arange(x0+w/2,x1-w/2+1e-8,3.):
        for cy in np.arange(y0+h/2,y1-h/2+1e-8,2.5):
            if np.hypot(cx,cy)<5: continue
            # Avoid the area covered by the bottom-right inset.
            if cx>8 and cy<-3: continue
            mask=(abs(p[:,0]-cx)<=w/2)&(abs(p[:,1]-cy)<=h/2)
            n=int(mask.sum())
            if n<30: continue
            zspan=float(np.ptp(np.quantile(p[mask,3],[.10,.90])))
            score=np.log1p(n)*min(zspan,4.)
            options.append((score,n,cx,cy))
    assert options, 'No nonempty region found in the GT crop'
    _,_,cx,cy=max(options)
    return bounds,(cx-w/2,cx+w/2,cy-h/2,cy+h/2)

def draw(ax,p,bounds,norm,marker):
    x0,x1,y0,y1=bounds
    mask=(p[:,0]>=x0)&(p[:,0]<=x1)&(p[:,1]>=y0)&(p[:,1]<=y1)
    sub=p[mask]
    # Stable depth ordering of points within the view.
    sub=sub[np.argsort(-sub[:,2],kind='stable')]
    ax.scatter(sub[:,0],sub[:,1],c=sub[:,3],s=marker,cmap='turbo',norm=norm,
               linewidths=0,rasterized=True)
    ax.set(xlim=(x0,x1),ylim=(y0,y1),xticks=[],yticks=[])
    ax.set_aspect('equal',adjustable='box'); ax.set_facecolor('white')
    for spine in ax.spines.values(): spine.set_visible(False)

def render(plots, view, metrics, out, show=False):
    # Same color scale for all panels: height relative to the sensor, not ground.
    norm=Normalize(-4,3,clip=True)
    fig, axes=plt.subplots(4,6,figsize=(21.6,14.0),facecolor='white')
    fig.subplots_adjust(left=.072,right=.99,top=.92,bottom=.155,wspace=.035,hspace=.60)
    for c,label in enumerate(LABELS): axes[0,c].set_title(label,fontsize=15,fontweight='bold',pad=10)
    for r,(dataset,scene,q) in enumerate([(d,s,q) for d,s in SCENES for q in (64,16)]):
        bounds,roi=view[(dataset,scene)]
        for c,mode in enumerate(['GT']+MODES):
            ax=axes[r,c]; p=plots[(dataset,scene,q,mode)]
            draw(ax,p,bounds,norm,.50)
            x0,x1,y0,y1=roi
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='black',lw=.9,zorder=5))
            ia=ax.inset_axes([.62,.02,.37,.44]); draw(ia,p,roi,norm,2.1)
            for spine in ia.spines.values(): spine.set_visible(True); spine.set_color('black'); spine.set_linewidth(.85)
            ax.add_artist(ConnectionPatch(xyA=(x1,y0),coordsA=ax.transData,xyB=(0,1),coordsB=ia.transAxes,color='#333333',lw=.55,alpha=.8,zorder=5))
            if mode=='GT':
                label=f'Original: {len(p):,} points\nUncompressed geometry'
            else:
                m=metrics.loc[(dataset,scene,q,mode)]
                label=(f'BPP {m.BPP:.5f} | D1 {m.D1_PSNR:.2f} dB\n'
                       f'D2 {m.D2_PSNR:.2f} dB\n'
                       f'T enc/dec: {m.encoder_core_latency_ms:.1f}/{m.decoder_core_latency_ms:.1f} ms\n'
                       f'E enc/dec: {m.encoder_energy_J:.2f}/{m.decoder_energy_J:.2f} J')
            ax.text(.5,-.04,label,ha='center',va='top',transform=ax.transAxes,fontsize=9.2,linespacing=1.22,color='black')
        ax=axes[r,0]
        short='KITTI 000001' if dataset=='KITTI' else 'Ford 02-0100'
        ax.text(-.13,.5,f'{short}\nposQ = {q}',transform=ax.transAxes,rotation=90,ha='center',va='center',fontsize=12,fontweight='bold')
    fig.suptitle('EdgeQuant-PCC — Qualitative reconstruction comparison',fontsize=20,fontweight='bold',y=.977)
    cax=fig.add_axes([.35,.055,.30,.012]); sm=plt.cm.ScalarMappable(norm=norm,cmap='turbo')
    cb=fig.colorbar(sm,cax=cax,orientation='horizontal',extend='both'); cb.set_label('Z coordinate (m, sensor frame; clipped color scale)',fontsize=10)
    fig.text(.5,.015,'Identical crop, camera, color scale and zoom per scene. Timing and GPU energy are means: KITTI n=10, Ford n=5 (separate campaigns).',ha='center',fontsize=10)
    for ext in ('png','pdf'):
        fig.savefig(out/f'QV02_Qualitative_Comparison.{ext}',dpi=220,facecolor='white')
    if show: plt.show()
    plt.close(fig)

def main(root,show=False):
    root=Path(root); runs=root/'runs'; out=runs/'QUALITATIVE_VISUALIZATION'; out.mkdir(exist_ok=True)
    qdir=runs/'FP16_QUALITY_EVALUATION/FULL_QUALITY_EVALUATION'
    mdir=runs/'FP16_ENERGY_BATCH/HARMONIZED_PROTOCOL'
    rdir=runs/'SINGLE_SCENE_10_REPETITIONS/KITTI_000001_Q8-16-32-64-128-256-512'
    quality=verified_csv(qdir/'full_quality_results.csv',load_json(qdir/'full_quality_report.json'),'quality_results_sha256')
    manifest=csv(out/'qualitative_manifest.csv')
    assert len(manifest)==20 and not manifest.duplicated(KEY).any()
    # Rejoin trusted quality table instead of relying on cached metrics in manifest.
    selected=manifest[KEY+['reconstruction_path']].merge(quality,on=KEY,validate='one_to_one')
    assert len(selected)==20
    assert set(map(tuple,selected[KEY].to_numpy()))=={(d,s,q,m) for d,s in SCENES for q in (16,64) for m in MODES}
    hist=verified_csv(mdir/'ALL_P3_CHAIN_RESULTS.csv',load_json(mdir/'FINAL_CAMPAIGN_REPORT.json'),'chain_results_sha256')
    r10_report=load_json(rdir/'energy_extension_report.json'); assert r10_report['status']=='COMPLETE'
    r10=verified_csv(rdir/'chain_results.csv',r10_report,'results_sha256')
    assert len(r10)==350 and r10.gpu_uuid.nunique()==1
    energy=pd.concat([r10[r10.dataset.eq('KITTI')],hist[hist.dataset.eq('Ford')]],ignore_index=True)
    energy=energy.merge(selected[KEY+['geometry_sha256','bitstream_sha256']],on=KEY,suffixes=('','_quality'),validate='many_to_one')
    assert len(energy)==150 and energy.status.eq('PASS').all()
    for field in ('geometry_sha256','bitstream_sha256'):
        assert energy[field].eq(energy[field+'_quality']).all(),field
    assert not energy.duplicated(KEY+['repetition']).any()
    assert np.isfinite(energy[METRICS]).all().all() and (energy[METRICS]>0).all().all()
    agg=energy.groupby(KEY)[METRICS].mean().join(energy.groupby(KEY).size().rename('n')).reset_index()
    assert (agg.n==agg.dataset.map({'KITTI':10,'Ford':5})).all()
    metrics=selected.merge(agg,on=KEY,validate='one_to_one').set_index(KEY)
    plots={}; view={}; checks=[]
    for dataset,scene in SCENES:
        folder='kittidet_examples' if dataset=='KITTI' else 'ford_vox1mm_examples'
        gtpath=root/'data'/folder/f'{scene}.ply'; gt=xyz(gtpath)
        subset=selected[selected.dataset.eq(dataset)&selected.scene.eq(scene)]
        assert subset.original_sha256.eq(sha(gtpath)).all()
        factor=.001 if dataset=='Ford' else 1.
        view[(dataset,scene)]=select_view(gt*factor)
        for q in (64,16):
            plots[(dataset,scene,q,'GT')]=project(gt*factor)
            base=None
            for mode in MODES:
                row=metrics.loc[(dataset,scene,q,mode)]
                path=resolve(root,row.reconstruction_path)
                assert sha(path)==row.reconstructed_file_sha256,path
                a=xyz(path)
                ghash=geometry_hash(a,q,dataset)
                assert ghash==row.geometry_sha256,(dataset,scene,q,mode,'voxel hash')
                u=np.unique(a,axis=0)
                if mode=='FP32': base=u
                identical=np.array_equal(base,u)
                assert identical,(dataset,scene,q,mode,'coordinate set mismatch')
                # Plot real file, sorted canonical points for identical rendering order.
                plots[(dataset,scene,q,mode)]=project(u*factor)
                checks.append({'dataset':dataset,'scene':scene,'posQ':q,'mode':mode,'file_sha256':sha(path),'geometry_sha256':ghash,'exact_coordinate_set_identity':identical,'unique_reconstructed_points':len(u),'original_points':len(gt),'reconstruction_path':str(path)})
                print(dataset,scene,q,mode,'— file / voxel / coordinate set: PASS',flush=True)
    metrics.reset_index().to_csv(out/'QV02_figure_metrics.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'QV02_geometry_audit.csv',index=False)
    (out/'QV02_view_settings.json').write_text(json.dumps({f'{d}/{s}':{'main_bounds_m':v[0],'zoom_bounds_m':v[1],'yaw_deg':25,'elevation_deg':60,'z_color_limits_m':[-4,3]} for (d,s),v in view.items()},indent=2))
    render(plots,view,metrics,out,show=show)
    print('QV.2 — COMPLETE | 20/20 exact coordinate sets | GPU: NONE')
    print('Output:',out/'QV02_Qualitative_Comparison.png')
    print('PDF:',out/'QV02_Qualitative_Comparison.pdf')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--show',action='store_true'); a=p.parse_args(); main(a.root,a.show)
