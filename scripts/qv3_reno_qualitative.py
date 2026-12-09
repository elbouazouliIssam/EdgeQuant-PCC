"""QV.3: audited qualitative visualization of RENO, CPU only."""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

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

# Camera and ROI selected by inspecting ONLY the two original scans.
# Orthographic projection; coordinates below are in the projected plane (m).
VIEWS = {
    ('KITTI','000001'): dict(yaw=45., elevation=20., bounds=(-27.,27.,-12.,12.), roi=(-11.,-5.,0.,3.)),
    ('Ford','Ford_02_vox1mm-0100'): dict(yaw=135., elevation=20., bounds=(-27.,27.,-12.,12.), roi=(-6.,2.,-5.5,-1.5)),
}
ZLIM=(-3.,2.5)


def draw(ax,p,bounds,marker):
    x0,x1,y0,y1=bounds
    mask=(p[:,0]>=x0)&(p[:,0]<=x1)&(p[:,1]>=y0)&(p[:,1]<=y1)
    sub=p[mask]
    # Stable depth ordering, using the same projection convention for all modes.
    # No independent camera adjustments for reconstructions.
    sub=sub[np.argsort(-sub[:,2],kind='stable')]
    ax.scatter(sub[:,0],sub[:,1],c=sub[:,3],s=marker,cmap='turbo',norm=Normalize(*ZLIM,clip=True),linewidths=0,rasterized=True)
    ax.set(xlim=(x0,x1),ylim=(y0,y1),xticks=[],yticks=[])
    ax.set_aspect('equal',adjustable='box'); ax.set_facecolor('white')
    for sp in ax.spines.values(): sp.set_visible(False)
    return len(sub)


def preview(root,out):
    fig,axes=plt.subplots(2,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[2.2,1]})
    for i,(d,s) in enumerate(SCENES):
        path=root/'data'/('kittidet_examples' if d=='KITTI' else 'ford_vox1mm_examples')/f'{s}.ply'
        a=xyz(path)*(.001 if d=='Ford' else 1.)
        v=VIEWS[d,s]; p=project(a,v['yaw'],v['elevation']); roi=v['roi']; x0,x1,y0,y1=roi
        draw(axes[i,0],p,v['bounds'],.85)
        axes[i,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec='#222222',lw=1.2))
        n=draw(axes[i,1],p,roi,1.2)
        assert n>0
        for sp in axes[i,1].spines.values():sp.set_visible(True);sp.set_linewidth(.8)
        axes[i,0].set_title(f'{d} {s} — original | {len(a):,} points',fontsize=11)
        axes[i,1].set_title(f'ROI — {n:,} projected points',fontsize=10)
    fig.subplots_adjust(left=.02,right=.98,top=.86,bottom=.16,hspace=.30,wspace=.07)
    fig.suptitle('Selected views — original LiDAR scans only',fontweight='bold',fontsize=15)
    ca=fig.add_axes([.35,.075,.3,.018]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*ZLIM),cmap='turbo'),cax=ca,orientation='horizontal',extend='both');cb.set_label('Sensor-frame Z (m), clipped',fontsize=9)
    fig.savefig(out/'QV03_GT_View_Preview.png',dpi=160,facecolor='white');plt.close(fig)


def render(plots, metrics, out, rows, modes, filename, dpi=220):
    nr,nc=len(rows),len(modes)
    fig=plt.figure(figsize=(3.15*nc+.8,3.15*nr+1.05),facecolor='white')
    gs=fig.add_gridspec(nr,nc,left=.067,right=.99,top=.905 if nr==2 else .94,bottom=.17 if nr==2 else .10,wspace=.075,hspace=.19)
    counts=[]
    for r,(d,s,q) in enumerate(rows):
        v=VIEWS[d,s]; roi=v['roi']; x0,x1,y0,y1=roi
        for c,mode in enumerate(modes):
            sub=gs[r,c].subgridspec(3,1,height_ratios=[1.15,1.0,.72],hspace=.055)
            ax=fig.add_subplot(sub[0]); zoom=fig.add_subplot(sub[1]); tx=fig.add_subplot(sub[2]);tx.axis('off')
            p=plots[d,s,q,mode]
            nmain=draw(ax,p,v['bounds'],.48)
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec='#151515',lw=1.0,zorder=6))
            nz=draw(zoom,p,roi,1.25)
            assert nmain>0 and nz>0,(d,s,q,mode,'empty crop')
            for sp in zoom.spines.values():sp.set_visible(True);sp.set_linewidth(.75);sp.set_edgecolor('#333333')
            zoom.text(.02,.96,'ROI',transform=zoom.transAxes,va='top',fontsize=7,color='#222222',bbox=dict(fc='white',ec='none',alpha=.8,pad=1))
            counts.append(dict(dataset=d,scene=s,posQ=q,mode=mode,main_points=nmain,roi_points=nz))
            if r==0:ax.set_title(dict(zip(['GT']+MODES,LABELS))[mode],fontweight='bold',fontsize=13,pad=6)
            if c==0:
                short='KITTI 000001' if d=='KITTI' else 'Ford 02-0100'
                ax.text(-.16,.1,f'{short}\nQ = {q}',transform=ax.transAxes,rotation=90,ha='center',va='center',fontweight='bold',fontsize=10)
            if mode=='GT':
                tx.text(.5,.72,f'{len(p):,} original points',ha='center',fontsize=9.5,fontweight='bold')
                tx.text(.5,.37,'Uncompressed geometry',ha='center',fontsize=9)
            else:
                m=metrics.loc[d,s,q,mode]
                tx.text(.5,.94,f'BPP {m.BPP:.5f} | D1/D2 {m.D1_PSNR:.2f}/{m.D2_PSNR:.2f} dB',ha='center',va='top',fontsize=8.4)
                tg,eg=m.latency_gain_percent,m.energy_gain_percent
                tl=f'Total T: {m.total_core_latency_ms:.1f} ms';el=f'Total E: {m.total_energy_J:.2f} J'
                if mode!='FP32':tl+=f' ({tg:+.1f}% gain)';el+=f' ({eg:+.1f}% gain)'
                tx.text(.5,.66,tl,ha='center',va='top',fontsize=9.3,color='#14734b' if mode!='FP32' and tg>0 else '#202020')
                tx.text(.5,.39,el,ha='center',va='top',fontsize=9.3,color='#14734b' if mode!='FP32' and eg>0 else '#202020',fontweight='bold')
                tx.text(.5,.12,'FP32 reference' if mode=='FP32' else '0 differing coordinates vs FP32',ha='center',va='top',fontsize=8,color='#444444')
    fig.suptitle('Qualitative reconstruction under FP16 quantization',fontsize=17,fontweight='bold',y=.985)
    cax=fig.add_axes([.36,.055 if nr>2 else .093,.28,.009 if nr>2 else .014]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*ZLIM),cmap='turbo'),cax=cax,orientation='horizontal',extend='both');cb.ax.tick_params(labelsize=8); cb.set_label('Sensor-frame Z (m); clipped color scale',fontsize=8,labelpad=1)
    fig.text(.5,.009,'Same camera, crop, ROI and color scale per scene. T: total core latency; E: GPU energy. KITTI n=10, Ford n=5 (separate campaigns). Gains: mean paired reductions vs FP32.',ha='center',fontsize=8.2)
    for ext in ('png','pdf'):fig.savefig(out/f'{filename}.{ext}',dpi=dpi,facecolor='white')
    plt.close(fig)
    return counts

def main(root,dpi=220,preview_only=False,output=None):
    root=Path(root); runs=root/'runs'; source=runs/'QUALITATIVE_VISUALIZATION'; out=Path(output) if output else source/'V3'; out.mkdir(parents=True,exist_ok=True)
    preview(root,out)
    if preview_only: return
    qdir=runs/'FP16_QUALITY_EVALUATION/FULL_QUALITY_EVALUATION'
    mdir=runs/'FP16_ENERGY_BATCH/HARMONIZED_PROTOCOL'
    rdir=runs/'SINGLE_SCENE_10_REPETITIONS/KITTI_000001_Q8-16-32-64-128-256-512'
    quality=verified_csv(qdir/'full_quality_results.csv',load_json(qdir/'full_quality_report.json'),'quality_results_sha256')
    manifest=csv(source/'qualitative_manifest.csv')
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
    # Each round contains all five modes on the same physical GPU/session.
    pair_keys=['dataset','scene','posQ','round_id','session','gpu_uuid']
    assert not energy.duplicated(pair_keys+['mode']).any()
    assert energy.groupby(pair_keys).size().eq(5).all()
    assert energy.groupby(pair_keys)['mode'].nunique().eq(5).all()
    totals=['total_core_latency_ms','total_energy_J']
    assert np.allclose(energy[totals[0]],energy[METRICS[0]]+energy[METRICS[1]],rtol=1e-8,atol=1e-6)
    assert np.allclose(energy[totals[1]],energy[METRICS[2]]+energy[METRICS[3]],rtol=1e-8,atol=1e-6)
    base=energy.loc[energy['mode'].eq('FP32'),pair_keys+totals]
    paired=energy.merge(base,on=pair_keys,suffixes=('','_FP32'),validate='many_to_one')
    assert len(paired)==len(energy)
    for metric,gain in zip(totals,['latency_gain_percent','energy_gain_percent']):
        paired[gain]=100*(1-paired[metric]/paired[metric+'_FP32'])
    paired.to_csv(out/'QV03_paired_measurements.csv',index=False)
    agg=paired.groupby(KEY)[METRICS+totals+['latency_gain_percent','energy_gain_percent']].mean().join(paired.groupby(KEY).size().rename('n')).reset_index()
    assert (agg.n==agg.dataset.map({'KITTI':10,'Ford':5})).all()
    metrics=selected.merge(agg,on=KEY,validate='one_to_one').set_index(KEY)
    plots={}; checks=[]
    for dataset,scene in SCENES:
        folder='kittidet_examples' if dataset=='KITTI' else 'ford_vox1mm_examples'
        gtpath=root/'data'/folder/f'{scene}.ply'; gt=xyz(gtpath)
        subset=selected[selected.dataset.eq(dataset)&selected.scene.eq(scene)]
        assert subset.original_sha256.eq(sha(gtpath)).all()
        factor=.001 if dataset=='Ford' else 1.
        v=VIEWS[dataset,scene]
        for q in (64,16):
            plots[(dataset,scene,q,'GT')]=project(gt*factor,v['yaw'],v['elevation'])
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
                plots[(dataset,scene,q,mode)]=project(u*factor,v['yaw'],v['elevation'])
                checks.append({'dataset':dataset,'scene':scene,'posQ':q,'mode':mode,'file_sha256':sha(path),'geometry_sha256':ghash,'exact_coordinate_set_identity':identical,'symmetric_difference_coordinates':0,'raw_reconstructed_points':len(a),'unique_reconstructed_points':len(u),'original_points':len(gt),'reconstruction_path':str(path)})
                print(dataset,scene,q,mode,'— file / voxel / coordinate set: PASS',flush=True)
    metrics.reset_index().to_csv(out/'QV03_figure_metrics.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'QV03_geometry_audit.csv',index=False)
    (out/'QV03_view_settings.json').write_text(json.dumps({'selection':'GT-only manual inspection of candidate cameras','z_color_limits_m':ZLIM,'views':{f'{d}/{s}':v for (d,s),v in VIEWS.items()}},indent=2))
    rows=[(d,s,q) for d,s in SCENES for q in (64,16)]
    counts=render(plots,metrics,out,rows,['GT']+MODES,'QV03_All_Strategies',dpi)
    pd.DataFrame(counts).to_csv(out/'QV03_crop_counts.csv',index=False)
    for dataset,scene in SCENES:
        render(plots,metrics,out,[r for r in rows if r[0]==dataset],['GT']+MODES,f'QV03_{dataset}_Detail',dpi)
    render(plots,metrics,out,rows,['GT','FP32','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED'],'QV03_Compact',dpi)
    (out/'QV03_report.json').write_text(json.dumps({'status':'COMPLETE','reconstructions_verified':len(checks),'exact_coordinate_sets':all(x['exact_coordinate_set_identity'] for x in checks),'paired_energy_rows':len(paired),'new_gpu_runs':0,'dpi':dpi},indent=2))
    print('QV.3 — COMPLETE | 20/20 exact coordinate sets | GPU: NONE')
    print('Output:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--dpi',type=int,default=220);p.add_argument('--preview-only',action='store_true');p.add_argument('--output');a=p.parse_args();main(a.root,a.dpi,a.preview_only,a.output)
