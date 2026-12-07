"""RDE.1: verified per-scene BD comparisons. CPU only."""
import argparse, json, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS={'BD_Rate':'BPP','BD_Energy':'total_energy_J_mean','BD_Latency':'total_core_latency_ms_mean'}
QUALITY={'D1':'D1_PSNR','D2':'D2_PSNR'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def bd(x0,y0,x1,y1):
    curves=[]
    for x,y in [(x0,y0),(x1,y1)]:
        x,y=np.asarray(x,float),np.asarray(y,float)
        assert len(x)==len(y)==7 and np.isfinite(x).all() and np.isfinite(y).all() and (y>0).all()
        idx=np.argsort(x); x=x[idx]; y=np.log(y[idx])
        assert np.all(np.diff(x)>0), 'Duplicate PSNR knots; review rather than silently merge'
        curves.append((x,y))
    (x0,y0),(x1,y1)=curves
    lo=max(x0[0],x1[0]); hi=min(x0[-1],x1[-1]); assert hi>lo
    f0=PchipInterpolator(x0,y0,extrapolate=False); f1=PchipInterpolator(x1,y1,extrapolate=False)
    delta=(f1.integrate(lo,hi)-f0.integrate(lo,hi))/(hi-lo)
    knots=np.unique(np.r_[lo,hi,x0[(x0>lo)&(x0<hi)],x1[(x1>lo)&(x1<hi)]])
    diff=np.interp(knots,x1,y1)-np.interp(knots,x0,y0)
    linear=np.sum(np.diff(knots)*(diff[:-1]+diff[1:])/2)/(hi-lo)
    return 100*np.expm1(delta),100*np.expm1(linear),lo,hi

def compute(agg,modes):
    rows=[]; point=[]
    for (dataset,scene),g in agg.groupby(['dataset','scene']):
        ref=g[g['mode']=='FP32'].sort_values('posQ')
        for mode in modes[1:]:
            alt=g[g['mode']==mode].sort_values('posQ')
            assert len(ref)==len(alt)==7 and np.array_equal(ref.posQ,alt.posQ)
            for qual,x in QUALITY.items():
                for metric,y in METRICS.items():
                    p,l,lo,hi=bd(ref[x],ref[y],alt[x],alt[y])
                    rows.append(dict(dataset=dataset,scene=scene,mode=mode,quality=qual,metric=metric,BD_percent=p,linear_percent=l,interpolation_difference_pp=abs(p-l),quality_min_dB=lo,quality_max_dB=hi,quality_span_dB=hi-lo,knots=7))
            for (_,a),(_,b) in zip(ref.iterrows(),alt.iterrows()):
                point.append(dict(dataset=dataset,scene=scene,mode=mode,posQ=int(a.posQ),D1_PSNR=a.D1_PSNR,D2_PSNR=a.D2_PSNR,delta_D1_dB=b.D1_PSNR-a.D1_PSNR,delta_D2_dB=b.D2_PSNR-a.D2_PSNR,BPP_FP32=a.BPP,BPP=b.BPP,rate_change_percent=100*(b.BPP/a.BPP-1),energy_FP32_J=a.total_energy_J_mean,energy_J=b.total_energy_J_mean,energy_change_percent=100*(b.total_energy_J_mean/a.total_energy_J_mean-1),latency_FP32_ms=a.total_core_latency_ms_mean,latency_ms=b.total_core_latency_ms_mean,latency_change_percent=100*(b.total_core_latency_ms_mean/a.total_core_latency_ms_mean-1)))
    r=pd.DataFrame(rows); p=pd.DataFrame(point)
    assert len(r)==240 and len(p)==280
    return r,p

def summary(r):
    groups=pd.concat([r.assign(scope=r.dataset),r.assign(scope='ALL')],ignore_index=True)
    return groups.groupby(['scope','mode','quality','metric']).agg(mean_BD_percent=('BD_percent','mean'),std_BD_percent=('BD_percent','std'),min_BD_percent=('BD_percent','min'),max_BD_percent=('BD_percent','max'),max_interp_difference_pp=('interpolation_difference_pp','max'),scenes=('scene','count')).reset_index()

def plot(r,s,out):
    modes=['FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']; labels=['FP16-A','FP16-B','FP16-C','FP16-G']; colors=['#0072B2','#E69F00','#009E73','#CC79A7']
    fig,axs=plt.subplots(2,3,figsize=(13,7.5))
    for i,qual in enumerate(QUALITY):
        for j,metric in enumerate(METRICS):
            ax=axs[i,j]
            for k,(mode,label,color) in enumerate(zip(modes,labels,colors)):
                g=r[(r.quality==qual)&(r.metric==metric)&(r['mode']==mode)]
                for dataset,marker in [('KITTI','o'),('Ford','^')]:
                    v=g[g.dataset==dataset].BD_percent.to_numpy()
                    ax.scatter(k+np.linspace(-.15,.15,len(v)),v,color=color,marker=marker,s=24,alpha=.7)
                ax.scatter(k,g.BD_percent.mean(),marker='D',s=52,facecolor='white',edgecolor='black',zorder=5)
            ax.axhline(0,color='.5',ls='--',lw=.8); ax.set_xticks(range(4),labels,rotation=15); ax.set_title(f'{metric.replace("_","-")} | {qual}'); ax.set_ylabel('Change vs FP32 (%)'); ax.grid(axis='y',alpha=.2)
    fig.suptitle('RDE.1 — Per-scene Bjøntegaard-type comparisons',fontweight='bold'); fig.text(.5,.015,'Circles: KITTI; triangles: Ford; outlined diamonds: equal-scene means. Negative = reduction. PCHIP on common PSNR interval.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.94]); fig.savefig(out/'RDE1_BD_COMPARISON.png',dpi=250,bbox_inches='tight'); fig.savefig(out/'RDE1_BD_COMPARISON.pdf',bbox_inches='tight'); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True,type=Path); a=ap.parse_args()
    base=a.root/'runs/FP16_10_SCENES'; out=base/'RDE_OPTIMIZATION/RDE_1'; out.mkdir(parents=True,exist_ok=True)
    # Reuse the already executed E8 source audit rather than unverified summary CSVs.
    sys.path.insert(0,str(base)); import e8_visualize_10_scenes as e8
    agg,paired,scenes,hashes=e8.audit(a.root)
    assert len(scenes)==10
    r,p=compute(agg,e8.MODES); s=summary(r)
    assert s[s.scope=='ALL'].scenes.eq(10).all()
    # Store actual matched mean gains separately from ratios of mean costs.
    g=paired.groupby(['dataset','scene','posQ','mode'])[['energy_gain_percent','latency_gain_percent','power_gain_percent']].mean().reset_index()
    p=p.merge(g,on=['dataset','scene','posQ','mode'],validate='one_to_one'); assert len(p)==280
    frames={'RDE1_BD_BY_SCENE.csv':r,'RDE1_BD_SUMMARY.csv':s,'RDE1_MATCHED_POSQ.csv':p,'RDE1_CONFIGURATIONS_350.csv':agg}
    for name,df in frames.items(): df.to_csv(out/name,index=False)
    for scope in ['ALL','KITTI','Ford']:
        print('\n',scope,'— mean BD changes (%)')
        print(s[s.scope==scope].pivot(index='mode',columns=['metric','quality'],values='mean_BD_percent').round(5).to_string())
    print('\nMax PCHIP vs log-linear difference (pp):')
    print(r.groupby(['metric','quality']).interpolation_difference_pp.max().round(6).to_string())
    print('\nSame-posQ max absolute BPP change (%):',p.rate_change_percent.abs().max())
    print('Same-posQ max absolute D1/D2 change (dB):',p[['delta_D1_dB','delta_D2_dB']].abs().max().to_dict())
    plot(r,s,out)
    report={'status':'COMPLETE','scenes':10,'configurations':350,'paired_comparisons':1400,'BD_values':len(r),'same_posQ_comparisons':len(p),'interpolation':'PCHIP of natural-log cost versus PSNR','sensitivity':'piecewise log-linear interpolation','integration':'common observed PSNR range only; no extrapolation','aggregation':'arithmetic mean of per-scene BD values; equal weight per scene','energy':'arithmetic mean GPU energy per chain, 5 repeats','latency':'arithmetic mean core latency per chain, 5 repeats','negative_means_reduction':True,'input_sha256':hashes,'output_sha256':{name:sha(out/name) for name in frames},'GPU_computation':False}
    (out/'RDE1_REPORT.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Output:',out)
if __name__=='__main__': main()
