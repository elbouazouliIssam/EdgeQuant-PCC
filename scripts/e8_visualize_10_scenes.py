import argparse, hashlib, json, re, shutil
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEY=['dataset','scene','posQ','mode']
ROUND=KEY[:3]+['repetition']
Q=[8,16,32,64,128,256,512]
MODES=['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
LABELS=['FP32','FP16-A','FP16-B','FP16-C','FP16-G']
COLORS=['#202020','#0072B2','#E69F00','#009E73','#CC79A7']
MARKERS=['o','s','^','D','v']
METRICS=['total_energy_J','total_core_latency_ms','average_power_W']
GAIN=['energy_gain_percent','latency_gain_percent','power_gain_percent']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return pd.read_csv(p,dtype={'scene':str})
def load(p): return json.loads(p.read_text())
def checked(p,h):
    assert sha(p)==h,p
    return read(p)

def audit(root):
    b=root/'runs/FP16_10_SCENES'; e=b/'FINAL_ENERGY_ANALYSIS'; q=b/'QUALITY_10_SCENES'
    er=load(e/'final_energy_audit_report.json'); qr=load(q/'E7_quality_report.json')
    assert er['status']==qr['status']=='COMPLETE'
    en=checked(e/'ALL_1750_ENERGY_CHAINS.csv',er['output_sha256']['ALL_1750_ENERGY_CHAINS.csv'])
    pa=checked(e/'ALL_1400_PAIRED_COMPARISONS.csv',er['output_sha256']['ALL_1400_PAIRED_COMPARISONS.csv'])
    qual=checked(q/'ALL_350_QUALITY_RESULTS.csv',qr['results_sha256'])
    assert len(en)==1750 and len(pa)==1400 and len(qual)==350
    assert en.status.eq('PASS').all()
    assert not qual.duplicated(KEY).any() and not en.duplicated(KEY+['repetition']).any() and not pa.duplicated(KEY+['repetition']).any()
    scenes=list(qual[['dataset','scene']].drop_duplicates().sort_values(['dataset','scene']).itertuples(index=False,name=None)); assert len(scenes)==10
    expected={(*s,p,m) for s,p,m in product(scenes,Q,MODES)}
    assert set(qual[KEY].itertuples(index=False,name=None))==expected
    assert set(en[KEY+['repetition']].itertuples(index=False,name=None))=={(*k,r) for k,r in product(expected,range(1,6))}
    assert set(pa[KEY+['repetition']].itertuples(index=False,name=None))=={(*k,r) for k,r in product(expected,range(1,6)) if k[-1]!='FP32'}
    qualitycols=['BPP','D1_PSNR','D2_PSNR','geometry_sha256','bitstream_sha256']
    joined=en.merge(qual[KEY+qualitycols],on=KEY,suffixes=('','_quality'),validate='many_to_one')
    assert len(joined)==1750
    for c in ['geometry_sha256','bitstream_sha256']: assert joined[c].notna().all() and joined[c].eq(joined[c+'_quality']).all(),c
    assert np.allclose(joined.BPP,joined.BPP_quality,rtol=1e-9,atol=1e-10)
    assert np.isfinite(joined[METRICS+['BPP','D1_PSNR','D2_PSNR']]).all().all()
    assert (joined[METRICS+['BPP']]>0).all().all()
    assert qual.groupby(KEY[:3]).geometry_sha256.nunique().eq(1).all()
    for c in ['D1_PSNR','D2_PSNR']: assert qual.groupby(KEY[:3])[c].nunique().eq(1).all()
    # Independently confirm saved gains from matched chain data.
    pk=ROUND+['session','gpu_uuid','round_id']
    base=en[en['mode']=='FP32'][pk+METRICS]
    calc=en[en['mode']!='FP32'].merge(base,on=pk,suffixes=('','_fp'),validate='many_to_one')
    assert len(calc)==1400
    for g,c in zip(GAIN,METRICS): calc[g+'_check']=100*(1-calc[c]/calc[c+'_fp'])
    pc=pa.merge(calc[KEY+['repetition','session','gpu_uuid','round_id']+[g+'_check' for g in GAIN]],on=KEY+['repetition','session','gpu_uuid','round_id'],validate='one_to_one')
    assert len(pc)==1400
    for g in GAIN: assert np.allclose(pc[g],pc[g+'_check'],rtol=1e-8,atol=1e-8),g
    ag=en.groupby(KEY)[METRICS].agg(['mean','std','count']); ag.columns=['_'.join(c) for c in ag.columns]; ag=ag.reset_index()
    agg=qual[KEY+qualitycols].merge(ag,on=KEY,validate='one_to_one')
    pg=pa.groupby(KEY)[GAIN].agg(['mean','std','count']); pg.columns=['_'.join(c) for c in pg.columns]; pg=pg.reset_index()
    agg=agg.merge(pg,on=KEY,how='left',validate='one_to_one')
    assert len(agg)==350 and agg.total_energy_J_count.eq(5).all()
    assert agg.loc[agg['mode']!='FP32','energy_gain_percent_count'].eq(5).all()
    print('[1] QUALITY + ENERGY + PAIRED REFERENCES: PASS',flush=True)
    return agg,pa,scenes,{'energy_chains':sha(e/'ALL_1750_ENERGY_CHAINS.csv'),'paired':sha(e/'ALL_1400_PAIRED_COMPARISONS.csv'),'quality':sha(q/'ALL_350_QUALITY_RESULTS.csv')}

def series(ax,df,x,y,sd=None,gains=False):
    for i,(m,l,c,mk) in enumerate(zip(MODES,LABELS,COLORS,MARKERS)):
        if gains and i==0: continue
        d=df[df['mode']==m].sort_values('posQ')
        ax.errorbar(d[x],d[y],yerr=d[sd] if sd else None,label=l,color=c,marker=mk,markersize=4.5,markerfacecolor='none' if i else c,linewidth=1.4,capsize=2,alpha=.95,linestyle=['-','--','-.',':','--'][i])
    if x=='posQ': ax.set_xscale('log',base=2); ax.set_xticks(Q,labels=Q); ax.set_xlabel('posQ')
    if gains: ax.axhline(0,color='.3',linewidth=.8,linestyle='--',zorder=0)
    ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)

def finish(fig,axes,title,caption,path,dpi):
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.suptitle(title,fontsize=14,fontweight='bold',y=.99)
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=len(labels),frameon=False,fontsize=9)
    fig.text(.5,.016,caption,ha='center',fontsize=8,color='#444444')
    fig.tight_layout(rect=[.015,.05,.985,.89],h_pad=2,w_pad=2)
    for ext in ['png','pdf']: fig.savefig(path.with_suffix('.'+ext),dpi=dpi,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def render(df,d,s,out,dpi):
    prefix=f'{d}_{s}'; label=f'{d} | {s}'
    fig,axs=plt.subplots(2,3,figsize=(13.6,7.8))
    for i,metric in enumerate(['D1_PSNR','D2_PSNR']):
        ax=axs[i,0]; series(ax,df,'BPP',metric); ax.set_xlabel('Bit rate (bits / original point)'); ax.set_ylabel(metric.split('_')[0]+' PSNR (dB)'); ax.set_title('Rate–distortion')
        ax.text(.03,.97,'Curves overlap: identical PSNR',transform=ax.transAxes,va='top',fontsize=8,color='.35')
        for j,(met,yl,ti) in enumerate([(METRICS[0],'GPU energy (J / chain)','Quality–energy'),(METRICS[1],'Core latency (ms / chain)','Quality–latency')],1):
            ax=axs[i,j]; series(ax,df,metric,met+'_mean',met+'_std'); ax.set_xlabel(metric.split('_')[0]+' PSNR (dB)'); ax.set_ylabel(yl); ax.set_title(ti)
    finish(fig,axs,label+' — Rate, distortion and efficiency','Energy and core latency: mean ± sample SD (5 repetitions); PSNR and BPP: one verified reconstruction per configuration.',out/(prefix+'_RD_Energy_Latency'),dpi)
    fig,axs=plt.subplots(2,3,figsize=(13.6,7.8))
    names=['GPU energy (J / chain)','Core latency (ms / chain)','Average GPU power (W)']
    for i,(m,g,yl) in enumerate(zip(METRICS,GAIN,names)):
        ax=axs[0,i]; series(ax,df,'posQ',m+'_mean',m+'_std'); ax.set_ylabel(yl)
        ax=axs[1,i]; series(ax,df,'posQ',g+'_mean',g+'_std',gains=True); ax.set_ylabel(['Energy gain (%)','Core latency gain (%)','Power gain (%)'][i])
    finish(fig,axs,label+' — Operational efficiency versus posQ','Mean ± sample SD (5 repetitions). Gains are paired within rounds; positive = reduction relative to FP32.',out/(prefix+'_Operational_Gains'),dpi)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--dpi',type=int,default=220); a=ap.parse_args()
    out=a.root/'runs/FP16_10_SCENES/E8_VISUALIZATIONS'; out.mkdir(parents=True,exist_ok=True)
    agg,pa,scenes,hashes=audit(a.root)
    agg.to_csv(out/'ALL_350_CONFIG_STATISTICS.csv',index=False)
    pa.groupby(['dataset','scene','mode'])[GAIN].agg(['mean','std','count']).to_csv(out/'SCENE_GAIN_STATISTICS.csv')
    pa.groupby(['dataset','mode','posQ'])[GAIN].agg(['mean','std','count']).to_csv(out/'DATASET_POSQ_GAIN_STATISTICS.csv')
    for i,(d,s) in enumerate(scenes,1):
        render(agg[(agg.dataset==d)&(agg.scene==s)],d,s,out,a.dpi)
        print(f'[{i}/10] {d} {s}: 2 figures PASS',flush=True)
    pngs=sorted(out.glob('*_RD_Energy_Latency.png'))+sorted(out.glob('*_Operational_Gains.png'))
    assert len(pngs)==20 and all(p.with_suffix('.pdf').is_file() for p in pngs)
    report={'status':'COMPLETE','scenes':10,'configurations':350,'repetitions_per_configuration':5,'figures':20,'png':20,'pdf':20,'input_sha256':hashes,'dispersion':'sample SD, not confidence interval','GPU_computation':False,'figure_sha256':{p.name:sha(p) for p in pngs+[p.with_suffix('.pdf') for p in pngs]}}
    (out/'E8_report.json').write_text(json.dumps(report,indent=2))
    archive=shutil.make_archive(str(out.parent/'E8_VISUALIZATIONS'),'zip',root_dir=out)
    print(json.dumps({k:v for k,v in report.items() if k!='figure_sha256'},indent=2)); print('Archive:',archive,flush=True)

if __name__=='__main__': main()
