"""RDE.2: exact per-scene Pareto fronts + explicit rate-budget selection."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Q=[8,16,32,64,128,256,512]
MODES=['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
LABELS=['FP32','FP16-A','FP16-B','FP16-C','FP16-G']
COLORS=['#444444','#0072B2','#E69F00','#009E73','#CC79A7']
KEY=['dataset','scene','posQ','mode']
R='BPP'; E='total_energy_J_mean'; T='total_core_latency_ms_mean'
D=['D1_PSNR','D2_PSNR']
BUDGETS=[0.,0.01,0.05,0.1]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def front(x):
    """Minimize every column. Exact dominance; ties remain on front."""
    x=np.asarray(x,float)
    assert x.ndim==2 and np.isfinite(x).all()
    dominates=(x[:,None,:]<=x[None,:,:]).all(axis=2)&(x[:,None,:]<x[None,:,:]).any(axis=2)
    return ~dominates.any(axis=0)

def analyze(df):
    df=df.copy().sort_values(KEY).reset_index(drop=True)
    assert len(df)==350 and not df.duplicated(KEY).any()
    assert df[['dataset','scene']].drop_duplicates().shape[0]==10
    assert df.groupby(KEY[:3]).size().eq(5).all()
    assert df.groupby(KEY[:2]).size().eq(35).all()
    assert df.groupby(KEY[:2]).posQ.apply(lambda x:set(x)==set(Q)).all()
    assert df.groupby(KEY[:3])['mode'].apply(lambda x:set(x)==set(MODES)).all()
    assert np.isfinite(df[[R,E,T]+D]).all().all()
    assert (df[[R,E,T]]>0).all().all() and df.total_energy_J_count.eq(5).all()
    for c in D: assert df.groupby(KEY[:3])[c].nunique().eq(1).all(),c
    assert df.groupby(KEY[:3]).geometry_sha256.nunique().eq(1).all()
    for col in ['pareto_RE_same_q','pareto_RET_same_q','pareto_RDE_global','pareto_RDET_global']:
        df[col]=False
    chosen=[]
    for _,g in df.groupby(KEY[:3]):
        df.loc[g.index,'pareto_RE_same_q']=front(g[[R,E]])
        df.loc[g.index,'pareto_RET_same_q']=front(g[[R,E,T]])
        ref=g[g['mode']=='FP32'].iloc[0]
        for b in BUDGETS:
            # Rate budget is relative to FP32 at the same posQ, not across qualities.
            for policy in ['energy_first','energy_no_mean_slowdown']:
                feasible=g[g[R]<=ref[R]*(1+b/100)+1e-12].copy()
                if policy=='energy_no_mean_slowdown':
                    feasible=feasible[feasible[T]<=ref[T]+1e-12]
                assert len(feasible)>=1
                # Strict energy minimum. Tie-break by rate then latency then mode.
                w=feasible.sort_values([E,R,T,'mode']).iloc[0]
                chosen.append({**{k:w[k] for k in KEY},'rate_budget_percent':b,'policy':policy,'feasible_modes':len(feasible),'BPP':w[R],'energy_J':w[E],'latency_ms':w[T], 'D1_PSNR':w[D[0]],'D2_PSNR':w[D[1]],'rate_change_percent':100*(w[R]/ref[R]-1),'energy_gain_percent':100*(1-w[E]/ref[E]),'latency_gain_percent':100*(1-w[T]/ref[T])})
    for _,g in df.groupby(KEY[:2]):
        # Both D1 and D2 are maximized; rate, energy and (optional) latency minimized.
        costs=np.column_stack([g[[R,E]].to_numpy(),-g[D].to_numpy()])
        df.loc[g.index,'pareto_RDE_global']=front(costs)
        df.loc[g.index,'pareto_RDET_global']=front(np.column_stack([costs,g[T]]))
    choices=pd.DataFrame(chosen)
    assert len(choices)==560
    assert (choices.rate_change_percent<=choices.rate_budget_percent+1e-7).all()
    assert (choices.energy_gain_percent>=-1e-7).all()
    assert (choices.loc[choices.policy=='energy_no_mean_slowdown','latency_gain_percent']>=-1e-7).all()
    counts=df.groupby(['posQ','mode'])[['pareto_RE_same_q','pareto_RET_same_q','pareto_RDE_global','pareto_RDET_global']].sum().reset_index()
    summary=choices.groupby(['rate_budget_percent','policy']).agg(conditions=('mode','size'),fp32_selected=('mode',lambda x:(x=='FP32').sum()),mean_rate_change_percent=('rate_change_percent','mean'),max_rate_increase_percent=('rate_change_percent','max'),mean_energy_gain_percent=('energy_gain_percent','mean'),mean_latency_gain_percent=('latency_gain_percent','mean'),mean_slowdown_conditions=('latency_gain_percent',lambda x:(x<-1e-7).sum())).reset_index()
    return df,choices,counts,summary

def render(df,choices,out,dpi=220):
    # Show absolute rate/energy per scene. Q annotated only for FP32 for clarity.
    fig,axes=plt.subplots(2,5,figsize=(20,8),squeeze=False)
    for ax,((dataset,scene),g) in zip(axes.ravel(),df.groupby(KEY[:2])):
        for m,l,c in zip(MODES,LABELS,COLORS):
            s=g[g['mode']==m].sort_values('posQ')
            ax.plot(s[R],s[E],marker='o',ms=3,lw=1,color=c,label=l)
            p=s[s.pareto_RDE_global]
            ax.scatter(p[R],p[E],s=48,facecolors='none',edgecolors=c,lw=1.2,zorder=4)
            if m=='FP32':
                for r in s.itertuples():
                    ax.annotate(str(r.posQ),(r.BPP,r.total_energy_J_mean),xytext=(2,4),textcoords='offset points',fontsize=7,color='.35')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(alpha=.2)
        ax.set_title(dataset+' | '+scene.replace('Ford_','').replace('_vox1mm',''),fontsize=10)
        ax.set_xlabel('BPP'); ax.set_ylabel('GPU energy (J)')
    h,l=axes[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=5,bbox_to_anchor=(.5,.945),frameon=False)
    fig.suptitle('Per-scene rate–energy curves and RDE Pareto membership',fontweight='bold')
    fig.text(.5,.015,'Open rings: non-dominated in BPP, energy, D1 and D2 jointly. Numbers: posQ on FP32. Log axes. No comparison of PSNR across datasets.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.90])
    for ext in ['png','pdf']: fig.savefig(out/f'RDE2_PARETO_ALL_SCENES.{ext}',dpi=dpi,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for i,policy in enumerate(['energy_first','energy_no_mean_slowdown']):
        for b in BUDGETS:
            g=choices[(choices.policy==policy)&(choices.rate_budget_percent==b)].groupby('posQ')
            for j,c in enumerate(['energy_gain_percent','latency_gain_percent']):
                axes[i,j].plot(Q,g[c].mean().reindex(Q),marker='o',label=f'Rate budget {b:g}%')
                axes[i,j].axhline(0,color='.5',lw=.7)
                axes[i,j].set_xscale('log',base=2); axes[i,j].set_xticks(Q,labels=Q); axes[i,j].grid(alpha=.2)
                axes[i,j].set_ylabel('Mean gain (%)'); axes[i,j].set_xlabel('posQ')
                axes[i,j].set_title(('Energy first' if i==0 else 'No mean slowdown')+' | '+('Energy' if j==0 else 'Latency'))
    h,l=axes[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Same-quality empirical selection under explicit rate budgets',fontweight='bold')
    fig.tight_layout(rect=[0,.06,1,.94])
    for ext in ['png','pdf']: fig.savefig(out/f'RDE2_RATE_BUDGETS.{ext}',dpi=dpi,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True,type=Path); ap.add_argument('--dpi',type=int,default=220); a=ap.parse_args()
    base=a.root/'runs/FP16_10_SCENES/RDE_OPTIMIZATION'; src=base/'RDE_1'; out=base/'RDE_2'; out.mkdir(parents=True,exist_ok=True)
    report=json.loads((src/'RDE1_REPORT.json').read_text()); assert report['status']=='COMPLETE'
    name='RDE1_CONFIGURATIONS_350.csv'; path=src/name
    assert sha(path)==report['output_sha256'][name]=='7104c958dfbaeee3693749f64dcfb170bcf5a3770fc67aa7769a599a10995a68'
    df=pd.read_csv(path,dtype={'scene':str}); print('[1] RDE.1 source integrity: PASS',flush=True)
    df,choices,counts,summary=analyze(df)
    print('[2] Pareto + rate budgets: PASS',flush=True)
    print('\nPARETO MEMBERSHIP (total per strategy over 70 conditions)')
    flags=['pareto_RE_same_q','pareto_RET_same_q','pareto_RDE_global','pareto_RDET_global']
    print(df.groupby('mode')[flags].sum().to_string())
    print('\nRATE BUDGET SENSITIVITY (ratios of mean costs, equal condition weights)')
    print(summary.round(5).to_string(index=False))
    for policy in choices.policy.unique():
        g=choices[(choices.policy==policy)&(choices.rate_budget_percent==0.1)]
        print('\n',policy,'| rate budget 0.1%: mode counts by posQ')
        print(pd.crosstab(g.posQ,g['mode']).reindex(index=Q,columns=MODES,fill_value=0).to_string())
        print('\nMean gains by posQ:')
        print(g.groupby('posQ')[['rate_change_percent','energy_gain_percent','latency_gain_percent']].mean().round(4).to_string())
    frames={'RDE2_PARETO_CONFIGURATIONS_350.csv':df,'RDE2_PARETO_COUNTS.csv':counts,'RDE2_RATE_BUDGET_CHOICES_560.csv':choices,'RDE2_RATE_BUDGET_SUMMARY.csv':summary}
    for name,g in frames.items(): g.to_csv(out/name,index=False)
    render(df,choices,out,a.dpi)
    result={'status':'COMPLETE','scenes':10,'configurations':350,'same_quality_conditions':70,'rate_budgets_percent':BUDGETS,'policies':2,'selection_rows':len(choices),'exact_pareto_counts':{f:int(df[f].sum()) for f in flags},'global_distortion_objectives':'maximize D1 and D2 jointly within scene','selection':'min mean GPU energy subject to rate budget and optional no mean core slowdown','gain_definition':'ratio of configuration means relative to FP32 at same posQ','selection_is_retrospective_not_predictive':True,'statistical_dominance_claimed':False,'GPU_computation':False,'input_sha256':sha(path),'output_sha256':{n:sha(out/n) for n in frames}}
    (out/'RDE2_REPORT.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); print('Output:',out)
if __name__=='__main__': main()
