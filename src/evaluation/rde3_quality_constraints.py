"""RDE.3: retrospective decisions across posQ under explicit quality budgets."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
Q=[8,16,32,64,128,256,512]
MODES=['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
R,E,T='BPP','total_energy_J_mean','total_core_latency_ms_mean'
D=['D1_PSNR','D2_PSNR']; KEY=['dataset','scene','posQ','mode']
RATE_BUDGET=.05; SLACKS=[0.,3.,6.]; EPS=1e-10

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def analyze(df):
    assert len(df)==350 and not df.duplicated(KEY).any()
    assert df.groupby(KEY[:2]).size().eq(35).all() and df.groupby(KEY[:2]).ngroups==10
    assert df.groupby(KEY[:3])['mode'].apply(lambda x:set(x)==set(MODES)).all()
    assert df.groupby(KEY[:2]).posQ.apply(lambda x:set(x)==set(Q)).all()
    assert np.isfinite(df[[R,E,T]+D]).all().all() and (df[[R,E,T]]>0).all().all()
    assert df.total_energy_J_count.eq(5).all()
    for col in D+['geometry_sha256']: assert df.groupby(KEY[:3])[col].nunique().eq(1).all(),col
    rows=[]
    for (dataset,scene),g in df.groupby(KEY[:2]):
        refs=g[g['mode']=='FP32'].set_index('posQ')
        for q in Q:
            ref=refs.loc[q]
            for slack in SLACKS:
                feasible=g[(g[D[0]]>=ref[D[0]]-slack-EPS)&(g[D[1]]>=ref[D[1]]-slack-EPS)&(g[R]<=ref[R]*(1+RATE_BUDGET/100)+EPS)&(g[E]<=ref[E]+EPS)]
                for no_slow in [False,True]:
                    f=feasible[feasible[T]<=ref[T]+EPS] if no_slow else feasible
                    assert len(f)>=1
                    for priority,order in [('energy_first',[E,R,T]),('rate_first',[R,E,T])]:
                        w=f.sort_values(order+['posQ','mode']).iloc[0]
                        same_q=refs.loc[w.posQ]
                        rows.append(dict(dataset=dataset,scene=scene,reference_posQ=q,quality_budget_dB=slack,rate_budget_percent=RATE_BUDGET,no_mean_slowdown=no_slow,priority=priority,selected_posQ=int(w.posQ),mode=w['mode'],feasible_count=len(f),D1_min=ref[D[0]]-slack,D2_min=ref[D[1]]-slack,D1_PSNR=w[D[0]],D2_PSNR=w[D[1]],D1_loss_vs_target_dB=ref[D[0]]-w[D[0]],D2_loss_vs_target_dB=ref[D[1]]-w[D[1]],BPP=w[R],energy_J=w[E],latency_ms=w[T],reference_BPP=ref[R],reference_energy_J=ref[E],reference_latency_ms=ref[T],rate_change_percent=100*(w[R]/ref[R]-1),energy_gain_percent=100*(1-w[E]/ref[E]),latency_gain_percent=100*(1-w[T]/ref[T]),numeric_only_energy_gain_percent=100*(1-w[E]/same_q[E]),numeric_only_rate_change_percent=100*(w[R]/same_q[R]-1),numeric_only_D1_delta_dB=w[D[0]]-same_q[D[0]],numeric_only_D2_delta_dB=w[D[1]]-same_q[D[1]]))
    a=pd.DataFrame(rows)
    assert len(a)==840
    assert (a.D1_loss_vs_target_dB<=a.quality_budget_dB+1e-8).all() and (a.D2_loss_vs_target_dB<=a.quality_budget_dB+1e-8).all()
    assert (a.rate_change_percent<=RATE_BUDGET+1e-7).all() and (a.energy_gain_percent>=-1e-7).all()
    assert (a.loc[a.no_mean_slowdown,'latency_gain_percent']>=-1e-7).all()
    assert a[['numeric_only_D1_delta_dB','numeric_only_D2_delta_dB']].abs().max().max()==0
    a['posQ_changed']=a.selected_posQ.ne(a.reference_posQ)
    a['FP32_selected']=a['mode'].eq('FP32')
    a['mean_slowdown']=a.latency_gain_percent.lt(-1e-7)
    def summarize(keys):
        return a.groupby(keys).agg(conditions=('mode','size'),posQ_changed=('posQ_changed','sum'),FP32_selected=('FP32_selected','sum'),mean_rate_change_percent=('rate_change_percent','mean'),max_rate_change_percent=('rate_change_percent','max'),mean_energy_gain_percent=('energy_gain_percent','mean'),mean_latency_gain_percent=('latency_gain_percent','mean'),mean_D1_loss_dB=('D1_loss_vs_target_dB','mean'),mean_D2_loss_dB=('D2_loss_vs_target_dB','mean'),mean_numeric_only_energy_gain_percent=('numeric_only_energy_gain_percent','mean'),mean_slowdown_conditions=('mean_slowdown','sum')).reset_index()
    keys=['quality_budget_dB','no_mean_slowdown','priority']
    return a,summarize(keys),summarize(keys+['reference_posQ'])

def render(s,out):
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for i,flag in enumerate([False,True]):
        for slack in SLACKS:
            for priority,ls in [('energy_first','-'),('rate_first','--')]:
                g=s[(s.no_mean_slowdown==flag)&(s.quality_budget_dB==slack)&(s.priority==priority)].sort_values('reference_posQ')
                for j,metric in enumerate(['mean_energy_gain_percent','mean_rate_change_percent']):
                    axes[i,j].plot(g.reference_posQ,g[metric],marker='o',ls=ls,color={0.:'#0072B2',3.:'#009E73',6.:'#CC79A7'}[slack],label=f'{slack:g} dB | {priority.replace("_"," ")}')
        for j,ax in enumerate(axes[i]):
            ax.set_xscale('log',base=2); ax.set_xticks(Q,labels=Q); ax.axhline(0,color='.5',lw=.8); ax.grid(alpha=.2); ax.set_xlabel('Reference posQ (FP32)'); ax.set_ylabel('Energy reduction (%)' if j==0 else 'Rate change (%)'); ax.set_title(('No mean slowdown' if flag else 'Slowdown allowed')+' | '+('Energy' if j==0 else 'Rate'))
    h,l=axes[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9)
    fig.suptitle('RDE decisions under joint D1/D2 quality budgets',fontweight='bold'); fig.tight_layout(rect=[0,.10,1,.94])
    for ext in ['png','pdf']: fig.savefig(out/f'RDE3_QUALITY_BUDGETS.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True,type=Path); a=ap.parse_args()
    base=a.root/'runs/FP16_10_SCENES/RDE_OPTIMIZATION'; src=base/'RDE_2'; out=base/'RDE_3'; out.mkdir(parents=True,exist_ok=True)
    path=src/'RDE2_PARETO_CONFIGURATIONS_350.csv'; rep=json.loads((src/'RDE2_REPORT.json').read_text()); assert rep['status']=='COMPLETE'
    assert sha(path)==rep['output_sha256'][path.name]=='081f6082040766f20eb7a71bbdca1113a355b96cdda89df791f0cc449a775297'
    print('[1] RDE.2 source integrity: PASS',flush=True)
    df=pd.read_csv(path,dtype={'scene':str}); choices,summary,byq=analyze(df)
    frames={'RDE3_CHOICES_840.csv':choices,'RDE3_SUMMARY.csv':summary,'RDE3_BY_REFERENCE_POSQ.csv':byq}
    for name,f in frames.items(): f.to_csv(out/name,index=False)
    print('[2] Joint quality, rate, energy and optional latency constraints: PASS')
    print('\nGLOBAL SUMMARY (relative to FP32 at reference posQ)\n',summary.round(4).to_string(index=False))
    for slack in SLACKS:
        g=choices[(choices.quality_budget_dB==slack)&(~choices.no_mean_slowdown)&(choices.priority=='energy_first')]
        print(f'\nENERGY FIRST | {slack:g} dB budget | reference vs selected posQ')
        print(pd.crosstab(g.reference_posQ,g.selected_posQ).reindex(index=Q,columns=Q,fill_value=0).to_string())
    print('\nZERO QUALITY LOSS | energy first | by reference posQ')
    print(byq[(byq.quality_budget_dB==0)&(byq.priority=='energy_first')].round(4).to_string(index=False))
    render(byq,out)
    report={'status':'COMPLETE','scenes':10,'reference_conditions':70,'decisions':len(choices),'quality_budgets_dB':SLACKS,'rate_budget_percent':RATE_BUDGET,'baseline':'FP32 at reference posQ in same scene','quality_constraint':'both D1 and D2 at least reference minus budget','energy_constraint':'no increase vs reference FP32 mean','latency_constraint':'optional no mean core slowdown vs reference FP32','priority':['energy_first','rate_first'],'numeric_only_quality_preserved':True,'retrospective_not_predictive':True,'GPU_computation':False,'output_sha256':{n:sha(out/n) for n in frames}}
    (out/'RDE3_REPORT.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Output:',out)
if __name__=='__main__': main()
