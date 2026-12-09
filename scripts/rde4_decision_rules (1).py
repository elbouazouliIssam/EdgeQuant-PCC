"""RDE.4: fixed precision vs leave-one-scene-out posQ policy; CPU only."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Q=[8,16,32,64,128,256,512]
MODES=['FP32','FP16_SELECTIVE_A','FP16_SELECTIVE_B','FP16_SELECTIVE_C','FP16_GLOBAL_PROTECTED']
LABELS=dict(zip(MODES,['FP32','FP16-A','FP16-B','FP16-C','FP16-G']))
K=['dataset','scene','posQ']
R='BPP'; E='total_energy_J_mean'; T='total_core_latency_ms_mean'
BUDGET=.05
EPS=1e-7
POLICIES=['energy_first','energy_no_mean_slowdown']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(df):
    assert len(df)==350 and not df.duplicated(K+['mode']).any()
    assert df[K[:2]].drop_duplicates().shape[0]==10
    assert df.groupby(K[:2]).size().eq(35).all()
    assert df.groupby(K[:2]).posQ.apply(lambda x:set(x)==set(Q)).all()
    assert df.groupby(K)['mode'].apply(lambda x:set(x)==set(MODES)).all()
    assert np.isfinite(df[[R,E,T,'D1_PSNR','D2_PSNR']]).all().all()
    assert (df[[R,E,T]]>0).all().all()
    assert df.total_energy_J_count.eq(5).all()
    for col in ['D1_PSNR','D2_PSNR','geometry_sha256']:
        assert df[col].notna().all() and df.groupby(K)[col].nunique().eq(1).all(),col
    ref=df[df['mode']=='FP32'][K+[R,E,T]]
    d=df.merge(ref,on=K,suffixes=('','_FP32'),validate='many_to_one')
    d['rate_change_percent']=100*(d[R]/d[R+'_FP32']-1)
    d['energy_gain_percent']=100*(1-d[E]/d[E+'_FP32'])
    d['latency_gain_percent']=100*(1-d[T]/d[T+'_FP32'])
    return d

def feasibility(d,policy):
    ok=(d.rate_change_percent<=BUDGET+EPS)&(d.energy_gain_percent>=-EPS)
    if policy=='energy_no_mean_slowdown': ok &= d.latency_gain_percent>=-EPS
    return ok

def fit(train,policy):
    # Only training outcomes may be used. Every observed training scene must satisfy constraints.
    train=train.assign(feasible=feasibility(train,policy))
    scores=train.groupby(['posQ','mode']).agg(eligible=('feasible','all'),energy=('energy_gain_percent','mean'),latency=('latency_gain_percent','mean'),rate=('rate_change_percent','mean')).reset_index()
    assert len(scores)==35
    s=scores[scores.eligible].sort_values(['posQ','energy','rate','latency','mode'],ascending=[True,False,True,False,True])
    rule=s.drop_duplicates('posQ').sort_values('posQ')
    assert list(rule.posQ)==Q
    return rule[['posQ','mode']]

def evaluate(d):
    selections=[]; foldrules=[]; finalrules=[]
    for policy in POLICIES:
        for (dataset,scene),test in d.groupby(K[:2]):
            train=d[~((d.dataset==dataset)&(d.scene==scene))]
            assert len(train)==315 and len(test)==35
            rule=fit(train,policy)
            foldrules.append(rule.assign(policy=policy,heldout_dataset=dataset,heldout_scene=scene))
            pick=test.merge(rule,on=['posQ','mode'],validate='one_to_one')
            assert len(pick)==7
            selections.append(pick.assign(method='LOSO_posQ_rule',policy=policy))
        finalrules.append(fit(d,policy).assign(policy=policy))
        for mode in MODES:
            selections.append(d[d['mode']==mode].assign(method='fixed_'+LABELS[mode],policy=policy))
        # Oracle sees test costs. It is not a deployable method.
        oracle=d[feasibility(d,policy)].sort_values(K+[E,R,T,'mode']).drop_duplicates(K)
        assert len(oracle)==70
        selections.append(oracle.assign(method='oracle',policy=policy))
    sel=pd.concat(selections,ignore_index=True)
    assert len(sel)==980 and not sel.duplicated(K+['policy','method']).any()
    sel['rate_violation']=sel.rate_change_percent>BUDGET+EPS
    sel['energy_violation']=sel.energy_gain_percent<-EPS
    sel['slowdown']=sel.latency_gain_percent<-EPS
    sel['constraint_violation']=sel.rate_violation|sel.energy_violation|((sel.policy=='energy_no_mean_slowdown')&sel.slowdown)
    assert not sel.loc[sel.method=='oracle','constraint_violation'].any()
    # No oracle fallback for the held-out predictions or fixed baselines.
    sel['fp32_selected']=sel['mode']=='FP32'
    def summarize(keys):
        return sel.groupby(keys).agg(conditions=('mode','size'),mean_energy_gain_percent=('energy_gain_percent','mean'),mean_latency_gain_percent=('latency_gain_percent','mean'),mean_rate_change_percent=('rate_change_percent','mean'),max_rate_change_percent=('rate_change_percent','max'),rate_violations=('rate_violation','sum'),energy_violations=('energy_violation','sum'),slowdown_conditions=('slowdown','sum'),constraint_violations=('constraint_violation','sum'),FP32_selected=('fp32_selected','sum')).reset_index()
    return sel,summarize(['policy','method']),summarize(['policy','method','posQ']),pd.concat(foldrules,ignore_index=True),pd.concat(finalrules,ignore_index=True)

def render(summary,byq,out):
    methods=['fixed_FP32','fixed_FP16-A','fixed_FP16-B','fixed_FP16-C','fixed_FP16-G','LOSO_posQ_rule','oracle']
    labels=['FP32','A','B','C','G','LOSO rule','Oracle']
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for i,policy in enumerate(POLICIES):
        s=summary[summary.policy==policy].set_index('method').reindex(methods)
        x=np.arange(len(methods)); ax=axes[i,0]
        ax.bar(x-.18,s.mean_energy_gain_percent,.36,label='Energy gain'); ax.bar(x+.18,s.mean_latency_gain_percent,.36,label='Latency gain')
        ax.axhline(0,color='.5',lw=.8); ax.set_xticks(x,labels,rotation=15); ax.set_ylabel('Mean gain (%)'); ax.legend(); ax.grid(axis='y',alpha=.2)
        ax=axes[i,1]
        ax.bar(x,s.constraint_violations); ax.set_xticks(x,labels,rotation=15); ax.set_ylim(0,73); ax.set_ylabel('Violations / 70'); ax.grid(axis='y',alpha=.2)
        for j,v in enumerate(s.constraint_violations): ax.text(j,v+1,str(v),ha='center',fontsize=9)
        title='Energy first' if i==0 else 'No mean core slowdown'
        axes[i,0].set_title(title+' — performance'); axes[i,1].set_title(title+' — constraint violations')
    fig.suptitle('RDE.4 — Fixed precision, held-out posQ rule and retrospective oracle')
    fig.text(.5,.012,'Quality unchanged at fixed posQ. Rate budget +0.05%. Held-out decisions are not corrected using test outcomes.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.95]);
    for ext in ['png','pdf']: fig.savefig(out/f'RDE4_POLICY_COMPARISON.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); a=p.parse_args()
    base=a.root/'runs/FP16_10_SCENES/RDE_OPTIMIZATION'; src=base/'RDE_2'; out=base/'RDE_4'; out.mkdir(parents=True,exist_ok=True)
    report=json.loads((src/'RDE2_REPORT.json').read_text()); assert report['status']=='COMPLETE'
    name='RDE2_PARETO_CONFIGURATIONS_350.csv'; path=src/name
    assert sha(path)==report['output_sha256'][name]=='081f6082040766f20eb7a71bbdca1113a355b96cdda89df791f0cc449a775297'
    d=prepare(pd.read_csv(path,dtype={'scene':str})); print('[1] RDE.2 SOURCE AND SAME-QUALITY REFERENCES: PASS',flush=True)
    sel,s,b,fold,rule=evaluate(d); print('[2] LEAVE-ONE-SCENE-OUT AND FIXED POLICIES: PASS',flush=True)
    print('\nGLOBAL POLICY COMPARISON\n',s.round(4).to_string(index=False))
    print('\nHELD-OUT RULE BY POSQ\n',b[b.method=='LOSO_posQ_rule'].round(4).to_string(index=False))
    print('\nRULE FIT ON ALL TEN SCENES (descriptive, not independently validated)\n',rule.assign(mode=rule['mode'].map(LABELS)).to_string(index=False))
    print('\nHELD-OUT SELECTION FREQUENCIES\n',pd.crosstab([fold.policy,fold.posQ],fold['mode'].map(LABELS)).to_string())
    frames={'RDE4_EVALUATED_DECISIONS.csv':sel,'RDE4_POLICY_SUMMARY.csv':s,'RDE4_POLICY_BY_POSQ.csv':b,'RDE4_LOSO_RULES.csv':fold,'RDE4_FINAL_RULE.csv':rule}
    for name,df in frames.items(): df.to_csv(out/name,index=False)
    render(s,b,out)
    result={'status':'COMPLETE','scenes':10,'conditions_per_policy_method':70,'rate_budget_percent':BUDGET,'quality_loss_dB':0,'folds':10,'training_scenes_per_fold':9,'decision_rows':len(sel),'training_constraint':'all training scenes must meet rate, nonincreasing mean energy and optional nonincreasing mean core latency','test_outcome_used_for_rule':False,'test_fallback':False,'oracle_is_retrospective':True,'new_independent_sequence_validation':False,'gain_definition':'ratios of configuration means; equal condition weights','GPU_computation':False,'input_sha256':sha(path),'output_sha256':{name:sha(out/name) for name in frames}}
    (out/'RDE4_REPORT.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); print('Output:',out)
if __name__=='__main__': main()
