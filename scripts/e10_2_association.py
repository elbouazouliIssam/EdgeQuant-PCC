"""Exploratory associations, controlled for dataset/posQ and hardware where available."""
import argparse, hashlib, json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEY=['dataset','scene','posQ','mode']
MODES={'FP16_SELECTIVE_A':'A','FP16_SELECTIVE_B':'B','FP16_SELECTIVE_C':'C','FP16_GLOBAL_PROTECTED':'G'}
METRICS=['energy_gain_percent','latency_gain_percent','power_gain_percent']
FEATURES=['data_unique_points','data_nn_median_m','data_local_linearity_median','data_local_planarity_median','data_local_scattering_median','data_occupied_cells_10cm','data_occupied_cells_50cm','leaf_voxels','prior_sites','target_sites','total_network_sites','total_neighbor_pairs','coded_transitions','cdf_symbols','workload_leaf_fraction_unique']
Q=[8,16,32,64,128,256,512]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def csv(p,h=None):
    if h is not None: assert sha(p)==h,p
    return pd.read_csv(p,dtype={'scene':str})

def correlations(config):
    rows=[]
    for (d,q,m),g in config.groupby(['dataset','posQ','mode']):
        assert len(g)==5
        for f in FEATURES:
            for y in METRICS:
                r=float(spearmanr(g[f],g[y]).statistic) if g[f].nunique()>1 and g[y].nunique()>1 else np.nan
                rows.append(dict(dataset=d,posQ=q,mode=m,feature=f,metric=y,n_scenes=len(g),rho=r))
    detail=pd.DataFrame(rows)
    # Equal weight for each estimable dataset/posQ stratum; descriptive only.
    summary=detail.groupby(['mode','feature','metric']).rho.agg(mean_rho='mean',median_rho='median',valid_strata='count').reset_index()
    return detail,summary

def matched_differences(data,control):
    strata=['dataset','posQ','mode','gpu_uuid']+(['session'] if control=='same_gpu_session' else [])
    agg=data.groupby(strata+['scene'],as_index=False)[FEATURES+METRICS].mean()
    rows=[]
    for key,g in agg.groupby(strata):
        g=g.sort_values('scene'); records=g.to_dict('records')
        for a,b in combinations(records,2):
            row=dict(zip(strata,key)); row.update(scene_a=a['scene'],scene_b=b['scene'])
            row.update({c:b[c]-a[c] for c in FEATURES+METRICS}); rows.append(row)
    keys=['dataset','posQ','mode','scene_a','scene_b']
    if not rows: return pd.DataFrame(columns=keys+FEATURES+METRICS+['control'])
    raw=pd.DataFrame(rows)
    # A given scene pair/q/mode is counted only once after averaging eligible hardware strata.
    out=raw.groupby(keys,as_index=False)[FEATURES+METRICS].mean(); out['control']=control
    return out

def concordance(pairs):
    rows=[]
    for (control,m),g in pairs.groupby(['control','mode']):
        for f in FEATURES:
            for y in METRICS:
                x=g[f].to_numpy(); v=g[y].to_numpy(); valid=(x!=0)&(v!=0)
                n=int(valid.sum()); same=int((np.sign(x[valid])==np.sign(v[valid])).sum())
                rows.append(dict(control=control,mode=m,feature=f,metric=y,scene_pair_q_count=len(g),non_tied=n,concordant=same,concordance_percent=100*same/n if n else np.nan))
    return pd.DataFrame(rows,columns=['control','mode','feature','metric','scene_pair_q_count','non_tied','concordant','concordance_percent'])

def main(root):
    base=root/'runs/FP16_10_SCENES'; src=base/'DATA_VARIABILITY/E10_1'; out=base/'DATA_VARIABILITY/E10_2'; out.mkdir(parents=True,exist_ok=True)
    report=load(src/'E10_1_REPORT.json'); assert report['status']=='COMPLETE'
    name='PAIRED_GAINS_WITH_DESCRIPTORS_1400.csv'; data=csv(src/name,report['output_sha256'][name]); assert len(data)==1400
    assert set(data['mode'])==set(MODES) and set(data.posQ)==set(Q)
    assert data.groupby(KEY).size().eq(5).all() and data.groupby(KEY).ngroups==280
    assert not data.duplicated(KEY+['repetition']).any()
    assert data[KEY+['gpu_uuid','session','round_id']].notna().all().all()
    assert np.isfinite(data[FEATURES+METRICS].to_numpy(dtype=float)).all()
    assert data.groupby(['dataset','scene','posQ'])[FEATURES].nunique().le(1).all().all()
    assert data.groupby(['dataset','scene','posQ','repetition'])[['gpu_uuid','session','round_id']].nunique().eq(1).all().all()
    config=data.groupby(KEY,as_index=False)[FEATURES+METRICS].mean(); assert len(config)==280
    print('[1] SOURCE INTEGRITY AND 280 CONFIGURATION MEANS: PASS',flush=True)
    detail,summary=correlations(config)
    print('[2] WITHIN-DATASET/POSQ CORRELATIONS: COMPLETE',flush=True)
    pairs=pd.concat([matched_differences(data,c) for c in ['same_gpu','same_gpu_session']],ignore_index=True)
    con=concordance(pairs)
    print('[3] HARDWARE-MATCHED SCENE PAIRS',flush=True)
    print(pairs.groupby(['control','mode']).size().to_string())
    chosen=['data_nn_median_m','data_occupied_cells_50cm','leaf_voxels','total_network_sites','total_neighbor_pairs']
    selected=summary[summary.feature.isin(chosen)&summary['mode'].isin(list(MODES)[2:])]
    print('\n[4] MEAN WITHIN-STRATUM SPEARMAN RHO (C/G)')
    print(selected.round(3).to_string(index=False))
    print('\n[5] SAME GPU AND SESSION — CONCORDANCE (C/G)')
    print(con[(con.control=='same_gpu_session')&con.feature.isin(chosen)&con['mode'].isin(list(MODES)[2:])].round(2).to_string(index=False))
    # Workload curves: raw and fixed-q residual association are deliberately separated.
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,m in enumerate(list(MODES)[2:]):
        g=config[config['mode']==m].copy(); g['log_sites']=np.log10(g.total_network_sites)
        for j,y in enumerate(METRICS):
            ax=axes[i,j]
            for (d,s),part in g.groupby(['dataset','scene']):
                part=part.sort_values('log_sites'); ax.plot(part.log_sites,part[y],marker='o',ms=3,lw=1,alpha=.7,color='#0072B2' if d=='KITTI' else '#E69F00')
            ax.set_title(f'FP16-{MODES[m]} — {y.split("_")[0]}'); ax.set_xlabel('log10 cumulative network sites'); ax.set_ylabel('Gain (%)'); ax.grid(alpha=.2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],color='#0072B2',label='KITTI'),Line2D([0],[0],color='#E69F00',label='Ford')],loc='lower center',ncol=2)
    fig.suptitle('Workload and measured gains — descriptive trajectories'); fig.tight_layout(rect=[0,.05,1,.95])
    for ext in ['png','pdf']: fig.savefig(out/f'E10_2_WORKLOAD_GAIN_CURVES.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,8),sharey=True)
    short=[f.removeprefix('data_').removeprefix('workload_') for f in FEATURES]
    for ax,m in zip(axes,list(MODES)[2:]):
        a=summary[summary['mode']==m].pivot(index='feature',columns='metric',values='mean_rho').reindex(index=FEATURES,columns=METRICS)
        im=ax.imshow(np.ma.masked_invalid(a.to_numpy()),vmin=-1,vmax=1,cmap='coolwarm',aspect='auto')
        ax.set_xticks(range(3),['Energy','Latency','Power']); ax.set_yticks(range(len(FEATURES)),short); ax.set_title('FP16-'+MODES[m]);
        for i in range(len(FEATURES)):
            for j in range(3):
                v=a.iloc[i,j]; ax.text(j,i,f'{v:.2f}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=8)
    fig.subplots_adjust(left=.27,right=.89,bottom=.08,top=.90,wspace=.12); fig.colorbar(im,cax=fig.add_axes([.92,.15,.015,.68]),label='Mean within-stratum Spearman rho'); fig.suptitle('Associations at fixed dataset and posQ (exploratory)')
    for ext in ['png','pdf']: fig.savefig(out/f'E10_2_CONTROLLED_CORRELATIONS.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    outputs={'CONFIGURATION_MEANS_280.csv':config,'WITHIN_STRATUM_CORRELATIONS.csv':detail,'CORRELATION_SUMMARY.csv':summary,'HARDWARE_MATCHED_SCENE_DIFFERENCES.csv':pairs,'HARDWARE_MATCHED_CONCORDANCE.csv':con}
    for n,df in outputs.items(): df.to_csv(out/n,index=False)
    final={'status':'COMPLETE','configurations':len(config),'scenes':10,'features':len(FEATURES),'within_stratum_rows':len(detail),'matched_scene_pair_q_mode_rows':{str(k):int(v) for k,v in pairs.groupby('control').size().items()},'correlations_exploratory':True,'p_values_computed':False,'predictive_validation_performed':False,'GPU_computation':False,'output_sha256':{n:sha(out/n) for n in outputs}}
    (out/'E10_2_REPORT.json').write_text(json.dumps(final,indent=2)); print('\n'+json.dumps(final,indent=2)); print('Output:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); main(p.parse_args().root)
