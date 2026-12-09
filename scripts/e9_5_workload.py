"""CPU reconstruction of RENO occupancy hierarchy; not a GPU profiler."""
import argparse, hashlib, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from e7_quality_10_scenes import xyz, voxels, resolve

Q=[8,16,32,64,128,256,512]
KEY=['dataset','scene','posQ']
MODES={'FP16_SELECTIVE_A':'FP16-A','FP16_SELECTIVE_B':'FP16-B','FP16_SELECTIVE_C':'FP16-C','FP16_GLOBAL_PROTECTED':'FP16-G'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def checked(p,h):
    assert sha(p)==h,p
    return pd.read_csv(p,dtype={'scene':str})

def hierarchy(v):
    levels=[v.astype(np.int64)]
    while True:
        parent=np.unique(levels[-1]//2,axis=0)
        levels.append(parent)
        if len(parent)<64: break
        assert len(levels)<40,'FOG termination failure'
    return levels

def neighbor_pairs(v):
    # Ordered occupied-site pairs with offsets in [-1,1]^3, including self.
    # Geometric proxy for stride-one 3x3x3 sparse convolution, not measured kernels.
    a=v-v.min(axis=0)+1
    sx,sy,sz=map(int,a.max(axis=0)+2)
    assert sx*sy*sz < 2**63
    key=(a[:,0]*sy+a[:,1])*sz+a[:,2]
    key.sort()
    total=len(key)
    for dx,dy,dz in itertools.product((-1,0,1),repeat=3):
        if (dx,dy,dz)<=(0,0,0): continue
        query=key+(dx*sy+dy)*sz+dz
        pos=np.searchsorted(key,query)
        total+=2*np.count_nonzero((pos<len(key)) & (key[np.minimum(pos,len(key)-1)]==query))
    assert len(v)<=total<=27*len(v)
    return int(total)

def verify_stream(p,q,levels):
    raw=p.read_bytes(); n=int(np.frombuffer(raw,dtype='<i4',count=1,offset=2)[0])
    assert float(np.frombuffer(raw,dtype='<f2',count=1)[0])==q
    assert n==len(levels[-1]) and 0<n<64
    coords=np.frombuffer(raw,dtype='<i4',count=n*3,offset=6).reshape(n,3)
    occ=np.frombuffer(raw,dtype='u1',count=n,offset=6+12*n)
    children=levels[-2]; parent=children//2
    pu,idx=np.unique(parent,axis=0,return_inverse=True)
    codes=1<<((children%2)@np.array([1,2,4]))
    expected=np.zeros(n,dtype=np.int64); np.add.at(expected,idx,codes)
    order=np.lexsort((coords[:,2],coords[:,1],coords[:,0]))
    assert np.array_equal(coords[order],pu) and np.array_equal(occ[order],expected),p
    cursor=6+13*n; count=int.from_bytes(raw[cursor:cursor+2],'little'); cursor+=2
    assert count==2*(len(levels)-2),p
    for _ in range(count):
        assert cursor+4<=len(raw); size=int.from_bytes(raw[cursor:cursor+4],'little'); cursor+=4+size
        assert cursor<=len(raw)
    assert cursor==len(raw),p

def describe(v):
    lev=hierarchy(v); ns=[len(x) for x in lev]
    ps=[neighbor_pairs(x) for x in lev[1:]]
    # FOG builds levels 1..L, network predicts on parent L..2 and target L-1..1.
    prior=sum(ns[2:]); target=sum(ns[1:-1]); pp=sum(ps[1:]); tp=sum(ps[:-1])
    return lev,dict(leaf_voxels=ns[0],fog_levels=len(lev)-1,coded_transitions=len(lev)-2,base_voxels=ns[-1],prior_sites=prior,target_sites=target,total_network_sites=prior+target,prior_neighbor_pairs=pp,target_neighbor_pairs=tp,total_neighbor_pairs=pp+tp,cdf_symbols=2*target,site_ratio_target_prior=target/prior if prior else 0),ps

def main(root):
    base=root/'runs/FP16_10_SCENES'; source=base/'FINAL_ENERGY_ANALYSIS'; out=base/'POWER_ANALYSIS/E9_5'; out.mkdir(parents=True,exist_ok=True)
    qr=base/'QUALITY_10_SCENES'; mr=load(qr/'normal_preparation_report.json'); assert mr['status']=='COMPLETE'
    manifest=checked(qr/'QUALITY_REFERENCE_MANIFEST.csv',mr['manifest_sha256']); assert len(manifest)==10
    fr=base/'FUNCTIONAL_EXTENSION'; f=load(fr/'final_functional_report.json'); assert f['status']=='COMPLETE'
    refs=checked(fr/'ALL_350_FUNCTIONAL_REFERENCES.csv',f['results_sha256']); assert len(refs)==350 and refs.status.eq('PASS').all()
    assert refs.groupby(KEY).geometry_sha256.nunique().eq(1).all()
    assert refs.groupby(KEY).cdf_calls.nunique().eq(1).all()
    fp=refs[refs['mode']=='FP32'].set_index(KEY); assert len(fp)==70 and fp.index.is_unique
    er=load(source/'final_energy_audit_report.json'); assert er['status']=='COMPLETE'
    p=checked(source/'ALL_1400_PAIRED_COMPARISONS.csv',er['output_sha256']['ALL_1400_PAIRED_COMPARISONS.csv']); assert len(p)==1400
    print('[1] SOURCE INTEGRITY: PASS',flush=True)
    rows=[]; detail=[]
    for m in manifest.to_dict('records'):
        d,s=m['dataset'],m['scene']; path=resolve(root,m['path']); assert sha(path)==m['file_sha256']; x=xyz(path); assert len(x)==int(m['original_points'])
        for q in Q:
            ref=fp.loc[d,s,q]; v=voxels(x,q,d); assert hashlib.sha256(v.tobytes()).hexdigest()==ref.geometry_sha256,(d,s,q,'geometry')
            lev,r,ps=describe(v); assert 2*r['coded_transitions']==int(ref.cdf_calls),(d,s,q,r,ref.cdf_calls)
            verified=False
            # Some historical reference rows have no persistent artifact_directory.
            art=ref.get('artifact_directory')
            if pd.notna(art) and str(art).strip():
                try:
                    w=resolve(root,art); bit=w/'compressed'/(path.name+'.bin')
                except AssertionError: bit=None
                if bit is not None and bit.is_file():
                    assert sha(bit)==ref.bitstream_sha256
                    verify_stream(bit,q,lev); verified=True
            r.update(dataset=d,scene=s,posQ=q,original_points=len(x),leaf_fraction=len(v)/len(x),geometry_sha256=ref.geometry_sha256,cdf_calls=int(ref.cdf_calls),base_bitstream_verified=verified)
            rows.append(r)
            for l,a in enumerate(lev):
                detail.append(dict(dataset=d,scene=s,posQ=q,level_from_leaf=l,active_voxels=len(a),neighbor_pairs_3x3x3=ps[l-1] if l else None,prior_level=l>=2,target_level=0<l<len(lev)-1))
        print(f'[{len(rows)}/70] {d} {s}: geometry and CDF count PASS',flush=True)
    desc=pd.DataFrame(rows); assert len(desc)==70 and not desc.duplicated(KEY).any()
    desc.to_csv(out/'WORKLOAD_70_CONFIGURATIONS.csv',index=False); pd.DataFrame(detail).to_csv(out/'HIERARCHY_LEVELS.csv',index=False)
    p=p.merge(desc,on=KEY,validate='many_to_one',suffixes=('','_workload')); assert len(p)==1400
    p['strategy']=p['mode'].map(MODES); assert p.strategy.notna().all()
    p.to_csv(out/'PAIRED_GAINS_WITH_WORKLOAD.csv',index=False)
    agg=p.groupby(KEY+['strategy']).agg(power_gain_percent=('power_gain_percent','mean'),energy_gain_percent=('energy_gain_percent','mean'),latency_gain_percent=('latency_gain_percent','mean')).reset_index().merge(desc,on=KEY,validate='many_to_one')
    agg.to_csv(out/'WORKLOAD_AND_MEAN_GAINS.csv',index=False)
    # Descriptive within-scene correlations only; power may be non-monotone.
    metrics=['leaf_voxels','prior_sites','target_sites','total_network_sites','total_neighbor_pairs','coded_transitions']
    corr=[]
    for (d,s,mode),g in agg.groupby(['dataset','scene','strategy']):
        for metric in metrics:
            rho=g[metric].rank().corr(g.power_gain_percent.rank()) if g[metric].nunique()>1 else np.nan
            corr.append(dict(dataset=d,scene=s,strategy=mode,descriptor=metric,spearman_rho=rho,n_posQ=7))
    pd.DataFrame(corr).to_csv(out/'WITHIN_SCENE_SPEARMAN_DESCRIPTIVE.csv',index=False)
    # Peaks and actual workloads at peaks, using observed scene means.
    peaks=agg.loc[agg.groupby(['dataset','scene','strategy']).power_gain_percent.idxmax()]
    peaks.to_csv(out/'WORKLOAD_AT_POWER_PEAKS.csv',index=False)
    print('\n[2] WORKLOAD AT POWER PEAKS (C/G)'); print(peaks[peaks.strategy.isin(['FP16-C','FP16-G'])][KEY+['strategy','leaf_voxels','prior_sites','target_sites','total_network_sites','power_gain_percent']].to_string(index=False))
    print('\n[3] WORKLOAD BY POSQ — MEDIAN ACROSS 10 SCENES'); print(desc.groupby('posQ')[['leaf_voxels','prior_sites','target_sites','total_network_sites','total_neighbor_pairs','coded_transitions']].median().to_string())
    fig,ax=plt.subplots(2,2,figsize=(12,9))
    for (d,s),g in desc.groupby(['dataset','scene']):
        g=g.sort_values('posQ'); label=f'{d} {s}'; ax[0,0].plot(g.posQ,g.leaf_voxels,'o-',label=label); ax[0,1].plot(g.posQ,g.total_network_sites,'o-',label=label)
    for a in ax[0]: a.set_xscale('log',base=2); a.set_yscale('log'); a.set_xticks(Q,labels=Q); a.set_xlabel('posQ')
    ax[0,0].set_ylabel('Unique leaf voxels'); ax[0,1].set_ylabel('Total neural site visits')
    for a,mode in zip(ax[1],['FP16-C','FP16-G']):
        for (d,s),g in agg[agg.strategy==mode].groupby(['dataset','scene']):
            g=g.sort_values('posQ'); a.plot(g.total_network_sites,g.power_gain_percent,'o-',label=f'{d} {s}')
        a.set_xscale('log'); a.set_xlabel('Total neural site visits'); a.set_ylabel('Power reduction (%)'); a.set_title(mode)
    for a in ax.ravel(): a.grid(alpha=.2)
    h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=8); fig.tight_layout(rect=[0,.11,1,1])
    for ext in ['png','pdf']: fig.savefig(out/f'E9_5_WORKLOAD.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    report=dict(status='COMPLETE',scenes=10,configurations=70,geometry_hash_matches=70,cdf_count_matches=70,base_bitstream_checks=int(desc.base_bitstream_verified.sum()),hierarchy_rows=len(detail),paired_comparisons=1400,workload_definition='CPU occupancy hierarchy and geometric neighbor pairs; not measured GPU operations',hardware_confounding_controlled=False,GPU_computation=False)
    (out/'E9_5_REPORT.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Output:',out)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); main(ap.parse_args().root)
