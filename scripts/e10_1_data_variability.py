"""CPU-only data descriptors for EdgeQuant-PCC; no new GPU measurements."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from e7_quality_10_scenes import xyz, resolve

KEY=['dataset','scene']; QKEY=KEY+['posQ']; Q=[8,16,32,64,128,256,512]
K=30

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def csv(p,h=None):
    if h is not None: assert sha(p)==h,p
    return pd.read_csv(p,dtype={'scene':str})

def describe(x, dataset):
    assert dataset in ('KITTI','Ford')
    # Original coordinates only; convert physical units, deduplicate exactly.
    u=np.unique(x,axis=0); n=len(u); assert n>=K
    m=u if dataset=='KITTI' else u/1000.0
    ext=np.ptp(m,axis=0); origin=m.min(axis=0)
    r={'data_original_points':len(x),'data_unique_points':n,'data_duplicate_fraction':1-n/len(x),
       **{f'data_extent_{a}_m':float(v) for a,v in zip('xyz',ext)}}
    tree=cKDTree(m)
    nn=[]; local=[]
    for start in range(0,n,4096):
        distance,idx=tree.query(m[start:start+4096],k=K,workers=2)
        nn.append(distance[:,1]); neighbors=m[idx]
        centered=neighbors-neighbors.mean(axis=1,keepdims=True)
        cov=np.einsum('nki,nkj->nij',centered,centered)/K
        eig=np.maximum(np.linalg.eigvalsh(cov),0) # ascending
        a,b,c=eig[:,2],eig[:,1],eig[:,0]
        assert (a>0).all(), 'Degenerate neighborhood'
        local.append(np.column_stack([(a-b)/a,(b-c)/a,c/a]))
    nn=np.concatenate(nn); local=np.concatenate(local)
    assert (nn>0).all() and np.allclose(local.sum(axis=1),1)
    for label,value in zip(['p10','median','p90'],np.percentile(nn,[10,50,90])):
        r[f'data_nn_{label}_m']=float(value)
    for i,name in enumerate(['linearity','planarity','scattering']):
        r[f'data_local_{name}_median']=float(np.median(local[:,i]))
        r[f'data_local_{name}_iqr']=float(np.percentile(local[:,i],75)-np.percentile(local[:,i],25))
    # Shared physical grid sizes; anchored at each cloud's minimum coordinate.
    for step,tag in [(0.1,'10cm'),(0.5,'50cm')]:
        cell=np.floor((m-origin)/step).astype(np.int64)
        _,counts=np.unique(cell,axis=0,return_counts=True)
        assert counts.sum()==n
        r[f'data_occupied_cells_{tag}']=len(counts)
        r[f'data_points_per_occupied_cell_{tag}']=float(counts.mean())
        r[f'data_singleton_cell_fraction_{tag}']=float((counts==1).mean())
    assert np.isfinite(list(r.values())).all()
    return r

def main(root):
    base=root/'runs/FP16_10_SCENES'; quality=base/'QUALITY_10_SCENES'; wdir=base/'POWER_ANALYSIS/E9_5'; source=base/'FINAL_ENERGY_ANALYSIS'; out=base/'DATA_VARIABILITY/E10_1'; out.mkdir(parents=True,exist_ok=True)
    mr=load(quality/'normal_preparation_report.json'); assert mr['status']=='COMPLETE'
    mp=quality/'QUALITY_REFERENCE_MANIFEST.csv'; manifest=csv(mp,mr['manifest_sha256']); assert len(manifest)==10 and not manifest.duplicated(KEY).any()
    er=load(source/'final_energy_audit_report.json'); assert er['status']=='COMPLETE'
    pp=source/'ALL_1400_PAIRED_COMPARISONS.csv'; paired=csv(pp,er['output_sha256'][pp.name]); assert len(paired)==1400
    wp=wdir/'WORKLOAD_70_CONFIGURATIONS.csv'; work=csv(wp); wr=load(wdir/'E9_5_REPORT.json'); assert wr['status']=='COMPLETE' and wr['geometry_hash_matches']==70 and wr['cdf_count_matches']==70
    assert len(work)==70 and not work.duplicated(QKEY).any() and set(work.posQ)==set(Q)
    fr=base/'FUNCTIONAL_EXTENSION'; frep=load(fr/'final_functional_report.json'); assert frep['status']=='COMPLETE'
    refs=csv(fr/'ALL_350_FUNCTIONAL_REFERENCES.csv',frep['results_sha256']); assert len(refs)==350 and refs.status.eq('PASS').all()
    fp=refs[refs['mode']=='FP32'][QKEY+['geometry_sha256','original_points','cdf_calls']]; assert len(fp)==70
    check=work.merge(fp,on=QKEY,suffixes=('','_ref'),validate='one_to_one'); assert len(check)==70
    for c in ['geometry_sha256','original_points','cdf_calls']: assert check[c].eq(check[c+'_ref']).all(),c
    expected={(d,s,q) for d,s in manifest[KEY].itertuples(index=False,name=None) for q in Q}
    assert set(work[QKEY].itertuples(index=False,name=None))==expected
    print('[1] SOURCE AND WORKLOAD REFERENCES: PASS',flush=True)
    rows=[]
    for row in manifest.to_dict('records'):
        d,s=row['dataset'],row['scene']; p=resolve(root,row['path']); assert sha(p)==row['file_sha256']
        x=xyz(p); assert len(x)==int(row['original_points'])
        r=describe(x,d); r.update(dataset=d,scene=s,source_sha256=row['file_sha256'])
        rows.append(r)
        print(f'[{len(rows)}/10] {d} {s} | unique={r["data_unique_points"]} | NN median={r["data_nn_median_m"]:.4f} m | PASS',flush=True)
    desc=pd.DataFrame(rows); assert len(desc)==10
    config=work.merge(desc,on=KEY,validate='many_to_one'); assert len(config)==70
    assert config.original_points.eq(config.data_original_points).all()
    config['workload_leaf_fraction_unique']=config.leaf_voxels/config.data_unique_points
    assert config.workload_leaf_fraction_unique.between(0,1).all()
    fields=['leaf_voxels','prior_sites','target_sites','total_network_sites','total_neighbor_pairs','coded_transitions','cdf_symbols','workload_leaf_fraction_unique']
    columns=QKEY+fields+[c for c in desc if c.startswith('data_')]
    assert not (set(columns)-set(QKEY)) & set(paired.columns), 'Unexpected column collision'
    joined=paired.merge(config[columns],on=QKEY,validate='many_to_one'); assert len(joined)==1400
    assert joined.groupby(QKEY+['mode']).size().eq(5).all() and joined.groupby(QKEY+['mode']).ngroups==280
    files={'SCENE_DESCRIPTORS_10.csv':desc,'CONFIGURATION_DESCRIPTORS_70.csv':config,'PAIRED_GAINS_WITH_DESCRIPTORS_1400.csv':joined}
    for name,df in files.items(): df.to_csv(out/name,index=False)
    summary=desc[KEY+['data_unique_points','data_nn_median_m','data_local_linearity_median','data_local_planarity_median','data_local_scattering_median','data_occupied_cells_10cm','data_occupied_cells_50cm']]
    print('\n[2] GEOMETRIC DESCRIPTORS'); print(summary.round(4).to_string(index=False))
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    items=[('data_unique_points','Unique points'),('data_nn_median_m','Median nearest-neighbor distance (m)'),('data_local_planarity_median','Median local planarity'),('data_local_linearity_median','Median local linearity'),('data_local_scattering_median','Median local scattering'),('data_occupied_cells_10cm','Occupied 10 cm cells')]
    labels=[f'K {s}' if d=='KITTI' else f'F {s.split("_")[1]}-{s.rsplit("-",1)[-1]}' for d,s in desc[KEY].itertuples(index=False,name=None)]
    for ax,(column,title) in zip(axes.ravel(),items):
        ax.bar(np.arange(10),desc[column],color=['#0072B2' if d=='KITTI' else '#E69F00' for d in desc.dataset]); ax.set_title(title); ax.set_xticks(np.arange(10),labels,rotation=55,ha='right'); ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'E10_1_GEOMETRIC_DESCRIPTORS.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    report={'status':'COMPLETE','scenes':10,'configurations':70,'paired_comparisons':1400,'source_units':{'KITTI':'m','Ford':'mm'},'descriptor_units':'m','local_PCA_K_including_query':K,'grid_sizes_m':[0.1,0.5],'grid_anchor':'scene coordinate minima','geometry_and_cdf_reference_matches':70,'GPU_computation':False,'predictive_validation_performed':False,'workload_file_sha256':sha(wp),'output_sha256':{name:sha(out/name) for name in files}}
    (out/'E10_1_REPORT.json').write_text(json.dumps(report,indent=2)); print('\n',json.dumps(report,indent=2)); print('Output:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); main(p.parse_args().root)
