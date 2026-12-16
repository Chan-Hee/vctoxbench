"""Test whether better recovery of pathway ranks identifies useful RNA models for an assay.
Weights use reference genes and labels from *training* chemicals only. All ranking
and discrimination scores for each assay are computed in exactly the same triplicate subset.
"""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import roc_auc_score
from numba import set_num_threads
from rank_utils import recovery
from inputs import MODELS,CELLS,R
sys.path.insert(0,str(R.parent))
from inference import Resample,ci,aucs,corr_rows
OUT=R/'results';OUT.mkdir(exist_ok=True)
SOURCES=MODELS+['M2']
def salience(train,y,labels):
    x=rankdata(train,axis=0,method='average')
    n1=y.sum();n0=len(y)-n1
    auc=(x[y==1].sum(0)-n1*(n1+1)/2)/(n1*n0)
    assert np.max(np.abs(auc[:2]-np.array([roc_auc_score(y,col) for col in train[:,:2].T])))<1.e-11
    w=np.abs(2*auc-1)
    # Names break ties for a secondary 10-set analysis only.
    top=np.zeros(len(w))
    top[np.lexsort((labels,-w))[:10]]=1/10
    return np.stack([w/w.sum(),np.ones(len(w))/len(w),top]),auc
def run(n=2000):
    set_num_threads(int(os.environ.get('THREADS','10')))
    full=pd.read_table(R.parent/'ranking/input/outer.tsv.gz',float_precision='round_trip',keep_default_na=False)
    assert full.groupby('idx').outer.nunique().max()==1
    bs=Resample(full.split_group,n,seed=48272)
    effects=[]; associations=[]; arch=[]; weights=[]
    spell=['salience','equal','top10']
    averages={};common={}; matrices={}
    for cell in CELLS:
        with np.load(R/'input'/(cell+'.npz')) as z:
            a={k:z[k] for k in z.files if not k.startswith('D_')}
        keep=a['complete'];ix=a['index'][keep];names=a['names']
        ass=full[full.setting.eq(cell)&full.idx.isin(ix)].copy()
        for ep,t in ass.groupby('assay'):
            t=t.sort_values('idx').reset_index(drop=True)
            q=pd.Index(ix).get_indexer(t.idx)
            assert q.min()>=0 and len(q)==len(np.unique(q))
            w=bs(t.split_group)
            ids=t.idx.values
            ref=a['X_Comp'][keep][q]
            cand={m:a['X_'+m][keep][q] for m in MODELS}
            refs={i:a['Ref_'+i][q] for i in '123'}
            measure={i:a['X_'+k][q] for i,k in zip('123',['23','13','12'])}
            scores=np.zeros((3,len(SOURCES),n+1))
            denom=np.zeros(n+1)
            for fo in range(1,6):
                te=(t.outer==fo).values; tr=~te
                assert not np.intersect1d(t.split_group[te],t.split_group[tr]).size
                weights_cv,auc=salience(ref[tr],t.y.values[tr],names)
                for j,tag in enumerate(names):
                    weights.append(dict(setting=cell,assay=ep,fold=fo,pathway=tag,
                       train_n=tr.sum(),held_n=te.sum(),train_auc=auc[j],weight=weights_cv[0,j],top10=weights_cv[2,j]>0))
                raw=np.zeros((62,len(SOURCES),n+1))
                ww=np.ascontiguousarray(w[:,te])
                effective=ww.sum(1)*(np.count_nonzero(ww,axis=1)>=2)
                denom+=effective
                for r in '123':
                    src={k:v[te] for k,v in cand.items()}
                    src['M2']=measure[r][te]
                    zz=recovery(ids[te],{'ref':refs[r][te]},src,ww,strata=np.zeros(te.sum(),int))
                    raw+=np.stack([zz[k,'ref'] for k in SOURCES],axis=1)/3
                scores+=(weights_cv@raw.reshape(62,-1)).reshape(3,len(SOURCES),n+1)*effective
            assert (denom>0).all() and denom[0]==len(t)
            scores/=denom
            keys=dict(setting=cell,assay=ep,n=len(t),n_positive=int(t.y.sum()),n_groups=t.split_group.nunique())
            for j,source in enumerate(SOURCES):
                effects.append(dict(**keys,source=source,**{k:v for ii,name in enumerate(spell) for k,v in ci(scores[ii,j],name).items()},
                    **ci(scores[0,-1]-scores[0,j],'measured_gap')))
            for refname in ('Q','QS','QS_full'):
                base=aucs(t.y,t[refname],w)
                arr=np.stack([aucs(t.y,t[refname+'_'+m],w) for m in MODELS],axis=1)
                gains=arr-base[:,None,:]
                for k,metric in enumerate(['AUROC','AP']):
                    for j,m in enumerate(MODELS):
                        arch.append(dict(**keys,source=m,reference=refname,metric=metric,base=base[0,k],augmented=arr[0,j,k],
                          **ci(gains[:,j,k],'gain')))
                    for h,tag in enumerate(spell):
                        x=scores[h,:8].T;y=gains[:,:,k]
                        rho=corr_rows(x,y)
                        assert np.isclose(rho[0],spearmanr(x[0],y[0]).statistic)
                        z=dict(weighting=tag,reference=refname,metric=metric)
                        associations.append(dict(**keys,**z,**ci(rho,'rho')))
                        mm=(tag,refname,metric)
                        averages.setdefault(mm,[]).append(rho)
                        matrices.setdefault(mm,[]).append((x,y))
            common[cell,ep]=scores
            print(cell,ep,len(t),np.round(scores[0,:,0],4),flush=True)
    for mm,values in averages.items():
        tag,refname,metric=mm
        z=dict(weighting=tag,reference=refname,metric=metric)
        assert len(values)==12
        means=np.mean(values,0)
        associations.append(dict(setting='both',assay='macro',**z,**ci(means,'rho')))
        x=np.stack([v[0] for v in matrices[mm]])
        y=np.stack([v[1] for v in matrices[mm]])
        # Diagnostic sensitivity to the set of fitted algorithms, evaluated separately from resampling compounds.
        loo=[np.mean(corr_rows(np.delete(x[:,0,:],i,axis=1),np.delete(y[:,0,:],i,axis=1))) for i in range(8)]
        for source,estimate in zip(MODELS,loo):
            associations.append(dict(setting='both',assay='without_'+source,**z,rho=estimate))
    v=np.mean(list(common.values()),axis=0)
    for j,source in enumerate(SOURCES):
        effects.append(dict(setting='both',assay='macro',source=source,
               **{k:a for ii,name in enumerate(spell) for k,a in ci(v[ii,j],name).items()},
               **ci(v[0,-1]-v[0,j],'measured_gap')))
    for name,tab in [('recovery',effects),('link',associations),('effects',arch),('weights',weights)]:
        d=pd.DataFrame(tab)
        d.to_csv(OUT/('pathway_'+name+'.tsv'),index=False,sep='\t')
        if name=='link':print(d.query("assay=='macro'")[['reference','metric','weighting','rho','rho_lo','rho_hi']].round(4).to_string(index=False))
if __name__=='__main__':run()
