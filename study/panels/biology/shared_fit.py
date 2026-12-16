"""Compare screens with the same labelled training and test sets.
All eight virtual cells, measured landmarks and the same ensemble are retained.
Cross-fitted RNA generators use their original unlabelled training profiles.
"""
from pathlib import Path
import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import multiprocessing as mp
from contextlib import ExitStack
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'model_choice'))
from more_models import b,setup,validate_chem,take,BASIC
OUT=ROOT/'results'
def inputs(s,name,ex):
    tr,te=s.parts(ex)
    assert not np.intersect1d(b.groups[tr],b.groups[te]).size
    if name[1:] in BASIC[:3]:
        q=b.read_x(name)
        return take(q,tr),take(q,te)
    idx=s.fold[tr]
    q=b.response(s,name,ex)
    xx=np.empty((len(tr),969),dtype=q[1].dtype)
    for k in np.unique(idx):
        assert k and k not in ex
        xx[idx==k]=take(b.response(s,name,tuple(sorted(ex+(k,)))),tr[idx==k])
    return xx,take(q,te)
def fit(job):
    e,i=job
    s=b.Split('both',e,i)
    t=b.Stacker(s,['chemical','core','nested_shared'])
    t.choose()
    assert (s.y[s.test]==-1).all()
    val=[];out=[]
    n=len(s.tr)
    with ExitStack() as ctx:
        chem=setup(s,t,ctx,False)
        q=t.pred['Q'][:,None]
        qs=chem[-1]
        def cal(x):return b.logit(x[:n],s.y[s.tr],x[n:])
        qv={}
        for j in s.blocks:
            tr,te=s.parts((j,))
            split={k:(s.fold[tr]==k) for k in s.blocks if k!=j}
            raw,_=validate_chem(s,j,tr,split,chem)
            train=raw[:,[t.choices['Q']['idx'][j]]]
            query=q[t.source==j]
            qv[j]=(train,query,auc(s.y[te],b.logit(train,s.y[tr],query)))
        for cell,h in [('HepaRG','H'),('MCF7','F')]:
            base=dict(setting=cell,assay=e,outer=i)
            tab=pd.DataFrame(dict(**base,idx=s.test,Q=cal(q),QS=cal(qs)))
            for src in BASIC+['M','Whole']:
                name=h+src
                if src in BASIC:
                    p=np.full(len(t.order),np.nan)
                    for ex in b.exclusions[:5]:
                        tr,te=s.parts(ex)
                        j=sum(ex)
                        x,v=inputs(s,name,ex)
                        y=s.y[tr]
                        pv=b.logit(x,y,v)
                        p[t.source==j]=pv
                        if j:
                            train,query,auc0=qv[j]
                            score=np.empty(len(y))
                            for k in s.blocks:
                                if k==j:continue
                                sel=s.fold[tr]==k
                                score[sel]=b.logit(x[~sel],y[~sel],x[sel])
                            comb=b.logit(np.c_[train,score],y,np.c_[query,pv])
                            val.append(dict(**base,inner=j,source=src,baseline=auc0,gain=auc(s.y[te],comb)-auc0))
                    if name in t.pred:np.testing.assert_allclose(p,t.pred[name],atol=1e-7,rtol=0)
                else:p=t.pred[name]
                assert np.isfinite(p).all()
                tab['Q_'+src]=cal(np.c_[q,p])
                tab['QS_'+src]=cal(np.c_[qs,p])
            out.append(tab)
    return pd.concat(out,ignore_index=True),pd.DataFrame(val)
def main():
    OUT.mkdir(exist_ok=True)
    jobs=[(e,i) for e in b.eps for i in range(1,6)]
    with mp.get_context('fork').Pool(min(10,len(jobs))) as pool:
        res=pool.map(fit,jobs,chunksize=1)
    a=pd.concat([x for x,y in res],ignore_index=True)
    v=pd.concat([y for x,y in res],ignore_index=True)
    keys=['setting','assay','outer']
    assert len(v)==1920 and len(a)==2*sum([533,230,674,653,717,640])
    m=v.groupby(keys+['source']).gain.mean().unstack()[BASIC].round(12)
    f=m.idxmax(axis=1).rename('selected').reset_index()
    a=a.merge(f,on=keys,validate='many_to_one')
    for bline in ['Q','QS']:
        a[bline+'_V8']=np.choose(a.selected.map(BASIC.index),[a[bline+'_'+tag] for tag in BASIC])
    for key,t in [('shared_predictions',a),('shared_validation',v)]:
        t.to_csv(OUT/(key+'.tsv.gz'),index=False,sep='\t',compression={'method':'gzip','mtime':0})
    print(f.selected.value_counts())
if __name__=='__main__':main()

