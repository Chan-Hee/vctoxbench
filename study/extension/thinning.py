"""Hold the number of excluded parents fixed and alter their identities.

Within each inner-fold by activity stratum, remove as many paired training
parents as plate exclusion removed. Repeat 16 times. This is a size control.
"""
import itertools, multiprocessing as mp
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import crossed, fit
from metrics import Data, MAIN, CELLS, read, parse, hkey
from dose import lr
from neighbours import make_pairs
from yield_cost import quota

draws=16
columns=[f'draw_{i:02d}' for i in range(1,draws+1)]
def sample_reduce(s,mask,bit,rng):
    alltrain=s.tr
    dropped=(bit[alltrain]&mask)!=0
    keep=np.ones(len(alltrain),dtype=bool)
    strata=2*s.fold[alltrain]+s.y[alltrain]
    assert set(strata)==set(range(2,10))
    for g in range(2,10):
        idx=np.flatnonzero(strata==g)
        n=int(dropped[idx].sum())
        if n:keep[rng.choice(idx,n,replace=False)]=False
    assert np.array_equal(np.bincount(strata[~keep]),np.bincount(strata[dropped]))
    return alltrain[keep]

def worker(job):
    c,e,f=job
    b=fit.b
    s,chemical=crossed.setup_task(job)
    bit,loc,x=info[c]
    result=[]
    for mask in np.unique(bit[s.test]):
        query=s.test[bit[s.test]==mask]
        expected=(bit[s.tr]&mask)==0
        kept_plate=int((~expected).sum())
        assert len(query)>0 and len(s.tr)>kept_plate
        records={}
        for d in chemical:
            records[d]=pd.DataFrame(dict(design=d,context=c,endpoint=e,outer_fold=f,
                parent_key=b.ids[query],removed=kept_plate),index=query)
        for r,col in enumerate(columns):
            gen=np.random.default_rng([472138, CELLS.index(c),MAIN.index(e),f,int(mask),r])
            tr=sample_reduce(s,mask,bit,gen)
            assert len(tr)==expected.sum()
            assert not np.intersect1d(b.groups[tr],b.groups[query]).size
            y=s.y[tr]
            p=np.full(b.N,np.nan)
            for j in range(5):
                i=tr[s.fold[tr]!=j] if j else tr
                q=tr[s.fold[tr]==j] if j else query
                assert not np.intersect1d(b.groups[i],b.groups[q]).size
                if len(q):p[q]=lr(x[loc[i]],s.y[i],x[loc[q]])
            for d,mat in chemical.items():
                a=np.column_stack([mat[tr],p[tr]])
                z=np.column_stack([mat[query],p[query]])
                records[d][col]=lr(a,y,z)
        result.extend(records.values())
    return pd.concat(result,ignore_index=True)

def summaries(t):
    names=['QS','M_joint','M_held']+columns
    keys=['design','context','endpoint']
    result=[]
    for g,d in t.groupby(keys):
        c,e,f=g
        d=d.reset_index(drop=True)
        d['hash']=d.parent_key.map(hkey)
        i,j=make_pairs(d,'QS','adjacent0')
        folds=list(d.groupby('outer_fold'))
        seats=quota(np.array([[len(u) for _,u in folds]],int))[0]
        for arm in names:
            correct=d[arm].to_numpy()[i]-d[arm].to_numpy()[j]
            sel=[]
            for (_,w),k in zip(folds,seats):
                order=w.sort_values(['QS','hash'],ascending=[False,True])
                width=k//2
                lock=order.iloc[:width]
                candidates=order.iloc[width:width+k].sort_values([arm,'hash'],ascending=[False,True])
                sel.extend(lock.y.tolist()+candidates.y.iloc[:k-width].tolist())
            assert len(sel)==seats.sum()
            result.append(dict(design=c,context=e,endpoint=f,arm=arm,tasks=1,n=len(d),pairs=len(i),tests=len(sel),
                hits=sum(sel),AUROC=roc_auc_score(d.y,d[arm]),AP=average_precision_score(d.y,d[arm]),
                correct_percent=np.mean((correct>0)+.5*(correct==0))*100,per_100=np.mean(sel)*100))
    a=pd.DataFrame(result)
    for design in ['paired','full']:
        sample=a.query('design==@design')
        means=sample.groupby('arm',sort=False).agg({k:('sum' if k in ['tasks','n','pairs','tests','hits'] else 'mean')
            for k in a.columns if k not in keys+['arm']})
        assert means.tasks.eq(12).all() and means.tests.eq(1114).all()
        assert means.loc[['QS','M_joint','M_held'],'hits'].tolist()==([651,702,695] if design=='paired' else [717,760,751])
        print(design,means.loc[columns,['hits','AUROC','AP','correct_percent','per_100']].agg(['min','mean','max']).round(6),flush=True)
        for arm,r in means.iterrows():
            rpt=dict(design=design,context='all',endpoint='mean',arm=arm,**r)
            for k in ['tasks','n','pairs','tests','hits']:rpt[k]=int(rpt[k])
            result.append(rpt)
    return result

def run():
    global data,info
    args=parse(__doc__)
    data=Data(args)
    crossed.data=data
    fit.setup(data.root,data.out)
    info={c:crossed.mapping(c) for c in CELLS}
    jobs=[]
    # Process larger tasks early while keeping the output order fixed.
    for c in CELLS:
        for e in MAIN:
            for i in range(1,6):
                s=fit.b.Split(c,e,i)
                jobs.append((len(s.tr)*len(np.unique(info[c][0][s.test])),(c,e,i)))
    with mp.get_context('fork').Pool(args.j) as pool:
        val=[]
        for k,d in enumerate(pool.imap_unordered(worker,[j for size,j in sorted(jobs,reverse=True)]),1):
            val.append(d)
            print('Size control',k,len(fit.PAIRED),d.iloc[0].context,d.iloc[0].endpoint,d.iloc[0].outer_fold,flush=True)
    s=pd.concat(val,ignore_index=True).sort_values(crossed.keys).reset_index(drop=True)
    x=read(data.stats/'crossed_scores.tsv')
    t=s.merge(x,on=crossed.keys,validate='one_to_one')
    assert len(s)==len(x)==len(t)==22194 and t.removed.eq(t.excluded).all()
    assert np.isfinite(t[columns].to_numpy()).all()
    rows=summaries(t)
    data.write('thinned_scores',s)
    data.write('thinned_effects',rows)
if __name__=='__main__':
    with threadpool_limits(1):run()
