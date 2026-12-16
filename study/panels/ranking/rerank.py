"""Re-evaluate the eight-model selection on each pre-existing ranking and shortlist.
RNA classifiers and combined scores use the paired set. Only the structural
reference is fitted and recalibrated on every training label in the full design.
The original two-predictor design remains a separate comparison.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import numpy as np
import pandas as pd
from sampling import bootstrap_pairs,quota,simulate
ROOT=Path(__file__).parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def ci(x,label):
    vals=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(vals,[.025,.975])
    return {label:x[0],label+'_lo':lo,label+'_hi':hi,label+'_B':len(vals)}
def load():
    def read(k): return pd.read_table(ROOT/'input'/(k+'.tsv.gz'),float_precision='round_trip')
    z=read('outer').rename(columns=dict(setting='context',assay='endpoint',outer='outer_fold'))
    a=read('structural_reference')
    keys=['context','endpoint','outer_fold','parent_key','y']
    m=z.merge(a,how='inner',on=keys,validate='one_to_one',suffixes=('','_check'))
    assert len(m)==len(z)==len(a)==11097 and m.parent_key.nunique()==1839
    for col,chk in [('QS','QS_check'),('QS_V','QS+V'),('QS_M','QS+M'),('QS_full_M','QS+M_all')]:
        np.testing.assert_allclose(m[col],m[chk],rtol=0,atol=1.e-12)
    m['hash']=m.parent_key.map(lambda s:hashlib.sha256(s.encode('ascii')).hexdigest())
    return m
def weights(names,seed):
    levels=pd.Index(np.unique(names.astype(str)))
    n=len(levels)
    assert n==1068
    rng=np.random.default_rng(seed)
    w=np.ones((5001,n),np.int16)
    for k in range(1,len(w)):
        w[k]=np.bincount(rng.integers(0,n,size=n),minlength=n)
    return levels,w
def scores(d,design):
    key='QS_' if design=='paired' else 'QS_full_'
    v={'structure':'QS','two':'QS_V','eight':'QS_V8','measured':'QS_M','broad':'QS+W'} if design=='paired' else {'structure':'QS_all','eight':'QS_full_V8','measured':'QS_full_M','broad':'QS+W_all'}
    v.update({m:key+m for m in ('PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG')})
    return v
def matched(d,arms,design,w):
    # Define neighbors in each fold using structural scores alone.
    ia,ib=[],[]
    many=defaultdict(list)
    for fold,t in d.groupby('outer_fold'):
        ref=t[arms['structure']].to_numpy()
        y=t.y.to_numpy()
        o=np.lexsort((t['hash'].to_numpy(),-ref))
        q=o[:2*(len(o)//2)].reshape(-1,2)
        q=q[y[q[:,0]]!=y[q[:,1]]]
        p=np.where(y[q[:,0]]==1,q[:,0],q[:,1])
        n=np.where(y[q[:,0]]==0,q[:,0],q[:,1])
        ia.extend(t.index[p]);ib.extend(t.index[n])
        if design=='paired':
            p,n=np.where((y[:,None]==1)&(y[None,:]==0))
            delta=np.abs(ref[p]-ref[n])
            for k,(lo,hi) in enumerate([(0,.01),(.01,.025),(.025,.05),(.05,.1),(.1,.2),(.2,.4),(.4,1.)]):
                s=(delta<=hi)&((delta>lo) if lo else (delta>=lo))
                many[f'{lo:g}–{hi:g}'].append(np.stack([t.index.to_numpy()[p[s]],t.index.to_numpy()[n[s]]]))
    result={}
    points=[]
    for key,(p,n) in [('adjacent',(np.array(ia),np.array(ib)))]+[(k,np.concatenate(v,axis=1)) for k,v in many.items()]:
        assert np.all(d.y.to_numpy()[p]==1) and np.all(d.y.to_numpy()[n]==0)
        vv=d[list(arms.values())].to_numpy(dtype='float64')
        mat=vv[p]-vv[n]
        hit=(mat>0)+.5*(mat==0)
        assert len(p)>0
        # All pair weights use the same linked-group multiplicities as the original analysis.
        z=bootstrap_pairs(w,p.copy(),n.copy(),np.ascontiguousarray(hit))
        np.testing.assert_allclose(z[0],hit.mean(0),atol=1e-12)
        result[key]=(len(p),dict(zip(arms,z.T)))
        if key=='adjacent':
            gap=np.abs(mat[:,0])
            points=pd.DataFrame(dict(context=d.context.iloc[0],endpoint=d.endpoint.iloc[0],design=design,
                fold=d.outer_fold.to_numpy()[p],active=d.parent_key.to_numpy()[p],inactive=d.parent_key.to_numpy()[n],
                gap=gap,**{'delta_'+k:mat[:,j] for j,k in enumerate(arms)}))
    return result,points
def screen(d,arms,design,w):
    blocks=list(d.groupby('outer_fold'))
    slots=quota(np.stack([w[:,t.index].sum(1) for _,t in blocks],axis=1))
    totals=np.zeros((len(w),len(arms)),int)
    audits=[]
    for k,(fold,t) in enumerate(blocks):
        y=t.y.to_numpy(dtype=np.int64)
        order=np.stack([np.lexsort((t['hash'].to_numpy(),-t[col].to_numpy())) for col in arms.values()])
        counts,_,used=simulate(np.ascontiguousarray(w[:,t.index]),y,order,slots[:,k].copy(),np.array([0.]))
        totals+=counts
        assert np.array_equal(used,slots[:,k])
        n=int(slots[0,k]); lock=n//2
        cand=order[0,lock:lock+n]
        fixed=order[0,:lock]
        audit=t[['context','endpoint','outer_fold','parent_key','y','selected']].copy()
        audit['design']=design
        audit['slots']=n
        audit['rank']=np.argsort(order[0])+1
        audit['candidate']=np.isin(np.arange(len(t)),cand)
        for j,(name,score) in enumerate(arms.items()):
            rank=np.argsort(order[j])
            chosen=cand[np.argsort(rank[cand])]
            take=np.isin(np.arange(len(t)),np.r_[fixed,chosen[:n-lock]])
            assert take.sum()==n and y[take].sum()==counts[0,j]
            cutoff=(t[score].to_numpy()[chosen[n-lock-1]]+t[score].to_numpy()[chosen[n-lock]])*.5
            audit[name]=t[score]
            audit['margin_'+name]=t[score]-cutoff
            audit['take_'+name]=take
            if name in ('structure','two','measured','broad'):
                key={'structure':'baseline','two':'predicted','broad':'broad_panel','measured':'measured'}[name]
                assert np.array_equal(take,t['take_'+key+('_all' if design=='all' else '')].to_numpy(bool))
            for r in [1,73,1011,4429,5000]:
                ns=slots[r,k]; nl=ns//2
                expanded=np.repeat(order[0],w[r,t.index][order[0]])
                sub=expanded[nl:nl+ns]
                picked=np.r_[expanded[:nl],sub[np.argsort(rank[sub],kind='stable')[:ns-nl]]]
                assert y[picked].sum()==counts[r,j] and len(picked)==ns
        audits.append(audit)
    return dict(zip(arms,100*totals.T/slots.sum(1))),pd.concat(audits,ignore_index=True)
def run():
    m=load()
    levels,wp=weights(m.split_group,20261218)
    _,ws=weights(m.split_group,20261221)
    rows=[];summ=[];praw=[];sraw=[]
    for design in ['paired','all']:
        pairagg=defaultdict(list);screenagg=[]; detail=[]
        arms=scores(m,design)
        def recordpair(c,e,key,values):
            for arm in arms:
                v=np.mean([w[arm] for _,w in values],axis=0)
                delta=v-np.mean([w['structure'] for _,w in values],axis=0)
                diff=v-np.mean([w['eight'] for _,w in values],axis=0)
                rows.append(dict(design=design,context=c,endpoint=e,rule=key,tasks=len(values),pairs=sum(n for n,_ in values),arm=arm,**ci(v,'fraction'),**ci(delta,'gain'),**ci(diff,'vs_eight')))
        def recordscreen(c,e,values,t):
            usr=t.take_structure.to_numpy(bool);y=t.y.eq(1).to_numpy()
            for arm in arms:
                v=np.mean([w[arm] for w in values],axis=0)
                delta=v-np.mean([w['structure'] for w in values],axis=0)
                diff=v-np.mean([w['eight'] for w in values],axis=0)
                pick=t['take_'+arm].to_numpy(bool)
                pos=t.loc[pick&y,'parent_key'].nunique()
                summ.append(dict(design=design,context=c,endpoint=e,tasks=len(values),arm=arm,tests=usr.sum(),initial=(usr&y).sum(),hits=(pick&y).sum(),gained=(pick&~usr&y).sum(),lost=(usr&~pick&y).sum(),net=((pick&y).sum()-(usr&y).sum()),unique_actives=pos,changed=(pick&~usr).sum(),**ci(v,'rate'),**ci(delta,'gain'),**ci(diff,'vs_eight')))
        for (c,e),t in m.groupby(['context','endpoint']):
            d=t.reset_index(drop=True)
            idx=levels.get_indexer(d.split_group)
            assert idx.min()>=0
            result,p=matched(d,arms,design,np.ascontiguousarray(wp[:,idx]))
            praw.append(p)
            for key,v in result.items():
                pairagg[key].append(v);recordpair(c,e,key,[v])
            z,t=screen(d,arms,design,np.ascontiguousarray(ws[:,idx]))
            detail.append(t);screenagg.append(z)
            recordscreen(c,e,[z],t)
            print(design,c,e,len(p),flush=True)
        for key,v in pairagg.items():recordpair('all','mean',key,v)
        detail=pd.concat(detail,ignore_index=True)
        sraw.append(detail);recordscreen('all','mean',screenagg,detail)
    p=pd.DataFrame(rows);s=pd.DataFrame(summ)
    a=p.query("context=='all' and rule=='adjacent'")
    b=s.query("context=='all'")
    print(a[['design','arm','pairs','fraction','vs_eight','vs_eight_lo','vs_eight_hi']].round(5).to_string(index=False))
    print(b[['design','arm','tests','hits','net','gained','lost','gain','gain_lo','gain_hi','unique_actives']].round(5).to_string(index=False))
    assert list(b.hits[[t in ('structure','two','measured','broad') for t in b.arm]])==[651,653,702,715,717,760,755]
    assert set(a.pairs)=={1215,1306}
    assert len(p.query("context=='all' and rule=='0–0.01' and pairs==13688"))==13
    for n,d in [('pairs',p),('screens',s),('adjacent',pd.concat(praw)),('decisions',pd.concat(sraw))]:
        d.to_csv(OUT/(n+'.tsv.gz'),index=False,sep='\t',compression={'method':'gzip','mtime':0})
if __name__=='__main__':run()
