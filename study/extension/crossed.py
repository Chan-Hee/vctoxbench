"""Re-estimate the measured landmark contribution after excluding the query's plate groups.

The upstream structural fits, structural ranking, nominal all-label prediction and
vehicle references are unchanged. Exclusions apply to all stocks for a parent.
The shared-plate fit must first recover every reported measured logit.
"""
from metrics import Data, Bootstrap, MAIN, CELLS, read, exposure, parse, ci, hkey, stats
from components import estimate
from dose import lr
from neighbours import make_pairs, bootstrap_pairs
from yield_cost import simulate, quota
from scipy.special import expit
import fit, itertools, multiprocessing as mp
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

def mapping(c):
    k=read(data.root/f'study/cache_inputs/matched_{c}.tsv')
    z=read(data.root/f'study/cache_rna/{c}/profiles.tsv')
    ids=['parent_key','cell','epa_sample_id','dose_level','dose_uM','exposure_h']
    df=k[ids].merge(z[ids+['pg_id','plate_ids']],on=ids,validate='one_to_one')
    assert len(k)==len(df) and df.groupby(['parent_key','epa_sample_id']).size().eq(3).all()
    pl=df.set_index('pg_id').plate_ids.str.split(';').explode().reset_index()
    assert pl.groupby('plate_ids').pg_id.nunique().max()==1
    assert (df.pg_id.nunique(),pl.plate_ids.nunique())==((29,87) if c=='HepaRG' else (41,123))
    assert df.pg_id.min()>=1 and df.pg_id.max()<=62
    masks=df.groupby('parent_key').pg_id.apply(lambda x:sum(1<<(int(i)-1) for i in set(x)))
    with np.load(data.root/f'study/cache_inputs/{c}.npz') as bank:
        ids=bank['ids']; x=fit.b.ranked_delta(bank['delta']).mean(1)
    assert set(ids)==set(masks.index)
    ix=data.index.get_indexer(ids)
    with np.load(data.root/f'matrix/{exposure(c)}M.npz') as bank:
        assert np.array_equal(ix,bank['index']) and np.array_equal(x,bank['x'])
    bit=np.zeros(fit.b.N,np.int64)
    bit[ix]=masks.loc[ids].to_numpy(np.int64)
    loc=np.full(fit.b.N,-1,int)
    loc[ix]=np.arange(len(ix))
    return bit,loc,x

def setup_task(job):
    c,e,f=job
    b,r,comb=fit.b,fit.r,fit.comb
    s=b.Split(c,e,f)
    full=b.Split('AllLabels',e,f)
    full.cohort='screening'
    r.outpath=comb.outpath=lambda s,k:data.out/'outofsample'/k/(s.key+'.npz')
    r.W=data.root
    r.read_chemical(s)
    ref=comb.Stacker(s,['chemical'])
    alt=comb.Stacker(full,['chemical'])
    ref.choose()
    alt.choose()
    rr=pd.Index(alt.order).get_indexer(ref.order)
    assert np.array_equal(ref.order,np.r_[s.tr,s.test])
    assert rr.min()>=0 and np.array_equal(alt.source[rr],ref.source)
    assert (s.y[s.test]==-1).all() and np.array_equal(s.y[s.tr],full.y[s.tr])
    chem={}
    for design,model,positions in [('paired',ref,np.arange(len(rr))),('full',alt,rr)]:
        mat=np.full((b.N,5),np.nan)
        mat[ref.order]=np.stack([model.pred[k][positions] for k in comb.qfams],axis=1)
        chem[design]=mat
    return s,chem

def fit_query(job):
    c,e,f=job
    b=fit.b
    s,chem=setup_task(job)
    bit,loc,x=info[c]
    assert (bit[np.r_[s.tr,s.test]]>0).all() and loc[np.r_[s.tr,s.test]].min()>=0
    records=[]
    for mask in np.r_[0,np.unique(bit[s.test])]:
        tr=s.tr[(bit[s.tr]&mask)==0]
        te=s.test if not mask else s.test[bit[s.test]==mask]
        assert len(te) and set(s.y[tr])=={0,1} and not set(b.groups[tr])&set(b.groups[te])
        if mask:
            assert not ((np.bitwise_or.reduce(bit[tr]))&(np.bitwise_or.reduce(bit[te])))
        z=np.full(b.N,np.nan)
        for j in range(5):
            i=tr[s.fold[tr]!=j] if j else tr
            q=tr[s.fold[tr]==j] if j else te
            assert not set(b.groups[i])&set(b.groups[q]) and set(s.y[i])=={0,1}
            if len(q):
                z[q]=lr(x[loc[i]],s.y[i],x[loc[q]])
        row=np.r_[tr,te]
        assert np.isfinite(z[row]).all()
        for design,mat in chem.items():
            fixed,term=estimate(mat[row],z[row],s.y[tr],np.arange(len(tr),len(row)))
            records.append(pd.DataFrame(dict(design=design,context=c,endpoint=e,outer_fold=f,
                parent_key=b.ids[te],held=bool(mask),train_n=len(tr),excluded=len(s.tr)-len(tr),
                plate_groups=','.join(str(i+1) for i in range(62) if (int(mask)>>i)&1),
                group_n=int(mask).bit_count(),M_held_base=fixed,M_held_term=term,M_held=expit(fixed+term))))
    return pd.concat(records,ignore_index=True)

arms=['QS','V_joint','M_joint','M_held','M_held_fixed','M_held_zero']
keys=['design','context','endpoint','outer_fold','parent_key']
def reconcile(result):
    orig=read(data.stats/'component_scores.tsv')
    assert len(orig)==22194
    a=orig.merge(result[~result.held],on=keys,validate='one_to_one')
    assert len(a)==len(orig)
    for old,new in [('M_joint','M_held'),('M_structure_logit','M_held_base'),('M_logit','M_held_term')]:
        np.testing.assert_allclose(a[old],a[new],atol=1e-10,rtol=0)
    print('All three quantities in the shared-plate reproduction equal the reference.',flush=True)
    d=orig[keys+['reference_logit','QS','V_joint','M_joint']].merge(result[result.held].drop(columns=['held']),on=keys,validate='one_to_one')
    assert len(d)==len(orig)
    d['M_held_fixed']=expit(d.reference_logit+d.M_held_term)
    d['M_held_zero']=expit(d.M_held_base)
    t=read(data.stats/'nominal_scores.tsv')
    d=d.merge(t[keys[1:]+['split_group','y']],on=keys[1:],validate='many_to_one')
    assert len(d)==len(orig) and np.isfinite(d[arms].to_numpy()).all()
    assert d.groupby(keys[1:]).train_n.nunique().max()==1
    assert d.groupby(keys[1:]).excluded.nunique().max()==1
    data.write('crossed_scores',d)
    return d

def trial(key):
    d=frames[key].reset_index(drop=True)
    i,j=make_pairs(d,'QS','adjacent0')
    y=d.y.to_numpy(np.int64)
    val=d[arms].to_numpy()
    delta=val[i]-val[j]
    corr=bootstrap_pairs(bp(d),i,j,(delta>0)+.5*(delta==0))
    w=by(d)
    folds=[g.index.to_numpy() for f,g in d.groupby('outer_fold')]
    total=quota(np.stack([w[:,ix].sum(1) for ix in folds],axis=1))
    hits=np.zeros((len(w),len(arms)),dtype=np.int64)
    take=np.zeros((len(y),len(arms)),bool)
    for k,ix in enumerate(folds):
        order=np.stack([np.lexsort((d['hash'].to_numpy()[ix],-val[ix,l])) for l in range(len(arms))])
        num=total[:,k]
        tmp,_,_=simulate(np.ascontiguousarray(w[:,ix]),y[ix],order,num.copy(),np.zeros(1))
        hits+=tmp
        lock=num[0]//2
        candidates=set(order[0,lock:lock+num[0]])
        assert len(candidates)==num[0]
        for l,rank in enumerate(order):
            a=order[0,:lock]
            b=np.array([idx for idx in rank if idx in candidates][:num[0]-lock],int)
            selected=ix[np.r_[a,b]]
            assert len(set(selected))==num[0] and y[selected].sum()==tmp[0,l]
            take[selected,l]=True
    assert np.array_equal(take.T@y,hits[0])
    changes=(take.astype(int)*y[:,None]).T
    gained=np.maximum(0,changes[:,None,:]-changes[None,:,:]).sum(2)
    models=stats(d,arms,ba(d))
    values=np.concatenate((np.stack([models[x] for x in arms],axis=1),
        corr[:,:,None]*100,(100*hits/total.sum(1)[:,None])[:,:,None]),axis=2)
    return (key,len(d),len(i),total[0].sum(),hits[0],gained,values)

def average(rows,part,label,c,e):
    design=part[0][0][0]
    assert all(t[0][0]==design for t in part)
    n,pairs,tests=np.sum([t[1:4] for t in part],axis=0)
    hits=np.sum([t[4] for t in part],axis=0)
    gained=np.sum([t[5] for t in part],axis=0)
    m=np.mean([t[6] for t in part],axis=0)
    if len(part)==12:
        assert (n,pairs,tests)==(11097,1306 if design=='paired' else 1215,1114)
        assert hits[:3].tolist()==([651,653,702] if design=='paired' else [717,716,760])
    for metric,tag in enumerate(['AUROC','AP','Correct pairs (%)','Actives per 100 tests']):
        for i,j in [(1,0),(2,0),(3,0),(3,1),(3,2),(4,0),(5,0),(3,5)]:
            a,b=m[:,i,metric],m[:,j,metric]
            assert hits[i]-hits[j]==gained[i,j]-gained[j,i]
            rows.append(dict(design=design,subset=label,context=c,endpoint=e,tasks=len(part),n=n,pairs=pairs,
                tests=tests,metric=tag,arm=arms[i],reference=arms[j],hits=hits[i],base_hits=hits[j],entered=gained[i,j],
                displaced=gained[j,i],**ci(a,'score'),**ci(b,'baseline'),**ci(a-b,'change')))

def run():
    global data,info,frames,bp,by,ba
    args=parse(__doc__)
    data=Data(args)
    fit.setup(data.root,data.out)
    info={c:mapping(c) for c in CELLS}
    with mp.get_context('fork').Pool(args.j) as pool:
        fits=[]
        for k,record in enumerate(pool.imap(fit_query,fit.PAIRED),1):
            fits.append(record)
            if k%5==0: print('Finished',k,'of 60 outer fits',flush=True)
    d=reconcile(pd.concat(fits,ignore_index=True))
    d['hash']=d.parent_key.map(hkey)
    frames={k:g for k,g in d.groupby(['design','context','endpoint'])}
    assert len(frames)==24
    bp=Bootstrap(frames.values(),seed=20261218)
    by=Bootstrap(frames.values(),seed=20261221)
    ba=bp
    with mp.get_context('fork').Pool(args.j) as pool:
        res=pool.map(trial,frames)
    rows=[]
    for t in res:
        _,c,e=t[0]
        average(rows,[t],'Task',c,e)
    for design in ['paired','full']:
        part=[t for t in res if t[0][0]==design]
        average(rows,part,'All','all','mean')
        for stress,label in [(True,'ARE and MMP'),(False,'Other four')]:
            g=[t for t in part if (t[0][2] in ['ARE','MMP'])==stress]
            average(rows,g,label,'all','mean')
    out=pd.DataFrame(rows)
    data.write('crossed_effects',out)
    k=out[(out.subset=='All') & (out.reference=='QS') & (out.arm=='M_held')]
    print(k[['design','metric','baseline','score','change','change_lo','change_hi','hits','entered','displaced']].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
