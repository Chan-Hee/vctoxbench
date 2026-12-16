"""Which information survives adjustment for global response summaries?

Independent reconstruction from profile arrays, including doubly cross-fitted mean correlations.
The output is descriptive. A profile's similarity to a mean response uses gene identity.
"""
from metrics import *
from dose import lr
from neighbours import make_pairs,bootstrap_pairs
from yield_cost import quota,simulate
from functools import lru_cache
from scipy.stats import spearmanr
import sys,multiprocessing as mp
from threadpoolctl import threadpool_limits

@lru_cache(None)
def features(c,model='M'):
    with np.load(data.root/f'study/cache_inputs/{c}.npz') as f:
        idx=data.index.get_indexer(f['ids'])
        if model=='M':x=f['delta']
        else:
            generated_idx,x=r.gen('matched',c,model)
            assert np.array_equal(idx,generated_idx)
        rmat=b.ranked_delta(x)
        if 'signed_rank' in f and model=='M':assert np.array_equal(f['signed_rank'],rmat)
        assert np.array_equal(idx,b.Split(c,None,1).sel)
    mag=np.concatenate([np.mean(abs(x),-1),x.mean(-1),np.sqrt((x*x).mean(-1)),(x>0).mean(-1)],axis=1).astype('f4')
    return idx,rmat,dict(Magnitude=mag,M=rmat.mean(1),ConcatM=rmat.reshape(len(rmat),-1))

def ranknorm(z):
    x=rankdata(z,axis=-1,method='average').astype('f8')
    x-=x.mean(axis=-1,keepdims=True)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

@lru_cache(None)
def reference(c,fold,ex,model='M'):
    s=b.Split(c,None,fold)
    i,r,_=features(c,model)
    train,test=s.parts(ex)
    assert not np.intersect1d(s.test,train).size
    assert not np.intersect1d(b.groups[test],b.groups[train]).size
    means=[]
    u=r[np.searchsorted(i,train)]
    v=r[np.searchsorted(i,test)]
    for k in [0,1,2,-1]:
        m=(u[:,k] if k>=0 else u.mean(1)).astype('f8').mean(0)
        y=(v[:,k] if k>=0 else v.mean(1))
        v1=ranknorm(y)@ranknorm(m[None,:])[0]
        # Independent implementation check before any labels enter the fit.
        for j in [0,-1]:assert abs(v1[j]-spearmanr(y[j],m).statistic)<1e-12
        means.append(v1)
    return test,np.stack(means,axis=1)

def readref(s,ex,idx,model='M'):
    i,t=reference(s.cohort,s.i,tuple(sorted(ex)),model)
    j=np.searchsorted(i,idx)
    assert np.array_equal(i[j],idx)
    return t[j]

arms=['QS','QS+V','QS+M','QS+Magnitude','QS+Sim','QS+Sim+Magnitude','QS+Magnitude+M','QS+Sim+Magnitude+M',
      'QS+ConcatM','QS+Sim+Magnitude+ConcatM']
pairs=[(k,'QS') for k in arms[1:]]+[
    ('QS+M','QS+V'),('QS+M','QS+Magnitude'),('QS+Magnitude+M','QS+Magnitude'),
    ('QS+Sim+Magnitude','QS+Magnitude'),('QS+Sim+Magnitude','QS+M'),
    ('QS+Sim+Magnitude+M','QS+Sim+Magnitude'),('QS+Sim+Magnitude+ConcatM','QS+Sim+Magnitude'),
    ('QS+ConcatM','QS+M'),('QS+Sim+Magnitude+ConcatM','QS+Sim+Magnitude+M')]

def fit(job):
    c,e,j=job
    s=b.Split(c,e,j)
    h=exposure(c)
    r.read_chemical(s)
    t=comb.Stacker(s,['chemical'])
    t.choose()
    raw={k:t.pred[k] for k in ['Q']+comb.qfams}
    idx,_,feats=features(c)
    design={k:np.full(b.N,np.nan) for k in [*feats,'Sim']}
    for g in range(5):
        ex=(g,) if g else ()
        a,o=s.parts(ex)
        assert np.all(s.y[s.test]==-1)
        xa=np.searchsorted(idx,a)
        xo=np.searchsorted(idx,o)
        assert np.array_equal(idx[xa],a) and np.array_equal(idx[xo],o)
        for key,x in feats.items():
            design[key][o]=lr(x[xa],s.y[a],x[xo])
        # Keep the held block and each query's own block out of its mean.
        sim=np.empty((len(a),4))
        for block in s.blocks:
            if block in ex:continue
            rows=s.blocks[block]
            sim[np.searchsorted(a,rows)]=readref(s,ex+(block,),rows)
        design['Sim'][o]=lr(sim,s.y[a],readref(s,ex,o))
    for name,y in design.items(): raw[name]=y[t.order]
    out={}
    check={}
    with np.load(data.root/'scores/all'/(s.key+'.npz')) as z:
        assert np.array_equal(z['index'],s.test)
        archive=dict(zip(z['columns'].tolist(),z['pred'].T))
    n=len(s.tr)
    for base in ['Q','QS']:
        for suffix in ['',*['+'+k for k in ['Magnitude','M','Sim','ConcatM','Sim+Magnitude','Magnitude+M','Sim+Magnitude+M','Sim+Magnitude+ConcatM']]]:
            others=suffix.split('+')[1:]
            names=(comb.qfams if base=='QS' else [base])+others
            x=np.stack([raw[k] for k in names],1)
            val=lr(x[:n],s.y[s.tr],x[n:])
            name=base+suffix
            old=base+''.join('+'+h+k for k in others)
            if old in archive:
                error=abs(archive[old]-val).max()
                assert error<1e-10,(s.key,name,error)
                check[name]=error
            else: assert base=='QS' and suffix not in ['', '+Magnitude','+M','+Magnitude+M'],name
            out[name]=val
    out['QS+V']=archive['QS+'+h+'V']
    # Store test-only data.
    return job,pd.DataFrame(out,index=s.test),dict(context=c,endpoint=e,outer=j,tests=len(s.test),**check)

def evaluate(job):
    d=full[job].reset_index(drop=True)
    # Reuse each estimand's joint draws throughout the supplement.
    z=stats(d,arms,bs[0](d))
    x,y=make_pairs(d,'QS','adjacent0')
    mat=d[arms].to_numpy()
    diff=mat[x]-mat[y]
    hit=(diff>0)+.5*(diff==0)
    acc=bootstrap_pairs(bs[0](d),x,y,hit)
    w=bs[1](d)
    ix=[t.index.values for j,t in d.groupby('outer_fold')]
    slots=quota(np.stack([w[:,i].sum(1) for i in ix],1))
    hits=np.zeros((len(w),len(arms)),np.int64)
    for j,index in enumerate(ix):
        t=d.loc[index]
        orders=np.stack([np.lexsort((t['hash'].to_numpy(),-t[col].values)) for col in arms])
        a,_,p=simulate(np.ascontiguousarray(w[:,index]),t.y.to_numpy(np.int64),orders,slots[:,j].copy(),np.array([0.]))
        hits+=a
    finds=100*hits/slots.sum(1)[:,None]
    return job,dict(zip(arms,[np.column_stack([z[arm],acc[:,i]*100,finds[:,i]]) for i,arm in enumerate(arms)])),len(x),hits[0],int(slots[0].sum())

def run():
    global data,b,r,comb,full,bs
    opt=parse(__doc__)
    data=Data(opt)
    os.environ.update(MS=str(data.root/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
    sys.path.insert(0,str(data.root/'src'))
    import base as b, readout as r, combine as comb
    assert b.W==data.root
    r.outpath=lambda split,branch:data.out/'refit_dose'/branch/(split.key+'.npz')
    comb.outpath=r.outpath
    jobs=list(itertools.product(CELLS,MAIN,range(1,6)))
    for c in CELLS:
        features(c)
        for k in range(1,6):
            for size in [0,1,2]:
                for ex in itertools.combinations(range(1,5),size):
                    reference(c,k,ex)
    print('Confirmed fold exclusion for 110 mean profiles at 4 levels',flush=True)
    with mp.get_context('fork').Pool(opt.j) as pool:
        results=pool.map(fit,jobs)
    data.write('summary_checks',[r0[2] for r0 in results])
    full={}
    for c,e in itertools.product(CELLS,MAIN):
        scores=pd.concat([v for (g,h,k),v,_ in results if (g,h)==(c,e)]).sort_index()
        main=data.scores(c,e)
        assert np.max(abs(scores[['Q','QS','QS+M','QS+V']].to_numpy()-main[['Q','QS','QS+M','QS+V']].to_numpy()))<1e-12
        u=main[['parent_key','split_group','outer_fold','y','hash']].join(scores)
        u['context']=c
        u['endpoint']=e
        full[c,e]=u
    data.write('summary_scores',pd.concat(full.values()).drop(columns=['hash']))
    bs=tuple(Bootstrap(full.values(),seed=s) for s in (20261218,20261221))
    with mp.get_context('fork').Pool(opt.j) as pool:
        out=pool.map(evaluate,full.keys())
    rows=[]
    for context,endpoint in list(full)+[('all','mean'),*[(c,'mean') for c in CELLS]]:
        sel=[l for l in out if context in ['all',l[0][0]] and endpoint in [l[0][1],'mean']]
        z=equal([t[1] for t in sel])
        d=pd.concat([full[t[0]] for t in sel])
        npair=sum(t[2] for t in sel)
        tests=sum(t[4] for t in sel)
        hits=dict(zip(arms,np.sum([t[3] for t in sel],axis=0)))
        if context=='all':
            assert (npair,tests,hits['QS'],hits['QS+V'],hits['QS+M'])==(1306,1114,651,653,702)
        for i,metric in enumerate(['AUROC','AP','Adjacent %','Per 100 tests']):
            for a,ref in pairs:
                rows.append(dict(context=context,endpoint=endpoint,tasks=len(sel),metric=metric,arm=a,reference=ref,**summ(d),
                                 pairs=npair,slots=tests,hits=hits[a],ref_hits=hits[ref],**ci(z[a][:,i],'score'),**ci(z[ref][:,i],'baseline'),
                                 **ci(z[a][:,i]-z[ref][:,i],'change')))
    data.write('summary_effects',rows)
    print(pd.DataFrame(rows).query('metric=="AUROC" and context=="all"')[['arm','reference','change','change_lo','change_hi']].round(5).to_string(index=False),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run()

