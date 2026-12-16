"""Can shared plate groups explain the predictive value of the common response?
Rebuild all summary references, RNA fits and the final stack with the test plate group removed.
Structural training and vehicle normalization are unchanged.
"""
from metrics import *
from dose import lr
from summary_response import ranknorm
from scipy.stats import spearmanr
import sys,multiprocessing as mp
from threadpoolctl import threadpool_limits

def load_design(c,design):
    ix=data.strict(c)
    d=design[design.context==c]
    assert d.groupby('parent_key').group.nunique().max()==1
    plates=np.full(b.N,-1,int)
    plates[ix]=d.groupby('parent_key').group.first().loc[data.index[ix]]
    assert (plates[ix]>0).all() and len(set(plates[ix])) in [29,41]
    with np.load(data.root/f'study/cache_inputs/{c}.npz') as f:
        idx=data.index.get_indexer(f['ids'])
        x=f['delta']
        rr=b.ranked_delta(x)
    mag=np.concatenate([np.abs(x).mean(-1),x.mean(-1),np.sqrt((x*x).mean(-1)),(x>0).mean(-1)],axis=1).astype('f4')
    x=np.concatenate([rr,rr.mean(1)[:,None,:]],axis=1)
    loc=np.full(b.N,-1,int)
    loc[idx]=np.arange(len(idx))
    assert (loc[ix]>=0).all()
    return ix,plates,x,mag,ranknorm(x),loc

def fit_correlations(c,o,holdplate):
    ix,plate,x,mag,ranks,loc=bank[c]
    split=b.Split(c,None,o)
    eligible=ix[plate[ix]!=holdplate]
    res={}
    for n in [0,1,2]:
        for ex in itertools.combinations(range(1,5),n):
            train,test=split.parts(ex)
            a=np.intersect1d(eligible,train)
            te=np.intersect1d(ix,test)
            assert not np.intersect1d(b.groups[a],b.groups[te]).size
            assert holdplate not in plate[a]
            assert split.fold[a].min()>0
            if holdplate:te=te[plate[te]!=holdplate] if ex else te[plate[te]==holdplate]
            center=x[loc[a]].astype('f8').mean(0)
            v=np.einsum('ndg,dg->nd',ranks[loc[te]],ranknorm(center))
            if n==0 and len(te):
                assert abs(spearmanr(center[-1],x[loc[te[0]],-1]).statistic-v[0,-1])<1e-12
            dest=np.full((b.N,4),np.nan)
            dest[te]=v
            res[ex]=dest
    return res

arms=['QS','QS+M','QS+Magnitude','QS+Sim','QS+Sim+Magnitude','QS+Sim+Magnitude+M']
def fit(job):
    c,e,o=job
    s=b.Split(c,e,o)
    ix,plate,x,mag,ranks,loc=bank[c]
    train=np.intersect1d(s.tr,ix)
    test=np.intersect1d(s.test,ix)
    r.read_chemical(s)
    q=comb.Stacker(s,['chemical'])
    q.choose()
    chem=np.full((b.N,5),np.nan)
    chem[q.order]=np.column_stack([q.pred[k] for k in comb.qfams])
    records=[]
    for pg in [0,*np.unique(plate[test])]:
        sim=fit_correlations(c,o,pg)
        tr=train[plate[train]!=pg]
        te=test[plate[test]==pg] if pg else test
        assert len(tr)>0 and len(te)>0 and s.y[te].max()==-1
        assert not np.intersect1d(b.groups[tr],b.groups[te]).size
        if pg: assert not np.intersect1d(plate[tr],plate[te]).size
        preds={k:np.full(b.N,np.nan) for k in ['Magnitude','Sim','M']}
        for j in range(5):
            a=tr[s.fold[tr]!=j] if j else tr
            z=tr[s.fold[tr]==j] if j else te
            assert len(z)>0 and not np.intersect1d(b.groups[a],b.groups[z]).size
            exc=(j,) if j else ()
            ft=np.full((len(a),4),np.nan)
            for k in range(1,5):
                if k==j:continue
                take=s.fold[a]==k
                ft[take]=sim[tuple(sorted(exc+(k,)))][a[take]]
            preds['Sim'][z]=lr(ft,s.y[a],sim[exc][z])
            for name,mat in [('M',x[:,3]),('Magnitude',mag)]:
                preds[name][z]=lr(mat[loc[a]],s.y[a],mat[loc[z]])
        rec=pd.DataFrame(dict(parent_key=b.ids[te],context=c,endpoint=e,outer_fold=o,group=plate[te],
                              exclusion='held out' if pg else 'shared',train_n=len(tr),removed=len(train)-len(tr)))
        for arm in arms:
            X=np.column_stack([chem]+[preds[k] for k in arm.split('+')[1:]])
            rec[arm]=lr(X[tr],s.y[tr],X[te])
        records.append(rec)
    return pd.concat(records)

def evaluate(d):
    keys=['context','endpoint','parent_key','outer_fold','group']
    orig=read(data.stats/'plate_holdout_scores.tsv')
    shared=d[d.exclusion=='shared'].merge(orig[keys+['y','split_group','QS','QS+M_123_123']],on=keys,suffixes=['','_ref'],validate='one_to_one')
    hold=d[d.exclusion=='held out'].merge(orig[keys+['y','split_group','base','augmented']],on=keys,validate='one_to_one')
    assert len(hold)==len(shared)==len(orig)==10207
    checks=[]
    for df,col1,col2 in [(shared,'QS_ref','QS+M_123_123'),(hold,'base','augmented')]:
        check=np.abs(df[['QS','QS+M']].to_numpy()-df[[col1,col2]].to_numpy()).max()
        assert check<1.e-10,check
        checks.append(check)
    print('Maximum difference for structure and RNA reference scores:',checks)
    full=shared[keys+['y','split_group']+arms].merge(hold[keys+arms],on=keys,suffixes=['','_held'],validate='one_to_one').sort_values(keys)
    data.write('summary_plate_scores',full)
    frames={k:g for k,g in full.groupby(['context','endpoint'])}
    bs=Bootstrap(frames.values(),seed=198112)
    pairs=[(k,'QS') for k in arms[1:]]+[(arms[-1],arms[-2]),(arms[-2],arms[2]),(arms[-2],arms[1])]
    names=arms+[k+'_held' for k in arms]
    rows=[]
    for fw in [False,True]:
        res={k:stats(g,names,bs(g),fw) for k,g in frames.items()}
        keys=list(frames)+[(c,'mean') for c in ('all',*CELLS)]
        for c,e in keys:
            z=equal([v for (a,t),v in res.items() if c in ['all',a] and e in ['mean',t]])
            for i,metric in enumerate(['AUROC','AP'][:1 if fw else 2]):
                for arm,ref in pairs:
                    diff=z[arm][:,i]-z[ref][:,i]
                    hdiff=z[arm+'_held'][:,i]-z[ref+'_held'][:,i]
                    rows.append(dict(context=c,endpoint=e,metric=metric,scope='within fold' if fw else 'pooled',
                         arm=arm,reference=ref,**ci(diff,'shared'),**ci(hdiff,'held'),**ci(hdiff-diff,'difference')))
    data.write('summary_plate_effects',rows)
    print(pd.DataFrame(rows).query('context=="all" and metric=="AUROC" and scope=="pooled"')[['arm','reference','shared','held','held_lo','held_hi','difference','difference_lo','difference_hi']].round(5).to_string(index=False))

def run():
    global data,b,r,comb,bank
    opt=parse(__doc__)
    data=Data(opt)
    os.environ.update(MS=str(data.root/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
    sys.path.insert(0,str(data.root/'src'))
    import base as b, readout as r, combine as comb
    r.outpath=lambda s,k:data.out/'refit_dose'/k/(s.key+'.npz')
    comb.outpath=r.outpath
    design=read(data.stats/'culture_design.tsv')
    bank={c:load_design(c,design) for c in CELLS}
    jobs=list(itertools.product(CELLS,MAIN,range(1,6)))
    records=[]
    with mp.get_context('fork').Pool(opt.j) as pool:
        for v in pool.imap_unordered(fit,jobs):
            records.append(v)
            if len(records)%5==0:print('folds',len(records),'of',len(jobs),flush=True)
    evaluate(pd.concat(records))
if __name__=='__main__':
    with threadpool_limits(1):run()

