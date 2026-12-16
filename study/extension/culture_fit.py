"""Rotate independent plate sets. Restrict all RNA fits and calibrators to complete triplicates.
Structure-only scores retain the original nested training labels. Re-use no test RNA in training.
"""
from metrics import *
import multiprocessing as mp,sys
from dose import lr,make_pipeline,StandardScaler,LogisticRegression
from scipy.special import expit
ROT=['1','2','3']
PAIRS=[(t,u) for t in ROT for u in ROT]
HELD=[(''.join(k for k in ROT if k!=u),u) for u in ROT]
ALL=[('123','123')]
def name(t,u,g='M'):
    return 'QS+'+g+'_'+t+'_'+u
def prep(c):
    idx=data.strict(c)
    ids=data.index[idx]
    x={}
    with np.load(data.out/f'profiles/replicates/{c}.npz') as z:
        i=pd.Index(z['ids']).get_indexer(ids)
        assert min(i)>=0 and np.all(z['stock_n'][i]==1)
        dk=z['delta'][i]
    for m in ('PR','LDM','M'):
        with np.load(data.root/'matrix'/(exposure(c)+m+'.npz')) as z:
            i=pd.Index(z['index']).get_indexer(idx)
            assert min(i)>=0
            x[m]=z['x'][i]
    with np.load(data.root/f'study/cache_inputs/{c}.npz') as avg:
        i=pd.Index(avg['ids']).get_indexer(ids)
        assert min(i)>=0
        triplicate=avg['delta'][i]
    for tag in ROT+['12','13','23','123']:
        r=b.ranked_delta(dk[:,:,[int(z)-1 for z in tag]].mean(2) if len(tag)<3 else triplicate)
        x[tag,'M']=r.mean(1)
        x[tag,'High']=r[:,2]
        x[tag,'NoHigh']=r[:,:2].mean(1)
    assert np.array_equal(x['M'],x['123','M'])
    return idx,x

def one(job):
    c,e,o=job
    s=b.Split(c,e,o)
    valid,x=bank[c]
    tr=np.intersect1d(s.tr,valid)
    te=np.intersect1d(s.test,valid)
    y=s.y[tr]
    assert (s.y[te]==-1).all() and not np.intersect1d(b.groups[tr],b.groups[te]).size
    order=np.r_[tr,te]
    fold=s.fold[order]
    n=len(tr)
    pos=np.searchsorted(valid,order)
    assert np.array_equal(valid[pos],order)
    inner=[np.flatnonzero(fold==j) for j in range(1,5)]
    assert all(set(y[j])=={0,1} for j in inner)
    r.read_chemical(s)
    full=comb.Stacker(s,['chemical'])
    full.choose()
    j=pd.Index(full.order).get_indexer(order)
    assert j.min()>=0 and np.array_equal(full.source[j],fold)
    stru=np.column_stack([full.pred[k][j] for k in comb.qfams])
    def stack(srna=None,base=stru):
        mat=base if srna is None else np.column_stack([base,srna])
        return lr(mat[:n],y,mat[n:])
    result={'QS':stack(),'Q':stack(None,full.pred['Q'][j,None])}
    components={}
    # Predicted expression. Inner model choice repeated separately for each calibration block.
    excluded=r.exclusions
    preds={}
    auc={}
    for m in ('PR','LDM'):
        u=x[m][pos]
        ref={}
        for ex in excluded:
            tt=np.flatnonzero(np.isin(fold,ex if ex else [0]))
            rr=np.flatnonzero((fold>0)&(~np.isin(fold,ex)))
            pred=np.full(len(order),np.nan)
            pred[tt]=lr(u[rr],y[rr],u[tt])
            ref[tuple(ex)]=pred
        auc[m]=[]
        vals=np.zeros(len(order))
        for ex in excluded[:5]:
            zz=ref[ex]
            vals[np.isfinite(zz)]=zz[np.isfinite(zz)]
            auc[m].append(np.mean([roc_auc_score(y[v],ref[tuple(sorted(ex+(k,)))][v])
                                   for k,v in enumerate(inner,start=1) if k not in ex]))
        preds[m]=vals
    choose=np.argmax(np.stack([auc['PR'],auc['LDM']]),axis=0)
    vv=np.choose(choose[fold],[preds['PR'],preds['LDM']])
    result['QS+V']=stack(vv)
    result['Q+V']=stack(vv,full.pred['Q'][j,None])
    for t,u in PAIRS+HELD+ALL:
        for g in (['M'] if len(t)==1 else ['M','High','NoHigh']):
            # At no point does the test culture enter the two-plate readout or calibration.
            v=x[t,g][pos]
            held=x[u,g][pos]
            p=np.full(len(order),np.nan)
            for j0 in range(1,5):
                a=np.flatnonzero((fold>0)&(fold!=j0))
                z=np.flatnonzero(fold==j0)
                p[z]=lr(v[a],y[a],v[z])
            p[n:]=lr(v[:n],y,held[n:])
            assert np.isfinite(p).all()
            result[name(t,u,g)]=stack(p)
            if g=='M':
                mat=np.column_stack([stru,p])
                fit=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=3000))
                fit.fit(mat[:n],y)
                q=fit[0].transform(mat[n:])*fit[1].coef_[0]
                base=q[:,:-1].sum(1)+fit[1].intercept_[0]
                assert np.max(abs(expit(base+q[:,-1])-result[name(t,u,g)]))<1e-12
                components['base_'+t+'_'+u]=base
                components['rna_'+t+'_'+u]=q[:,-1]
            if g=='M' and (t,u) in HELD+ALL:
                result[name(t,u,g).replace('QS+','Q+')]=stack(p,full.pred['Q'][j,None])
    foldmeta=dict(context=c,endpoint=e,outer=o,test=len(te),rna_train=len(tr),structure_train=len(s.tr),
                  min_validation_positives=min(y[g].sum() for g in inner),**{f'choice_{j}':['PR','LDM'][k] for j,k in enumerate(choose)})
    return job,pd.DataFrame(result,index=te),foldmeta,pd.DataFrame(components,index=te)
def run():
    global data,b,r,comb,bank
    args=parse(__doc__)
    data=Data(args)
    os.environ.update(MS=str(data.root/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
    sys.path.insert(0,str(data.root/'src'))
    import base as b
    import readout as r
    import combine as comb
    r.outpath=lambda s,k:data.out/'refit_dose'/k/(s.key+'.npz')
    comb.outpath=r.outpath
    bank={c:prep(c) for c in CELLS}
    jobs=list(itertools.product(CELLS,MAIN,range(1,6)))
    rec,logs,parts=[],[],[]
    with mp.get_context('fork').Pool(args.j,maxtasksperchild=4) as p:
        for (c,e,o),scores,info,pieces in p.imap_unordered(one,jobs,chunksize=1):
            logs.append(info)
            df=data.panel.loc[scores.index,['parent_key','split_group','outer_fold',e]].copy()
            assert df.outer_fold.eq(o).all()
            df['y']=df.pop(e).astype(int)
            df['context']=c
            df['endpoint']=e
            rec.append(df.join(scores))
            parts.append(df.join(pieces))
            if len(rec)%10==0:print(len(rec),'of',len(jobs),'strict fits',flush=True)
    frame=pd.concat(rec).sort_values(['context','endpoint','parent_key'])
    assert (len(frame),frame.parent_key.nunique(),frame.split_group.nunique())==(10207,1745,1008)
    assert not frame.isna().any().any()
    data.write('culture_scores',frame)
    data.write('culture_components',pd.concat(parts).sort_values(['context','endpoint','parent_key']))
    data.write('culture_folds',pd.DataFrame(logs).sort_values(['context','endpoint','outer']))
    print('Strict test rows',len(frame),'unique',frame.parent_key.nunique())
if __name__=='__main__':run()
