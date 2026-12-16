"""Hold parent and label eligibility fixed. Refit dosage and process controls.

For optional --counts supply the directory printed by 'run.py counts'. This enables
full re-creation of the broad-panel readouts and checks all marker responses.
"""
from metrics import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings,sys,multiprocessing as mp,json
warnings.simplefilter('error',ConvergenceWarning)

def collect(c):
    keys=['parent_key','cell','epa_sample_id','dose_level','dose_uM','exposure_h']
    v=data.root/'study'
    a=read(v/f'cache_rna/{c}/profiles.tsv')
    matched=read(v/f'cache_inputs/matched_{c}.tsv')
    frame=matched[keys].merge(a,how='left',on=keys,validate='one_to_one')
    assert frame.row_id.notna().all()
    g=frame.groupby(['parent_key','dose_level'])
    doses=g.dose_uM.agg(lambda x:np.log(x).mean()).unstack()
    covar=pd.concat([doses,g.size().unstack(),g.n_replicates.mean().unstack(),g.n_control_wells.mean().unstack(),
                     pd.crosstab(frame.parent_key,frame.pg_id,normalize='index')],axis=1).to_numpy(float)
    key=doses.index
    idx=data.index.get_indexer(key)
    assert (idx>=0).all() and np.array_equal(np.flatnonzero(data.eligible[c]==1),idx)
    with np.load(v/f'cache_inputs/{c}.npz') as z:
        assert np.array_equal(z['ids'],key)
        assert np.allclose(np.exp(doses),z['dose_uM'],rtol=0,atol=1e-9)
        R=b.ranked_delta(z['delta'])
    items={'M':R.mean(1),'Low':R[:,0],'Mid':R[:,1],'High':R[:,2],
           'NoHigh':R[:,:2].mean(1),'Design':covar}
    with np.load(data.root/'matrix'/(exposure(c)+'M.npz')) as z:
        assert np.array_equal(items['M'],z['x']) and np.array_equal(idx,z['index'])
    if a_counts:
        items['W']=broad(c,idx,g,frame)
    return {k:np.ascontiguousarray(x) for k,x in items.items()},idx

def broad(c,idx,g,frame):
    meta=read(data.root/'study/analysis/rna/common_genes.tsv')
    hx=read(data.root/'study/analysis/rna/landmark_map.tsv').query("both_observed")
    land=pd.Index(meta.hgnc_id).get_indexer(hx.hgnc_id)
    path=a_counts/'study/cache_rna'/c
    x=np.load(path/'common_delta.npy',mmap_mode='r')
    source=read(path/'profiles.tsv')
    assert (source.row_id==np.arange(len(source))).all()
    for k in ('parent_key','sample_ids','plate_ids','dose_level'):
        assert np.array_equal(source.iloc[frame.row_id][k],frame[k]),k
    z=np.stack([x[t.row_id.values].mean(axis=0,dtype='f8').astype('f4') for _,t in g]).reshape(len(idx),3,-1)
    assert z.shape==(len(idx),3,18917)
    with np.load(data.root/f'study/cache_inputs/{c}.npz') as r:
        diff=abs(z[:,:,land]-r['delta']).max()
        assert diff<1e-6,(c,diff)
    mt=read(data.root/'validation/marker_measurements.tsv.gz')
    mt=mt[mt.context.eq(c)].sort_values(['parent_key','level'])
    assert np.array_equal(mt.parent_key,np.repeat(data.index[idx],3))
    targets=list(mt.columns[4:-1])
    ix=pd.Index(meta.symbol).get_indexer(targets)
    assert ix.min()>=0 and len(ix)==21
    m=z[:,:,ix].reshape(-1,len(ix))
    err=np.max(abs(mt[targets].to_numpy(np.float32)-m))
    assert err<1e-6,(c,err)
    m0=np.mean(abs(z[:,:,~meta.symbol.isin(targets)]),axis=2,dtype='f8')
    err_mag=np.max(abs(m0.ravel()-mt.abs_other))
    assert err_mag<1e-10,(c,err_mag)
    print(c,z.shape,'landmark max_abs',float(diff),'21 markers max_abs',float(err),'other genes max_abs',float(err_mag),flush=True)
    wide=np.empty((len(idx),z.shape[-1]),np.float32)
    for sel in np.array_split(np.arange(len(idx)),30):
        wide[sel]=b.ranked_delta(z[sel]).mean(1)
    return wide

def lr(x,y,z):
    assert np.isfinite(x).all() and np.isfinite(z).all() and set(y)=={0,1}
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver='lbfgs',max_iter=3000))
    return model.fit(x,y).predict_proba(z)[:,1]

def fit_one(job):
    c,e,j=job
    s=b.Split(c,e,j)
    feat,idx=bank[c]
    oo=np.r_[s.tr,s.test]
    h=exposure(c)
    y=s.y[s.tr]
    n=len(y)
    assert (s.y[s.test]==-1).all()
    # Re-create the structurally nested and predicted-RNA covariates in a writable folder.
    r.read_chemical(s)
    r.read_features(s,'core')
    t=comb.Stacker(s,['chemical','core'])
    t.choose()
    raw={k:t.pred[k] for k in ['Q']+comb.qfams}
    raw['V']=t.pred[h+'V']
    if all_labels:
        # Base probabilities before calibration. Their calibration folds must
        # coincide with the RNA calibration folds, even for new training rows.
        a=b.Split('AllLabels',e,j)
        alt=comb.Stacker(a,['chemical'])
        alt.choose()
        ix=pd.Index(alt.order).get_indexer(oo)
        assert ix.min()>=0 and np.array_equal(alt.source[ix],t.source)
        assert np.all(a.y[s.tr]==y) and (a.y[s.test]==-1).all()
        for k in ['Q']+comb.qfams: raw[k]=alt.pred[k][ix]
    for k,x in feat.items():
        if k=='W' and not a_counts:continue
        p=np.full(len(s.y),np.nan)
        for hold in range(5):
            tr,te=s.parts([hold] if hold else [])
            it=np.searchsorted(idx,tr)
            iv=np.searchsorted(idx,te)
            assert np.array_equal(idx[it],tr) and np.array_equal(idx[iv],te)
            assert not set(s.test)&set(tr)
            assert not np.intersect1d(b.groups[tr],b.groups[te]).size
            p[te]=lr(x[it],s.y[tr],x[iv])
        raw[k]=p[oo]
    assert np.max(abs(raw['M']-t.pred[h+'M']))<1e-12
    result={}
    for base in ['Q','QS']:
        for suf in ['','Low','Mid','High','NoHigh','M','V','Design','Design+M','Design+V']+(['W'] if a_counts else []):
            cols=(comb.qfams if base=='QS' else ['Q'])+(suf.split('+') if suf else [])
            pp=np.column_stack([raw[k] for k in cols])
            arm=base+('+'+suf if suf else '')
            result[arm]=lr(pp[:n],y,pp[n:])
    for tag in ('Design','Low','Mid','High','NoHigh','M'):
        result[tag]=lr(raw[tag][:n,None],y,raw[tag][n:,None])
    errors={}
    ref=data.out/'scores' if all_labels else data.root/'scores/all'
    with np.load(ref/(s.key+'.npz')) as z:
        assert np.array_equal(z['index'],s.test)
        labels=z['columns'].tolist()
        for k,val in result.items():
            if 'Design' in k or 'NoHigh' in k:continue
            original=k.split('+')[0] if k in ['QS','Q'] else (k.split('+')[0]+'+' if '+' in k else '')+h+dict(Low='LowM',Mid='MidM',High='HighM',M='M',V='V',W='Whole')[k.split('+')[-1]]
            if original not in labels:
                assert (all_labels and k.split('+')[-1] in ['Low','Mid','High','W']) or k in ['QS+Low','QS+Mid','QS+High'],(s.key,original)
                continue
            err=np.max(abs(z['pred'][:,labels.index(original)]-val))
            errors[k]=err
            assert err<1e-10,(s.key,k,err)
    return pd.DataFrame(result,index=s.test),dict(context=c,endpoint=e,fold=j,test=len(s.test),**errors)

def summary_one(job):
    c,e=job
    d=merged[job]
    w=bs(d)
    opts=['QS','Q']
    pairs=[(k+'+'+v,k) for k in opts for v in ['Low','Mid','High','NoHigh','M','V','Design']]
    for base in opts:
        pairs+=[(base+'+High',base+'+M'),(base+'+M',base+'+NoHigh'),(base+'+Design+M',base+'+Design'),(base+'+Design+V',base+'+Design')]
        if base+'+W' in d:pairs+=[(base+'+W',base),(base+'+W',base+'+M')]
    pairs+=[(v,'QS') for v in ('Design','Low','Mid','High','NoHigh','M')]
    z=stats(d,sorted(set(itertools.chain.from_iterable(pairs))),w)
    return job,z,pairs

def run():
    global a_counts,data,b,r,comb,bank,merged,bs,all_labels
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--counts',type=Path)
    p.add_argument('--all-labels',action='store_true',help='Use the enlarged structure training set after fit.py bridge.')
    p.add_argument('-j',type=int,default=4)
    cfg=p.parse_args()
    data=Data(cfg)
    all_labels=cfg.all_labels
    loc=data.out/'refit_dose'
    loc.mkdir(exist_ok=True)
    os.environ.update(MS=str(data.root/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
    sys.path.insert(0,str(data.root/'src'))
    if all_labels:
        import fit
        fit.setup(data.root,data.out)
        b,r,comb=fit.b,fit.r,fit.comb
        r.W=data.root
    else:
        import base as b
        import readout as r
        import combine as comb
        assert b.W==data.root
    r.outpath=lambda split,branch:(data.out/'outofsample' if split.cohort=='AllLabels' else loc)/branch/(split.key+'.npz')
    comb.outpath=r.outpath
    a_counts=cfg.counts
    bank={c:collect(c) for c in CELLS}
    scores,checks=[],[]
    jobs=list(itertools.product(CELLS,MAIN,range(1,6)))
    with mp.get_context('fork').Pool(cfg.j,maxtasksperchild=5) as pool:
        for v,k in pool.imap_unordered(fit_one,jobs):
            v['context']=k['context']
            v['endpoint']=k['endpoint']
            scores.append(v)
            checks.append(k)
            if len(scores)%5==0:print('dose fits',len(scores),'of',len(jobs),flush=True)
    d=pd.concat(scores).sort_values(['context','endpoint'],kind='stable')
    d['parent_key']=data.panel.loc[d.index,'parent_key'].values
    d['split_group']=data.panel.loc[d.index,'split_group'].values
    d['outer_fold']=data.panel.loc[d.index,'outer_fold'].values
    d['y']=[int(data.panel.at[i,e]) for i,e in zip(d.index,d.endpoint)]
    d=d.sort_values(['context','endpoint','parent_key'])
    assert len(d)==11097
    suf=('_broad' if all_labels else '')+('_verified' if a_counts else '')
    data.write('dose_scores'+suf,d)
    data.write('dose_agreement'+suf,pd.DataFrame(checks).sort_values(['context','endpoint','fold']))
    merged={k:g for k,g in d.groupby(['context','endpoint'])}
    bs=Bootstrap(merged.values(),seed=20261218)
    stats(next(iter(merged.values())),['M'],bs(next(iter(merged.values())))[:2])
    with mp.get_context('fork').Pool(cfg.j) as pool:
        z=pool.map(summary_one,list(merged))
    rows=[]
    for k,vals,pairs in z:
        save_metrics(rows,vals,pairs,dict(context=k[0],endpoint=k[1],tasks=1,**summ(merged[k])))
    for c in ['all',*CELLS]:
        sel=[(k,v) for k,v,pairs in z if c in ['all',k[0]]]
        frame=pd.concat([merged[k] for k,_ in sel])
        save_metrics(rows,equal([v for _,v in sel]),pairs,dict(context=c,endpoint='mean',tasks=len(sel),**summ(frame)))
    t=pd.DataFrame(rows)
    data.write('doses'+suf,t)
    print(t.query("context=='all' and metric=='AUROC'")[['arm','reference','score','baseline','change','change_lo','change_hi']].round(4).to_string(index=False))
if __name__=='__main__':run()
