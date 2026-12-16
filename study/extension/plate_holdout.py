"""Remove a test parent's entire plate group from RNA fitting and both final calibrators.
The original structural training labels and common vehicle transformation are unchanged.
"""
from metrics import *
from dose import lr
import multiprocessing as mp,sys

def run_job(job):
    c,e,o=job
    s=b.Split(c,e,o)
    use,plate,x=bank[c]
    train=np.intersect1d(s.tr,use)
    test=np.intersect1d(s.test,use)
    r.read_chemical(s)
    q=comb.Stacker(s,['chemical'])
    q.choose()
    chem=np.full((b.N,5),np.nan)
    chem[q.order]=np.column_stack([q.pred[k] for k in comb.qfams])
    records=[]
    for pg in np.unique(plate[test]):
        tr=train[plate[train]!=pg]
        te=test[plate[test]==pg]
        assert len(tr)>0 and len(te)>0 and s.y[te].max()==-1
        assert pg>0 and not np.intersect1d(b.groups[tr],b.groups[te]).size
        assert not np.intersect1d(plate[tr],plate[te]).size
        p=np.full(b.N,np.nan)
        for j in range(1,5):
            a=tr[s.fold[tr]!=j]
            z=tr[s.fold[tr]==j]
            assert not np.intersect1d(b.groups[a],b.groups[z]).size
            p[z]=lr(x[a],s.y[a],x[z])
        p[te]=lr(x[tr],s.y[tr],x[te])
        raw=np.column_stack((chem,p))
        pp=lr(chem[tr],s.y[tr],chem[te])
        pq=lr(raw[tr],s.y[tr],raw[te])
        rec=pd.DataFrame(dict(parent_key=b.ids[te],context=c,endpoint=e,outer_fold=o,
                              group=pg,train_n=len(tr),excluded_n=len(train)-len(tr),base=pp,augmented=pq))
        records.append(rec)
    return pd.concat(records)

def run():
    global data,b,r,comb,bank
    cfg=parse(__doc__)
    data=Data(cfg)
    os.environ.update(MS=str(data.root/'study'),PR=str(data.root/'upstream'),DD=str(data.root/'design'))
    sys.path.insert(0,str(data.root/'src'))
    import base as b
    import readout as r
    import combine as comb
    r.outpath=lambda s,k:data.out/'refit_dose'/k/(s.key+'.npz')
    comb.outpath=r.outpath
    design=read(data.stats/'culture_design.tsv')
    bank={}
    for c in CELLS:
        ix=data.strict(c)
        d=design[design.context==c]
        assert d.groupby('parent_key').group.nunique().max()==1
        plates=np.full(b.N,-1,int)
        plates[ix]=d.groupby('parent_key').group.first().loc[data.index[ix]]
        with np.load(data.root/f'matrix/{exposure(c)}M.npz') as z:
            x=b.put(z['index'],z['x'])
        bank[c]=ix,plates,x
    jobs=list(itertools.product(CELLS,MAIN,range(1,6)))
    records=[]
    with mp.get_context('fork').Pool(cfg.j,maxtasksperchild=4) as p:
        for v in p.imap_unordered(run_job,jobs):
            records.append(v)
            if len(records)%5==0:print('folds',len(records),'of',len(jobs),flush=True)
    keys=['context','endpoint','parent_key','outer_fold']
    d=pd.concat(records).sort_values(keys)
    old=read(data.stats/'culture_scores.tsv')
    d=d.merge(old[keys+['split_group','y','QS','QS+M_123_123']],on=keys,validate='one_to_one')
    assert len(d)==len(old)
    data.write('plate_holdout_scores',d)
    frames={k:g for k,g in d.groupby(['context','endpoint'])}
    bs=Bootstrap(frames.values(),seed=198112)
    out=[]
    for fw in [False,True]:
        rows={}
        for k,q in frames.items():
            z=stats(q,['QS','QS+M_123_123','base','augmented'],bs(q),fw)
            rows[k]=z
        selections=[(*key,[v]) for key,v in rows.items()]
        selections+=[(c,'mean',[v for (a,e),v in rows.items() if c in ['all',a]]) for c in ('all',*CELLS)]
        for c,e,sel in selections:
            z=equal(sel)
            for k,m in enumerate(['AUROC','AP'][:1 if fw else 2]):
                a=z['QS+M_123_123'][:,k]-z['QS'][:,k]
                b1=z['augmented'][:,k]-z['base'][:,k]
                out.append(dict(context=c,endpoint=e,metric=m,scope='within fold' if fw else 'pooled',tasks=len(sel),
                     **ci(z['base'][:,k],'baseline'),**ci(z['augmented'][:,k],'measured'),
                     **ci(a,'shared_gain'),**ci(b1,'excluded_gain'),**ci(b1-a,'difference')))
    z=pd.DataFrame(out)
    data.write('plate_holdout',z)
    print(z.query('context=="all"')[['scope','metric','baseline','measured','shared_gain','excluded_gain','excluded_gain_lo','excluded_gain_hi','difference','difference_lo','difference_hi']].round(5).to_string(index=False))

if __name__=='__main__':run()
