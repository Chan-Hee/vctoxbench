"""Test sensitivity to task choice, label availability, evaluation rule and replicate availability."""
from metrics import *
import multiprocessing as mp

def cases():
    global tasks,meta
    if a.step=='primary':
        strict={c:data.strict(c) for c in CELLS}
        for c,e in itertools.product(CELLS,MAIN):
            d=data.scores(c,e)
            tasks[c,e]=d
            meta[c,e]=dict(primary=np.ones(len(d),bool),triplicate=d.index.isin(strict[c]),remove_largest=d.split_group.ne(data.big).values)
    if a.step=='extended':
        for c,e in itertools.product(CELLS,EXTRA):
            d=data.scores(c,e,'extended')
            tasks[c,e]=d
            meta[c,e]=dict(extended=np.ones(len(d),bool))
    if a.step=='broad':
        for c,e in itertools.product(CELLS,MAIN):
            d=data.scores(c,e,'broad')
            ref=data.scores(c,e)
            assert np.array_equal(d.index,ref.index)
            for col in ['Q','QS','Q+M','Q+V','QS+M','QS+V']:
                d['original_'+col]=ref[col].values
            tasks[c,e]=d
            meta[c,e]=dict(broad=np.ones(len(d),bool))

def models(stage):
    pairs=[(r+'+'+m,r) for r in ('Q','QS') for m in ('V','M')]
    pairs+=[(r+'+M',r+'+V') for r in ('Q','QS')]
    pairs+=[('QS','Q'),('M','V'),('M','QS'),('V','QS')]
    if stage=='primary':
        pairs+=[('QS+W','QS'),('QS+W','QS+M'),('Q+W','Q')]
    if stage=='broad':
        pairs+=[(r+'+'+m,r+'_all') for r in ('Q','QS') for m in ('V','M')]
        pairs+=[(r,'original_'+r) for r in ('Q','QS','QS+V','QS+M','Q+M','Q+V')]
        pairs+=[('QS','QS_all'),('Q','Q_all')]
    return pairs

def quantify(job):
    c,e=job
    ts={}
    for subset,keep in meta[job].items():
        d=tasks[job].loc[keep]
        w=weights(d)
        for fw in ([False,True] if subset not in ('triplicate','remove_largest') else [False]):
            z=stats(d,cols,w,fw)
            ts[subset,fw]=z
    return job,ts

def by_split():
    rows=[]
    for p in ['primary','r1','r2','r3','fp']:
        all_d=[]
        for c,e in itertools.product(CELLS,MAIN):
            d=data.scores(c,e,p)
            for k in range(6):
                sub=d if k==0 else d.loc[d.outer_fold.eq(k)]
                assert len(sub) and set(sub.y).issubset({0,1})
                for r in ('Q','QS'):
                    for arm in ('V','M'):
                        auroc=lambda col:roc_auc_score(sub.y,sub[col]) if sub.y.nunique()>1 else np.nan
                        u=auroc(r+'+'+arm)
                        v=auroc(r)
                        s=sub.y.sum()
                        rows.append(dict(split=p,context=c,endpoint=e,fold=k,reference=r,arm=arm,n=len(sub),positive=s,groups=sub.split_group.nunique(),
                                         pairs=s*(len(sub)-s),score=u,baseline=v,change=u-v))
    d=pd.DataFrame(rows)
    data.write('alternative_partitions',d)
    main=d.loc[d.fold.gt(0)].copy()
    main['U']=main.pairs*main.change
    ix=['split','reference','arm','context','endpoint']
    z=main.groupby(ix).agg(U=('U','sum'),pairs=('pairs','sum'),folds=('change','count'),unweighted=('change','mean')).reset_index()
    z['within']=z.U/z.pairs
    z=z.merge(d.loc[d.fold.eq(0),ix+['change']].rename(columns={'change':'pooled'}),on=ix,validate='1:1')
    data.write('fold_effects',z)

def label_impact(job,z):
    c,e=job
    idx=tasks[job].index
    m=data.panel[e].notna()
    rec=dict(context=c,endpoint=e,matched_n=len(idx),labelled_n=int(m.sum()),added_n=int(m.sum())-len(idx),
             matched_active=int(tasks[job].y.sum()),labelled_active=int(data.panel[e].sum()))
    for k in ('Q','QS'):
        for arm in ('M','V'):
            base=z['original_'+k+'+'+arm][:,0]-z['original_'+k][:,0]
            new=z[k+'+'+arm][:,0]-z[k][:,0]
            rec.update(ci(new-base,k+'_'+arm+'_effect_shift'))
    return rec

def run():
    global data,tasks,meta,weights,pairs,cols,a
    a=parse(__doc__,['primary','extended','broad'])
    data=Data(a)
    tasks,meta={},{}
    cases()
    weights=Bootstrap(tasks.values(),seed=20261218)
    pairs=models(a.step)
    cols=sorted(set(itertools.chain.from_iterable(pairs)))
    # Compile once. Validation also checks weighted ties.
    t=next(iter(tasks.values()))
    stats(t,['Q'],weights(t)[:2])
    with mp.get_context('fork').Pool(a.j) as pool:
        fits=dict(pool.map(quantify,tasks,chunksize=1))
    rows,macro,shifts=[],[],[]
    for key,dd in fits.items():
        c,e=key
        for (subset,fw),z in dd.items():
            sub=tasks[key].loc[meta[key][subset]]
            save_metrics(rows,z,pairs,dict(context=c,endpoint=e,subset=subset,**summ(sub)),fw)
            if subset=='broad' and not fw:shifts.append(label_impact(key,z))
    for subset,fw in next(iter(fits.values())):
        sets=dict(all=list(tasks))
        for c in CELLS:sets[c]=[k for k in tasks if k[0]==c]
        if subset=='extended':
            sets['no_pilot']=[k for k in tasks if k[1] not in ('p53','HSE')]
            sets['pilot']=[k for k in tasks if k[1] in ('p53','HSE')]
        else:
            sets['original_Tox21']=[k for k in tasks if k[1] in ('ARE','MMP','AhR','ERa')]
        for group,keys in sets.items():
            dd=[fits[k][subset,fw] for k in keys]
            zz=equal(dd)
            q=pd.concat([tasks[k].loc[meta[k][subset]] for k in keys])
            info=dict(subset=subset,group=group,tasks=len(keys),unique_parents=q.parent_key.nunique(),unique_groups=q.split_group.nunique(),
                      rows=len(q),positive_rows=int(q.y.sum()),draws=NBOOT)
            part=[]
            save_metrics(part,zz,pairs,info,fw)
            for rr in part:
                i=int(rr['metric']=='AP')
                points=np.array([t[rr['arm']][0,i]-t[rr['reference']][0,i] for t in dd])
                rr.update(higher=int((points>0).sum()),lowest=points.min(),highest=points.max(),median=np.median(points))
            macro+=part
            if subset=='broad' and not fw:
                shifts.append(label_impact_group(group,zz))
    t=pd.DataFrame(rows)
    s=pd.DataFrame(macro)
    data.write('metrics_'+a.step,t)
    data.write('means_'+a.step,s)
    if a.step=='primary':
        assert (len(tasks),len(weights.index))==(12,1068)
        v=data.tab('primary.tsv')
        x=t.query('metric=="AUROC" & scope=="pooled" & subset=="primary" & arm=="Q+V" & reference=="Q"').merge(v,on=['context','endpoint'],validate='1:1')
        assert len(x)==12 and (abs(x.change-x.delta_auroc_qv_minus_q)<1e-12).all()
        by_split()
    if shifts:data.write('label_change',shifts)
    print(s.loc[(s.group.isin(['all','no_pilot']))&(s.reference.isin(['Q','QS','QS_all']))&s.arm.isin(['QS+V','QS+M','Q+V','Q+M']) &
                (s.metric=='AUROC'),['subset','group','scope','arm','reference','higher','baseline','change','change_lo','change_hi']].round(5).to_string(index=False))
    print('checked',len(tasks),'tasks',len(weights.index),'scaffold groups',s.change_B.min(),'valid draws or more')

def label_impact_group(group,z):
    rec=dict(context=group,endpoint='mean')
    for k in ('Q','QS'):
        for arm in ('M','V'):
            base=z['original_'+k+'+'+arm][:,0]-z['original_'+k][:,0]
            new=z[k+'+'+arm][:,0]-z[k][:,0]
            rec.update(ci(new-base,k+'_'+arm+'_effect_shift'))
    return rec

if __name__=='__main__':run()
