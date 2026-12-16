"""Pairwise ranking inside outer test folds. The pair sets are fixed before resampling."""
from metrics import *
import multiprocessing as mp

@njit(cache=True)
def bootstrap_pairs(w,a,b,val):
    z=np.zeros((len(w),val.shape[1]))
    for r in range(len(w)):
        u=0
        for k in range(len(a)):
            m=w[r,a[k]]*w[r,b[k]]
            u+=m
            for j in range(val.shape[1]):
                z[r,j]+=m*val[k,j]
        for j in range(val.shape[1]):
            z[r,j]=z[r,j]/u if u else np.nan
    return z

def make_pairs(t,ref,rule):
    i,j=[],[]
    for f,k in t.groupby('outer_fold'):
        x=k[ref].to_numpy()
        y=k.y.to_numpy()
        if rule.startswith('adjacent'):
            # Decide adjacency without using any outcome information.
            order=np.lexsort((k['hash'].to_numpy(),-x))
            offset=int(rule[-1])
            r=order[offset:]
            a,b=r[:2*(len(r)//2)].reshape(-1,2).T
            keep=y[a]!=y[b]
            p=np.where(y[a]==1,a,b)[keep]
            n=np.where(y[a]==1,b,a)[keep]
            assert len(set(p)|set(n))==2*len(p)
        else:
            mask=(y[:,None]==1)&(y[None,:]==0)
            if rule=='decile':
                bands=np.floor(10*(rankdata(x,method='average')-.5)/len(x)).astype(int)
                mask&=bands[:,None]==bands[None,:]
            if rule=='gap001':
                mask&=abs(x[:,None]-x[None,:])<=0.01
            p,n=np.where(mask)
        i.extend(k.index[p].tolist())
        j.extend(k.index[n].tolist())
    i,j=np.array(i,dtype=int),np.array(j,dtype=int)
    assert len(i)==len(j)>0 and (t.y.iloc[i]==1).all() and (t.y.iloc[j]==0).all()
    return i,j

def one(job):
    c,e,ref=job
    d=frames[c,e].reset_index(drop=True)
    w=bs(d)
    cols=[ref,'V','M',ref+'+V',ref+'+M']
    if step=='primary':
        cols+=['W',ref+'+W']
    val=d[cols].to_numpy()
    records={}
    logs=[]
    for rule in ('adjacent0','adjacent1','gap001','decile'):
        i,j=make_pairs(d,ref,rule)
        gap=np.abs(val[i,0]-val[j,0])
        mat=val[i]-val[j]
        hit=(mat>0)+0.5*(mat==0)
        z=bootstrap_pairs(w,i,j,hit)
        for k in (0,1,len(w)-1):
            a=w[k,i]*w[k,j]
            if a.sum():assert np.allclose(z[k],np.average(hit,weights=a,axis=0),atol=1e-13,rtol=0)
        records[rule]=(dict(zip(cols,z.T)),gap,len(np.unique(i)),len(np.unique(j)),np.sum(d.split_group.to_numpy()[i]==d.split_group.to_numpy()[j]))
        if rule.startswith('adjacent'):
            x=pd.DataFrame(dict(context=c,endpoint=e,reference=ref,rule=rule,fold=d.outer_fold.to_numpy()[i],
                            active=d.parent_key.to_numpy()[i],inactive=d.parent_key.to_numpy()[j],gap=gap))
            x[['delta_'+s for s in ('structure','V','M','structure_V','structure_M')]]=mat[:,:5]
            logs.append(x)
    return job,records,pd.concat(logs)

def describe(rows,key,vals):
    allgaps=np.concatenate([q[1] for q in vals])
    zz=equal([q[0] for q in vals])
    ref=key['reference']
    base=dict(**key,tasks=len(vals),pairs=len(allgaps),median_gap=np.median(allgaps),
              p90_gap=np.quantile(allgaps,.9),max_gap=allgaps.max(),
              active_occurrences=sum(z[2] for z in vals),inactive_occurrences=sum(z[3] for z in vals),
              same_group_pairs=sum(z[4] for z in vals))
    for lab,scores in zz.items():
        comp='V' if lab in ['M','W'] else ref+'+V' if lab in [ref+'+M',ref+'+W'] else ref
        rows.append(dict(**base,arm=lab,**ci(scores,'fraction'),**ci(scores-zz[ref],'vs_structure'),
                         comparator=comp,**ci(scores-zz[comp],'difference'),
                         higher=sum(v[0][lab][0]>v[0][comp][0] for v in vals)))
def run():
    global frames,bs,step
    cfg=parse(__doc__,['primary','broad','extended'])
    step=cfg.step
    data=Data(cfg)
    panels=EXTRA if step=='extended' else MAIN
    frames={k:data.scores(*k,source=step) for k in itertools.product(CELLS,panels)}
    bs=Bootstrap(frames.values(),seed=20261218)
    bootstrap_pairs(np.ones((1,2),dtype='i2'),np.array([0]),np.array([1]),np.ones((1,1)))
    with mp.get_context('fork').Pool(cfg.j) as pool:
        fits=pool.map(one,list(itertools.product(CELLS,panels,('Q','QS'))))
    rows,macro=[],[]
    for (c,e,ref),values,_ in fits:
        for method,z in values.items():
            describe(rows,dict(context=c,endpoint=e,reference=ref,rule=method),[z])
    for ref in ('Q','QS'):
        for method in fits[0][1]:
            if step=='extended':
                for group,selected in {'all':panels,'pilot':panels[:2],'no_pilot':panels[2:]}.items():
                    describe(macro,dict(reference=ref,group=group,rule=method),[vals[method] for (_,e,r),vals,_ in fits if r==ref and e in selected])
            else:
                describe(macro,dict(reference=ref,rule=method),[vals[method] for (_,_,r),vals,_ in fits if r==ref])
    v=pd.DataFrame(macro)
    if step=='primary':
        target=data.tab('within_structure_macro.tsv').query('bands==10')
        for r in v[v.rule.eq('decile')].itertuples():
            col=r.arm.replace(r.reference+'+','ref_').replace(r.reference,'reference').replace('W','Whole')
            row=target[(target.reference==r.reference)&(target.arm==col)].iloc[0]
            assert r.pairs==row.pairs
            assert np.allclose([r.fraction,r.fraction_lo,r.fraction_hi],[row.auroc,row.lo,row.hi],rtol=0,atol=1e-12)
    data.write('pairs_'+step,rows)
    data.write('pair_means_'+step,macro)
    data.write('adjacent_cases_'+step,pd.concat([d for _,_,d in fits],ignore_index=True))
    print(v.loc[~v.arm.str.contains("W"),['reference','rule','pairs','median_gap','p90_gap','arm','fraction','fraction_lo','fraction_hi','vs_structure','difference','difference_lo','difference_hi','higher']].round(4).to_string(index=False))
if __name__=='__main__':run()
