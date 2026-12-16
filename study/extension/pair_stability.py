"""Check sensitivity of pair contrasts to group weights and pair definitions.
Pair sets and scores are fixed. Resampling never optimizes a gap or offset.
"""
from metrics import *
from neighbours import make_pairs
import multiprocessing as mp

@njit(cache=True)
def star(w,i,j,same,hit):
    z=np.full((len(w),hit.shape[1]),np.nan)
    for r in range(len(w)):
        count=0
        z[r]=0
        for k in range(len(i)):
            n=w[r,i[k]] if same[k] else w[r,i[k]]*w[r,j[k]]
            count+=n
            for t in range(hit.shape[1]):z[r,t]+=n*hit[k,t]
        for t in range(hit.shape[1]):z[r,t]=z[r,t]/count if count else np.nan
    return z

def by_task(key):
    d=frames[key].reset_index(drop=True)
    w=boot(d)
    m=d[['QS','QS+V','QS+M']].to_numpy()
    out={}
    for rule in ('adjacent0','adjacent1','gap001'):
        i,j=make_pairs(d,'QS',rule)
        same=d.split_group.to_numpy()[i]==d.split_group.to_numpy()[j]
        gap=abs(m[i,0]-m[j,0])
        ia=boot.index.get_indexer(d.split_group.iloc[i])
        ib=boot.index.get_indexer(d.split_group.iloc[j])
        assert np.array_equal(ia==ib,same)
        sets={'all':np.ones_like(same)}
        if rule=='adjacent0':sets['gap001']=gap<=.01
        if rule!='adjacent1':sets.update({'within':same,'between':~same})
        for subgroup,keep in sets.items():
            ij=np.flatnonzero(keep)
            diff=m[i[ij]]-m[j[ij]]
            hit=(diff>0)+.5*(diff==0)
            z=star(w,i[ij],j[ij],same[ij],hit)
            # Fixed-pair sensitivity, remove both occurrences if a group is omitted.
            n=len(boot.index)
            a=ia[ij]
            b=ib[ij]
            groups=np.r_[a,b[a!=b]]
            members=np.r_[ij,ij[a!=b]]
            occurrences=np.bincount(groups,minlength=n)
            contributions=np.column_stack([np.bincount(groups,weights=np.r_[col,col[a!=b]],minlength=n) for col in hit.T])
            denom=len(ij)-occurrences
            leave=np.divide(hit.sum(0)-contributions,denom[:,None],where=denom[:,None]>0,out=np.full((n,3),np.nan))
            for g in np.unique(groups)[:3]:
                sel=(a!=g)&(b!=g)
                if sel.any(): assert np.allclose(leave[g],hit[sel].mean(0))
            alt=star(w[:2],i[ij],j[ij],np.zeros(len(ij),bool),hit)
            assert np.allclose(z[0],alt[0],equal_nan=True)
            out[rule,subgroup]=(len(ij),len(np.unique(groups)),z,leave,int(sum(same[ij])))
    return key,out

def report(rows,c,e,parts):
    for rule,subgroup in parts[0]:
        cases=[p[rule,subgroup] for p in parts]
        n=sum(t[0] for t in cases)
        nz=sum(t[0]>0 for t in cases)
        z=np.mean([x[2] for x in cases],axis=0)
        loo=np.mean([x[3] for x in cases],axis=0)
        for a,b in [(1,0),(2,0),(2,1)]:
            diff=loo[:,a]-loo[:,b]
            ok=np.isfinite(diff)
            ranks=['QS','QS+V','QS+M']
            rows.append(dict(context=c,endpoint=e,tasks=len(cases),populated=nz,rule=rule,subset=subgroup,
                             pairs=n,same_group=sum(t[4] for t in cases),arm=ranks[a],reference=ranks[b],
                             **ci(z[:,a],'fraction'),**ci(z[:,b],'baseline'),**ci(z[:,a]-z[:,b],'contrast'),
                             min_after_exclusion=np.nanmin(diff) if ok.any() else np.nan,
                             max_after_exclusion=np.nanmax(diff) if ok.any() else np.nan,
                             excluding_largest=diff[boot.index.get_loc(data.big)] if data.big in boot.index else np.nan,
                             valid_exclusions=int(ok.sum())))
def repartition():
    rows=[]
    for split in ['primary','fp','r1','r2','r3']:
        for c,e in itertools.product(CELLS,MAIN):
            d=data.scores(c,e,split)
            for omit in [False,True]:
                if omit:
                    # Always omit the original giant component's parents, including under fp.
                    d=d.loc[data.panel.split_group.loc[d.index]!=data.big]
                d=d.reset_index(drop=True)
                for rule in ['adjacent0','adjacent1','gap001']:
                    i,j=make_pairs(d,'QS',rule)
                    row=dict(split=split,context=c,endpoint=e,omit_large=omit,rule=rule,pairs=len(i))
                    for col in ['QS','QS+V','QS+M']:
                        z=d[col].to_numpy()[i]-d[col].to_numpy()[j]
                        row[col]=np.mean((z>0)+.5*(z==0))
                    row['M_minus_V']=row['QS+M']-row['QS+V']
                    rows.append(row)
    x=pd.DataFrame(rows)
    data.write('pair_partitions',x)
    print(x.groupby(['rule','omit_large','split']).M_minus_V.mean().unstack().round(4))

def run():
    global frames,boot,data
    cfg=parse(__doc__,['primary','broad'])
    data=Data(cfg)
    frames={k:data.scores(*k,source=cfg.step) for k in itertools.product(CELLS,MAIN)}
    boot=Bootstrap(frames.values(),seed=20261218)
    star(np.ones((1,2),np.int16),np.array([0]),np.array([1]),np.array([False]),np.ones((1,3)))
    with mp.get_context('fork').Pool(cfg.j) as p:
        jobs=dict(p.map(by_task,frames))
    rows=[]
    for (c,e),job in jobs.items():report(rows,c,e,[job])
    report(rows,'all','mean',list(jobs.values()))
    x=pd.DataFrame(rows)
    t=x.query("context=='all' and arm=='QS+M' and reference=='QS+V'")
    old=read(data.stats/('pair_means_'+cfg.step+'.tsv')).query("reference=='QS' and arm=='QS+M'")
    z=t.query("subset=='all'").merge(old,on='rule',validate='1:1')
    assert len(z)==3 and np.max(abs(z.contrast-z.difference))<1.e-11
    print(t[['rule','subset','pairs','same_group','contrast','contrast_lo','contrast_hi','contrast_B','min_after_exclusion','max_after_exclusion','excluding_largest']].round(4).to_string(index=False))
    data.write('pair_robustness_'+cfg.step,x)
    if cfg.step=='primary':repartition()
if __name__=='__main__':run()
