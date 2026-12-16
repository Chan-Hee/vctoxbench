"""Fixed-capacity screening and tests of structural reweighting. Rebuild lists and quotas in every draw."""
import numpy as np,pandas as pd,sys
from rerank import load,weights,scores,ROOT,OUT,ci
from sampling import quota,simulate,bootstrap_pairs
from numba import njit
from collections import defaultdict
def allocate(sizes,percent):
    n=sizes.sum(1)
    k=(n*percent+99)//100
    scaled=sizes*k[:,None]
    per=scaled//n[:,None]
    rem=scaled%n[:,None]
    order=np.argsort(-rem,axis=1,kind='stable')
    delta=k-per.sum(1)
    for j in range(5):
        ok=delta>j
        per[ok,order[ok,j]]+=1
    assert np.array_equal(per.sum(1),k)
    if percent==10:assert np.array_equal(per,quota(sizes))
    return per
@njit(cache=True)
def unrestricted(w,y,order,slots):
    hits=np.zeros((len(w),len(order)),dtype=np.int32)
    for i in range(len(w)):
        for j in range(len(order)):
            left=slots[i]
            for t in order[j]:
                if left<=0:break
                use=min(left,w[i,t])
                hits[i,j]+=use*y[t]
                left-=use
            assert left==0
    return hits
def one(d,design,w,wp):
    arms=scores(d,design)
    extended={**arms,'recalibrated':'recalibrated'}
    for source in ['eight','M','PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']:
        for check in ['structural_only','frozen_structure']:
            extended[source+'_'+check]=source+'_'+check
    cols=list(extended.values())
    u=d[cols].to_numpy(float)
    assert np.isfinite(u).all()
    groups=list(d.groupby('outer_fold'))
    sizes=np.stack([w[:,g.index].sum(1) for k,g in groups],axis=1)
    orders=[]
    for k,g in groups:
        order=np.stack([np.lexsort((g['hash'].values,-g[key].values)) for key in cols])
        orders.append(order)
    a=[];b=[]
    for z,(fold,g) in enumerate(groups):
        r=orders[z][0];y=g.y.values
        pp=r[:len(r)//2*2].reshape(-1,2)
        pp=pp[y[pp[:,0]]!=y[pp[:,1]]]
        i=np.where(y[pp[:,0]]==1,pp[:,0],pp[:,1])
        j=np.where(y[pp[:,0]]==0,pp[:,0],pp[:,1])
        a.extend(g.index[i]);b.extend(g.index[j])
    diff=u[a]-u[b]
    rank=bootstrap_pairs(wp,np.array(a),np.array(b),np.ascontiguousarray((diff>0)+.5*(diff==0)))
    assert np.allclose(rank[0],((diff>0)+.5*(diff==0)).mean(0))
    out={}
    for pc in [2,5,10,15,20,25,30]:
        names=list(extended) if pc==10 else list(arms)
        slots=allocate(sizes,pc)
        n=slots.sum(1)
        count=np.zeros((len(w),len(names)),int)
        full=np.zeros_like(count)
        for z,(fo,g) in enumerate(groups):
            y=g.y.values.astype('i8')
            mult=np.ascontiguousarray(w[:,g.index])
            order=orders[z][:len(names)]
            limits=np.ascontiguousarray(slots[:,z])
            hits,_,used=simulate(mult,y,order,limits,np.zeros(1))
            assert np.array_equal(limits,used)
            pure=unrestricted(mult,y,order,limits)
            assert np.array_equal(hits[:,0],pure[:,0])
            count+=hits;full+=pure
            # Verify materialized lists, including multiplicities, at non-default fractions.
            for r in [0,937,3125]:
                k=limits[r];fixed=k//2
                order0=np.repeat(order[0],mult[r,order[0]])
                pool=order0[fixed:fixed+k]
                for j in [1,2,len(names)-1]:
                    test=pool[np.argsort(np.argsort(order[j])[pool],kind='stable')[:k-fixed]]
                    assert len(test)==k-fixed
                    assert y[order0[:fixed]].sum()+y[test].sum()==hits[r,j]
                    assert y[np.repeat(order[j],mult[r,order[j]])[:k]].sum()==pure[r,j]
        for typ,vals in [('cutoff',count),('entire_list',full)]:
            out[(typ,pc)]=(names,n[0],vals[0],100*vals/n[:,None])
    return out,(list(extended),len(a),rank)
def run():
    data=load()
    terms=pd.read_table(ROOT/'input/terms.tsv.gz',float_precision='round_trip')
    levels,w=weights(data.split_group,20261221);_,wp=weights(data.split_group,20261218)
    sr=[];pr=[]
    def report(design,c,e,dd,pa):
        for key in dd[0]:
            typ,pc=key
            values=[d[key] for d in dd]
            names=values[0][0]
            base=names.index('structure');sel=names.index('eight')
            n=sum(x[1] for x in values)
            counts=np.sum([x[2] for x in values],axis=0)
            rates=np.mean([x[3] for x in values],axis=0)
            for j,arm in enumerate(names):
                sr.append(dict(design=design,context=c,endpoint=e,policy=typ,percent=pc,arm=arm,tests=n,hits=counts[j],net=counts[j]-counts[base],
                  **ci(rates[:,j],'rate'),**ci(rates[:,j]-rates[:,base],'gain'),**ci(rates[:,j]-rates[:,sel],'vs_eight')))
        names=pa[0][0];n=sum(x[1] for x in pa)
        rate=np.mean([x[2] for x in pa],axis=0)
        for j,arm in enumerate(names):
            pr.append(dict(design=design,context=c,endpoint=e,arm=arm,pairs=n,**ci(rate[:,j],'correct'),
                **ci(rate[:,j]-rate[:,0],'gain'),**ci(rate[:,j]-rate[:,names.index('eight')],'vs_eight')))
    for design,f in terms.groupby('design'):
        k=['context','endpoint','outer_fold','parent_key','idx','selected']
        m=data.merge(f,on=k,validate='one_to_one')
        assert len(m)==len(data)
        dd=[];pa=[]
        for (c,e),t in m.groupby(['context','endpoint']):
            d=t.reset_index(drop=True)
            p=levels.get_indexer(d.split_group)
            assert p.min()>=0
            v,a=one(d,design,np.ascontiguousarray(w[:,p]),np.ascontiguousarray(wp[:,p]))
            dd.append(v);pa.append(a)
            report(design,c,e,[v],[a])
            print(design,c,e,flush=True)
        report(design,'all','mean',dd,pa)
    x=pd.DataFrame(sr);y=pd.DataFrame(pr)
    s=pd.read_table(OUT/'screens.tsv.gz',float_precision='round_trip')
    k=['design','context','endpoint','arm']
    z=x.query("percent==10 and policy=='cutoff'").merge(s,on=k,validate='one_to_one',suffixes=('','_prev'))
    assert len(z)==len(s) and (z.hits==z.hits_prev).all()
    np.testing.assert_allclose(z.gain_lo,z.gain_lo_prev,atol=1.e-9)
    a=pd.read_table(OUT/'pairs.tsv.gz',float_precision='round_trip').query("rule=='adjacent'")
    zz=y.merge(a,on=k,validate='one_to_one',suffixes=('','_prev'))
    assert len(zz)==len(a)
    np.testing.assert_allclose(zz.correct,zz.fraction,atol=1e-12)
    x.to_csv(OUT/'budget.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    y.to_csv(OUT/'component_ranking.tsv',sep='\t',index=False)
    print(x.query("context=='all' and design=='all' and policy=='cutoff' and arm in ['structure','measured','eight','eight_frozen_structure','eight_structural_only','recalibrated','M_frozen_structure','M_structural_only']")[['percent','arm','tests','hits','net','gain','gain_lo','gain_hi']].round(3).to_string(index=False))
if __name__=='__main__':run()
