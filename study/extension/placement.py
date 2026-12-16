"""Extend the exact random comparator to two larger structural training designs."""
import sys, os
from metrics import Data, parse, read, Bootstrap, ci, hkey, np, pd
from yield_cost import quota

def simulate(task, orders, rng, draws=50000):
    """Draw candidates on each side. Rank the selected copies directly."""
    n=int(task.slots.iloc[0])
    chosen=n-n//2
    y=task.y.to_numpy(dtype=float)
    score=np.argsort(orders,axis=1)
    block=1000
    series=np.empty((draws,3))
    for i in range(0,draws,block):
        a,b=rng.random((2,block,n)).argsort(axis=2)
        candidates=np.column_stack((a[:,:chosen],b[:,:n-chosen]+n))
        leaders=y[a[:,chosen:]].sum(axis=1)
        for j in range(3):
            keep=score[j][candidates].argsort(axis=1)[:,:chosen]
            people=np.take_along_axis(candidates,keep,axis=1)
            series[i:i+block,j]=leaders+y[people].sum(axis=1)
    return series

def run():
    args=parse(__doc__)
    data=Data(args)
    for key,name in [('MS','study'),('PR','upstream'),('DD','design')]:
        os.environ[key]=str(data.root/name)
    sys.path.insert(0,str(data.root/'src'))
    from profile_allocation import probabilities,enumerate_small,evaluate
    enumerate_small()
    rng=np.random.default_rng(4307)
    old=data.tab('allocation_macro.tsv').set_index('arm')
    oldtask=data.tab('allocation_by_assay.tsv').set_index(['context','endpoint','arm'])
    designs=[('Paired','primary','QS'),('Expanded','broad','QS'),('Full','broad','QS_all')]
    arms=['V','M','W']
    rows=[]
    table=None
    def report(name,c,e,n,x,h,mc):
        for j,k in enumerate(arms):
            ref,near,rand=x[:,j].T
            row=dict(design=name,context=c,endpoint=e,arm=k,tests=n,tasks=12 if c=='all' else 1,
                     initial=int(h[0,j,0]),targeted=int(h[0,j,1]),random_hits=h[0,j,2])
            for label,z in [('ensemble',ref),('near',near),('random',rand),('near_gain',near-ref),
                            ('random_gain',rand-ref),('placement',near-rand)]:
                row.update(ci(z,label))
            if mc is not None:
                se=mc[:,j].std(ddof=1)/np.sqrt(len(mc))
                err=abs(mc[:,j].mean()-row['random_hits'])
                assert err<5*se+1.e-10
                row.update(mc_draws=len(mc),mc_hits=mc[:,j].mean(),mc_se=se,mc_error=err)
            if name=='Paired':
                arm='Whole' if k=='W' else k
                prev=old.loc[arm] if c=='all' else oldtask.loc[c,e,arm]
                for col in prev.index.intersection(row.keys()):
                    np.testing.assert_allclose(row[col],prev[col],atol=1e-10,rtol=0)
            rows.append(row)
    for name,source,base in designs:
        raw=read(data.stats/('decisions_'+source+'.tsv'))
        d=raw.loc[raw.reference==base].merge(data.panel[['parent_key','split_group']],validate='many_to_one')
        d['hash']=d.parent_key.map(hkey)
        assert len(d)==11097
        bs=Bootstrap([d],seed=20261221)
        jobs=[]
        for (c,e),s in d.groupby(['context','endpoint']):
            parts=[v.sort_values('rank') for _,v in s.groupby('outer_fold')]
            w=[bs(t) for t in parts]
            slots=quota(np.column_stack([v.sum(axis=1,dtype=np.int64) for v in w]))
            assert list(slots[0])==[t.slots.iloc[0] for t in parts]
            jobs.append((c,e,parts,w,slots))
        top=max(int(job[-1].max()) for job in jobs)
        if table is None:
            table=np.zeros((top+1,2,top+1,top+1))
            for n in range(1,top+1):table[n,:,:n+1,:n+1]=probabilities(n)
        assert len(table)==top+1
        total=[]
        scores=[]
        for c,e,parts,w,slots in jobs:
            sim=[]
            blocks=[]
            for i,t in enumerate(parts):
                order=np.stack([np.lexsort((t['hash'], -t['QS+'+arm])) for arm in arms])
                blocks.append(evaluate(w[i],slots[:,i],t.y.to_numpy(np.int64),order,table))
                sim.append(simulate(t,order,rng))
            hits=sum(blocks)
            rate=100*hits/slots.sum(axis=1)[:,None,None]
            report(name,c,e,int(slots[0].sum()),rate,hits,sum(sim))
            scores.append(rate)
            total.append(hits)
        report(name,'all','mean',1114,np.mean(scores,axis=0),sum(total),None)
        ref=read(data.stats/('yield_means_'+source+'.tsv'))
        ref=ref[(ref.reference==base)&(ref.context=='all')].set_index('arm')
        for row in rows[-3:]:
            rr=ref.loc[row['arm']]
            for key in ['initial','targeted','near_gain','near_gain_lo','near_gain_hi']:
                col=key.replace('near_','').replace('targeted','final')
                np.testing.assert_allclose(row[key],rr[col],atol=1e-10,rtol=0)
            print(name,row['arm'],*[round(row[k],5) for k in ['initial','random_hits','targeted','random_gain','placement','placement_lo','placement_hi']],flush=True)
    data.write('placement',rows)
    print(len(rows),'verified rows. Largest absolute simulation error',pd.DataFrame(rows).mc_error.max())
if __name__=='__main__':run()

