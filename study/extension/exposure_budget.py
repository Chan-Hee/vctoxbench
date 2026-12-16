"""Post hoc budget sensitivity suggested by the single-dose AUROCs.

One unit is a compound at one nominal concentration, including its replicate wells.
This is a count of concentration conditions, not a price model. For k assay slots,
compare the original 3k conditions (k compounds at three levels) to k conditions
(k compounds at a single level) or 3k conditions (3k compounds at a single level).
The latter uses a wider candidate set. Use all three levels separately.
"""
from metrics import *
from yield_cost import quota
import multiprocessing as mp
names=['structure','three_near','two_near','low_near','mid_near','high_near','low_wider','mid_wider','high_wider','two_wider','three_wider']
cols=['QS','QS+M','QS+NoHigh','QS+Low','QS+Mid','QS+High','QS+Low','QS+Mid','QS+High','QS+NoHigh','QS+M']

@njit(cache=True)
def evaluate(weights,y,quotas,orders):
    h=np.zeros((len(weights),len(orders)),np.int64)
    eligible=np.empty(len(y),np.int64)
    observed=np.zeros((len(weights),2),np.int64)
    for i in range(len(weights)):
        k=quotas[i]
        for scheme in range(2):
            first=k//2 if scheme==0 else 0
            limit=first+k if scheme==0 else 3*k
            n=0
            ok=0
            for j in orders[0]:
                old=n
                n+=weights[i,j]
                ok+=max(0,min(n,first)-old)*y[j]
                eligible[j]=max(0,min(n,limit)-max(first,old))
            observed[i,scheme]=min(n,limit)-first
            for arm in range(0 if scheme==0 else 6,6 if scheme==0 else len(orders)):
                need=k-first
                got=ok
                for j in orders[arm]:
                    nused=min(need,eligible[j])
                    need-=nused
                    got+=nused*y[j]
                    if need==0:break
                assert need==0
                h[i,arm]=got
    return h,observed
def one(key):
    c,e=key
    d=tasks[key].reset_index(drop=True)
    w=bs(d)
    ix=[z.index.values for f,z in d.groupby('outer_fold')]
    slots=quota(np.stack([w[:,k].sum(1) for k in ix],axis=1))
    h=np.zeros((len(w),len(cols)),np.int64)
    seen=np.zeros((len(w),2),np.int64)
    for n,j in enumerate(ix):
        bl=d.iloc[j]
        y=bl.y.to_numpy(np.int64)
        order=np.stack([np.lexsort((bl['hash'].to_numpy(),-bl[name].to_numpy())) for name in cols])
        values,op=evaluate(np.ascontiguousarray(w[:,j]),y,slots[:,n].copy(),order)
        h+=values
        seen+=op
        for b in (0,1,1127,len(w)-1):
            expanded=np.repeat(np.arange(len(j)),w[b,j].astype(int))
            ranks=np.argsort(order,axis=1)
            initial=expanded[np.argsort(ranks[0,expanded],kind='stable')]
            k=slots[b,n]
            for arm in range(len(cols)):
                lock=k//2 if arm<6 else 0
                cand=initial[lock:lock+k if arm<6 else 3*k]
                keep=cand[np.argsort(ranks[arm,cand],kind='stable')][:k-lock]
                assert len(keep)==k-lock and y[np.r_[initial[:lock],keep]].sum()==values[b,arm]
    count=slots.sum(1)
    assert np.all(seen[:,0]==count)
    assert seen[0,1]==3*count[0]
    return key,h[0],int(count[0]),h/count[:,None]*100,seen
def describe(rows,c,e,sub):
    n=sum(i[2] for i in sub)
    h=sum(i[1] for i in sub)
    z=np.stack([i[3] for i in sub]).mean(0)
    clipped=np.any(np.stack([i[4][:,1]!=3*i[4][:,0] for i in sub]),axis=0)
    for j,label in enumerate(names):
        compounds=0 if j==0 else n if j<6 else 3*n
        wells=compounds*(3 if label.startswith('three') else 2 if label.startswith('two') else 1)
        ref=names.index(label.replace('_wider','_near'))
        full=10 if j>=6 else 1
        rows.append(dict(context=c,endpoint=e,tasks=len(sub),strategy=label,rank_by=cols[j],tests=n,compounds=compounds,
                         conditions=wells,hits=h[j],net=h[j]-h[0],truncated_bootstraps=int(clipped.sum()) if j>=6 else 0,
                         **ci(z[:,j],'rate'),**ci(z[:,j]-z[:,0],'gain'),**ci(z[:,j]-z[:,1],'vs_three_near'),
                         **ci(z[:,j]-z[:,ref],'vs_same_near'),**ci(z[:,j]-z[:,full],'vs_three_same_rule')))
def run():
    global bs,tasks
    cfg=parse(__doc__)
    data=Data(cfg)
    for suf in ('','_broad'):
        src=data.stats/('dose_scores'+suf+'_verified.tsv')
        if not src.exists():src=data.stats/('dose_scores'+suf+'.tsv')
        if suf and not src.exists():continue
        analyse(data,read(src),suf,cfg.j)

def analyse(data,d,suf,workers):
    global bs,tasks
    d['hash']=d.parent_key.map(hkey)
    tasks={key:sub for key,sub in d.groupby(['context','endpoint'])}
    bs=Bootstrap(tasks.values(),seed=20261221)
    evaluate(np.ones((1,5),np.int16),np.ones(5,np.int64),np.array([1]),np.tile(np.arange(5),(len(cols),1)))
    with mp.get_context('fork').Pool(workers) as pool:
        res=pool.map(one,list(tasks))
    rows=[]
    for a in res:describe(rows,*a[0],[a])
    for c in ['all',*CELLS]:
        describe(rows,c,'mean',[a for a in res if c in ['all',a[0][0]]])
    tab=pd.DataFrame(rows)
    check=tab.loc[(tab.context=='all')&(tab.strategy=='three_near')].iloc[0]
    if not suf:
        assert (check.hits,check.tests,check.net)==(702,1114,51)
        assert abs(check.gain-4.506217782110511)<1e-10
    else:
        y=read(data.stats/'yield_means_broad.tsv').query('reference=="QS" and arm=="M"').iloc[0]
        assert (check.hits,check.tests,check.net)==(y.final,1114,y.net)
        assert abs(check.gain-y.gain)<1e-10
    data.write('exposure_budget'+suf,tab)
    print(tab.loc[tab.context=='all',['strategy','tests','compounds','conditions','hits','net','gain','gain_lo','gain_hi','vs_three_near','vs_three_near_lo','vs_three_near_hi','truncated_bootstraps']].round(3).to_string(index=False))
if __name__=='__main__':run()
