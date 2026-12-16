"""Separate the effects of widening the candidate pool and protecting the leaders."""
from metrics import *
from yield_cost import quota
import multiprocessing as mp
FEATURES=['structure','three','high']
POLICIES=['near protected','near open','wide protected','wide open']

@njit(cache=True)
def assign(w,y,quotas,order):
    n=len(w)
    hits=np.zeros((n,3,4),np.int64)
    exposed=np.zeros((n,4),np.int64)
    avail=np.zeros((4,len(y)),np.int64)
    for r in range(n):
        k=quotas[r]
        half=k//2
        start=0
        for j in order[0]:
            end=start+w[r,j]
            for p in range(4):
                first=half if not p%2 else 0
                last=3*k if p>=2 else k+half
                count=max(0,min(end,first)-start)
                for a in range(3):
                    hits[r,a,p]+=count*y[j]
                avail[p,j]=max(0,min(end,last)-max(start,first))
                exposed[r,p]+=avail[p,j]
            start=end
        assert start>=3*k
        for a in range(3):
            for p in range(4):
                need=k-half if not p%2 else k
                for j in order[a]:
                    add=min(need,avail[p,j])
                    hits[r,a,p]+=add*y[j]
                    need-=add
                    if need==0:break
                assert need==0
    return hits,exposed

def one(key):
    d=frames[key].reset_index(drop=True)
    w=bs(d)
    ix=[s.index.values for f,s in d.groupby('outer_fold')]
    quotas=quota(np.stack([w[:,i].sum(1) for i in ix],axis=1))
    h=np.zeros((len(w),3,4),np.int64)
    ne=np.zeros((len(w),4),np.int64)
    for n,i in enumerate(ix):
        s=d.iloc[i]
        y=s.y.to_numpy(np.int64)
        ids=s['hash'].to_numpy()
        order=np.stack([np.lexsort((ids,-s[a].to_numpy())) for a in ['QS','QS+M','QS+High']])
        z,x=assign(np.ascontiguousarray(w[:,i]),y,quotas[:,n].copy(),order)
        h+=z
        ne+=x
        for j in (0,1,907,len(w)-1):
            k=quotas[j,n]
            base=np.repeat(order[0],w[j,i[order[0]]])
            for p in range(4):
                first=0 if p%2 else k//2
                last=k+k//2 if p<2 else 3*k
                choices=base[first:last]
                assert len(choices)==x[j,p]
                for a in range(3):
                    rank=np.argsort(order[a])
                    keep=choices[np.argsort(rank[choices],kind='stable')[:k-first]]
                    assert y[np.r_[base[:first],keep]].sum()==z[j,a,p]
    assert np.all(h[:,0,:]==h[:,0,:1])
    total=quotas.sum(1)
    return key,h[0],ne[0],int(total[0]),100*h/total[:,None,None]

def describe(rows,context,endpoint,parts):
    hits=sum(t[1] for t in parts)
    ne=sum(t[2] for t in parts)
    n=sum(t[3] for t in parts)
    r=np.mean([t[4] for t in parts],axis=0)
    for a in (1,2):
        for p,policy in enumerate(POLICIES):
            rows.append(dict(context=context,endpoint=endpoint,tasks=len(parts),levels=FEATURES[a],policy=policy,
                tests=n,profiled=ne[p],conditions=ne[p]*(3 if a==1 else 1),initial=hits[0,0],hits=hits[a,p],
                **ci(r[:,a,p]-r[:,0,0],'gain'),
                **ci(r[:,a,p]-r[:,1,0],'vs_three_near'),
                **ci(r[:,a,p]-r[:,a,p%2],'vs_near'),
                **ci(r[:,a,p]-r[:,a,p-p%2],'vs_protected'),
                **ci(r[:,a,p]-r[:,1,p],'vs_three')))
def main():
    global frames,bs
    cfg=parse(__doc__,['primary','broad'])
    data=Data(cfg)
    suffix='' if cfg.step=='primary' else '_broad'
    d=read(data.stats/('dose_scores'+suffix+'_verified.tsv'))
    d['hash']=d.parent_key.map(hkey)
    frames={key:s for key,s in d.groupby(['context','endpoint'])}
    assert len(frames)==12
    bs=Bootstrap(frames.values(),seed=20261221)
    assign(np.ones((1,5),np.int16),np.ones(5,np.int64),np.array([1]),np.tile(np.arange(5),(3,1)))
    with mp.get_context('fork').Pool(cfg.j) as p:
        res=p.map(one,list(frames))
    rows=[]
    for t in res:describe(rows,*t[0],[t])
    for c in ['all',*CELLS]:describe(rows,c,'mean',[t for t in res if c in ['all',t[0][0]]])
    z=pd.DataFrame(rows)
    old=read(data.stats/('exposure_budget'+suffix+'.tsv'))
    for r in z.itertuples():
        if r.policy in ('near protected','wide open'):
            policy=r.levels+('_near' if r.policy=='near protected' else '_wider')
            check=old.query('context==@r.context and endpoint==@r.endpoint and strategy==@policy')
            assert len(check)==1
            for column in ('conditions','hits','gain','gain_lo','gain_hi','vs_three_near_lo','vs_three_near_hi'):
                assert abs(check[column].item()-getattr(r,column))<1.e-10
    data.write('allocation'+suffix,z)
    print(z[z.context=='all'].round(4).to_string(index=False))

if __name__=='__main__':main()
