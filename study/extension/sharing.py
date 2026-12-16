"""Campaign-level profile sharing. One choice of exposure setting, six screens.
Slot rounding and resampling match yield_cost.py.
"""
from metrics import *
from yield_cost import simulate,quota,GRID
@njit(cache=True)
def band(w,order,slots,idx,seen):
    for i in range(len(w)):
        k=slots[i]
        m=k//2
        a=0
        for j in order:
            z=a+w[i,j]
            head=max(m-a,0)
            tail=min(m+k-a,w[i,j])
            if head<tail:
                mask=((1<<(tail-head))-1)<<head
                seen[i,idx[j]] |= mask
            a=z
            if a>=m+k:break
@njit(cache=True)
def popcounts(arr):
    out=np.zeros(len(arr),np.int64)
    for r in range(len(arr)):
        for a in arr[r]:
            while a:
                out[r]+=a&1
                a=a>>1
    return out
@njit(cache=True)
def expand(w,y,order,slots,budget,grid):
    z=np.zeros((len(w),len(grid)))
    hist=np.empty(w.sum(1).max()+1,np.int64)
    hist[0]=0
    for i in range(len(w)):
        n=0
        k=slots[i]
        for j in order:
            for v in range(w[i,j]):
                n+=1
                hist[n]=hist[n-1]+y[j]
        for g,r in enumerate(grid):
            x=min(float(n),k+r*k*budget[i])
            a=int(np.floor(x))
            z[i,g]=hist[a]+(x-a)*(hist[min(n,a+1)]-hist[a])
    return z
def evaluate(c):
    ix=pd.Index(sorted(set().union(*(set(d.parent_key) for (a,e),d in frames.items() if a==c))))
    seen=np.zeros((len(bs),len(ix)),np.int32)
    work=[]
    slots=np.zeros(len(bs),np.int64)
    ds=[]
    assert bs.weights.max()<31
    for e in MAIN:
        d=frames[c,e].reset_index(drop=True)
        w=bs(d)
        ixlist=[t.index.values for _,t in d.groupby('outer_fold')]
        sizes=np.stack([w[:,j].sum(1) for j in ixlist],axis=1)
        q=quota(sizes)
        slots+=q.sum(1)
        for j,idx in enumerate(ixlist):
            k=q[:,j].copy()
            v=d.loc[idx]
            order=np.stack([np.lexsort((v['hash'].values,-v[g].values)) for g in ('QS','QS+M')])
            pos=ix.get_indexer(v.parent_key)
            assert min(pos)>=0
            wt=np.ascontiguousarray(w[:,idx])
            band(wt,order[0],k,pos,seen)
            work.append((e,idx,order,k))
            ds.extend(v.parent_key.iloc[order[0,k[0]//2:k[0]//2+k[0]]])
    n=popcounts(seen)
    assert n[0]==len(set(ds)) and slots[0]==len(ds)
    assert set(ix[seen[0]!=0])==set(ds)
    assert (n<=slots).all()
    factor=n/slots
    # Cross-check copy identity using explicit lists on selected resamples.
    for i in [0,1,5,500,len(bs)-1]:
        union=set()
        for e,idx,order,ks in work:
            sub=frames[c,e].iloc[idx]
            wi=bs.weights[i,bs.index.get_indexer(sub.split_group)]
            ids=sub.parent_key.to_numpy()
            z=[(ids[j],int(copy)) for j in order[0] for copy in range(wi[j])]
            k=ks[i]
            union.update(z[k//2:k//2+k])
        assert len(union)==n[i]
    records=[]
    for e in MAIN:
        d=frames[c,e].reset_index(drop=True)
        w=bs(d)
        counts=np.zeros((len(bs),2),np.int64)
        extra=[np.zeros((len(bs),len(GRID))) for _ in range(2)]
        total=np.zeros(len(bs),np.int64)
        for ep,idx,order,k in work:
            if e!=ep:continue
            ww=np.ascontiguousarray(w[:,idx])
            y=d.y.values[idx].astype(np.int64)
            h,x,p=simulate(ww,y,order,k,GRID)
            assert np.array_equal(p,k)
            counts+=h
            total+=k
            extra[0]+=x
            extra[1]+=expand(ww,y,order[0],k,factor,GRID)
        assert np.all(extra[1]<=extra[0]+1e-12)
        rate=counts/total[:,None]*100
        records.append(dict(initial=rate[:,0],measured=rate[:,1],separate=extra[0]/total[:,None]*100,shared=extra[1]/total[:,None]*100))
    avg=equal(records)
    return n,slots,avg
def describe(c,rec,lines,rows):
    n=sum(t[0] for t in rec)
    k=sum(t[1] for t in rec)
    v=equal([z[2] for z in rec])
    for mode in ['separate','shared']:
        diff=v['measured'][:,None]-v[mode]
        match=diff<=1e-10
        cutoff=np.where(np.any(match,axis=1),GRID[np.argmax(match,axis=1)],np.nan)
        rows.append(dict(context=c,accounting=mode,tasks=6*len(rec),tests=int(k[0]),
             profiles=int(k[0] if mode=='separate' else n[0]),net_rate=v['measured'][0]-v['initial'][0],
             **ci(cutoff,'first_grid_match'),censored=int((~np.any(match[1:],axis=1)).sum())))
        for g,r in enumerate(GRID):
            lines.append(dict(context=c,accounting=mode,profile_cost_ratio=r,
                  **ci(v[mode][:,g]-v['initial'],'extra_gain'),**ci(diff[:,g],'measured_minus_extra')))
def run():
    global frames,bs
    cfg=parse(__doc__,['primary','broad','full'])
    data=Data(cfg)
    source='broad' if cfg.step=='full' else cfg.step
    frames={key:data.scores(*key,source=source) for key in itertools.product(CELLS,MAIN)}
    if cfg.step=='full':
        for d in frames.values():d['QS']=d['QS_all']
    bs=Bootstrap(frames.values(),seed=20261221)
    lines,rows=[],[]
    res=[evaluate(c) for c in CELLS]
    for c,r in zip(CELLS,res):describe(c,[r],lines,rows)
    describe('all',res,lines,rows)
    current=pd.DataFrame(rows)
    lines=pd.DataFrame(lines)
    ref='QS_all' if cfg.step=='full' else 'QS'
    prior=read(data.stats/('opportunity_'+source+'.tsv')).query('context=="all" and reference==@ref')
    v=lines.query('context=="all" and accounting=="separate"')
    for k in ['measured_minus_extra','measured_minus_extra_lo','measured_minus_extra_hi']:
        assert max(abs(v[k].to_numpy()-prior[k].to_numpy()))<1e-11
    if cfg.step=='primary':assert current.loc[(current.context=='all')&(current.accounting=='shared'),'profiles'].item()==806
    data.write('sharing_summary_'+cfg.step,current)
    data.write('sharing_curve_'+cfg.step,lines)
    print(current.round(4).to_string(index=False))
    print(lines.query('context=="all" and accounting=="shared" and profile_cost_ratio in [0.1,0.12,0.14,0.15,0.2,0.25]').round(5).to_string(index=False))
if __name__=='__main__':run()
