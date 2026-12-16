"""Rebuild shortlist decisions, then expand follow-up testing instead of measuring RNA.

One additional complete profile costs r follow-up tests, including the full concentration
series and repeat measurements. For a fold with k test slots, profile k candidates or
test the next r*k compounds by structure alone. Interpolate fractional final positions.
Reallocate slots and reselect compounds on every paired bootstrap draw.
"""
from metrics import *
import multiprocessing as mp
GRID=np.arange(101)/100
@njit(cache=True)
def simulate(w,y,order,slots,grid):
    n=len(y)
    hits=np.zeros((len(w),len(order)),np.int32)
    expanded=np.zeros((len(w),len(grid)))
    measured=np.zeros(len(w),np.int32)
    # Maximum possible number of ordered copies, including duplication by the resample.
    temp=np.empty(w.sum(axis=1).max()+2,np.int32)
    allow=np.empty(n,np.int32)
    for i in range(len(w)):
        k=slots[i]
        if k==0:continue
        lock=k//2
        nuse=0
        temp[0]=0
        for t in order[0]:
            start=nuse
            for m in range(w[i,t]):
                nuse+=1
                temp[nuse]=temp[nuse-1]+y[t]
            allow[t]=max(0,min(nuse,lock+k)-max(start,lock))
        assert k<=nuse
        measured[i]=min(nuse-lock,k)
        hits[i,0]=temp[k]
        for g in range(len(grid)):
            x=min(float(nuse),k+grid[g]*measured[i])
            low=int(np.floor(x))
            expanded[i,g]=temp[low]+(x-low)*(temp[min(nuse,low+1)]-temp[low])
        for j in range(1,len(order)):
            active=temp[lock]
            vacant=k-lock
            for t in order[j]:
                use=min(allow[t],vacant)
                active+=y[t]*use
                vacant-=use
                if vacant==0:break
            assert vacant==0
            hits[i,j]=active
    return hits,expanded,measured

def quota(sizes):
    # Largest remainders, ties resolved by ascending test-fold identifier.
    n=sizes.sum(1).astype(int)
    k=(n+9)//10
    assert n.min()>0
    v=sizes*k[:,None]
    rem=v%n[:,None]
    per=v//n[:,None]
    order=np.argsort(-rem,axis=1,kind='stable')
    delta=k-per.sum(1)
    for i in range(sizes.shape[1]):
        select=delta>i
        per[select,order[select,i]]+=1
    assert np.all(per.sum(1)==k)
    return per

def one(job):
    c,e,reference=job
    d=frames[c,e].reset_index(drop=True)
    w=bs(d)
    arms=[reference,'QS+V','QS+M']
    if step!='extended':arms+=['QS+W']
    ix=[t.index.values for j,t in d.groupby('outer_fold')]
    slots=quota(np.stack([w[:,i].sum(1) for i in ix],1))
    hits=np.zeros((len(w),len(arms)),np.int64)
    total=slots.sum(1)
    profiled=np.zeros(len(w),np.int64)
    extra=np.zeros((len(w),len(GRID)))
    detail=[]
    for k,index in enumerate(ix):
        t=d.loc[index].reset_index(drop=True)
        y=t.y.to_numpy(np.int64)
        o=np.stack([np.lexsort((t['hash'].to_numpy(),-t[col].values)) for col in arms])
        a,b,p=simulate(np.ascontiguousarray(w[:,index]),y,o,slots[:,k].copy(),GRID)
        hits+=a
        extra+=b
        profiled+=p
        # Independent list and interpolation checks based on expanded copies.
        for r in [0,1,100,1777,len(w)-1]:
            copies=np.repeat(np.arange(len(t)),w[r,index].astype(int))
            rank=np.argsort(o,axis=1)
            s=copies[np.argsort(rank[0,copies],kind='stable')]
            n=slots[r,k]
            lock=n//2
            available=s[lock:lock+n]
            assert len(available)==p[r]
            for j,col in enumerate(arms):
                use=available[np.argsort(rank[j,available],kind='stable')][:n-lock]
                chosen=np.r_[s[:lock],use]
                assert len(chosen)==n and y[chosen].sum()==a[r,j]
            res=np.interp(n+GRID*len(available),np.arange(1+len(s)),np.r_[0,np.cumsum(y[s])])
            assert np.allclose(res,b[r],rtol=0,atol=1e-10)
        n=int(slots[0,k])
        r=o[0]
        protected=r[:n//2]
        cand=r[n//2:n//2+n]
        tt=t[['parent_key','outer_fold','y']+arms].copy()
        tt['context'],tt['endpoint'],tt['reference']=c,e,reference
        tt['slots']=n
        tt['rank']=np.argsort(r)+1
        tt['protected']=tt.index.isin(protected)
        tt['candidate']=tt.index.isin(cand)
        for j,col in enumerate(arms):
            take=[p for p in o[j] if p in set(cand)][:n-n//2]
            colname=['baseline','predicted','measured','broad_panel'][j]
            tt['take_'+colname]=tt.index.isin(np.r_[protected,take])
            assert int((tt['take_'+colname]*tt.y).sum())==a[0,j]
        assert np.array_equal(tt.take_baseline,tt['rank']<=n)
        detail.append(tt)
    assert (hits[:,0]==extra[:,0]).all()
    assert np.all(np.diff(extra,axis=1)>=-1e-12) and np.all(profiled==total)
    vals={arm:hits[:,j]/total*100 for j,arm in enumerate(arms)}
    vals['expanded']=extra/total[:,None]*100
    return job,vals,pd.concat(detail,ignore_index=True)

def curve(c,e,ref,z,tasks):
    base=z[ref]
    rows=[]
    for g,r in enumerate(GRID):
        expanded=z['expanded'][:,g]
        rows.append(dict(context=c,endpoint=e,reference=ref,tasks=tasks,profile_cost_ratio=r,
                         **ci(expanded,'hits_extra'),**ci(expanded-base,'gain_extra'),
                         **ci(z['QS+M']-expanded,'measured_minus_extra'),
                         **ci(z['QS+V']-expanded,'predicted_minus_extra')))
    return rows

def summary(c,e,ref,z,tasks,detail):
    rows=[]
    for m in ['V','M']+(['W'] if step!='extended' else []):
        arm='QS+'+m
        used=detail[dict(V='take_predicted',M='take_measured',W='take_broad_panel')[m]]
        prev=detail.take_baseline
        active=detail.y.eq(1)
        gained=(used&~prev&active).sum()
        lost=(prev&~used&active).sum()
        assert gained-lost==(used&active).sum()-(prev&active).sum()
        meta=dict(context=c,endpoint=e,reference=ref,tasks=tasks,arm=m,
                 opportunity_rows=len(detail),tests=prev.sum(),protected=detail.protected.sum(),profiles=detail.candidate.sum(),
                 initial=(prev&active).sum(),final=(used&active).sum(),changed=(used&~prev).sum(),
                 gained=gained,lost=lost,net=gained-lost)
        diff=z[arm][:,None]-z['expanded']
        crossed=np.any(diff<=1e-10,axis=1)
        stop=np.argmax(diff<=1e-10,axis=1)
        # Lower boundary of any flat region. Truncate right-censoring at the grid maximum.
        cost=np.where(crossed,GRID[stop],np.nan)
        rows.append(dict(**meta,**ci(z[ref],'baseline'),**ci(z[arm],'rate'),**ci(z[arm]-z[ref],'gain'),
                         **ci(z[arm]-z['QS+V'],'versus_predicted'),**ci(cost,'first_grid_match'),
                         censored_draws=int(sum(~crossed[1:]))))
    return rows

def run():
    global step,frames,bs
    cfg=parse(__doc__,['primary','extended','broad'])
    step=cfg.step
    data=Data(cfg)
    endpoints=EXTRA if step=='extended' else MAIN
    frames={job:data.scores(*job,source=step) for job in itertools.product(CELLS,endpoints)}
    if step=='broad':frames={k:data.restore_wide(q,*k) for k,q in frames.items()}
    bs=Bootstrap(frames.values(),seed=20261221)
    refs=['QS','QS_all'] if step=='broad' else ['QS']
    simulate(np.ones((1,2),np.int16),np.ones(2,np.int64),np.tile(np.arange(2),(2,1)),np.array([1]),GRID)
    with mp.get_context('fork').Pool(cfg.j) as pool:
        res=pool.map(one,list(itertools.product(CELLS,endpoints,refs)),chunksize=1)
    rows,curves,macros=[],[],[]
    for (c,e,ref),v,d in res:
        rows+=summary(c,e,ref,v,1,d)
        curves+=curve(c,e,ref,v,1)
    for ref in refs:
        subset=[z for z in res if z[0][2]==ref]
        for label,keys in [('all',subset)]+([('no_pilot',[x for x in subset if x[0][1] not in ['p53','HSE']])] if step=='extended' else []):
            v=equal([z for _,z,_ in keys])
            d=pd.concat([d for _,_,d in keys],ignore_index=True)
            macros+=summary(label,'mean',ref,v,len(keys),d)
            curves+=curve(label,'mean',ref,v,len(keys))
    f=pd.DataFrame(rows)
    g=pd.DataFrame(macros)
    z=pd.DataFrame(curves)
    if step=='primary':
        t=data.tab('triage_exchanges.tsv').query("strategy=='boundary' & reference=='QS'").replace({'arm':{'Whole':'W'}})
        m=f.merge(t,on=['context','endpoint','arm'],validate='1:1',suffixes=('','_orig'))
        assert len(m)==36
        for a,b in [('initial','original_hits'),('final','hits'),('tests','tested'),('gained','added_active'),('lost','lost_active'),('profiles','candidates'),('changed','n_changed')]:
            assert (m[a]==m[b]).all()
        t=data.tab('triage_macro.tsv').query("split=='main' & selection=='within' & strategy=='boundary' & reference=='QS'").replace({'arm':{'Whole':'W'}})
        m=g.merge(t,on='arm',validate='1:1')
        for k in ['','_lo','_hi']:
            assert max(abs(m['gain'+k]-m['change_pp'+k]))<1e-10
    data.write('decisions_'+step,pd.concat([d for _,_,d in res],ignore_index=True))
    data.write('yield_'+step,f)
    data.write('yield_means_'+step,g)
    data.write('opportunity_'+step,z)
    print(g[['context','reference','arm','tests','initial','final','gained','lost','net','gain','gain_lo','gain_hi','first_grid_match','first_grid_match_lo','first_grid_match_hi','censored_draws']].round(4).to_string(index=False))
    print(z.loc[(z.endpoint=='mean') & z.profile_cost_ratio.isin([0,.05,.10,.15,.2,.25,.5,1]),['context','reference','profile_cost_ratio','gain_extra','measured_minus_extra','measured_minus_extra_lo','measured_minus_extra_hi']].round(3).to_string(index=False))
if __name__=='__main__':run()
