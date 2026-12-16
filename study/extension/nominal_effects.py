"""Compare increasing the number of labels available for predictions and calibration."""
import itertools
import multiprocessing as mp
import numpy as np
import pandas as pd
from neighbours import make_pairs,bootstrap_pairs
from metrics import Bootstrap,CELLS,Data,MAIN,ci,parse,read,stats
from yield_cost import quota,simulate

def one(job):
    c,e,model=job
    d=panel[c,e].copy()
    q=scores[(scores.context==c)&(scores.endpoint==e)].set_index('parent_key').loc[d.parent_key]
    np.testing.assert_array_equal(q.y,d.y)
    np.testing.assert_array_equal(q.outer_fold,d.outer_fold)
    for key in ['paired_cal','paired_V','expanded_V','full','full_V','full_OneV']:
        d[key]=q[model+'_'+key].to_numpy()
    d['matched_V']=d[model+'+V']
    d['measured']=d[model+'+M']
    w=sw(d)
    u=yw(d)
    reg=['paired_cal','paired_V','expanded_V','full','full_V','full_OneV','matched_V','measured']
    z=stats(d,reg,w)
    out={}
    size={}
    for name,cols in [('full',['full','matched_V','expanded_V','full_V','full_OneV','measured']),
                      ('paired_cal',['paired_cal','matched_V','paired_V','expanded_V','measured'])]:
        vals=d[cols].to_numpy()
        i,j=make_pairs(d,name,'adjacent0')
        diff=vals[i]-vals[j]
        v=bootstrap_pairs(w,i,j,(diff>0)+.5*(diff==0))
        blocks=[t.index.values for _,t in d.groupby('outer_fold')]
        slots=quota(np.stack([u[:,k].sum(1) for k in blocks],1))
        hits=np.zeros((len(w),len(cols)),np.int64)
        direct={k:np.zeros(len(w),np.int64) for k in ['full_V','full_OneV']} if name=='full' else {}
        for k,ix in enumerate(blocks):
            part=d.iloc[ix]
            order=np.stack([np.lexsort((part['hash'].to_numpy(),-part[arm].values)) for arm in cols])
            add,_,_=simulate(np.ascontiguousarray(u[:,ix]),part.y.to_numpy(np.int64),order,slots[:,k].copy(),np.array([0.]))
            hits+=add
            for key in direct:
                rank=order[cols.index(key)]
                value=part.y.to_numpy(np.int64)
                top,_,_=simulate(np.ascontiguousarray(u[:,ix]),value,rank[None,:],slots[:,k].copy(),np.array([0.]))
                assert top[0,0]==value[rank[:slots[0,k]]].sum()
                direct[key]+=top[:,0]
        size[name]=(int(slots[0].sum()),len(i))
        out[name]={arm:(hits[0,m],np.column_stack((z[arm],v[:,m],100*hits[:,m]/slots.sum(1)))) for m,arm in enumerate(cols)}
        for key,arr in direct.items():
            out[name][key+'_all_ranks']=(arr[0],np.column_stack((z[key],v[:,cols.index(key)],100*arr/slots.sum(1))))
    return c,e,model,out,size

def summarize(jobs,c,e,method):
    rows=[]
    for name,comparisons in [
        ('full',[('full_V','full'),('full_OneV','full'),('measured','full'),('matched_V','full'),
                 ('full_V','matched_V'),('measured','full_V'),('full_V','expanded_V'),('full_V_all_ranks','full'),('full_OneV_all_ranks','full'),
                 ('measured','full_V_all_ranks'),('full_V_all_ranks','full_V')]),
        ('paired_cal',[('paired_V','paired_cal'),('matched_V','paired_cal'),('expanded_V','paired_cal'),
                       ('paired_V','matched_V'),('expanded_V','paired_V'),('measured','expanded_V')])]:
        runs=[j[3][name] for j in jobs]
        total=sum(j[4][name][0] for j in jobs)
        pairs=sum(j[4][name][1] for j in jobs)
        x={k:np.mean([t[k][1] for t in runs],axis=0) for k in runs[0].keys()}
        for arm,ref in comparisons:
            for i,stat in enumerate(['AUROC','AP','Adjacent','Per 100 tests']):
                if 'all_ranks' in (arm+ref) and stat!='Per 100 tests':continue
                a,b=x[arm][:,i],x[ref][:,i]
                rec=dict(context=c,endpoint=e,structure=method,ranking=name,arm=arm,reference=ref,metric=stat,
                        tasks=len(jobs),tests=total,pairs=pairs,hits=sum(int(t[arm][0]) for t in runs),
                        initial=sum(int(t[ref][0]) for t in runs),**ci(a,'score'),**ci(b,'baseline'),**ci(a-b,'change'))
                rows.append(rec)
    return rows

def run():
    global scores,sw,yw,panel
    cfg=parse(__doc__)
    data=Data(cfg)
    scores=read(data.stats/'nominal_scores.tsv')
    keys=list(itertools.product(CELLS,MAIN))
    panel={k:data.scores(*k,source='broad').reset_index(drop=True) for k in keys}
    sw=Bootstrap(panel.values(),seed=20261218)
    yw=Bootstrap(panel.values(),seed=20261221)
    with mp.get_context('fork').Pool(cfg.j) as pool:
        res=pool.map(one,list(itertools.product(CELLS,MAIN,['Q','QS'])))
    rows=[]
    for t in res:rows+=summarize([t],*t[:3])
    for method in ['Q','QS']:
        for c in ['all',*CELLS]:
            rows+=summarize([j for j in res if j[2]==method and c in ('all',j[0])],c,'mean',method)
    z=pd.DataFrame(rows)
    reference=read(data.stats/'label_budget.tsv')
    u=z[(z.context=='all')&(z.structure=='QS')&(z.ranking=='full')&(z.reference=='full')]
    for t in u[u.arm.eq('measured')&u.metric.ne('Adjacent')].itertuples():
        orig=reference.query('context=="all" and arm=="full+M" and reference=="full" and metric==@t.metric')
        assert len(orig)==1
        for k in ['score','baseline','change','change_lo','change_hi','tests','hits','initial']:
            np.testing.assert_allclose(getattr(t,k),orig[k].item(),atol=1e-10,rtol=0)
    data.write('nominal_effects',z)
    print(u[['arm','metric','tests','hits','initial','score','baseline','change','change_lo','change_hi']].round(5).to_string(index=False))
if __name__=='__main__':run()

