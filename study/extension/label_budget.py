"""Compare existing label coverage, expression acquisition and calibration on the same candidates."""
from metrics import *
from yield_cost import quota,simulate
import multiprocessing as mp

def one(key):
    a=data.scores(*key).reset_index(drop=True)
    b=data.restore_wide(data.scores(*key,source='broad'),*key).reset_index(drop=True)
    assert a[['parent_key','split_group','y','outer_fold']].equals(b[['parent_key','split_group','y','outer_fold']])
    ws=score_weights(a)
    wy=yield_weights(a)
    ix=[t.index.values for j,t in a.groupby('outer_fold')]
    slots=quota(np.stack([wy[:,i].sum(1) for i in ix],1))
    hits={};quality={}
    for family,q,name in [('paired',a,'QS'),('expanded',b,'QS'),('full',b,'QS_all')]:
        cols=[name,'QS+V','QS+M','QS+W']
        arms=[family+tag for tag in ['','+V','+M','+W']][:len(cols)]
        h=np.zeros((len(wy),len(cols)),np.int64)
        point=stats(q,cols,ws)
        for k,index in enumerate(ix):
            test=q.iloc[index]
            y=test.y.to_numpy(np.int64)
            order=np.stack([np.lexsort((test['hash'].to_numpy(),-test[c].to_numpy())) for c in cols])
            u,_,_=simulate(np.ascontiguousarray(wy[:,index]),y,order,slots[:,k].copy(),np.array([0.]))
            h+=u
        for j,arm in enumerate(arms):
            hits[arm]=h[0,j]
            quality[arm]=np.column_stack((point[cols[j]],h[:,j]*100/slots.sum(1)))
    for tag in ['V','M','W']:
        # In the last two populations the combined score is identical. Baseline
        # and list membership change because calibration affects candidate order.
        assert np.allclose(quality['full+'+tag][:,:2],quality['expanded+'+tag][:,:2])
    return key,hits,quality,int(slots[0].sum())

def describe(c,e,sel,rows):
    z=equal([v for _,_,v,_ in sel])
    h={k:sum(v[k] for _,v,_,_ in sel) for k in z}
    n=sum(t[-1] for t in sel)
    for metric,ix in [('AUROC',0),('AP',1),('Per 100 tests',2)]:
        for k,p in [('paired+'+a,'paired') for a in ['V','M','W']]+[
            ('expanded','paired'),('full','paired'),('full','expanded'),
            ('expanded','paired+M'),('full','paired+M'),('expanded','paired+W'),('full','paired+W')]+[
            (r+'+'+a,r) for r in ['expanded','full'] for a in ['M','V']]+[
            (r+'+'+a,'paired+'+a) for r in ['expanded','full'] for a in ['M','V']]+[
            ('full+'+a,'expanded+'+a) for a in ['M','V']]+[
            ('full+M','full+V'),('full+M','paired+W'),('full+W','full'),('expanded+W','expanded'),
            ('full+W','paired+W'),('full+W','full+M'),('expanded+W','expanded+M')]:
            x=z[k][:,ix];y=z[p][:,ix]
            rows.append(dict(context=c,endpoint=e,tasks=len(sel),metric=metric,arm=k,reference=p,tests=n,hits=h[k],
                        initial=h[p],**ci(x,'score'),**ci(y,'baseline'),**ci(x-y,'change')))
        for label in ['full','expanded']:
            for arm in ['M','V']:
                delta=(z[label+'+'+arm][:,ix]-z[label][:,ix])-(z['paired+'+arm][:,ix]-z['paired'][:,ix])
                rows.append(dict(context=c,endpoint=e,tasks=len(sel),metric=metric,arm='gain_'+label+'+'+arm,
                    reference='gain_paired+'+arm,tests=n,**ci(delta,'change')))
def main():
    global data,score_weights,yield_weights
    cfg=parse(__doc__)
    data=Data(cfg)
    keys=list(itertools.product(CELLS,MAIN))
    frames=[data.scores(*k) for k in keys]
    score_weights=Bootstrap(frames,seed=20261218)
    yield_weights=Bootstrap(frames,seed=20261221)
    with mp.get_context('fork').Pool(cfg.j) as pool:
        res=pool.map(one,keys)
    rows=[]
    for t in res:describe(*t[0],[t],rows)
    for c in ['all',*CELLS]:
        describe(c,'mean',[t for t in res if c in ['all',t[0][0]]],rows)
    z=pd.DataFrame(rows)
    for name,tag,ref in [('primary','paired','QS'),('broad','expanded','QS'),('broad','full','QS_all')]:
        t=read(data.stats/('yield_means_'+name+'.tsv'))
        for r in t[t.reference==ref].itertuples():
            f=z[(z.context=='all')&(z.metric=='Per 100 tests')&(z.arm==tag+'+'+r.arm)&(z.reference==tag)]
            assert len(f)==1
            assert tuple(f.iloc[0][['tests','hits','initial']])==(r.tests,r.final,r.initial)
            for k in ['','_lo','_hi']:assert abs(f['change'+k].item()-getattr(r,'gain'+k))<1.e-9
    data.write('label_budget',z)
    print(z.query('context=="all" and metric!="AP"')[['metric','arm','reference','hits','initial','change','change_lo','change_hi']].round(4).to_string(index=False))
if __name__=='__main__':main()
