"""Within-test reassignment of the RNA logit component. A negative control without null testing."""
from metrics import *
from culture_fit import HELD,ALL,PAIRS,name
from scipy.special import expit
import multiprocessing as mp
N=1000
def task(key):
    c,e=key
    d=frames[key].reset_index(drop=True)
    uid=data.index.get_indexer(d.parent_key)
    assert min(uid)>=0
    y=d.y.to_numpy(int)
    n=y.sum()
    def auc(raw):
        ranks=rankdata(raw,axis=-1,method='average')
        ans=((ranks@y)-n*(n+1)/2)/(n*(len(y)-n))
        assert abs(ans[0]-roc_auc_score(y,raw[0]))<1e-12
        return ans
    reference=roc_auc_score(d.y,d.QS)
    res={}
    for k,blocks in [('same plate',['outer_fold','group']),('other plate allowed',['outer_fold'])]:
        order=np.tile(np.arange(len(d)),(N+1,1))
        sizes=[]
        for g,sub in d.groupby(blocks):
            i=sub.index.values
            sizes.append(len(i))
            order[1:,i]=i[np.argsort(keys[c][:,uid[i]],axis=1)]
        assert np.array_equal(np.sort(order,axis=1),np.tile(np.arange(len(d)),(N+1,1)))
        assert (d.outer_fold.values[order]==d.outer_fold.values[None,:]).all()
        if k=='same plate':assert (d.group.values[order]==d.group.values[None,:]).all()
        for label,choices in [('three',ALL),('two_to_one',HELD),('one_same',[(a,b) for a,b in PAIRS if a==b]),('one_distinct',[(a,b) for a,b in PAIRS if a!=b])]:
            scores=[]
            for a,b in choices:
                x=d['base_'+a+'_'+b].to_numpy()
                v=d['rna_'+a+'_'+b].to_numpy()
                z=expit(x[None,:]+v[order])
                assert np.max(abs(z[0]-d[name(a,b)]))<1e-11
                scores.append(auc(z))
            gain=np.mean(scores,axis=0)-reference
            res[k,label]=(gain,len(sizes),sizes.count(1),len(y))
    return key,res
def summarise(rows,distr,c,e,subset):
    for k,label in subset[0]:
        vals=[item[k,label] for item in subset]
        z=np.mean([v[0] for v in vals],axis=0)
        lo,hi=np.quantile(z[1:],[.025,.975])
        rows.append(dict(context=c,endpoint=e,tasks=len(vals),condition=k,design=label,
                rows=sum(v[3] for v in vals),blocks=sum(v[1] for v in vals),singletons=sum(v[2] for v in vals),
                correct_gain=z[0],reassigned_mean=z[1:].mean(),reassigned_q025=lo,reassigned_q975=hi,
                correct_minus_reassigned=z[0]-z[1:].mean(),permutations=N))
        if c=='all':
            distr.append(pd.DataFrame(dict(condition=k,design=label,shuffle=np.arange(N+1),gain=z)))
def run():
    global data,keys,frames
    cfg=parse(__doc__)
    data=Data(cfg)
    cols=['parent_key','context','endpoint','outer_fold','y','split_group']
    d=read(data.stats/'culture_scores.tsv').merge(read(data.stats/'culture_components.tsv'),on=cols,validate='1:1')
    g=read(data.stats/'culture_design.tsv').query('position==1 and level==4')
    d=d.merge(g[['context','parent_key','group']],on=['context','parent_key'],validate='m:1')
    assert len(d)==10207
    frames={k:z for k,z in d.groupby(['context','endpoint'])}
    rng=np.random.default_rng(710244)
    keys={c:rng.random((N,len(data.panel))) for c in CELLS}
    with mp.get_context('fork').Pool(cfg.j,maxtasksperchild=3) as p:
        out=dict(p.map(task,list(frames)))
    rows,dist=[],[]
    for (c,e),sub in out.items():summarise(rows,dist,c,e,[sub])
    for c in ['all',*CELLS]:summarise(rows,dist,c,'mean',[sub for (cc,e),sub in out.items() if c in ['all',cc]])
    tab=pd.DataFrame(rows)
    data.write('plate_shuffles',tab)
    data.write('plate_shuffles_mean',pd.concat(dist))
    print(tab.loc[tab.context=='all',['condition','design','blocks','singletons','correct_gain','reassigned_mean','reassigned_q025','reassigned_q975','correct_minus_reassigned']].round(5).to_string(index=False))
if __name__=='__main__':run()
