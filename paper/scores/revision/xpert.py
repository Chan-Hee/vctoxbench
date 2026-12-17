"""Restricted XPert comparison. Only the original partition enters the 12 tests."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from common import read,input_table,KEY,close

def auc_many(y,x):
    n = int(sum(y))
    return (rankdata(x,axis=1)[:,y==1].sum(1)-n*(n+1)/2)/(n*(len(y)-n))

def probability(t):
    x = t.response.to_numpy()
    b = t.tokens.to_numpy()
    y = t.y.to_numpy(int)
    g,u = pd.factorize(t.split_group,sort=True)
    diff = roc_auc_score(y,x)-roc_auc_score(y,b)
    rng = np.random.default_rng(8128)
    swap = rng.integers(2,size=(10000,len(u)),dtype='i1')
    n = 0
    for h in range(0,len(swap),500):
        w = swap[h:h+500,g].astype(bool)
        v = auc_many(y,np.where(w,x,b))-auc_many(y,np.where(w,b,x))
        n += np.count_nonzero(abs(v) >= abs(diff)-1.e-14)
    return (n+1)/(len(swap)+1)

def analyse(d):
    x = input_table('xpert')
    f = read('figures/FigS4/c.tsv')
    assert len(f)==48
    scores = []
    for (c,e,k),t in x.groupby(KEY+['split']):
        r = f[(f.setting==c)&(f.endpoint==e)&(f.split==k)].iloc[0]
        assert len(t)==t.parent_key.nunique()==r.n and t.y.sum()==r.positive
        assert t.groupby('split_group').outer.nunique().max()==1
        assert t.split_group.nunique()==r.groups
        a,b = [roc_auc_score(t.y,t[j]) for j in ['response','tokens']]
        close([a,b,a-b],[r.arm_auc,r.reference_auc,r.auc])
        scores.append(dict(setting=c,assay=e,split=k,change=a-b))
    grid = pd.DataFrame(scores).pivot(index=KEY,columns='split',values='change')
    table = grid.rename(columns=lambda k:'partition_'+str(k))
    table['mean'] = grid.mean(axis=1)
    table['n_positive_changes'] = (grid>0).sum(axis=1)
    null = []
    for (c,e),t in x[x.split==0].groupby(KEY):
        null.append(dict(setting=c,assay=e,parents=len(t),active=int(t.y.sum()),p=probability(t)))
    test = pd.DataFrame(null).sort_values('p')
    assert len(test)==12
    test['p_holm'] = np.minimum(1,np.maximum.accumulate(test.p.to_numpy()*np.arange(12,0,-1)))
    out = table.reset_index().merge(test,on=KEY,validate='1:1')
    return {'xpert_tasks':out,'xpert_assays':out.groupby('assay',as_index=False)[
            ['partition_0','partition_1','partition_2','partition_3','mean']].mean()}
