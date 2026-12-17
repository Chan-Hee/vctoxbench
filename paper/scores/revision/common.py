"""Functions for score-level reanalysis. No files are fetched or model weights read."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KEY = ['setting', 'assay']
ID = KEY + ['outer', 'parent_key', 'y']
SEED = 20261218

def read(name):
    return pd.read_csv(ROOT / name, sep='\t', float_precision='round_trip',
                       keep_default_na=False, na_values=[''], low_memory=False)

def input_table(name):
    return read(f'revision/inputs/{name}.tsv.gz')

def close(x, y, tol=2e-12):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)

def interval(a):
    return [a[0], *np.nanquantile(a[1:], [.025,.975]), int(np.isfinite(a[1:]).sum())]

def stats(a, name='change'):
    return dict(zip([name, name+'_lo', name+'_hi', name+'_draws'], interval(a)))

def draws(groups, n=5000, seed=SEED):
    """Index zero is the observed sample. Share one count per scaffold across tasks."""
    labels = pd.Index(sorted(set(groups)))
    m = len(labels)
    rng = np.random.default_rng(seed)
    w = np.ones((n+1,m), np.int16)
    for r in range(1,n+1):
        w[r] = np.bincount(rng.integers(m,size=m), minlength=m)
    return labels, w

def indexes(labels, groups):
    z = labels.get_indexer(groups)
    assert z.min() >= 0
    return z

@njit
def weighted_auc(order, ties, labels, group, w):
    """Count concordant active–inactive pairs. Split the credit for ties."""
    out = np.empty(len(w),np.float64)
    for r in range(len(w)):
        neg = pos = credit = 0.
        for j in range(len(order)):
            k = order[j]
            m = w[r,group[k]]
            if labels[k]:
                pos += m
                credit += neg * m
            else:
                neg += m
        for j in range(len(ties)):
            a,b = ties[j]
            left = right = 0.
            # Remove the stable-order credit inside this tie and give half.
            for u in range(a,b):
                k = order[u]
                m = w[r,group[k]]
                if labels[k]:
                    left += m
                    credit -= right*m
                else:
                    right += m
            credit += .5*left*right
        out[r] = credit/(pos*neg) if pos*neg else np.nan
    return out

def auc(t, name, sample):
    g,w = sample
    x = t[name].to_numpy(float)
    y = t.y.to_numpy(np.int8)
    assert set(y)=={0,1} and np.isfinite(x).all()
    order = np.argsort(x,kind='stable')
    edge = np.r_[0, np.flatnonzero(np.diff(x[order]))+1, len(order)]
    ties = np.column_stack((edge[:-1],edge[1:]))[np.diff(edge)>1]
    ix = indexes(g,t.split_group)
    v = weighted_auc(order, ties, y, ix, w)
    close(v[0],roc_auc_score(y,x))
    for r in [1,len(w)-1]:
        if np.isfinite(v[r]):
            close(v[r],roc_auc_score(y,x,sample_weight=w[r,ix]))
    return v
