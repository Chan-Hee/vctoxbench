"""Quantify tied predictions in each pathway before averaging rank recovery."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
INP, OUT = HERE / 'inputs', HERE / 'results'
MODELS = ['PR', 'LDM', 'DIC', 'CPA', 'ExPO', 'LPM', 'DCE', 'CG']


def compare(test, ref):
    assert test.shape == ref.shape and np.isfinite(test).all() and np.isfinite(ref).all()
    # Count tied unordered pairs, independent of the tie break used to rank.
    n, p = test.shape
    tied = np.zeros(p, int)
    for j in range(p):
        cnt = np.unique(test[:, j], return_counts=True)[1]
        tied[j] = cnt @ (cnt - 1) // 2
    x = rankdata(test, axis=0) - (n+1)/2
    y = rankdata(ref, axis=0) - (n+1)/2
    scale = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    r = np.divide((x*y).sum(axis=0),scale,out=np.zeros(p),where=scale > 0)
    return r, (scale == 0), tied / (n*(n-1)//2)


def main():
    panel = pd.read_table(OUT/'transfer_eligibility.tsv',index_col='parent_key')
    with np.load(INP/'shared.npz') as z:
        old = dict(z)
    with np.load(INP/'independent.npz') as z:
        new = dict(z)
    names = old['names']
    np.testing.assert_array_equal(names, new['names'])
    np.testing.assert_array_equal(new['ids'], panel.index)
    got = pd.read_table(OUT/'transfer_paths.tsv',float_precision='round_trip').set_index(
        ['population','level','aggregation','source','target','pathway']).sort_index()
    assert got.index.is_unique
    rows = []
    for pop in ['shared', 'aligned', 'new', 'strict']:
        keep = panel[pop].to_numpy()
        n = int(keep.sum())
        shared = pop in ('shared','aligned')
        ix = pd.Index(old['ids']).get_indexer(panel.index[keep])
        s = panel.loc[keep, 'original_fold'].to_numpy()
        if shared:
            assert ix.min() >= 0 and set(s) == set(range(1,6))
        for j, level in enumerate(['integrated', 'high']):
            target = {'external_other': new['reference'][j,keep],
                      'external_landmarks': new['study'][j,keep]}
            if shared:
                target['original_other'] = old['other'][j,ix]
            for source in MODELS+(['M','other'] if shared else ['M']):
                for method in (['within','pooled'] if shared else ['fold_mean']):
                    if shared:
                        pairs = [(s == f,old[source][j,ix[s==f]]) for f in range(1,6)] if method == 'within' else [
                            (np.ones(n,bool),old[source][j,ix])]
                    else:
                        keys = ([source] if source in MODELS[:3] else ['study'] if source == 'M'
                                else [source+'_'+str(i) for i in range(1,6)])
                        pairs = [(np.ones(n,bool),new[k][j,keep]) for k in keys]
                    weights = np.array([b.sum() for b,_ in pairs],float)
                    weights /= weights.sum()
                    for ref, y in target.items():
                        values = np.array([compare(a,y[b]) for b,a in pairs])
                        key = (pop,level,method,source,ref)
                        z = got.loc[key,'rho'].loc[names]
                        rho, und, tie = np.tensordot(weights, values, axes=1)
                        np.testing.assert_allclose(rho,z.values,atol=5e-13,rtol=0)
                        if ref != 'external_other':
                            continue
                        nonflat = 1 - values[:,1,:]
                        wv = nonflat * weights[:,None]
                        data = dict(population=pop,level=level,aggregation=method,source=source,
                                    n=n,observations=len(pairs)*len(names),undefined=int(values[:,1,:].sum()),
                                    tied_fraction=float(tie.mean()),rho=float(rho.mean()),
                                    nonconstant_rho=(float((wv*values[:,0,:]).sum()/wv.sum()) if wv.sum() else np.nan))
                        rows.append(data)
    df = pd.DataFrame(rows)
    assert df.rho.notna().all()
    df.to_csv(OUT/'transfer_resolution.tsv',sep='\t',index=False)
    print('All individual rank estimates independently reproduced', len(got))
    print(df.query("level=='integrated' and aggregation!='pooled' and undefined > 0").round(4).to_string(index=False))


if __name__ == '__main__':
    main()
