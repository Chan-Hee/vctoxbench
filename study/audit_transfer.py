"""Independent checks of study transfer. No study modules are imported.

Run with env/analysis.txt. Read the published tables and reproduce the
assay comparisons from per-fit probabilities and the original labels.
"""
import itertools
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'benchmark'
EXT = ROOT/'panels/transfer'
INP = EXT/'inputs'
OUT = EXT/'results'
MODELS = ['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
if sys.flags.optimize:
    raise RuntimeError('Keep Python assertions enabled.')


def table(f):
    return pd.read_table(f, float_precision='round_trip',low_memory=False)


def near(x,y):
    np.testing.assert_allclose(x, y, atol=3.e-12, rtol=0, equal_nan=True)


def membership():
    m = table(BASE/'study/analysis/panel/compounds.tsv')
    variant = table(BASE/'study/analysis/panel/structural_variants.tsv')
    present = table(BASE/'study/analysis/checks/tier_eligibility.tsv')
    f = table(BASE/'profiles/external/flags.tsv')
    z = table(OUT/'transfer_eligibility.tsv').set_index('parent_key').loc[f.parent_key]
    assert len(z) == 310 and z.index.is_unique
    # Reconstruct the connected components using a sparse bipartite graph.
    a = pd.concat([x[['parent_key','scaffold_key']] for x in (m,variant,f)],ignore_index=True)
    left, keys = pd.factorize(a.parent_key)
    right, labels = pd.factorize(a.scaffold_key)
    assert min(left) >=0 and min(right) >=0
    N = len(keys)+len(labels)
    graph = coo_matrix((np.ones(len(a)),(left,right+len(keys))),shape=(N,N))
    _, g = connected_components(graph,directed=False)
    label = pd.Series(g[:len(keys)],index=keys)
    z['comp'] = label.loc[z.index]
    assert z.groupby('block').comp.nunique().eq(1).all()
    assert z.groupby('comp').block.nunique().eq(1).all()
    seen = label.loc[present.parent_key[present.either==1]]
    assert z['new'].eq(~z.comp.isin(seen)).all() and z['new'].sum()==193
    assert z.shared.eq(z.index.isin(present.parent_key[present.HepaRG==1])).all()
    ok = f.parent_matches.eq(0) & f.scaffold_matches.eq(0)
    assert z.strict.eq(z['new'] & ok.to_numpy()).all() and z.strict.sum()==51
    eligible = pd.read_table(BASE/'validation/transfer/eligibility.tsv',index_col=0)
    zz = z.loc[eligible.index].assign(cluster=eligible.cluster)
    assert len(zz)==93 and zz['new'].all() and zz.comp.nunique()==91
    assert zz.groupby('cluster').comp.nunique().eq(1).all()
    assert zz.groupby('comp').cluster.nunique().eq(1).all()
    with np.load(INP/'shared.npz') as shared:
        ix = shared['ids']
        assert len(ix)==64 and set(z.index[z.shared]) == set(ix)
        np.testing.assert_array_equal(z.loc[ix,'original_fold'],m.set_index('parent_key').loc[ix,'outer_fold'])
        compare = table(ROOT/'analysis/transfer/doses.tsv').set_index('parent_key').loc[ix].values
        src = m.set_index('parent_key').smiles.loc[ix]
        obs = table(BASE/'raw/external_HepaRG.tsv').groupby('parent_key').smiles.first().loc[ix]
        d = np.abs(np.log(compare) - np.log(shared['dose']))
        assert z.aligned.sum()==60
        assert z.loc[ix,'aligned'].eq((d.max(1)<=np.log(1.1)) & src.eq(obs)).all()
    print('Independent structure linking, source folds and concentrations verified.')
    return m, eligible


def validate_inputs(m, eligible):
    with np.load(BASE/'study/cache_inputs/HepaRG.npz') as data:
        ids = pd.Index(m.parent_key).get_indexer(data['ids'])
    assert min(ids)>=0
    assert not np.intersect1d(ids, eligible.pos).size
    checks = table(INP/'source_checks.tsv')
    assert len(checks)==25 and not checks.duplicated(['source','fold']).any()
    assert checks.max_error.lt(1e-6).all()
    for fold in range(1,6):
        blocks = m.loc[ids,'inner_'+str(fold)]
        with np.load(INP/f'test_{fold}.npz') as z:
            np.testing.assert_array_equal(z['ids'],eligible.index)
            for key in MODELS[3:]:
                assert z[key].shape==(93,835) and np.isfinite(z[key]).all()
        for r in (1,2):
            for excl in itertools.combinations('1234',r):
                with np.load(INP/'training'/f"{fold}_x{''.join(excl)}.npz") as z:
                    keep = ids[blocks.isin([int(v) for v in excl])]
                    np.testing.assert_array_equal(keep,z['idx'])
                    tr = ids[~blocks.isin([0]+[int(v) for v in excl])]
                    a, b = m.split_group.iloc[tr],m.split_group.iloc[keep]
                    assert not b.isin(a).any()
                    for key in MODELS[3:]:
                        assert z[key].shape==(len(keep),835) and np.isfinite(z[key]).all()
    print('Checked five external fits per family and 250 training matrices.')


def calculate(y, p, w):
    """Compute the pairwise AUROC and threshold-integrated AP with resampled weights."""
    order = np.argsort(-p, kind='stable')
    # Sum ties at every unique threshold. Reverse integration is independent
    # of the order of rows within the tied set.
    stops = np.r_[np.where(np.diff(p[order]))[0],len(p)-1]
    npos = (w*y)[:,order].cumsum(axis=1)[:,stops]
    n = w[:,order].cumsum(axis=1)[:,stops]
    nneg = n-npos
    newtp = np.diff(npos,axis=1,prepend=0)
    newfp = np.diff(nneg,axis=1,prepend=0)
    wprec = np.divide(npos,n,out=np.zeros_like(npos,dtype=float),where=n>0)
    good = (nneg[:,-1]>0)&(npos[:,-1]>0)
    s = np.full((len(w),2),np.nan)
    s[good,0] = ((newfp*(npos-.5*newtp)).sum(1)[good]/
                 (npos[good,-1]*nneg[good,-1]))
    s[good,1] = (newtp*wprec).sum(1)[good]/npos[good,-1]
    near(s[0],[roc_auc_score(y,p),average_precision_score(y,p)])
    return s


def assess(m, eligible):
    df = table(OUT/'external_folds.tsv.gz')
    sel = table(ROOT/'figure2/source_data/selections.tsv').query("setting=='HepaRG'").set_index(['assay','outer'])
    assert len(df)==93*3*5
    assert not df.duplicated(['parent_key','endpoint','source_fold']).any()
    assert df.max_structural_error.max()<1.e-5
    for (ep,f), d in df.groupby(['endpoint','source_fold']):
        assert set(d.parent_key)==set(eligible.index)
        if ep=='p53':
            assert d.selected.isna().all()
            continue
        assert d.structural_choice.eq(sel.loc[(ep,f),'structural']).all()
        key=sel.loc[(ep,f),'selected']
        assert d.selected.eq(key).all()
        for b in ['Q','QS']:
            np.testing.assert_array_equal(d[b+'+HV8'],d[b+'+H'+key])
    pred = table(OUT/'external_predictions.tsv')
    effect = table(OUT/'external_effects.tsv')
    assert len(effect)==232 and len(pred)==191
    expected = m.set_index('parent_key').loc[eligible.index,['ARE','MMP','p53']].stack().rename('call')
    obs = pred.set_index(['parent_key','endpoint'])
    assert obs.index.is_unique and obs.shape[0]==len(expected)
    np.testing.assert_array_equal(obs.y,expected.loc[obs.index])
    np.testing.assert_array_equal(pred.cluster,eligible.cluster.loc[pred.parent_key])
    np.testing.assert_array_equal(pred.matched,eligible.exact.loc[pred.parent_key])
    pcols = [v for v in pred if v in ('Q','QS') or '+H' in v]
    cal = df.groupby(['parent_key','endpoint'])[pcols].mean()
    near(cal.loc[obs.index].values,obs[pcols].values)
    assert pred.groupby('endpoint').y.sum().astype(int).to_dict()=={'ARE':13,'MMP':10,'p53':11}
    done = 0
    for pop,q in [('all',pred),('same',pred[pred.matched])]:
        ids = sorted(q.cluster.unique().astype(str))
        k = len(ids)
        draws = np.random.default_rng(618278).integers(k,size=(5000,k))
        w = np.vstack([np.ones(k,int),np.stack([np.bincount(a,minlength=k) for a in draws])])
        for ep,d in q.groupby('endpoint'):
            weights = w[:,pd.Index(ids).get_indexer(d.cluster.astype(str))]
            x={col:calculate(d.y.to_numpy(),d[col].to_numpy(),weights) for col in pcols if d[col].notna().any()}
            for r in effect[(effect.population==pop)&(effect.assay==ep)].itertuples():
                assert (r.n,r.active,r.groups) == (len(d),d.y.sum(),d.cluster.nunique())
                j = ['auroc','ap'].index(r.metric)
                baseline = x[r.reference][:,j]
                summary = x[r.reference+'+H'+r.source][:,j]
                gap = x[r.reference+'+HM'][:,j]-summary
                for name,z in [('baseline',baseline),('estimate',summary),('gain',summary-baseline),('measured_gap',gap)]:
                    arr=z[1:][np.isfinite(z[1:])]
                    assert len(arr)==getattr(r,name+'_B')
                    near([getattr(r,name+s) for s in ('','_lo','_hi')],[z[0],*np.percentile(arr,[2.5,97.5])])
                done+=1
    assert done==len(effect)
    print('Matched all classifier probabilities, 232 effects and their 5,000-draw intervals.')


if __name__ == '__main__':
    master, group = membership()
    validate_inputs(master,group)
    assess(master,group)
