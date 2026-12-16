"""Does rank recovery improve for pathways that repeat across training cultures?

Inputs never include assay calls. The pathway groups are fixed by non-landmark
measurements outside each outer fold. Their evaluation uses held-out parents.
Bootstrap inference is conditional on the fitted models and the training lists.
"""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads
from scipy.stats import rankdata, spearmanr

from inputs import R, CELLS, MODELS
from rank_utils import recovery
sys.path.insert(0, str(R.parent))
from inference import Resample, ci

B = 2000
SEED = 713045
SUMMARY = ['all', 'top16', 'next16', 'next15', 'last15', 'rest46', 'top_minus_rest']
SOURCE = ['Repeat', 'M2', *MODELS, 'Mean8']
BENCH = Path(os.environ.get('VC_BENCHMARK', R.parents[1] / 'benchmark'))
OUT = R / 'results'


def concordance(a, b):
    """Column-wise Spearman correlation, counting uninformative ranks as zero."""
    x, y = (rankdata(t, axis=0) - (1 + len(t)) / 2 for t in (a, b))
    den = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    return np.divide((x * y).sum(0), den, out=np.zeros_like(den), where=den > 0)


def pathway_order(training, names):
    """Only the three training measurements of the non-landmark genes enter here."""
    assert len(training) == 3
    rho = np.mean([concordance(t, training[i - 1]) for i, t in enumerate(training)], axis=0)
    ranks = np.argsort(np.lexsort((names, -rho)))
    bins = np.searchsorted([16, 32, 47], ranks, side='right')
    np.testing.assert_array_equal(np.bincount(bins), [16, 16, 15, 15])
    return rho, ranks + 1, bins


def score_fold(refs, measured, preds, weights, idx):
    # Three non-landmark pairs are compared once each. A different reference
    # culture is reserved at each rotation for both measured and model scores.
    total = np.zeros((10, 62, len(weights)), dtype=float)
    for r, ref in enumerate(refs):
        tests = {'Repeat': refs[r - 1], 'M2': measured[r], **preds}
        rr = recovery(idx, {'non_landmarks': ref}, tests, weights, strata=np.ones(len(idx), int))
        for i, key in enumerate(tests):
            values = rr[key, 'non_landmarks']
            total[i] += values / 3
            np.testing.assert_allclose(values[:, 0], concordance(ref, tests[key]), atol=5e-13)
    return np.concatenate((total, total[2:].mean(0, keepdims=True)), axis=0)


def summarize(df, cell, level, values):
    for j, label in enumerate(SUMMARY):
        for k, source in enumerate(SOURCE):
            x = values[j, k]
            df.append(dict(setting=cell, level=level, group=label, source=source,
                           **ci(x, 'rho'), **ci(values[j, 1] - x, 'M2_minus_source')))


def fold_data(s, a, c, col, model):
    if col is None:
        return a['X_' + model][s] if model in MODELS else a[model]
    return a['D_' + model][s, col] if model in MODELS else c[model][:, col]


def evaluate(exclusion=False):
    suffix = '_omit' if exclusion else ''
    set_num_threads(min(config.NUMBA_NUM_THREADS, max(1, int(os.getenv('THREADS', '4')))))
    parents = pd.read_table(BENCH / 'study/analysis/panel/compounds.tsv',
                            usecols=['parent_key', 'split_group', 'outer_fold'], keep_default_na=False)
    assert parents.parent_key.is_unique and parents.groupby('split_group').outer_fold.nunique().max() == 1
    panels, included = {}, {}
    for cell in CELLS:
        with np.load(R / f'input/{cell}.npz') as inputs:
            idx = inputs['index'][inputs['complete']]
            base = parents.iloc[idx].copy()
            biggest = base.split_group.value_counts().idxmax()
            assert biggest == 'c1ccccc1'
            included[cell] = (base.split_group != biggest).to_numpy() if exclusion else np.ones(len(idx), bool)
            panels[cell] = base[included[cell]]
    bootstrap = Resample(pd.concat(panels.values()).split_group, B, seed=SEED)
    all_results, tables, folds = {}, [], []
    labels = {None: 'integrated', 0: '1', 1: '10', 2: '100'}
    for cell in CELLS:
        panel = panels[cell]
        weights = bootstrap(panel.split_group)
        with np.load(R / f'input/{cell}.npz') as a, np.load(R / f'input/{cell}_cultures.npz') as c:
            names, s = a['names'].astype(str), a['complete']
            idx = panel.index.to_numpy()
            assert np.array_equal(idx, c['index'][included[cell]]) and np.array_equal(names, c['names'])
            assert len(np.unique(names)) == 62
            for col, label in labels.items():
                scores = {k: fold_data(s, a, c, col, k)[included[cell]]
                          for k in [*MODELS, 'Ref_1', 'Ref_2', 'Ref_3', 'X_23', 'X_13', 'X_12']}
                ref = [scores['Ref_' + j] for j in '123']
                out = np.zeros((7, len(SOURCE), B + 1))
                denominator = np.zeros(B + 1)
                for fold in range(1, 6):
                    test = panel.outer_fold.to_numpy() == fold
                    train = ~test
                    assert not set(panel.split_group[test]).intersection(panel.split_group[train])
                    tr, rank, bins = pathway_order([x[train] for x in ref], names)
                    ref_te = [x[test] for x in ref]
                    m_te = [scores['X_' + k][test] for k in ('23', '13', '12')]
                    pred_te = {k: scores[k][test] for k in MODELS}
                    w = np.ascontiguousarray(weights[:, test])
                    assert test.sum() >= 2
                    effective = w.sum(1) * (np.count_nonzero(w, axis=1) >= 2)
                    denominator += effective
                    z = score_fold(ref_te, m_te, pred_te, w, idx[test])
                    if test.sum() >= 20:
                        assert abs(spearmanr(ref_te[0][:, 0], ref_te[1][:, 0]).statistic -
                               concordance(ref_te[0], ref_te[1])[0]) < 1e-11
                    for j, name in enumerate(names):
                        folds.append(dict(setting=cell, level=label, fold=fold, n_train=train.sum(),
                                          n_held=test.sum(), test_groups=panel.split_group[test].nunique(),
                                          valid_draws=(effective[1:] > 0).sum(), pathway=name, training_rho=tr[j],
                                          rank=rank[j], group=SUMMARY[1 + bins[j]],
                                          **dict(zip(SOURCE, z[:, j, 0]))))
                    masks = [np.ones(62, bool), *(bins == k for k in range(4)), bins != 0]
                    for i, mask in enumerate(masks):
                        out[i] += z[:, mask].mean(1) * effective
                assert denominator[0] == len(panel) and denominator.min() > 0
                out /= denominator
                out[-1] = out[1] - out[5]
                np.testing.assert_allclose(out[0], (16 * out[1] + 46 * out[5]) / 62, atol=2e-13)
                summarize(tables, cell, label, out)
                all_results[cell, label] = out
                print(cell, label, 'complete', flush=True)
    for label in labels.values():
        summarize(tables, 'combined', label, np.mean([all_results[k, label] for k in CELLS], axis=0))
    df = pd.DataFrame(tables)
    check = pd.read_table(R / 'input/aggregate_reference.tsv')
    x = df.query("level == 'integrated' and group == 'all'").merge(
        check[['cell','source','rho']], left_on=['setting','source'], right_on=['cell','source'],
        validate='one_to_one')
    assert len(x) == 27
    if not exclusion:
        np.testing.assert_allclose(x.rho_x, x.rho_y, atol=3e-12, rtol=0)
        print('Verified 27 integrated coefficients against the independent reference analysis.')
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f'repeatability{suffix}.tsv', sep='\t', index=False)
    pd.DataFrame(folds).to_csv(OUT / f'repeatability_paths{suffix}.tsv', sep='\t', index=False)


if __name__ == '__main__':
    evaluate()
    evaluate(exclusion=True)
