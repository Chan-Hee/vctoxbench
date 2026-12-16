"""Compare rank recovery and toxicity on exactly the same chemical profiles.

Use only chemicals with labels and three separate cultures for testing.
Exposure models, readout training and panels are held fixed. Two landmark
cultures provide inputs, the third supplies the non-landmark reference.
"""
import os
import numpy as np
import pandas as pd
from numba import set_num_threads, config
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pathway_readout import (R, MODELS, CELLS, OUT, LABELS, SOURCES, Split,
                             build_stacker, original, panels, Resample, ci, aucs)
from rank_utils import recovery

BOOT = 2000
SEED = 309177
PAIRS = ('23', '13', '12')


def train(x, y):
    assert set(y) == {0, 1}
    return make_pipeline(StandardScaler(), LogisticRegression(
        solver='lbfgs', C=1., max_iter=3000)).fit(x, y)


def measured_predictions(cell, ep, ix):
    """Refit with all available training profiles. Rotate only the test measurements."""
    d = original(cell)
    idx = pd.Index(d['index'])
    ids = pd.Index(d['index'][d['complete']])
    scores = pd.DataFrame(index=ix, columns=['original', *PAIRS], dtype=float)
    with np.load(R / f'input/{cell}.npz') as a:
        tests = {p: a['X_' + p] for p in PAIRS}
    for outer in range(1, 6):
        s = Split(cell, ep, outer)
        fitted = build_stacker(s)
        chem = np.column_stack([fitted.pred[n] for n in fitted.ensemble['QS']])
        probs = pd.Series(index=s.tr, dtype=float)
        for j in range(1, 5):
            cols = panels(cell, outer, j)[0][1]
            tr, va = s.parts((j,))
            p = train(d['X_M'][idx.get_indexer(tr)][:, cols], s.y[tr])
            probs.loc[va] = p.predict_proba(d['X_M'][idx.get_indexer(va)][:, cols])[:, 1]
        assert probs.notna().all() and (idx.get_indexer(s.tr) >= 0).all()
        model = train(np.column_stack((chem[:len(s.tr)], probs.to_numpy())), s.y[s.tr])
        cols = panels(cell, outer, 0)[0][1]
        assay = train(d['X_M'][idx.get_indexer(s.tr)][:, cols], s.y[s.tr])
        selected = np.isin(s.test, ix)
        test = s.test[selected]
        assert (s.y[test] == -1).all() and (ids.get_indexer(test) >= 0).all()
        for k in scores.columns:
            values = (d['X_M'][idx.get_indexer(test)] if k == 'original'
                      else tests[k][ids.get_indexer(test)])
            prob = assay.predict_proba(values[:, cols])[:, 1]
            stack = np.column_stack((chem[len(s.tr):][selected], prob))
            assert scores.loc[test, k].isna().all()
            scores.loc[test, k] = model.predict_proba(stack)[:, 1]
    assert np.isfinite(scores.to_numpy()).all()
    return scores


def paired_chemicals():
    """Construct predictions without reading any test outcome."""
    rows = []
    for cell in CELLS:
        a = original(cell)
        keep = a['index'][a['complete']]
        for ep in LABELS:
            tests = np.concatenate([Split(cell, ep, k).test for k in range(1, 6)])
            idx = np.intersect1d(tests, keep)
            scores = measured_predictions(cell, ep, idx)
            rows.append(scores.rename_axis('idx').reset_index().assign(setting=cell, assay=ep))
    return pd.concat(rows, ignore_index=True)


def rank_scores(t, w, cell):
    ix = t.idx.to_numpy()
    total = np.zeros((len(SOURCES), len(w)))
    denom = np.zeros(len(w))
    with np.load(R / f'input/{cell}.npz') as a:
        pos = pd.Index(a['index'][a['complete']]).get_indexer(ix)
        assert pos.min() >= 0
        pred = {m: a['X_' + m][a['complete']][pos] for m in MODELS}
        refs = [a[f'Ref_{k}'][pos] for k in range(1, 4)]
        meas = [a['X_' + k][pos] for k in PAIRS]
    for fold in range(1, 6):
        keep = t.outer.to_numpy() == fold
        ww = np.ascontiguousarray(w[:, keep])
        size = ww.sum(1) * (np.count_nonzero(ww, axis=1) >= 2)
        denom += size
        use = panels(cell, fold, 0)[0][1]
        src = {k: v[keep][:, use] for k, v in pred.items()}
        for r, ref in enumerate(refs):
            src['M'] = meas[r][keep][:, use]
            res = recovery(ix[keep], {'target': ref[keep][:, use]}, src, ww,
                           strata=np.ones(keep.sum(), dtype=int))
            for j, tag in enumerate(SOURCES):
                total[j] += res[tag, 'target'].mean(axis=0) * size / 3
    assert denom[0] == len(ix) and denom.min() > 0
    return total / denom


def run():
    set_num_threads(min(config.NUMBA_NUM_THREADS, max(1, int(os.getenv('THREADS', '4')))))
    measured = paired_chemicals()
    saved = pd.read_table(OUT / 'pathway_oof.tsv.gz', float_precision='round_trip')
    d = measured.merge(saved, on=['idx', 'assay', 'setting'], validate='one_to_one')
    assert len(d) == len(measured) == 10207 and d.idx.nunique() == 1745 and d.split_group.nunique() == 1008
    np.testing.assert_allclose(d.original, d.QS_M_repeat16, atol=1e-11, rtol=0)
    d = d[['parent_key','idx','outer','assay','setting','split_group','y','QS',
           *['QS_' + k + '_repeat16' for k in SOURCES], *PAIRS]]
    d.to_csv(OUT / 'matched_scores.tsv.gz', sep='\t', index=False, compression={'method':'gzip','mtime':0})
    bootstrap = Resample(d.split_group, BOOT, seed=SEED)
    rows = []
    def report(cell, ep, n, ranks, gain):
        for j, source in enumerate(SOURCES):
            rows.append(dict(setting=cell, assay=ep, n=n, source=source,
                             **ci(ranks[j], 'rho'), **ci(ranks[-1] - ranks[j], 'rho_gap'),
                             **ci(gain[j, :, 0], 'delta_auroc'), **ci(gain[j, :, 1], 'delta_ap'),
                             **ci(gain[-1, :, 0] - gain[j, :, 0], 'auroc_gap'),
                             **ci(gain[-1, :, 1] - gain[j, :, 1], 'ap_gap')))
    arrays = []
    for cell in CELLS:
        ranks, gains = [], []
        for ep in LABELS:
            task = d[(d.setting == cell) & (d.assay == ep)].sort_values('idx').reset_index(drop=True)
            w = bootstrap(task.split_group)
            rank = rank_scores(task, w, cell)
            baseline = aucs(task.y, task.QS, w)
            z = [aucs(task.y, task['QS_' + m + '_repeat16'], w) for m in MODELS]
            z.append(np.mean([aucs(task.y, task[k], w) for k in PAIRS], axis=0))
            gain = np.stack(z) - baseline[None, :, :]
            report(cell, ep, len(task), rank, gain)
            ranks.append(rank)
            gains.append(gain)
        avg = np.mean(ranks, 0), np.mean(gains, 0)
        arrays.append(avg)
        report(cell, 'macro', d[d.setting == cell].idx.nunique(), *avg)
        print(cell, 'six paired tasks', flush=True)
    report('combined', 'macro', d.idx.nunique(), np.mean([q[0] for q in arrays], 0),
           np.mean([q[1] for q in arrays], 0))
    pd.DataFrame(rows).to_csv(OUT / 'matched_response.tsv', index=False, sep='\t')


if __name__ == '__main__':
    run()
