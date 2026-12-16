"""Test pathway-based readouts under the original scaffold and calibration splits.

A fixed panel of 62 pathways, the 16 most repeatable training pathways and
50 size- and collection-matched samples. The selection step is re-run inside
each calibration split before scoring that block. No classifier is selected
based on the new comparisons.
"""
import argparse
from functools import lru_cache
import itertools
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from repeatability import R, BENCH, CELLS, MODELS, OUT, Resample, ci, pathway_order
from inference import aucs

for name in ['PR', 'MS', 'DD']:
    os.environ.pop(name, None)
sys.path.insert(0, str(BENCH / 'src'))
import readout
import combine
from combine import Split, Stacker, logit, local_index, groups, key, folds, ids

SOURCES = [*MODELS, 'M']
PANEL_NAMES = ['all62', 'repeat16']
BASELINES = ['Q', 'QS']
N_RANDOM = 50
SEED = 309174
LABELS = ['LDH', 'Ames', 'ARE', 'MMP', 'AhR', 'ERa']


@lru_cache(maxsize=2)
def original(cell):
    with np.load(R / ('input/' + cell + '.npz')) as x:
        return {k: x[k] for k in ['index', 'complete', 'names', 'collection',
                                   'Ref_1', 'Ref_2', 'Ref_3', *['X_' + m for m in SOURCES]]}


@lru_cache(maxsize=22)
def nested(cell, outer, block):
    if not block:
        a = original(cell)
        ix = a['index']
        return ix, {m: a['X_' + m] for m in MODELS[3:]}
    with np.load(R / f'input/nested/{outer}_{key(block)}.npz') as x:
        ix = x[cell + '_index']
        assert np.array_equal(np.unique(ix), ix)
        assert set(np.unique(folds[ix, outer])) == set(block)
        assert not np.isin(ix, np.flatnonzero(folds[:, outer] == 0)).any()
        return ix, {m: x[cell + '_' + m] for m in MODELS[3:]}


def matrix(s, source, block, ix):
    a = original(s.cohort)
    if source == 'M' or source in MODELS[:3]:
        indices, values = a['index'], a['X_' + source]
    else:
        indices, d = nested(s.cohort, s.i, tuple(sorted(block)))
        values = d[source]
    assert set(s.fold[ix]).issubset(set(block) or {0})
    return values[local_index(indices, ix)]


@lru_cache(maxsize=50)
def panels(cell, outer, inner):
    a = original(cell)
    ix = a['index'][a['complete']]
    mask = (folds[ix, outer] != 0) & (folds[ix, outer] != inner)
    assert not np.intersect1d(groups[ix[mask]], groups[ix[~mask]]).size
    ref = [a[f'Ref_{j}'][mask] for j in (1, 2, 3)]
    _, rank, bins = pathway_order(ref, a['names'].astype(str))
    top = bins == 0
    selected = [np.arange(62), np.flatnonzero(top)]
    # Hold the matched null permutation order constant across folds, sources and assays.
    # Only the two training-side collection sizes may vary across partitions.
    rng = np.random.default_rng(SEED)
    pools = [np.flatnonzero(a['collection'] == k) for k in np.unique(a['collection'])]
    for _ in range(N_RANDOM):
        c = np.sort(np.concatenate([rng.permutation(g)[:top[g].sum()] for g in pools]))
        assert len(c) == len(np.unique(c)) == 16
        selected.append(c)
    return selected, int(mask.sum()), rank


def build_stacker(s):
    # Recompute structural scores from the single and double exclusions. Give
    # both modules a per-fit scratch file, leaving the benchmark read-only.
    with tempfile.TemporaryDirectory() as tmp:
        def target(split, branch):
            assert branch == 'chemical'
            return Path(tmp) / (split.key + '.npz')
        with patch.object(readout, 'outpath', target), patch.object(combine, 'outpath', target):
            readout.read_chemical(s)
            t = Stacker(s, ['chemical'])
    t.choose()
    for b in BASELINES:
        t.add(b)
    return t


def fit_one(job):
    cell, ep, outer = job
    s = Split(cell, ep, outer)
    t = build_stacker(s)
    assert np.all(s.y[s.test] == -1)
    n = len(s.tr)
    pos = pd.Index(t.order)
    assert np.array_equal(t.order[:n], s.tr)
    structures = {b: np.column_stack([t.pred[v] for v in t.ensemble.get(b, [b])])
                  for b in BASELINES}
    full = np.empty((len(SOURCES), len(BASELINES), N_RANDOM + 2, len(s.test)))
    for m, source in enumerate(SOURCES):
        responses = np.full((N_RANDOM + 2, len(t.order)), np.nan)
        for j in range(5):
            dropped = (j,) if j else ()
            train, query = s.parts(dropped)
            assert s.y[train].min() >= 0
            columns, _, _ = panels(cell, outer, j)
            blocks = [k for k in s.blocks if k != j]
            rows = np.concatenate([s.blocks[k] for k in blocks])
            assert np.array_equal(np.sort(rows), train)
            x = np.concatenate([matrix(s, source, (*dropped, k), s.blocks[k])
                                for k in blocks])[np.argsort(rows)]
            xt = matrix(s, source, dropped, query)
            ix = pos.get_indexer(query)
            assert (ix >= 0).all() and np.isnan(responses[:, ix]).all()
            for a, sub in enumerate(columns):
                responses[a, ix] = logit(x[:, sub], s.y[train], xt[:, sub])
        assert np.isfinite(responses).all()
        for k, b in enumerate(BASELINES):
            for a, predictions in enumerate(responses):
                features = np.column_stack((structures[b], predictions))
                full[m, k, a] = logit(features[:n], s.y[s.tr], features[n:])
    return job, s.test, t.scores, full


def fit_all(work, jobs):
    tasks = list(itertools.product(CELLS, LABELS, range(1, 6)))
    # Store all new predictions before joining the test outcomes.
    with mp.get_context('fork').Pool(jobs) as pool:
        for i, (task, idx, base, scores) in enumerate(pool.imap_unordered(fit_one, tasks), 1):
            np.savez(work / ('_'.join(map(str, task)) + '.npz'), index=idx, **base, augmented=scores)
            print(i, len(tasks), *task, flush=True)
    checks = []
    for cell, outer, inner in itertools.product(CELLS, range(1, 6), range(5)):
        cols, n, rank = panels(cell, outer, inner)
        data = original(cell)
        for k, name in enumerate(data['names']):
            checks.append(dict(setting=cell, outer=outer, inner=inner, n=n, pathway=name, rank=rank[k],
                               selected=k in cols[1], random_count=sum(k in c for c in cols[2:])))
    pd.DataFrame(checks).to_csv(OUT / 'score_panels.tsv', sep='\t', index=False)


def evaluate(work):
    d = pd.read_table(R.parent / 'ranking/input/outer.tsv.gz', float_precision='round_trip')
    assert len(d) == 11097 and d.parent_key.nunique() == 1839
    boot = Resample(d.split_group, 2000, seed=309175)
    raw, random, blocks = [], [], []
    for cell, ep in itertools.product(CELLS, LABELS):
        observed = d.query('setting == @cell and assay == @ep').set_index('idx')
        observed = observed.sort_values('outer', kind='stable')
        estimates, actual, ix = [], [], []
        for outer in range(1, 6):
            with np.load(work / f'{cell}_{ep}_{outer}.npz') as z:
                idx = z['index']
                ix.extend(idx)
                assert (observed.loc[idx, 'outer'] == outer).all()
                assert np.array_equal(observed.loc[idx, 'parent_key'], ids[idx])
                for b in BASELINES:
                    np.testing.assert_allclose(observed.loc[idx, b], z[b], rtol=0, atol=1.e-11)
                estimates.append(z['augmented'])
        assert len(ix) == len(set(ix)) == len(observed)
        t = observed.loc[ix]
        y = t.y.to_numpy()
        w = boot(t.split_group)
        f = np.concatenate(estimates, axis=3)
        output = t[['parent_key', 'outer', 'split_group', 'y', 'setting', 'assay', 'Q', 'QS']].reset_index()
        all_methods = np.empty((len(BASELINES), len(SOURCES), 4, len(w), 2))
        for k, b in enumerate(BASELINES):
            base = aucs(y, t[b], w)
            for j, source in enumerate(SOURCES):
                truth = aucs(y, t[b + '_' + source], w)
                all_methods[k, j, :2] = base, truth
                for q, panel in enumerate(PANEL_NAMES):
                    values = f[j, k, q]
                    output[f'{b}_{source}_{panel}'] = values
                    all_methods[k, j, q + 2] = aucs(y, values, w)
                for draw, value in enumerate(f[j, k, 2:], 1):
                    rho = aucs(y, value, w[:1])[0] - base[0]
                    random.append(dict(setting=cell, assay=ep, reference=b, source=source,
                                       sample=draw, delta_auroc=rho[0], delta_ap=rho[1]))
        blocks.append(all_methods)
        raw.append(output)
    pd.concat(raw).to_csv(OUT / 'pathway_oof.tsv.gz', sep='\t', index=False,
                          compression={'method': 'gzip', 'mtime': 0})
    random = pd.DataFrame(random)
    random.to_csv(OUT / 'pathway_random.tsv', sep='\t', index=False)
    blocks = np.stack(blocks).reshape(2, 6, len(BASELINES), len(SOURCES), 4, 2001, 2)
    summary = []
    for i, cell in enumerate([*CELLS, 'combined']):
        for q, ep in enumerate([*LABELS, 'macro']):
            if cell == 'combined' and ep != 'macro':
                continue
            z = blocks.mean(0) if cell == 'combined' else blocks[i]
            z = z.mean(0) if ep == 'macro' else z[q]
            sub = random if cell == 'combined' else random[random.setting.eq(cell)]
            if ep != 'macro':
                sub = sub[sub.assay.eq(ep)]
            for k, b in enumerate(BASELINES):
                for j, src in enumerate(SOURCES):
                    sample = sub[(sub.reference == b) & (sub.source == src)].groupby('sample')
                    for h, metric in enumerate(('auroc', 'ap')):
                        nulls = sample['delta_' + metric].mean().to_numpy()
                        assert len(nulls) == N_RANDOM
                        base, genes, full, top = z[k, j, :, :, h]
                        summary.append(dict(setting=cell, assay=ep, reference=b, source=src, metric=metric,
                            baseline=base[0], **ci(genes - base, 'genes'), **ci(full - base, 'all62'),
                            **ci(top - base, 'repeat16'), **ci(top - full, 'vs62'), **ci(top - genes, 'vs969'),
                            null_median=np.median(nulls), null_min=nulls.min(), null_max=nulls.max(),
                            null_as_large=(nulls >= top[0] - base[0]).sum()))
    pd.DataFrame(summary).to_csv(OUT / 'pathway_utility.tsv', sep='\t', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-j', type=int, default=2)
    p.add_argument('--work', type=Path, help='Keep the unlabelled scores in an empty directory.')
    arg = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if arg.j < 1 or not __debug__:
        raise ValueError('Use positive jobs and enable assertions.')
    if arg.work:
        arg.work.mkdir(parents=True, exist_ok=True)
        if any(arg.work.iterdir()):
            raise ValueError('Output directory must be empty.')
        fit_all(arg.work, arg.j)
        evaluate(arg.work)
    else:
        with tempfile.TemporaryDirectory() as temp:
            fit_all(Path(temp), arg.j)
            evaluate(Path(temp))
