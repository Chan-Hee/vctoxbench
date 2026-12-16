"""Rebuild cross-fitted RNA assay scores for chemicals with complete cultures.

The frozen matrices and classical and graph fits come from benchmark/.
--rna points to the larger, separately materialised benchmark/rna directory
with the five fitted families. It is optional for downstream estimation.
Each query has been omitted from both the response and classifier fits.
"""
import argparse
from functools import lru_cache
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'biology'))
from pathway_readout import (readout as r, Split, groups, ids, MODELS, CELLS, LABELS,
                             build_stacker, BENCH, local_index)
from combine import qfams

DB = Path(os.environ.get('VC_ANALYSIS', HERE.parents[1] / 'analysis'))


@lru_cache(maxsize=2)
def availability():
    trip = pd.read_table(DB / 'results/culture_design.tsv')
    assert set(trip.position) == {1, 2, 3}
    for c, t in trip.groupby('context'):
        assert not t.duplicated(['parent_key','level','position']).any()
        assert t.groupby('parent_key').size().eq(9).all()
        assert t.groupby('plate').position.nunique().eq(1).all()
        assert t.groupby('culture').position.nunique().eq(1).all()
    assert len(trip) == 23157
    return {c: np.flatnonzero(np.isin(ids, t.parent_key.unique()))
            for c, t in trip.groupby('context')}


def fetch(s, model, omitted, which):
    marker = r.short[s.cohort]
    permitted = set(omitted) if omitted else {0}
    assert len(which) and set(s.fold[which]) <= permitted
    if model in MODELS[:3]:
        idx, values = r.read_x(marker + model)
    else:
        path = storage / 'main' / r.trained[model] / str(s.i) / r.key(omitted) / 'response.npz'
        idx, values = r.response_matrix(path, int(marker == 'F'))
        assert set(s.fold[idx]) == permitted
    answer = values[local_index(idx, which)]
    assert answer.shape == (len(which), 969) and np.isfinite(answer).all()
    return answer


def predict(s, source, order):
    # Training on another held-out block's fitted responses requires double
    # exclusions, including the block whose classifier is being calibrated.
    yhat = np.full(len(ids), np.nan)
    for j in (0, 1, 2, 3, 4):
        omit = (j,) if j else ()
        test = order[s.fold[order] == j]
        blocks = [k for k in s.blocks if k != j]
        ix = [order[s.fold[order] == k] for k in blocks]
        training = np.concatenate(ix)
        assert not np.intersect1d(groups[training], groups[test]).size
        assert not np.intersect1d(groups[training], groups[s.test]).size
        permutations = np.argsort(training)
        x = np.concatenate([fetch(s, source, omit+(k,), a)
                            for k,a in zip(blocks, ix)])
        score = r.logit(x[permutations], s.y[training[permutations]],
                        fetch(s, source, omit, test))
        assert np.isnan(yhat[test]).all()
        yhat[test] = score
    assert np.isfinite(yhat[order]).all()
    return yhat[order]


def job(which):
    cell, outer = which
    records = []
    selected = availability()[cell]
    for ep in LABELS:
        s = Split(cell, ep, outer)
        t = build_stacker(s)
        assert np.all(s.y[s.test] == -1)
        paired = np.isin(t.order, selected)
        pos = t.order[paired]
        assert np.all(s.fold[pos] == t.source[paired])
        frame = pd.DataFrame(dict(context=cell, endpoint=ep, outer_fold=outer,
                                  parent_key=ids[pos], idx=pos, block=s.fold[pos]))
        for k in qfams:
            frame[k] = t.pred[k][paired]
        for k in MODELS:
            frame[k] = predict(s, k, pos)
        q = frame.block != 0
        assert len(q) and q.any() and (~q).any()
        assert not set(groups[pos[q]]) & set(groups[pos[~q]])
        records.append(frame)
    return pd.concat(records, ignore_index=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rna', type=Path, default=BENCH / 'rna')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('-j', type=int, default=2)
    args = ap.parse_args()
    storage = args.rna.resolve()
    if args.output.exists() or sys.flags.optimize:
        raise ValueError('Choose a fresh output path and keep assertions enabled.')
    tasks = [(c, i) for c in CELLS for i in range(1, 6)]
    with mp.get_context('fork').Pool(args.j, maxtasksperchild=1) as pool:
        blocks = []
        for part in pool.imap(job, tasks):
            print(part.context.iloc[0], part.outer_fold.iloc[0], len(part), flush=True)
            blocks.append(part)
    scores = pd.concat(blocks, ignore_index=True)
    assert len(scores) == 51035
    assert (scores.block == 0).sum() == 10207
    assert scores.groupby(['context', 'endpoint','parent_key']).size().eq(5).all()
    assert not scores.duplicated(['context','endpoint','outer_fold','parent_key']).any()
    assert np.isfinite(scores[qfams + MODELS]).all().all()
    scores.to_csv(args.output, index=False, sep='\t',
                  compression={'method':'gzip','mtime':0})
    print('Wrote',len(scores),'rows of classifier predictions before calibration.')
