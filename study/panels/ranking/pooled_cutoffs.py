"""Sensitivity of screening to using one threshold across outer test folds.

Each compound keeps its own held-out scores. Pool only within one task.
The default in Fig. 6 allocates tests within folds to keep independently
calibrated model scores on their original scales.
"""
import numpy as np
import pandas as pd
from rerank import OUT, ci, load, scores, weights
from sampling import simulate

FRACTIONS = (2, 5, 10, 15, 20, 25, 30)


def priority(chemicals, score):
    return np.lexsort((chemicals['hash'].values, -chemicals[score].to_numpy()))


def explicit(order, multiplicities, active, k):
    """Materialise a single resampled population and rank just its candidates."""
    rows = np.repeat(order[0], multiplicities[order[0]])
    half = k // 2
    keep, consider = rows[:half], rows[half:half+k]
    n = k - half
    found = np.empty(len(order), int)
    for j, ix in enumerate(order):
        rank = np.argsort(ix)
        selected = consider[np.argsort(rank[consider], kind='stable')[:n]]
        found[j] = active[keep].sum() + active[selected].sum()
        assert len(keep) + len(selected) == k
    return found


def run():
    data = load()
    groups, draw = weights(data.split_group, 20261221)
    arms = scores(data, 'all')
    names = list(arms)
    assert names[0] == 'structure' and len(names) == 12
    selected = names.index('eight')
    task = {}

    def collect(context, assay, pc, tests, hits, rates):
        for j, name in enumerate(names):
            yield dict(context=context, endpoint=assay, percent=pc, arm=name,
                       tests=tests, hits=int(hits[j]), net=int(hits[j]-hits[0]),
                       **ci(rates[:, j], 'rate'),
                       **ci(rates[:, j]-rates[:, 0], 'gain'),
                       **ci(rates[:, j]-rates[:, selected], 'vs_eight'))

    for (context, assay), rows in data.groupby(['context', 'endpoint']):
        assert rows.parent_key.is_unique and rows.outer_fold.nunique() == 5
        idx = groups.get_indexer(rows.split_group)
        assert idx.min() >= 0
        w = np.ascontiguousarray(draw[:, idx])
        y = rows.y.to_numpy('i8')
        order = np.stack([priority(rows, col) for col in arms.values()])
        assert np.isfinite(rows[list(arms.values())].values).all()
        for pc in FRACTIONS:
            k = (pc * w.sum(1) + 99) // 100
            assert k.min() > 0
            hits, _, used = simulate(w, y, order, k, np.zeros(1))
            assert np.array_equal(used, k)
            for b in (0, 24, 615, 4250):
                np.testing.assert_array_equal(hits[b], explicit(order, w[b], y, k[b]))
            task[(context, assay, pc)] = (int(k[0]), hits[0], hits * 100.0 / k[:, None])

    result = []
    for key, value in task.items():
        result.extend(collect(*key, *value))
    for pc in FRACTIONS:
        terms = [t for key, t in task.items() if key[2] == pc]
        assert len(terms) == 12
        tests, hits, rate = zip(*terms)
        result.extend(collect('all', 'mean', pc, sum(tests), np.sum(hits, 0), np.mean(rate, 0)))
    res = pd.DataFrame(result)
    assert len(res) == 13 * len(names) * len(FRACTIONS)
    assert not res.duplicated(['context','endpoint','percent','arm']).any()
    res.to_csv(OUT / 'pooled_cutoffs.tsv', sep='\t', index=False)
    q = res.query("context == 'all' and arm in ['structure', 'eight', 'measured']")
    print(q[['percent','arm','tests','hits','gain','gain_lo','gain_hi',
             'vs_eight','vs_eight_lo','vs_eight_hi']].round(4).to_string(index=False))


if __name__ == '__main__':
    run()
