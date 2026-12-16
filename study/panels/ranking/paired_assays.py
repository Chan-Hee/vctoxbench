"""Exploratory paired versus separate follow-up of ARE and MMP.

Trade-offs use fully adjudicated compounds. The joint policy adds two
out-of-fold scores and spends two tests per selected chemical. Each strategy
gets the same capacity in each assay. The archived benchmark is unchanged.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

from rerank import load, scores
from sampling import quota
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Resample, ci

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
ASSAYS = ('ARE', 'MMP')
CELLS = ('HepaRG', 'MCF7')
ARM = scores(None, 'all')
ARM.pop('broad')
B = 5000
SEED = 713075
METRICS = ('calls', 'chemicals', 'detected', 'double_hits', 'single_hits', 'dual_origin',
           'profiles', 'dual_tests')


def audit_original(data):
    """Recount changes in the original endpoint lists before changing eligibility."""
    calls = data.pivot_table(index='parent_key', columns='endpoint', values='y', aggfunc='first')
    assert data.groupby(['parent_key', 'endpoint']).y.nunique().max() == 1
    summary = []
    for (cell, assay, fold), block in data.groupby(['context', 'endpoint', 'outer_fold']):
        if assay not in ASSAYS:
            continue
        other = ASSAYS[int(assay == 'ARE')]
        status = block.parent_key.map(calls[other]).fillna(-1).astype(int).to_numpy()
        K = int(block.take_baseline_all.sum())
        order = np.lexsort((block['hash'], -block.QS_all))
        lock = K // 2
        fixed, near = order[:lock], order[lock:lock + K]
        base = np.argsort(order) < K
        np.testing.assert_array_equal(base, block.take_baseline_all)
        for name, column in ARM.items():
            ranks = np.lexsort((block['hash'].to_numpy()[near], -block[column].to_numpy()[near]))
            take = np.zeros(len(block), bool)
            take[np.r_[fixed, near[ranks[:K - lock]]]] = True
            if name == 'measured':
                np.testing.assert_array_equal(take, block.take_measured_all)
            if name == 'structure':
                np.testing.assert_array_equal(take, base)
            assert take.sum() == K
            active = block.y.to_numpy().astype(bool)
            for x in (-1, 0, 1):
                match = active & (status == x)
                summary.append(dict(setting=cell, assay=assay, fold=fold, source=name, other_call=x,
                                    original=int((match & base).sum()), final=int((match & take).sum()),
                                    added=int((match & take & ~base).sum()),
                                    lost=int((match & base & ~take).sum())))
    audit = pd.DataFrame(summary)
    obs = audit[audit.source == 'measured'].groupby('other_call')[['added', 'lost']].sum()
    np.testing.assert_array_equal(obs.values, [[23, 5], [11, 5], [23, 18]])
    assert audit.groupby('source').original.sum().eq(299).all()
    assert audit.query("source == 'eight'").final.sum() == 298
    audit.to_csv(OUT / 'paired_turnover.tsv', index=False, sep='\t')


def make_orders(scores, keys):
    """Each order is determined before looking at assay status."""
    assert np.isfinite(scores).all() and 0 <= scores.min() and scores.max() <= 1
    return np.asarray([[np.lexsort((keys, -col)) for col in z.T]
                       for z in (scores[0], scores[1], scores.sum(axis=0))], dtype=np.int32)


@njit(cache=True)
def choose(order, w, slots):
    """Return copy counts for the test list and candidate window of one task."""
    selections = np.zeros_like(order)
    eligible = np.zeros(len(w), dtype=np.int32)
    lower, seen = slots // 2, 0
    for i in order[0]:
        end = seen + w[i]
        selections[0, i] = max(0, min(end, lower) - seen)
        eligible[i] = max(0, min(end, lower + slots) - max(seen, lower))
        seen = end
        if seen >= lower + slots:
            break
    for j in range(1, len(order)):
        selections[j] = selections[0]
    for j in range(len(order)):
        free = slots - lower
        for i in order[j]:
            add = min(eligible[i], free)
            selections[j, i] += add
            free -= add
            if free == 0:
                break
        assert free == 0
    return selections, eligible


@njit(cache=True)
def count_draws(orders, w, slots, y):
    out = np.zeros((len(w), 2, orders.shape[1], 8), dtype=np.int32)
    for b in range(len(w)):
        k = slots[b]
        if k == 0:
            continue
        a, ha = choose(orders[0], w[b], k)
        m, hm = choose(orders[1], w[b], k)
        both, hb = choose(orders[2], w[b], k)
        for joint in range(2):
            for j in range(orders.shape[1]):
                x = out[b, joint, j]
                total = 0
                for i in range(len(y)):
                    aa = both[j, i] if joint else a[j, i]
                    mm = both[j, i] if joint else m[j, i]
                    total += aa + mm
                    pos_a, pos_m = aa * y[i, 0], mm * y[i, 1]
                    x[0] += pos_a + pos_m
                    x[1] += max(aa, mm)
                    x[2] += max(pos_a, pos_m)
                    x[3] += min(pos_a, pos_m)
                    x[4] += abs(pos_a - pos_m)
                    x[5] += (aa + mm) * y[i, 0] * y[i, 1]
                    if j > 0:
                        x[6] += hb[i] if joint else max(ha[i], hm[i])
                    x[7] += min(aa, mm)
                assert total == 2 * k and x[1] + x[7] == total
                assert x[2] + x[3] == x[0] and x[4] + x[3] == x[2]
    return out


def direct(orders, weights, slots):
    """Reference implementation for the original lists and selected bootstrap draws."""
    lists = []
    for matrix in orders:
        copies = np.repeat(matrix[0], weights[matrix[0]].astype(int))
        locked, candidates = copies[:slots//2], copies[slots//2:slots//2 + slots]
        take = []
        for order in matrix:
            pos = np.argsort(order)
            reranked = candidates[np.argsort(pos[candidates], kind='stable')]
            pick = np.r_[locked, reranked[:slots - slots//2]]
            assert len(pick) == slots
            take.append(np.bincount(pick, minlength=len(weights)))
        lists.append(np.asarray(take))
    return np.stack(lists)


def evaluate(data, ids, cell, cohort, resample, details):
    key = ['parent_key', 'outer_fold', 'split_group', 'hash']
    d = data[data.context.eq(cell) & data.parent_key.isin(ids) & data.endpoint.isin(ASSAYS)]
    tabs = [d[d.endpoint.eq(ep)].set_index(key).sort_index() for ep in ASSAYS]
    assert tabs[0].index.equals(tabs[1].index) and len(tabs[0]) == len(ids)
    df = tabs[0].index.to_frame(index=False)
    folds = df.outer_fold.to_numpy()
    scores = np.stack([a[list(ARM.values())].to_numpy() for a in tabs])
    y = np.stack([a.y.to_numpy() for a in tabs], axis=1).astype('i4')
    w = resample(df.split_group)
    slots = quota(np.stack([w[:, folds == f].sum(1) for f in range(1, 6)], axis=1))
    z = np.zeros((len(w), 2, len(ARM), len(METRICS)), dtype=np.int32)
    for f in range(1, 6):
        s = folds == f
        if not s.any():
            assert not slots[:, f - 1].any()  # omission can empty an entire fold
            continue
        orders = make_orders(scores[:, s], df['hash'].to_numpy()[s])
        local = np.ascontiguousarray(w[:, s])
        k = slots[:, f-1].copy()
        labels = np.ascontiguousarray(y[s])
        v = count_draws(orders, local, k, labels)
        z += v
        for i in (0, 12, 140, 2026, 4065):
            selected = direct(orders, local[i], k[i])
            a, b, c = selected
            for t, (sa, sm) in enumerate(((a, b), (c, c))):
                np.testing.assert_array_equal(v[i, t, :, 0], sa @ labels[:, 0] + sm @ labels[:, 1])
                np.testing.assert_array_equal(v[i, t, :, 1], np.maximum(sa, sm).sum(1))
                np.testing.assert_array_equal(v[i, t, :, 3], np.minimum(
                    sa * labels[:, 0], sm * labels[:, 1]).sum(1))
                if i == 0:
                    for j, source in enumerate(ARM):
                        record = df.loc[s, ['parent_key', 'outer_fold']].reset_index(drop=True)
                        details.append(record.assign(setting=cell, sample=cohort, source=source,
                                       policy=['separate', 'joint'][t], slots=k[0],
                                       ARE=labels[:, 0], MMP=labels[:, 1],
                                       chosen_ARE=sa[j], chosen_MMP=sm[j]))
    return z, 2 * slots.sum(1)


def summarize(cohort, cell, n, z, tests, rows):
    rate = z * 100. / tests[:, None, None, None]
    for k, label in enumerate(('separate', 'joint')):
        for j, method in enumerate(ARM):
            for m, metric in enumerate(METRICS):
                q = rate[:, k, j, m]
                change = rate[:, 1, j, m] - rate[:, 0, j, m]
                delta = change - rate[:, 1, 0, m] + rate[:, 0, 0, m]
                rows.append(dict(sample=cohort, setting=cell, n=n, n_tests=tests[0], policy=label,
                                 source=method, metric=metric, observed=z[0, k, j, m],
                                 **ci(q, 'rate'), **ci(q - rate[:, k, 0, m], 'gain'),
                                 **ci(change, 'joint_minus_separate'),
                                 **ci(delta, 'change_in_gain')))


def run():
    data = load()
    audit_original(data)
    sets = [set(data.loc[data.context.eq(c) & data.endpoint.eq(e), 'parent_key'])
            for c in CELLS for e in ASSAYS]
    shared = set.intersection(*sets)
    assert len(shared) == 582
    s = data[data.parent_key.isin(shared)]
    assert s.groupby('parent_key').size().min() >= 4
    assert s.groupby('parent_key').split_group.nunique().max() == 1
    reduced = set(s.loc[s.split_group != 'c1ccccc1', 'parent_key'])
    cohorts = dict(common=[shared, shared], omit=[reduced, reduced],
                   complete=[sets[0] & sets[1], sets[2] & sets[3]])
    rows, details = [], []
    for name, lists in cohorts.items():
        resample = Resample(data[data.parent_key.isin(set.union(*lists))].split_group, B, seed=SEED)
        values, totals = [], []
        for cell, names in zip(CELLS, lists):
            z, tests = evaluate(data, names, cell, name, resample, details)
            summarize(name, cell, len(names), z, tests, rows)
            values.append(z)
            totals.append(tests)
        if name != 'complete':
            np.testing.assert_array_equal(totals[0], totals[1])
            summarize(name, 'combined', len(lists[0]), np.mean(values, axis=0), totals[0], rows)
        else:
            mean_rates = np.mean([v / t[:, None, None, None] for v, t in zip(values, totals)], axis=0)
            temp = []
            summarize(name, 'combined', np.nan, 100.*mean_rates, np.full(len(tests), 100), temp)
            for row in temp:
                row['observed'] = row['n_tests'] = np.nan  # unequal denominators
            rows.extend(temp)
    pd.DataFrame(rows).to_csv(OUT / 'paired_assays.tsv', sep='\t', index=False)
    pd.concat(details).to_csv(OUT / 'paired_lists.tsv.gz', sep='\t', index=False,
                              compression={'method': 'gzip', 'mtime': 0})


if __name__ == '__main__':
    run()
