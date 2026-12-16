"""Which QSAR orders change, and how often is the change favourable?

A binary switch is worth one, a change to or from a tie is worth half.
The probability of an improvement conditional on a switch is the ratio of
two equal-task means. Resample the same linked scaffolds in every task.
"""
from collections import defaultdict
import numpy as np
import pandas as pd
from rerank import ROOT, OUT, weights, scores, load
from sampling import bootstrap_pairs

CUTS = (0., .01, .025, .05, .1, .2, .4, 1.)
SEED = 20261218
FIXED = ('eight', 'M', 'PR', 'LDM', 'DIC', 'CPA', 'ExPO', 'LPM', 'DCE', 'CG')


def strata(d):
    """Reconstruct pairs within a held-out fold, never across folds."""
    all_pairs, adjacent = [], []
    for _, t in d.groupby('outer_fold'):
        p, n = np.where((t.y.values[:, None] == 1) & (t.y.values[None] == 0))
        all_pairs.append(np.column_stack((t.index.values[p], t.index.values[n])))
        z = t.sort_values(['QS', 'hash'], ascending=[False, True])
        x, y = z.index.values[:2 * (len(z) // 2)].reshape(-1, 2).T
        keep = d.y.values[x] != d.y.values[y]
        x, y = x[keep], y[keep]
        pos = d.y.values[x] == 1
        adjacent.append(np.column_stack((np.where(pos, x, y), np.where(pos, y, x))))
    yield 'adjacent', np.vstack(adjacent)
    ij = np.vstack(all_pairs)
    gap = np.abs(d.QS.values[ij[:, 0]] - d.QS.values[ij[:, 1]])
    assert gap.min() >= 0 and gap.max() <= 1
    b = np.searchsorted(CUTS[1:], gap, side='left')
    for i, (low, high) in enumerate(zip(CUTS[:-1], CUTS[1:])):
        yield f'{low:g}–{high:g}', ij[b == i]


def examine(d, arms, w):
    values = d[list(arms.values())].values
    assert np.isfinite(values).all()
    for rule, pairs in strata(d):
        pos, neg = pairs.T.copy()
        margin = values[pos] - values[neg]
        credit = .5 * (1 + np.sign(margin))
        assert (d.y.values[pos] == 1).all() and (d.y.values[neg] == 0).all()
        diff = credit[:, 1:] - credit[:, :1]
        plus = np.maximum(0, diff)
        minus = np.maximum(0, -diff)
        res = bootstrap_pairs(w, pos, neg,
                              np.column_stack((credit[:, 0], plus, minus)))
        np.testing.assert_allclose(res[0, 0], credit[:, 0].mean(), atol=1e-12)
        yield rule, len(pos), res


def ratio(x, y):
    return np.divide(x, y, where=y > 0, out=np.full_like(x, np.nan))


def summarize(field, arr):
    vals = arr[1:][np.isfinite(arr[1:])]
    q = np.quantile(vals, [.025, .975]) if len(vals) else [np.nan] * 2
    return {field: arr[0], field+'_lo': q[0], field+'_hi': q[1], field+'_B': len(vals)}


def run():
    all_data = load()
    keys = ['context', 'endpoint', 'outer_fold', 'idx', 'parent_key', 'selected']
    fx = pd.read_table(ROOT / 'input/terms.tsv.gz', float_precision='round_trip')
    fx = fx.loc[fx.design.eq('paired'), keys + ['structure'] +
                [m+'_frozen_structure' for m in FIXED]]
    m = all_data.merge(fx, on=keys, validate='1:1', how='left')
    np.testing.assert_allclose(m.QS, m.structure, atol=1e-12, rtol=0)
    groups, w = weights(m.split_group, SEED)
    arms = scores(m, 'paired')
    arms.update({k+'_fixed': k+'_frozen_structure' for k in FIXED})
    assert next(iter(arms)) == 'structure'
    rows, collect = [], defaultdict(list)

    def record(cell, ep, rule, parts):
        mean = np.mean([a for _, a in parts], axis=0)
        denominator = sum(n for n, _ in parts)
        base = mean[:, 0]
        arm_names = list(arms)[1:]
        j0 = arm_names.index('eight')
        up0, down0 = mean[:, 1+j0], mean[:, len(arms)+j0]
        for j, arm in enumerate(arm_names):
            gain, loss = mean[:, 1+j], mean[:, len(arms)+j]
            changes = gain + loss
            row = dict(context=cell, endpoint=ep, rule=rule, arm=arm,
                       tasks=len(parts), pairs=denominator)
            for name, variable in [('base', base), ('corrected', gain), ('spoiled', loss),
                                   ('change', changes), ('net', gain-loss),
                                   ('success', ratio(gain, changes)),
                                   ('fix_rate', ratio(gain, 1-base)),
                                   ('harm_rate', ratio(loss, base)),
                                   ('d_change', changes - (up0+down0)),
                                   ('d_net', gain-loss - (up0-down0)),
                                   ('d_success', ratio(gain, changes) - ratio(up0, up0+down0))]:
                row.update(summarize(name, variable))
            rows.append(row)
    for (cell, ep), t in m.groupby(['context', 'endpoint']):
        index = groups.get_indexer(t.split_group)
        assert index.min() >= 0
        for rule, n, result in examine(t.reset_index(drop=True), arms,
                                       np.ascontiguousarray(w[:, index])):
            record(cell, ep, rule, [(n, result)])
            collect[rule].append((n, result))
        print(cell, ep, flush=True)
    for rule, parts in collect.items():
        assert len(parts) == 12
        record('all', 'mean', rule, parts)
    d = pd.DataFrame(rows)
    np.testing.assert_allclose((d.change * (2*d.success - 1)).fillna(0), d.net, atol=1e-12)
    assert d.loc[d.arm.eq('measured') & d.context.eq('all') &
                 d.rule.ne('adjacent'), 'pairs'].sum() == 344916
    d.to_csv(OUT/'order_changes.tsv', sep='\t', index=False)
    print(d.loc[d.context.eq('all') & d.arm.isin(['eight', 'measured', 'M_fixed']),
                ['arm','rule','base','change','success','net']].round(4).to_string(index=False))


if __name__ == '__main__':
    run()
