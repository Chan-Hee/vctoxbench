"""Compare two-culture reversals with a benchmark preserving marginal rates.

The reference exchanges pair identity in one test culture while preserving
its reversal rate conditional on assay, screen, fold, training position and
whether QSAR was originally correct. It is the exact conditional mean over
such permutations. Both marginal rates are re-estimated in each scaffold
resample. This diagnostic uses already scored pairs and does not fit models.
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from rerank import OUT, load, weights, ci

TASK = ['context', 'endpoint']
KEY = TASK + ['outer_fold', 'parent_key']
RNA = ['rna_%d_%d' % (i, j) for i in (1, 2, 3) for j in (1, 2, 3) if i != j]
SEED = 20261218


def read_pairs():
    def read(name):
        return pd.read_table(OUT / (name + '.tsv.gz'), float_precision='round_trip')
    d = read('culture_pairs')
    d = d.loc[~d.same_call].copy()
    v = read('culture_terms').set_index(KEY, verify_integrity=True)
    terms = []
    for suffix in ('', '_other'):
        keys = d[KEY[:3] + ['parent_key' + suffix]].copy()
        keys.columns = KEY
        lookup = v.loc[pd.MultiIndex.from_frame(keys)]
        for f in ('split_group', 'y'):
            np.testing.assert_array_equal(d[f + suffix], lookup[f])
        terms.append(lookup[RNA].values)
    assert len(d) == 1102 and (d.y > d.y_other).all()
    g = logit(d.QS.values) - logit(d.QS_other.values)
    scores = (terms[0] - terms[1] + g[:, None]).reshape(-1, 3, 2)
    assert np.isfinite(scores).all() and (scores != 0).all() and (g != 0).all()
    d['qsar_correct'] = g > 0
    return d.reset_index(drop=True), (scores > 0) != (g > 0)[:, None, None]


def compare(task, reversed_, multiplicity):
    total = multiplicity[:, task.index].sum(axis=1)
    observed = np.zeros((len(total), 2))
    expected = np.zeros_like(observed)
    for (_, correct), block in task.groupby(['outer_fold', 'qsar_correct']):
        ix = block.index.values
        w = multiplicity[:, ix]
        n = w.sum(1)
        # The three training positions are averaged, never counted as extra pairs.
        changes = reversed_[ix].astype(float)
        a, b = w @ changes[:, :, 0], w @ changes[:, :, 1]
        both = w @ changes.prod(2)
        joint = (a * b) / np.maximum(1, n[:, None])
        observed[:, int(correct)] += both.mean(1)
        expected[:, int(correct)] += joint.mean(1)
        # At equal pair weights the permutation expectation is the mean over
        # every cyclic shift of the second culture, including the identity.
        check = np.mean([(changes[:, :, 0] * np.roll(changes[:, :, 1], k, axis=0)).sum(0)
                         for k in range(len(ix))], axis=0)
        np.testing.assert_allclose(check, joint[0], atol=1e-13)
    with np.errstate(invalid='ignore'):
        res = np.column_stack([observed, expected]) / total[:, None]
    return res


def run():
    d, changed = read_pairs()
    groups, copies = weights(load().split_group, SEED)
    group = [groups.get_indexer(d[k]) for k in ('split_group', 'split_group_other')]
    assert min(i.min() for i in group) >= 0
    w = copies[:, group[0]].astype(float) * copies[:, group[1]]
    ans = []
    for subset, sample in [('opposite', d), ('opposite_unlinked', d[~d.shared_group])]:
        tasks = [(c, e, len(t), compare(t, changed, w))
                 for (c, e), t in sample.groupby(TASK)]
        assert len(tasks) == 12
        for label in ('HepaRG', 'MCF7', 'all'):
            rows = [(n, x) for c,e,n,x in tasks[:12] if label=='all' or label==c]
            tasks.append((label, 'mean', sum(n for n,x in rows), np.mean([x for n,x in rows], 0)))
        for c, e, n, data in tasks:
            obs_c, obs_e, exp_c, exp_e = data.T
            for key, observed, reference in [('correction', obs_c, exp_c),
                                            ('error', obs_e, exp_e),
                                            ('net', obs_c-obs_e, exp_c-exp_e)]:
                ans.append(dict(context=c, endpoint=e, subset=subset, pairs=n, outcome=key,
                                **ci(observed, 'observed'), **ci(reference, 'expected'),
                                **ci(observed-reference, 'excess')))
    df = pd.DataFrame(ans)
    assert len(df) == 90
    audit = pd.read_table(OUT / 'culture_orders.tsv',float_precision='round_trip')
    audit = audit[audit.arm.eq('one')].set_index(TASK + ['subset'])
    for r in ans:
        z = audit.loc[(r['context'], r['endpoint'], r['subset'])]
        assert r['pairs'] == z.pairs
        for key in ('','_lo','_hi','_B'):
            np.testing.assert_allclose(r['observed'+key],z['repeat_'+r['outcome']+key],
                                       atol=1e-12,rtol=0)
    df.to_csv(OUT / 'culture_margins.tsv', sep='\t', index=False)
    print(df[df.context.eq('all')].round(6).to_string(index=False))


if __name__ == '__main__':
    run()
