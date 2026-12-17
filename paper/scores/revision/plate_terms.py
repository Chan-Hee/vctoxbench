"""Recalculate the 8,008 points behind Fig. S9b and the three-culture row of Table S9.

The culture components are the actual logit terms of each fitted joint model.
The intercept is included in the structural component. RNA is not defined by
subtracting the separately fitted QSAR-only logit from a joint prediction.
"""
from itertools import product

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

from common import KEY, ID, close, input_table, read


def read_components():
    joint = input_table('culture_scores')
    terms = input_table('culture_components')
    key = ID + ['split_group']
    assert len(terms) == len(joint) == 10207
    data = terms.merge(joint, on=key, validate='1:1', sort=False)
    assert len(data) == len(terms)
    return data


def check_three(data):
    """Fix the original QSAR logit in the pairs, distinct from the Fig. S9 design."""
    pairs = input_table('culture_pairs').rename(columns={
        'context': 'setting', 'endpoint': 'assay', 'outer_fold': 'outer'})
    assert (pairs.y == 1).all() and (pairs.y_other == 0).all()
    cols = KEY + ['outer', 'parent_key']
    for suffix in ('', '_other'):
        match = {name: name + suffix for name in ('parent_key', 'rna_123_123')}
        z = data[cols + ['rna_123_123']].rename(columns=match)
        pairs = pairs.merge(z, validate='1:1', sort=False)
    assert len(pairs) == 1102
    margin = (logit(pairs.QS) - logit(pairs.QS_other)
              + pairs.rna_123_123 - pairs.rna_123_123_other)
    pairs['credit'] = (np.sign(margin) + 1) / 2
    check = read('data/culture_orders.tsv').query(
        'arm == "three" and subset == "opposite"')
    score = pairs.groupby(KEY).credit.mean()
    assert len(score) == 12
    for (cell, assay), v in score.items():
        close(v, check.loc[(check.context == cell) & (check.endpoint == assay), 'correct'].item())
    close(score.mean(), check.loc[check.context == 'all', 'correct'].item())


def auc(y, scores):
    pos = int(y.sum())
    ranks = rankdata(scores, axis=-1)
    return ((ranks[..., y].sum(axis=-1) - pos * (pos+1)/2)
            / (pos * (len(y) - pos)))


def permutations(frame, block, keys, indices):
    """Row zero retains each RNA term. Every other row is a within-block permutation."""
    n = len(frame)
    order = np.tile(np.arange(n), (1 + len(keys), 1))
    for ix in frame.groupby(block).indices.values():
        order[1:, ix] = ix[np.argsort(keys[:, indices[ix]], axis=1)]
    assert (np.sort(order, axis=1) == np.arange(n)).all()
    for label in block:
        group = frame[label].to_numpy()
        assert (group[order] == group).all()
    return order


def analyse(_scores):
    data = read_components()
    check_three(data)
    groups = {
        'three': ['123_123'],
        'two_to_one': ['23_1', '13_2', '12_3'],
        'one_same': ['1_1', '2_2', '3_3'],
        'one_distinct': [f'{i}_{j}' for i, j in product('123', repeat=2) if i != j],
    }
    blocks = {'same plate': ['outer', 'group'], 'other plate allowed': ['outer']}
    panel = read('data/folds.tsv').set_index('parent_key', verify_integrity=True)
    assert len(panel) == 11459
    rng = np.random.default_rng(710244)
    curves = {(b, g): [] for b in blocks for g in groups}
    for cell in ('HepaRG', 'MCF7'):
        keys = rng.random((1000, len(panel)))
        for _, frame in data[data.setting == cell].groupby('assay'):
            y = frame.y.to_numpy(bool)
            ids = panel.index.get_indexer(frame.parent_key)
            assert (ids >= 0).all()
            close(frame.outer, panel.iloc[ids].outer_fold)
            baseline = auc(y, frame.QS_complete.to_numpy())
            for condition, block in blocks.items():
                p = permutations(frame, block, keys, ids)
                for design, rotations in groups.items():
                    values = []
                    for rotation in rotations:
                        fixed = frame['base_' + rotation].to_numpy()
                        rna = frame['rna_' + rotation].to_numpy()
                        score = expit(fixed + rna[p])
                        close(score[0], frame['QS+M_' + rotation])
                        values.append(auc(y, score))
                    curves[condition, design].append(np.mean(values, axis=0) - baseline)
    out = read('figures/FigS9/b.tsv')
    summary = read('figures/FigS9/b_summary.tsv')
    assert len(out) == 8008 and len(summary) == 8
    for (condition, design), values in curves.items():
        assert np.shape(values) == (12, 1001)
        v = np.mean(values, axis=0)
        choose = lambda t: t[(t.condition == condition) & (t.design == design)]
        sub = choose(out).sort_values('shuffle')
        close(sub.shuffle, np.arange(1001))
        close(v, sub.gain)
        row = choose(summary).iloc[0]
        close([v[0], v[1:].mean(), *np.quantile(v[1:], [.025, .975])],
              [row.correct_gain, row.reassigned_mean, row.reassigned_q025, row.reassigned_q975])
        close(v[0] - v[1:].mean(), row.correct_minus_reassigned)
    print('Verified all 8,008 entries in Fig. S9b and 12 task accuracies in Table S9.')
    return {}
