"""Check the concordant-label cells of Fig. S2b and the rank contrast in Fig. S16c.

Only the shared-compound refits belong in the rank contrast. The full-panel
predictions in data/scores.tsv.gz use a different training population.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from common import read, input_table, draws, indexes, close, auc

def concordance(scores, figure):
    rows = figure[figure.scheme.eq('Concordant labels')]
    assert len(rows) == 16
    for (setting, assay), t in scores.groupby(['setting', 'assay']):
        sample = draws(t.split_group, n=2000, seed=8128)
        base = auc(t, 'Q', sample)
        assert t.parent_key.is_unique and t.groupby('split_group').outer.nunique().max() == 1
        subset = rows[(rows.cohort == 'ncats' + setting) & (rows.endpoint == assay)]
        assert len(subset) == 2 and subset.arm.is_unique
        for r in subset.itertuples(index=False):
            name = {'V': 'predicted', 'M': 'measured'}[r.arm[-1]]
            value = auc(t, name, sample)
            gain = value - base
            valid = np.isfinite(gain[1:])
            close([r.n, r.positive, r.n_groups, r.valid],
                  [len(t), t.y.sum(), t.split_group.nunique(), valid.sum()])
            close([r.auc, r.gain, r.auc_lo, r.auc_hi, r.gain_lo, r.gain_hi],
                  [value[0], gain[0], *np.nanquantile(value[1:], [.025, .975]),
                   *np.nanquantile(gain[1:], [.025, .975])])
    print('Fig. S2b: 16 concordant-label estimates and paired intervals verified.')

def curves(score, y, w):
    # Aggregate all tied ranks before integrating the empirical curves.
    order = np.unique(score)[::-1]
    bins = score[:, None] == order
    pos = w @ (bins * y[:, None])
    neg = w @ (bins * (1.0 - y[:, None]))
    a, b = pos.cumsum(1), neg.cumsum(1)
    p = np.divide(a, a + b, out=np.zeros_like(a), where=(a + b > 0))
    aucs = (neg * (a - .5 * pos)).sum(1) / a[:, -1] / b[:, -1]
    aps = (pos * p).sum(1) / a[:, -1]
    close([aucs[0], aps[0]], [roc_auc_score(y, score), average_precision_score(y, score)])
    return {'AUROC': aucs, 'AP': aps}

def stress():
    data = input_table('shared_stress_scores')
    plate = read('figures/FigS16/c_stress.tsv')
    rows = plate[plate.analysis.eq('difference_in_ranks')]
    assert len(rows) == 48
    for setting, group in data.groupby('setting'):
        value = ['y'] + [k for k in group if k.startswith('QS')]
        tab = group.pivot(index=['parent_key', 'idx', 'outer', 'split_group'],
                          columns='assay', values=value).reset_index()
        assert len(tab) == 582 and tab.notna().all().all()
        g, weights = draws(tab.split_group, n=5000, seed=259302)
        discordant = (tab.y.ARE != tab.y.MMP).to_numpy()
        y = tab.y.ARE.to_numpy(int)[discordant]
        assert (y.sum(), len(y) - y.sum()) == (38, 45)
        w = weights[:, indexes(g, tab.split_group)[discordant]].astype(float)
        subset = rows[rows.setting.eq(setting)]
        by_source = {}
        for source in subset.source.unique():
            col = 'QS' if source == 'baseline' else 'QS_' + source
            ranks = tab[col].groupby(tab.outer).rank(method='average')
            size = tab.outer.map(tab.outer.value_counts())
            # Subtract midranks before division to keep equal differences tied.
            diff = ((ranks.ARE - ranks.MMP) / size).to_numpy()
            by_source[source] = curves(diff[discordant], y, w)
        for r in subset.itertuples(index=False):
            v = by_source[r.source][r.metric]
            base = by_source['baseline'][r.metric]
            close(r.baseline, base[0])
            for key, arr in [('score', v), ('gain', v - base),
                             ('vs_selected', v - by_source['V8'][r.metric])]:
                close([getattr(r, key + suf) for suf in ['', '_lo', '_hi', '_B']],
                      [arr[0], *np.quantile(arr[1:], [.025, .975]), len(arr) - 1])
    print('Fig. S16c: 48 rank-based estimates and 5,000-draw comparisons verified.')

def analyse(d):
    concordance(input_table('concordance_scores'), read('figures/FigS2/b.tsv'))
    stress()
    return {}
