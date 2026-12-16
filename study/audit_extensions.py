"""Verify the new mechanistic and decision analyses from individual records.

This independent check uses only source arrays and saved tabular data. It
does not load any study code. All task means give every task equal weight.
"""
from collections import defaultdict
import hashlib
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent
BIO = ROOT / 'panels/biology'
ORDER = ROOT / 'panels/ranking'
FAMILIES = ['PR', 'LDM', 'DIC', 'CPA', 'ExPO', 'LPM', 'DCE', 'CG']
CELLS = ('HepaRG', 'MCF7')
PAIR = ('23', '13', '12')
COLS = ['setting', 'assay', 'idx']
if sys.flags.optimize:
    raise RuntimeError('Python assertions are required.')


def read(base, name):
    return pd.read_csv(base / name, sep='\t', float_precision='round_trip')


def check(actual, target):
    np.testing.assert_allclose(actual, target, rtol=0., atol=3e-11, equal_nan=True)


def normalized(x):
    # Sample z-scores of midranks divided by sqrt(n-1) have unit norm.
    ranks = pd.DataFrame(x).rank()
    return ((ranks - ranks.mean()) / ranks.std(ddof=0) / np.sqrt(len(x))).fillna(0.).values


def triplets(refs):
    return np.mean([np.sum(normalized(a) * normalized(b), 0)
                    for a, b in itertools.combinations(refs, 2)], 0)


def audit_arrays():
    scores = read(ORDER, 'input/outer.tsv.gz')
    master = read(ROOT, 'benchmark/study/analysis/panel/compounds.tsv')
    assert master.parent_key.is_unique
    assert master.groupby('split_group').outer_fold.nunique().max() == 1
    assert scores.shape[0] == 11097 and scores.idx.nunique() == 1839
    assert not scores.duplicated(COLS).any()
    arrays = {}
    for cell in CELLS:
        with np.load(BIO / f'input/{cell}.npz') as z:
            arrays[cell] = {k: z[k] for k in z.files}
        a = arrays[cell]
        wells = read(ROOT, f'benchmark/study/cache_rna/{cell}/profiles.tsv')
        series = wells[wells.dose_level.isin([4, 6, 8]) & wells.n_replicates.ge(1)]
        eligible = series.groupby(['parent_key','epa_sample_id']).dose_level.nunique().eq(3)
        parents = eligible[eligible].index.get_level_values('parent_key')
        flags = read(ROOT, 'benchmark/study/analysis/checks/tier_eligibility.tsv')
        np.testing.assert_array_equal(flags.parent_key, master.parent_key)
        np.testing.assert_array_equal(master.parent_key.isin(parents), flags[cell].astype(bool))
        expected = master.index[master.parent_key.isin(parents)]
        np.testing.assert_array_equal(a['index'], expected)
        assert len(set(a['names'])) == 62
        for assay, t in scores[scores.setting == cell].groupby('assay'):
            ma = master.loc[t.idx]
            assert len(t) == master.loc[expected, assay].notna().sum()
            for src, ref in (('parent_key','parent_key'), ('split_group','split_group'),
                             ('y', assay), ('outer', 'outer_fold')):
                np.testing.assert_array_equal(t[src], ma[ref])
    nested = read(BIO, 'input/nested/training_inputs.tsv')
    assert len(nested) == 275 and nested.path.nunique() == 275 and nested.sha256.str.len().eq(64).all()
    for k in range(1, 6):
        inner = master[f'inner_{k}']
        assert inner.eq(0).equals(master.outer_fold.eq(k))
        assert master.groupby('split_group')[f'inner_{k}'].nunique().max() == 1
        for size in (1, 2):
            for block in itertools.combinations('1234', size):
                key = 'x'+''.join(block)
                h = nested.loc[(nested.outer == k) & (nested.exclusion == key)]
                assert set(h.source) == set(FAMILIES[3:])
                n = m = 0
                with np.load(BIO / f'input/nested/{k}_{key}.npz') as z:
                    for cell, a in arrays.items():
                        ii = a['index']
                        u = inner.loc[ii].astype(str)
                        held = u.index[u.isin(block)]
                        np.testing.assert_array_equal(held, z[cell+'_index'])
                        for model in FAMILIES[3:]:
                            x = z[cell+'_'+model]
                            assert x.shape == (len(held), 62) and np.isfinite(x).all()
                        n += len(held)
                        m += (~u.isin([*block, '0'])).sum()
                assert (h['query'] == n).all() and (h.train == m).all()
    print('Matched 11,097 held-out records to the master and checked 50 inner partitions.')
    return scores, master, arrays


def check_ranking(master, arrays):
    selection = read(BIO, 'results/score_panels.tsv')
    comps = read(BIO, 'results/components.tsv')
    axes = read(BIO, 'results/directions.tsv')
    assert len(selection) == 50*62
    top = {}
    for omit in (False, True):
        label = '_omit' if omit else ''
        paths = read(BIO, f'results/repeatability_paths{label}.tsv')
        macro = read(BIO, f'results/repeatability{label}.tsv')
        for cell, a in arrays.items():
            idx = a['index'][a['complete']]
            keep = np.ones(len(idx), bool) if not omit else master.loc[idx].split_group.ne('c1ccccc1').values
            ix = idx[keep]
            paths0 = paths[paths.setting.eq(cell) & paths.level.eq('integrated')]
            all_refs = np.array([a[f'Ref_{i}'][keep] for i in (1, 2, 3)])
            all_meas = np.array([a['X_'+p][keep] for p in PAIR])
            accum = defaultdict(float)
            for fold in range(1, 6):
                splits = master.loc[ix, 'inner_'+str(fold)].values
                test = (splits == 0)
                for inner in (range(4, -1, -1) if not omit else [0]):
                    train = (splits != inner) & ~test
                    coef = triplets(all_refs[:, train])
                    rank = pd.Series(coef, index=a['names']).sort_index().rank(method='first', ascending=False)
                    order = rank.loc[a['names']].to_numpy()
                    if not omit:
                        f = selection[(selection.setting == cell) & (selection.outer == fold) &
                                      (selection.inner == inner)].set_index('pathway').loc[a['names']]
                        np.testing.assert_array_equal(order, f['rank'])
                        np.testing.assert_array_equal(order <= 16, f.selected)
                        assert f.n.unique().item() == train.sum() and f.random_count.sum() == 800
                        if inner == 0:
                            top[cell, fold] = (order <= 16)
                obs = paths0[paths0.fold.eq(fold)].set_index('pathway').loc[a['names']]
                check(coef, obs.training_rho)
                assert len(obs) == 62 and obs.n_held.eq(test.sum()).all()
                np.testing.assert_array_equal(order, obs['rank'])
                candidates = dict(M2=all_meas[:, test], Repeat=np.roll(all_refs[:, test], 1, 0))
                for model in FAMILIES:
                    candidates[model] = [a['X_'+model][a['complete']][keep][test]] * 3
                for name, use in [('all', np.ones(62, bool)), ('top16', order <= 16)]:
                    a0 = normalized(all_refs[:, train, :].mean(0)[:, use])
                    _, s, v = np.linalg.svd(a0, full_matrices=False)
                    d = axes[(axes.setting == cell) & (axes.fold == fold) & (axes.omit == omit) &
                             (axes.group == name)].set_index('pathway').loc[a['names'][use]]
                    check(abs(v[0] @ d.weight.values), 1.)
                    check(s[:2]**2 / use.sum(), [d.train_PC1.iloc[0], d.train_PC2.iloc[0]])
                    projector = np.eye(use.sum()) - np.outer(v[0], v[0])
                    refs = [normalized(r[:, use]) for r in all_refs[:, test]]
                    for model, values in candidates.items():
                        pairs = [(r, normalized(m[:, use])) for r, m in zip(refs, values)]
                        by_path = np.mean([(x*y).sum(0) for x, y in pairs], 0)
                        check(by_path, obs.loc[use, model])
                        rest = np.mean([np.sum((x @ projector)*(y @ projector), axis=0)
                                        for x, y in pairs])
                        accum[model, name] += test.mean() * np.array([by_path.mean(), rest])
            for (model, name), z in accum.items():
                sub = comps[(comps.omit == omit) & (comps.group == name) &
                            (comps.source == model) & (comps.setting == cell)].iloc[0]
                check(z, [sub.total, sub.other])
                near = macro[(macro.setting == cell) & (macro.source == model) &
                             (macro.level == 'integrated') & (macro.group == name)]
                check(z[0], near.rho.item())
    print('Recomputed all 50 training lists, test ranks and orthogonal components by SVD.')
    return top


def aucs(y, prediction):
    return np.array([roc_auc_score(y, prediction), average_precision_score(y, prediction)])


def check_pathway_readouts(scores, arrays, top):
    out = read(BIO, 'results/pathway_oof.tsv.gz').set_index(COLS).sort_index()
    model = read(BIO, 'results/pathway_utility.tsv').set_index(['setting','assay','reference','source','metric'])
    paired = read(BIO, 'results/matched_scores.tsv.gz').set_index(COLS).sort_index()
    obs = read(BIO, 'results/matched_response.tsv').set_index(['setting','assay','source'])
    standard = scores.set_index(COLS).sort_index()
    assert standard.index.equals(out.index)
    assert list(out.y) == list(standard.y)
    check(out[['Q','QS']], standard[['Q','QS']])
    pd.testing.assert_frame_equal(paired[out.columns.intersection(paired.columns)],
                                  out.loc[paired.index, out.columns.intersection(paired.columns)])
    methods = [*FAMILIES,'M']
    assert len(paired) == 10207 and len(paired.index.unique(2)) == 1745 and len(set(paired.split_group)) == 1008
    for cell, a in arrays.items():
        loc = pd.Index(a['index'][a['complete']])
        c = out.loc[cell]
        totals = defaultdict(list)
        d = paired.loc[cell]
        assert set(d.index) == {(ep, i) for ep, i in c.index if i in loc}
        for ep in c.index.unique(0):
            sub = c.loc[ep]
            ref = standard.loc[cell, ep]
            for branch in ['Q', 'QS']:
                base = aucs(sub.y, sub[branch])
                for source in methods:
                    key = f'{branch}_{source}'
                    g = aucs(sub.y, ref[key])
                    r62 = aucs(sub.y, sub[key+'_all62'])
                    r16 = aucs(sub.y, sub[key+'_repeat16'])
                    for i, name in enumerate(('auroc','ap')):
                        z = model.loc[cell,ep,branch,source,name]
                        check(z[['baseline','genes','all62','repeat16','vs62','vs969']].to_numpy(float),
                              [base[i],g[i]-base[i],r62[i]-base[i],r16[i]-base[i],r16[i]-r62[i],r16[i]-g[i]])
            t = d.loc[ep]
            sums = defaultdict(float)
            for k, grp in t.groupby('outer'):
                positions = loc.get_indexer(grp.index)
                assert min(positions) >= 0
                cols = top[cell, k]
                for rep, left in enumerate(PAIR, 1):
                    target = normalized(a['Ref_'+str(rep)][positions][:,cols])
                    for src in methods:
                        if src == 'M':
                            p = a['X_'+left][positions][:,cols]
                        else:
                            p = a['X_'+src][a['complete']][positions][:,cols]
                        sums[src] += (target * normalized(p)).sum() * len(grp) / (len(t)*16*3)
            base = aucs(t.y, t.QS)
            response = np.mean([aucs(t.y,t[p]) for p in PAIR], axis=0)
            for src in methods:
                u = response if src == 'M' else aucs(t.y,t['QS_'+src+'_repeat16'])
                z = [sums[src], sums['M']-sums[src], *(u-base), *(response-u)]
                fields = ['rho','rho_gap','delta_auroc','delta_ap','auroc_gap','ap_gap']
                check(obs.loc[(cell,ep,src),fields].to_numpy(), z)
                totals[src].append(z)
        for src in methods:
            check(obs.loc[(cell,'macro',src),fields].to_numpy(), np.mean(totals[src],0))
    print('Verified every within-task AUROC and average precision for two baselines, nine sources and two panels.')
    print('Recomputed all task-specific chemical rankings and gains on complete, labelled profiles.')


def order_and_allocation(scores):
    adj = read(ORDER,'results/adjacent.tsv.gz')
    delta = read(ORDER,'results/order_changes.tsv')
    stored = read(ORDER,'results/pairs.tsv.gz')
    key = ['context','endpoint','arm','rule','pairs']
    check0 = stored[(stored.design == 'paired') & (stored.arm != 'structure')].merge(
        delta, on=key, validate='1:1')
    assert len(check0) == 13*12*8
    for end in ('','_lo','_hi','_B'):
        check(check0['gain'+end], check0['net'+end])
    check(check0.fraction, check0.base+check0.net)
    key = ['context','endpoint','arm']
    t = adj[adj.design == 'paired']
    q = t.delta_structure.to_numpy()
    changes = delta[delta.rule.eq('adjacent')].set_index(key)
    for src in ['eight','measured', *FAMILIES]:
        diff = (np.sign(t['delta_'+src])-np.sign(q))/2
        h = t.assign(up=diff.clip(lower=0),down=(-diff).clip(lower=0))
        matched = h.groupby(['context','endpoint'])[['up','down']].mean()
        matched.loc[('all','mean'),:] = matched.mean()
        for (context, ep), row in matched.iterrows():
            z = changes.loc[context, ep, src]
            total = row.up + row.down
            check([z.corrected,z.spoiled,z.change,z.success],
                  [row.up,row.down,total,row.up/total if total > 0 else np.nan])
    print('Reconciled 1,248 net gains, paired scaffold limits and transitions in 1,306 adjacent pairs.')
    original = read(ORDER,'input/structural_reference.tsv.gz')
    sel = original[original.endpoint.isin(['ARE','MMP'])].copy()
    y = sel.pivot_table(index='parent_key', columns='endpoint', values='y', aggfunc='min')
    rec = read(ORDER,'results/paired_turnover.tsv')
    sel['status'] = [y.loc[p, 'MMP' if e == 'ARE' else 'ARE'] for p, e in zip(sel.parent_key, sel.endpoint)]
    sel['other'] = sel.status.fillna(-1)
    active = sel[sel.y == 1].copy()
    x, m = active.take_baseline_all, active.take_measured_all
    direct = active.assign(added=(m & ~x), lost=(~m & x)).groupby('other')[['added','lost']].sum()
    check(direct.values, rec[rec.source.eq('measured')].groupby('other_call')[['added','lost']].sum().values)
    raw = read(ORDER,'results/paired_lists.tsv.gz')
    results = read(ORDER,'results/paired_assays.tsv')
    srcs = {'structure':'QS_all','eight':'QS_full_V8','measured':'QS_full_M',
            **{k:'QS_full_'+k for k in FAMILIES}}
    upstream = scores.merge(original[['context','endpoint','parent_key','QS_all']],
                            left_on=['setting','assay','parent_key'],
                            right_on=['context','endpoint','parent_key'],validate='1:1')
    upstream = upstream[upstream.assay.isin(['ARE','MMP'])]
    merged = upstream.set_index(['setting','assay','parent_key']).sort_index()
    complete = {cell: set(merged.loc[cell, 'ARE'].index) & set(merged.loc[cell, 'MMP'].index)
                for cell in CELLS}
    shared = set.intersection(*complete.values())
    assert len(shared) == 582
    omit = shared.difference(upstream[upstream.split_group.eq('c1ccccc1')].parent_key)
    selections = defaultdict(set)
    for cell in CELLS:
        for sample, keys in [('common', shared), ('complete',complete[cell]), ('omit',omit)]:
            rows = sorted(keys)
            a, b = [merged.loc[cell, tag].loc[rows] for tag in ['ARE','MMP']]
            np.testing.assert_array_equal(a.outer, b.outer)
            tally = a.groupby('outer').size()
            cap = int(np.ceil(len(keys)*.1))
            k = (cap*tally)//len(keys)
            extra = (cap*tally)%len(keys)
            k.loc[extra.sort_values(ascending=False,kind='stable').index[:cap-k.sum()]] += 1
            for fold, slots in k.items():
                parents = list(a.index[a.outer.eq(fold)])
                for tag, score in [('ARE',a),('MMP',b),('joint',a[list(srcs.values())]+b[list(srcs.values())])]:
                    data = score.loc[parents].copy()
                    data['tie'] = [hashlib.sha256(p.encode('ascii')).hexdigest() for p in parents]
                    order = data.sort_values(['QS_all','tie'], ascending=[False,True])
                    held = order.iloc[:slots//2]
                    pool = order.iloc[slots//2:slots//2+slots]
                    for source, name in srcs.items():
                        by = pool.sort_values([name,'tie'],ascending=[False,True]).iloc[:slots-len(held)]
                        selections[cell,sample,source,tag].update(set(held.index)|set(by.index))
            for source in srcs:
                for policy in ['separate','joint']:
                    detail = raw[(raw.setting == cell) & (raw['sample'] == sample) &
                                 (raw.source == source) & (raw.policy == policy)].set_index('parent_key')
                    assert set(detail.index) == keys and detail.index.is_unique
                    positive = []
                    for assay in ['ARE','MMP']:
                        ref = selections[cell,sample,source,assay if policy == 'separate' else 'joint']
                        observed = set(detail.index[detail['chosen_'+assay].eq(1)])
                        assert len(observed) == cap and observed == ref
                        positive.append(observed.intersection(y[y[assay].eq(1)].index))
                    one, two = positive
                    z = results[(results.setting == cell) & (results['sample'] == sample) &
                                (results.source == source) & (results.policy == policy)].set_index('metric')
                    check(z.loc[['calls','double_hits','detected','single_hits'],'observed'].values,
                          [len(one)+len(two),len(one&two),len(one|two),len(one^two)])
                    check(z.rate,100 * z.observed / (2*cap))
    print('Rebuilt both assay lists for all 11 scores and three eligibility rules, in both settings.')


def calibration_lists():
    """Rebuild every choice using separate rank operations on archived scores."""
    d = read(ORDER, 'results/calibration_lists.tsv.gz')
    origin = read(ORDER,'input/outer.tsv.gz').rename(
        columns={'setting':'context','assay':'endpoint','outer':'outer_fold'})
    baseline = read(ORDER,'input/structural_reference.tsv.gz')
    keys = ['context','endpoint','outer_fold','parent_key','y']
    raw = origin.merge(baseline[keys + ['QS_all']],on=keys,validate='1:1')
    terms = read(ORDER,'input/terms.tsv.gz').query("design=='all'")
    raw = raw.merge(terms,on=keys[:-1]+['idx','selected'],validate='1:1')
    data = d.merge(raw,on=keys+['selected'],validate='m:1',suffixes=('','_raw'))
    assert len(data)==4*11097 and not data.duplicated(['policy',*keys]).any()
    parts = ['structure','eight','measured',*FAMILIES]
    summary = read(ORDER, 'results/matched_calibration.tsv')
    data['hash'] = data.parent_key.map(lambda x:hashlib.sha256(x.encode('ascii')).hexdigest())
    for rule,dt in data.groupby('policy'):
        results = summary[summary.policy==rule]
        base = {'matched':'QS_full','expanded':'QS_all','paired':'QS','fixed':'QS_all'}[rule]
        check(dt.structure,dt[base])
        for col in parts[1:]:
            source = {'eight':'V8','measured':'M'}.get(col,col)
            if rule=='fixed':
                q = dt.QS_all.values
                eta = np.log(q/(1-q)) + dt[('eight' if col=='eight' else source)+'_term'].values
                check(dt[col],1/(1+np.exp(-eta)))
            else:
                check(dt[col],dt[('QS_' if rule=='paired' else 'QS_full_')+source])
        m = []
        for (context,endpoint),t in dt.groupby(['context','endpoint']):
            target = int(np.ceil(len(t)*0.10))
            alloc = target*t.groupby('outer_fold').size()/len(t)
            cap = np.floor(alloc).astype(int)
            plus = (alloc-cap).round(10).nlargest(target-cap.sum()).index
            cap.loc[plus] += 1
            for fold,block in t.groupby('outer_fold'):
                n = cap.loc[fold]
                q = block.sort_values('hash')
                ranks = q[base].rank(method='first',ascending=False)
                check(q['rank'],ranks)
                pool = (ranks>n//2)&(ranks<=n+n//2)
                check(q.candidate,pool)
                for col in parts:
                    pick = q[col].where(pool).rank(method='first',ascending=False)
                    yes = (ranks<=n//2)|(pick<=n-n//2)
                    assert np.array_equal(yes,q['test_'+col]) and yes.sum()==n
            counts = t.loc[t.y==1,['test_'+c for c in parts]].sum().to_numpy()
            z = results.query('context==@context and endpoint==@endpoint').set_index('arm').loc[parts]
            check(z.tests, target)
            check(z.hits, counts)
            m.append((counts-counts[0])*100/target)
        agg = results.query("context=='all'").set_index('arm').loc[parts]
        check(agg.gain,np.mean(m,axis=0))
        for col in parts:
            hit = dt[dt['test_'+col]&dt.y.eq(1)]
            check(agg.loc[col,'hits'],len(hit))
            check(agg.loc[col,'distinct_actives'],hit.parent_key.nunique())
        assert (agg.tests==1114).all()
    print('Rebuilt 4 calibration designs × 11 strategies × 11,097 assay records.')


if __name__ == '__main__':
    base, parents, features = audit_arrays()
    panels = check_ranking(parents, features)
    check_pathway_readouts(base, features, panels)
    order_and_allocation(base)
    calibration_lists()
    print('All extension audits passed.')
