"""Independent reconstruction of pooling and repeated corrections from scored records.

Uses the held-out records and RNA coefficients, without loading estimation
or plotting code. Requires NumPy, SciPy and pandas in the CPU environment.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / 'panels' / 'ranking'
TASK = ['context', 'endpoint']
KEY = TASK + ['outer_fold', 'parent_key']


def read(file):
    return pd.read_table(ROOT / file, float_precision='round_trip', keep_default_na=False)


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)


def draws(data, seed):
    labels = sorted(set(data.split_group))
    assert len(labels) == 1068
    generator = np.random.default_rng(seed)
    matrix = np.ones((5001, len(labels)), dtype=np.int16)
    for b in range(1, len(matrix)):
        indices = generator.integers(0, len(labels), size=len(labels))
        matrix[b] = np.bincount(indices, minlength=len(labels))
    return pd.DataFrame(matrix, columns=labels)


def interval(row, field, values):
    check(row[field], values[0])
    check([row[field + '_lo'], row[field + '_hi']], np.percentile(values[1:], [2.5, 97.5]))
    assert row[field + '_B'] == 5000


def verify_lists(data):
    reference = read('input/structural_reference.tsv.gz')
    d = data.merge(reference, on=KEY+['y'], validate='one_to_one', suffixes=['', '_ref'])
    assert len(d) == 11097
    check(d.QS_full_M, d['QS+M_all'])
    summary = read('results/pooled_cutoffs.tsv')
    by = summary.set_index(TASK + ['percent', 'arm'], verify_integrity=True)
    expanded = read('results/budget.tsv.gz')
    base = expanded.query("design=='all' and policy=='cutoff'").set_index(TASK+['percent','arm'])
    columns = dict(structure='QS_all', measured='QS+M_all', eight='QS_full_V8', broad='QS+W_all')
    for model in ('PR','DIC','LDM','CPA','ExPO','LPM','DCE','CG'):
        columns[model] = 'QS_full_' + model
    rates = {}
    check_counts = 0
    for (context, endpoint), block in d.groupby(TASK):
        # Rank from the original records with a string tie breaker.
        block = block.copy()
        block['tie'] = [hashlib.sha256(v.encode()).hexdigest() for v in block.parent_key]
        def first(rows, score, n):
            return rows.sort_values([score,'tie'], ascending=[False,True]).iloc[:n]
        for pc in (2,5,10,15,20,25,30):
            k = int(np.ceil(len(block) * pc / 100))
            h = k // 2
            sorted_q = first(block,'QS_all',len(block))
            fixed = sorted_q.iloc[:h]
            group = sorted_q.iloc[h:h+k]
            for arm, col in columns.items():
                result = by.loc[(context,endpoint,pc,arm)]
                found = int(fixed.y.sum() + first(group,col,k-h).y.sum())
                assert result.tests == k and result.hits == found
                assert base.loc[(context,endpoint,pc,arm),'tests'] == k
                check_counts += 1
    # Recalculate pointwise intervals for the three strategies in the text.
    # Work in batches. For a chemical, its multiplicity in a slice is the
    # intersection of its rank interval with the retained interval.
    mult = draws(data, 20261221)
    for (context, endpoint), t in d.groupby(TASK):
        t = t.copy()
        t['tie'] = [hashlib.sha256(s.encode()).hexdigest() for s in t.parent_key]
        t = t.sort_values(['QS_all','tie'], ascending=[False,True]).reset_index(drop=True)
        idx = {arm:t.sort_values([columns[arm],'tie'], ascending=[False,True]).index.values
               for arm in ('structure','eight','measured')}
        yy = t.y.values
        values = {(pc,arm):[] for pc in (2,5,10,15,20,25,30) for arm in idx}
        for a in range(0,len(mult),256):
            weight = mult.iloc[a:a+256][t.split_group].values.astype('i4')
            right = weight.cumsum(1, dtype='i4')
            for pc in (2,5,10,15,20,25,30):
                k = (right[:, -1:] * pc + 99) // 100
                keep = k // 2
                before = np.minimum(weight, np.maximum(keep - right + weight,0))
                allow = np.minimum(weight,np.maximum(keep+k-right+weight,0)) - before
                assert np.array_equal(allow.sum(1),k[:,0])
                fixed = before @ yy
                for arm, order in idx.items():
                    w = allow[:, order]
                    taken = np.minimum(w, np.maximum(k-keep-w.cumsum(1,dtype='i4')+w,0))
                    hits = fixed + taken @ yy[order]
                    values[(pc,arm)].append(100 * hits / k[:,0])
        for key in values:
            rates[(context,endpoint,*key)] = np.concatenate(values[key])
    for arm in ['structure','eight','measured']:
        for pc in sorted(summary.percent.unique()):
            included = [(c,e) for c,e in d.groupby(TASK).groups]
            rates[('all','mean',pc,arm)] = np.mean([rates[(c,e,pc,arm)] for c,e in included],0)
            terms = summary.query("context!='all' & arm==@arm & percent==@pc")
            got = by.loc[('all','mean',pc,arm)]
            assert terms.hits.sum() == got.hits and terms.tests.sum() == got.tests
    for (context, endpoint, pc, arm), value in rates.items():
        record = by.loc[(context,endpoint,pc,arm)]
        interval(record,'rate',value)
        interval(record,'gain',value - rates[(context,endpoint,pc,'structure')])
        interval(record,'vs_eight',value - rates[(context,endpoint,pc,'eight')])
    print('Verified',check_counts,'task counts and',len(rates)*3,'pointwise intervals for the pooled comparisons.')


def verify_cultures(data):
    scores = read('results/culture_terms.tsv.gz').set_index(KEY,verify_integrity=True)
    pairs = read('results/culture_pairs.tsv.gz')
    pairs = pairs[pairs.y != pairs.y_other].reset_index(drop=True)
    assert len(pairs)==1102 and pairs.y.eq(1).all()
    reversal = np.zeros((len(pairs),3,2),int)
    baseline = data.set_index(KEY,verify_integrity=True)
    for i, pair in pairs.iterrows():
        key = tuple(pair[k] for k in KEY)
        other = key[:-1]+(pair.parent_key_other,)
        q = baseline.at[key,'QS']
        u = baseline.at[other,'QS']
        # Compare odds rather than logits.
        odds = q*(1-u)/(u*(1-q))
        for t in range(1,4):
            for j,s in enumerate(x for x in range(1,4) if x!=t):
                k = 'rna_'+str(t)+'_'+str(s)
                mix = odds * np.exp(scores.at[key,k] - scores.at[other,k])
                assert mix != 1
                reversal[i,t-1,j] = (mix > 1) != (odds > 1)
    counts = draws(data, 20261218)
    pairs['right'] = pairs.QS > pairs.QS_other
    mass = counts[pairs.split_group].values.astype(float) * counts[pairs.split_group_other].values
    target = read('results/culture_margins.tsv').set_index(TASK+['subset','outcome'], verify_integrity=True)
    verified = 0
    for subset, keep in [('opposite',pairs), ('opposite_unlinked', pairs[pairs.split_group != pairs.split_group_other])]:
        by_task = {}
        for task, block in keep.groupby(TASK):
            result = np.zeros((len(mass),2,2))
            for (fold,right), entries in block.groupby(['outer_fold','right']):
                cols = entries.index
                w = mass[:,cols]
                weight = w.sum(1)
                for t in range(3):
                    # Compute the 2 by 2 contingency table of reversal events.
                    key = 2 * reversal[cols,t,0] + reversal[cols,t,1]
                    both = w[:,key==3].sum(1)
                    first, second = w[:,key==2].sum(1), w[:,key==1].sum(1)
                    expectation = (both+first)*(both+second)/np.maximum(1,weight)
                    result[:,int(right),0] += both/3
                    result[:,int(right),1] += expectation/3
            by_task[task] = result / mass[:,block.index].sum(axis=1)[:,None,None]
        for label in ['HepaRG','MCF7','all']:
            by_task[(label,'mean')] = np.mean([values for (c,e),values in by_task.items()
                                             if e!='mean' and (c==label or label=='all')], axis=0)
        for (context,endpoint), z in by_task.items():
            for name, arr in [('correction',z[:,0]),('error',z[:,1]),('net',z[:,0]-z[:,1])]:
                row = target.loc[(context,endpoint,subset,name)]
                for field,values in [('observed',arr[:,0]),('expected',arr[:,1]),('excess',arr[:,0]-arr[:,1])]:
                    interval(row,field,values)
                    verified += 1
    assert verified == 270
    print('Verified',verified,'point estimates and intervals in the two-culture marginal analysis.')


if __name__ == '__main__':
    if __import__('sys').flags.optimize:
        raise RuntimeError('Run with assertions enabled.')
    source = read('input/outer.tsv.gz').rename(columns={'outer':'outer_fold','assay':'endpoint','setting':'context'})
    verify_cultures(source)
    verify_lists(source)
