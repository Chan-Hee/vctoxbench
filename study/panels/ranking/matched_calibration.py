"""Repeat screening after rebuilding both lists with a common calibration set.

QS_all and QS_full share structural fits. The first is calibrated on all
available training labels and the second on paired training records.
We always re-form the initial list from the structural score in force.
Each contrast uses the same out-of-fold records and joint scaffold draws.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from rerank import load, weights, scores, ci
from sampling import quota, simulate

R = Path(__file__).resolve().parent
OUT = R/'results'
SEED = 20261221
ARMS = ('structure','eight','measured','PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG')
RULES = ('expanded','matched','fixed','paired')


def policies():
    expanded = scores(None, 'all')
    same = dict(expanded, structure='QS_full')
    fixed = {'structure':'QS_all'}
    for source in ARMS[1:]:
        fixed[source] = ('M' if source=='measured' else source)+'_frozen_structure'
    return [expanded, same, fixed, scores(None,'paired')]


def fit_lists(d, w):
    """Point lists by explicit sorting. Resampled lists use integer multiplicities."""
    blocks = list(d.groupby('outer_fold'))
    slots = quota(np.stack([w[:,v.index].sum(1) for _,v in blocks],axis=1))
    total = np.zeros((len(RULES),len(w),len(ARMS)),dtype=np.int64)
    selected = np.zeros((len(RULES),len(d),len(ARMS)),dtype=bool)
    info = []
    for j, policy in enumerate(policies()):
        columns = [policy[a] for a in ARMS]
        assert np.isfinite(d[columns].values).all()
        for k, (fold,t) in enumerate(blocks):
            y = t.y.to_numpy(dtype=np.int64)
            ordered = np.stack([np.lexsort((t['hash'].values,-t[p].values)) for p in columns])
            mult = np.ascontiguousarray(w[:,t.index])
            hits, _, used = simulate(mult,y,ordered,slots[:,k].copy(),np.zeros(1))
            total[j] += hits
            assert np.array_equal(used,slots[:,k])
            # Independently materialise three draws as lists with duplicated rows.
            for r in (0,139,2223):
                rows = np.repeat(np.arange(len(t)),mult[r])
                base = t.iloc[rows].reset_index(drop=True)
                base['source_position'] = rows
                z = base.sort_values([columns[0],'hash'],ascending=[False,True])
                n = int(slots[r,k])
                h = n//2
                pool = z.iloc[h:h+n]
                for m,col in enumerate(columns):
                    rerank = pool.sort_values([col,'hash'],ascending=[False,True])
                    loc = np.r_[z.source_position.to_numpy()[:h],
                                rerank.source_position.to_numpy()[:n-h]]
                    assert len(loc)==n and y[loc].sum()==hits[r,m]
                    if r==0:
                        selected[j,t.index[loc],m] = True
            rows = t[['context','endpoint','outer_fold','parent_key','y','selected']].copy()
            rows['policy'] = RULES[j]
            rows['slots'] = slots[0,k]
            rows['rank'] = np.argsort(ordered[0])+1
            rows['candidate'] = (rows['rank'] > rows.slots//2) & (rows['rank'] <= rows.slots//2 + rows.slots)
            for m, name in enumerate(ARMS):
                rows[name] = t[columns[m]].values
                rows['test_'+name] = selected[j,t.index,m]
            info.append(rows)
    assert np.all((selected & d.y.to_numpy(bool)[None,:,None]).sum(axis=1)==total[:,0,:])
    assert np.array_equal(selected[0,:,0],selected[2,:,0])
    assert (selected.sum(1)==slots[0].sum()).all()
    rates = total*100. / slots.sum(1)[None,:,None]
    return rates,pd.concat(info,ignore_index=True)


def report(records,c,e,rates,lists):
    for j,rule in enumerate(RULES):
        tasks = lists[lists.policy==rule]
        base = tasks.test_structure.astype(bool)
        z = tasks.loc[tasks.y==1]
        for k,source in enumerate(ARMS):
            picked = tasks['test_'+source].astype(bool)
            hit = z[z['test_'+source]]
            before = int(z.test_structure.sum())
            g = rates[j,:,k]-rates[j,:,0]
            records.append(dict(policy=rule,context=c,endpoint=e,arm=source,tests=int(picked.sum()),
                                initial=before,hits=len(hit),net=len(hit)-before,
                                gained=int((hit.test_structure==False).sum()),
                                lost=int((z.test_structure & ~z['test_'+source]).sum()),
                                replacements=int((~base & picked).sum()),
                                distinct_actives=hit.parent_key.nunique(),
                                pooled_gain=100*(len(hit)-before)/picked.sum(),
                                **ci(rates[j,:,k],'rate'), **ci(g,'gain'),
                                **ci(rates[j,:,k]-rates[j,:,1],'vs_eight'),
                                **ci(g-(rates[0,:,k]-rates[0,:,0]),'change_in_gain')))


def run():
    data = load()
    terms = pd.read_table(R/'input/terms.tsv.gz',float_precision='round_trip')
    keys = ['context','endpoint','outer_fold','parent_key','idx','selected']
    t = data.merge(terms.query("design=='all'"),on=keys,validate='one_to_one')
    assert len(t)==len(data)
    np.testing.assert_allclose(t.recalibrated,t.QS_full,atol=1e-10,rtol=0)
    np.testing.assert_allclose(t.structure,t.QS_all,atol=1e-12,rtol=0)
    levels, wt = weights(t.split_group,SEED)
    rates, decisions, rows = [], [], []
    for (c,e),z in t.groupby(['context','endpoint']):
        pos = levels.get_indexer(z.split_group)
        assert pos.min()>=0
        score, d = fit_lists(z.reset_index(drop=True),np.ascontiguousarray(wt[:,pos]))
        report(rows,c,e,score,d)
        rates.append(score)
        decisions.append(d)
    assert len(rates)==12
    tabs = pd.concat(decisions,ignore_index=True)
    report(rows,'all','mean',np.mean(rates,axis=0),tabs)
    answer = pd.DataFrame(rows)
    assert (answer.gained-answer.lost==answer.net).all()
    b = pd.read_table(OUT/'budget.tsv.gz',float_precision='round_trip')
    b = b.query("percent==10 and policy=='cutoff'")
    for policy, grp in [('expanded','all'),('paired','paired'),('fixed','all')]:
        ref = answer.query('policy==@policy').copy()
        if policy=='fixed':
            ref['arm'] = ['structure' if k=='structure' else
                          ('M' if k=='measured' else k)+'_frozen_structure' for k in ref.arm]
        z = ref.merge(b.query('design==@grp'),on=['context','endpoint','arm'],validate='1:1')
        assert len(z)==13*len(ARMS)
        for name in ['tests','hits','gain','gain_lo','gain_hi']:
            np.testing.assert_allclose(z[name+'_x'],z[name+'_y'],atol=1e-11,rtol=0)
    answer.to_csv(OUT/'matched_calibration.tsv',sep='\t',index=False)
    tabs.to_csv(OUT/'calibration_lists.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    print(answer.query("context=='all' and arm in ['structure','eight','measured']")[
        ['policy','arm','tests','hits','net','gain','gain_lo','gain_hi','distinct_actives']
    ].round(3).to_string(index=False))


if __name__=='__main__':
    run()
