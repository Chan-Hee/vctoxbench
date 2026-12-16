"""Reconstruct pair identities, orders and joint intervals independently.

This verifier uses no analysis modules. It starts from the original QSAR
scores, independent-culture contributions and the new coefficients for
predicted expression. Equal-task estimates are reconstructed from the
pair decisions, including a second calculation of the paired intervals.
"""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
D = ROOT/'panels/ranking'
BASE = ROOT/'analysis/results'
KEY = ['context','endpoint','outer_fold','parent_key']
NAMES = ['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG','eight']


def read(p):
    return pd.read_table(p,float_precision='round_trip',keep_default_na=False)


def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2.e-12)


def main():
    if sys.flags.optimize:
        raise ValueError('Leave assertions enabled.')
    original = read(D/'input/outer.tsv.gz').rename(
        columns={'setting':'context','assay':'endpoint','outer':'outer_fold'})
    ref = read(BASE/'culture_components.tsv')
    data = read(D/'results/culture_terms.tsv.gz')
    meta = read(D/'results/culture_pairs.tsv.gz')
    pairs = read(D/'results/adjacent.tsv.gz').query('design=="paired"')
    report = read(D/'results/culture_orders.tsv')
    assert len(data)==len(ref)==10207 and len(report)==630
    assert set(data.parent_key) == set(ref.parent_key)
    i = KEY+['split_group','y']
    x = data.merge(ref,on=i,validate='1:1',suffixes=('','_ref'))
    assert len(x)==len(data)
    for col in data:
        if col.startswith('rna_'):
            check(x[col],x[col+'_ref'])
    all_q = original.sort_values('idx')
    assert len(all_q)==11097 and not all_q.duplicated(KEY).any()
    z = all_q.merge(data,on=i,how='left',validate='1:1')
    for k,part in z[z.eight.notna()].groupby('selected'):
        check(part[k],part.eight)
    assert set(NAMES[:-1])==set(z.selected)
    check(z.eight.notna().sum(),10207)
    # Rebuild pairs sequentially, without using stored adjacent IDs.
    ranks, kept = [],[]
    for key,b in z.groupby(KEY[:3]):
        sort = sorted(b.itertuples(),key=lambda a:(-a.QS,hashlib.sha256(a.parent_key.encode()).digest()))
        for l,r in zip(sort[::2], sort[1::2]):
            if r.y>l.y:
                l,r=r,l
            if l.y!=r.y:
                ranks.append((*key,l.parent_key,r.parent_key))
            if np.isfinite(l.eight) and np.isfinite(r.eight):
                kept.append((l.Index,r.Index))
    assert len(ranks)==1306
    assert set(ranks)==set(map(tuple,pairs[['context','endpoint','fold','active','inactive']].values))
    assert len(kept)==len(meta)==4680
    l,r=(z.loc[list(idx)].reset_index(drop=True) for idx in zip(*kept))
    assert np.array_equal(l[KEY].values,meta[KEY].values)
    assert np.array_equal(r.parent_key.values,meta.parent_key_other.values)
    assert np.array_equal(l.y==r.y,meta.same_call)
    assert np.array_equal(l.split_group==r.split_group,meta.shared_group)
    assert int(meta.same_call.sum())==3578
    # Compare odds times exp(RNA term) instead of adding terms on a logit scale.
    odds = [a.QS.to_numpy()/(1-a.QS.to_numpy()) for a in (l,r)]

    def order(x,y):
        return (x>y)*1.+(x==y)*.5

    def score(tag):
        a,b=l[tag].values,r[tag].values
        return order(odds[0]*np.exp(a),odds[1]*np.exp(b)),order(a,b)

    def agree(a,b):
        return np.where((a==.5)|(b==.5),.5,(a==b)*1.)

    m = {}
    for j in range(1,4):
        m[j] = [score(f'rna_{j}_{k}') for k in range(1,4) if k!=j]
    original_q=order(*odds)
    correct = np.mean([p for v in m.values() for p,_ in v],axis=0)
    agreement = np.mean([agree(a[1],b[1]) for a,b in m.values()],axis=0)
    replicate = [((a[0]==1)&(b[0]==1)&(original_q==0),
                  (a[0]==0)&(b[0]==0)&(original_q==1)) for a,b in m.values()]
    assert not (original_q==.5).any()
    first,second=(np.mean(k,axis=0) for k in zip(*replicate))
    three,_ = score('rna_123_123')
    v = {'one':dict(correct=correct,agreement=agreement,repeat_correction=first,
                    repeat_error=second,repeat_net=first-second),
         'three':dict(correct=three,three_minus_one=three-correct)}
    for tag in NAMES:
        a,b=score(tag)
        assoc=np.mean([agree(b,y) for u in m.values() for _,y in u],axis=0)
        v[tag]=dict(correct=a,agreement=assoc,agreement_gap=agreement-assoc,
                    one_minus_v=correct-a,three_minus_v=three-a,term_tie=1.*(b==.5))
    for arm in v.values():
        arm['gain'] = arm['correct']-original_q
        arm['fixed'] = original_q
    families = sorted(set(original.split_group))
    rng = np.random.default_rng(20261218)
    weights = np.zeros((5001,len(families)),np.int16)
    weights[0]=1
    for row in weights[1:]:
        np.add.at(row,rng.choice(len(families),size=len(families)),1)
    assert (weights.sum(1)==len(families)).all()
    xx,yy=[pd.Index(families).get_indexer(g.split_group) for g in (l,r)]
    checked = intervals = 0
    for kind,frame in report.groupby('subset'):
        mask = (l.y == r.y) == kind.startswith('same')
        if kind.endswith('_unlinked'):
            mask &= (xx!=yy)
        assert mask.sum()==frame.query('context=="all"').pairs.unique().item()
        order_cols=[(model,stat) for model,row in v.items() for stat in row
                    if not kind.startswith('same') or (model!='three' and
                    stat in ['agreement','agreement_gap','term_tie'])]
        records = np.stack([v[model][stat] for model,stat in order_cols])
        checks=[]
        for (c,e),ix in l[mask].groupby(['context','endpoint']).groups.items():
            w=weights[:,xx[ix]]*weights[:,yy[ix]]
            assert w.sum(1).min()>0
            by_task=frame[(frame.context==c)&(frame.endpoint==e)].set_index('arm')
            assert by_task.pairs.eq(len(ix)).all()
            y=records[:,ix]@w.T/w.sum(1)
            for (model,stat),values in zip(order_cols,y):
                check(values[0],float(by_task.loc[model,stat]))
                checked+=1
            checks.append(y)
        assert len(checks)==12
        target=frame[frame.context=='all'].set_index('arm')
        for (model,stat),values in zip(order_cols,sum(checks)/12):
            row=target.loc[model]
            check(values[0],float(row[stat]))
            check(np.percentile(values[1:],[2.5,97.5]),[float(row[stat+k]) for k in ('_lo','_hi')])
            check(float(row[stat+'_B']),5000)
            intervals+=1
    print('Reconstructed 1,306 primary pairs, 4,680 complete pairs,',checked,
          'task estimates and',intervals,'joint intervals in the culture analysis.')


if __name__=='__main__':
    main()
