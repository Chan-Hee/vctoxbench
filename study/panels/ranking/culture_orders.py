"""Do near-neighbour rankings of chemicals recur in two unshared cultures?

Fix the original structural score, pairing and validation choices. Compare
expression terms alone, then add each term to the same structural logit.
All three possible single-culture training positions are averaged within
each pair. Scaffold resampling is joint across tasks and models.
"""
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rerank import ROOT, OUT, ci, load, weights

warnings.simplefilter('error', ConvergenceWarning)
DB = Path(os.environ.get('VC_ANALYSIS', ROOT.parents[1] / 'analysis')) / 'results'
Q = ['LR', 'KNN', 'SVM', 'RF', 'DMP']
MODELS = ['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
K = ['context','endpoint','outer_fold']
INDEX = K + ['parent_key']
SEED = 20261218
CULTURES = [(1,2,3), (2,1,3), (3,1,2)]
TERMS = ['rna_'+str(t)+'_'+str(u) for t,i,j in CULTURES for u in (i,j)]


def read(path):
    return pd.read_table(path, float_precision='round_trip', keep_default_na=False)


def calibrated(training, y, test):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1., solver='lbfgs', max_iter=3000))
    m.fit(training, y)
    z = m[0].transform(test) * m[-1].coef_[0]
    p = expit(z.sum(1) + m[-1].intercept_[0])
    np.testing.assert_allclose(p, m.predict_proba(test)[:,1], atol=1e-13, rtol=0)
    return p, z[:, -1]


def refit(a):
    """The inner predictions only are used to fit structural and joint calibration."""
    meta = read(DB/'culture_folds.tsv').rename(columns={'outer':'outer_fold'}).set_index(K)
    design = read(ROOT/'input/culture_readouts.tsv.gz')
    base = read(DB/'culture_scores.tsv')
    terms = read(DB/'culture_components.tsv')
    ident = INDEX + ['split_group','y']
    original = base.merge(terms, on=ident, validate='1:1')
    for t,i,j in CULTURES:
        np.testing.assert_allclose(original[f'base_{t}_{i}'], original[f'base_{t}_{j}'],
                                   atol=1e-12, rtol=0)
    for suffix in [f'{t}_{u}' for t,i,j in CULTURES for u in (i,j)] + ['123_123']:
        np.testing.assert_allclose(expit(original['base_'+suffix]+original['rna_'+suffix]),
                                   original['QS+M_'+suffix], atol=1e-12, rtol=0)
    assert len(design) == 51035 and len(original) == 10207
    assert not design.duplicated(INDEX).any() and not a.duplicated(INDEX).any()
    assert design.groupby(['context','endpoint','idx']).size().eq(5).all()
    frame = design.merge(a[K[:2]+['idx','parent_key','split_group','y','selected','outer_fold']]
                         .rename(columns={'outer_fold':'held'}),
                         on=K[:2]+['idx','parent_key'],validate='m:1',how='left')
    assert len(frame) == len(design) and frame.notna().all().all()
    assert np.array_equal(frame.held == frame.outer_fold, frame.block == 0)
    result = []
    for task,d in frame.groupby(K, sort=True):
        m = meta.loc[task]
        train, test = d[d.block>0].copy(), d[d.block==0].copy()
        assert (len(train),len(test)) == (m.rna_train,m.test)
        assert set(train.block)=={1,2,3,4} and set(train.y)=={0,1}
        assert not set(train.split_group) & set(test.split_group)
        assert not d.groupby('split_group').block.nunique().gt(1).any()
        assert not set(train.parent_key) & set(test.parent_key)
        s = test[ident].merge(original, on=ident,validate='1:1',how='left')
        assert len(s)==len(test) and s.notna().all().all()
        y = train.y.to_numpy()
        prob, _ = calibrated(train[Q].values,y,test[Q].values)
        np.testing.assert_allclose(prob,s.QS,atol=1e-12,rtol=0)
        # Independently reproduce the original two-model calibration.
        d = d.copy()
        d['two'] = np.choose(
            d.block.map({j:int(m['choice_'+str(j)]=='LDM') for j in range(5)}),
            [d.PR.values,d.LDM.values])
        prob, _ = calibrated(d.loc[d.block>0,Q+['two']].values,y,
                             d.loc[d.block==0,Q+['two']].values)
        np.testing.assert_allclose(prob,s['QS+V'],atol=1e-12,rtol=0)
        rows = s[ident+TERMS+['rna_123_123']].copy()
        for model in MODELS:
            _, term = calibrated(train[Q+[model]].values,y,test[Q+[model]].values)
            rows[model] = term
        selected = test.selected.unique().item()
        rows['eight'] = rows[selected]
        result.append(rows)
    z = pd.concat(result,ignore_index=True)
    assert len(z)==10207 and z.parent_key.nunique()==1745 and z.split_group.nunique()==1008
    return z


def original_neighbours(a):
    mat = []
    for _,t in a.groupby(K):
        q = t.sort_values(['QS','hash'],ascending=[False,True])
        ix = q.index.to_numpy()
        mat.append(ix[:2*(len(ix)//2)].reshape(-1,2))
    i,j = np.vstack(mat).T
    assert len(set(i) & set(j))==0
    # Active first in opposite-call pairs. Maintain original order in the rest.
    y = a.y.to_numpy()
    pos = np.where(y[i]<y[j],j,i)
    neg = np.where(y[i]<y[j],i,j)
    assert (y[pos]>=y[neg]).all()
    assert (y[pos]!=y[neg]).sum()==1306
    return pos, neg


def agree(a,b):
    return .5*(1+np.sign(a)*np.sign(b))


def credit(x):
    return .5*(1+np.sign(x))


def contributions(a,i,j):
    """Per-pair scores. A pair never receives more weight for more measurements."""
    def delta(col):
        v = a[col].to_numpy()
        return v[i]-v[j]
    terms = delta(TERMS).reshape(len(i),3,2)
    structure = logit(a.QS.values[i])-logit(a.QS.values[j])
    q = credit(structure)
    g = structure[:,None,None]
    m = credit(terms+g)
    correct = np.maximum(m-q[:,None,None],0)
    lost = np.maximum(q[:,None,None]-m,0)
    single = m.mean((1,2))
    paired = dict(
        agreement=agree(terms[:,:,0],terms[:,:,1]).mean(1),
        term_tie=(terms==0).mean((1,2)),
        correct=single, fixed=q, gain=single-q,
        corrected=correct.mean((1,2)), new_error=lost.mean((1,2)),
        repeat_correction=correct.min(2).mean(1),
        repeat_error=lost.min(2).mean(1),
        repeat_net=(correct.min(2)-lost.min(2)).mean(1))
    three = delta('rna_123_123')
    score = credit(structure+three)
    yield 'one', paired
    yield 'three', dict(correct=score,fixed=q,gain=score-q,
                        term_tie=(three==0).astype(float),three_minus_one=score-single,
                        corrected=np.maximum(score-q,0),new_error=np.maximum(q-score,0))
    for model in MODELS+['eight']:
        v = delta(model)
        rho = agree(terms,v[:,None,None]).mean((1,2))
        x = credit(structure+v)
        yield model, dict(agreement=rho,agreement_gap=paired['agreement']-rho,
                          term_tie=(v==0).astype(float),
                          correct=x,fixed=q,gain=x-q,one_minus_v=single-x,
                          three_minus_v=score-x,corrected=np.maximum(x-q,0),
                          new_error=np.maximum(q-x,0))


def analyse(d,rows):
    a = d.merge(rows,on=INDEX+['y','split_group'],how='left',validate='1:1',sort=False)
    assert len(a)==11097 and np.array_equal(a.idx.values,d.idx.values)
    i,j = original_neighbours(a)
    use = a.eight.notna().values
    good = use[i]&use[j]
    i,j = i[good], j[good]
    assert a.iloc[np.r_[i,j]][TERMS+MODELS].notna().all().all()
    same = a.y.values[i]==a.y.values[j]
    groups, draw = weights(a.split_group,SEED)
    labels = groups.get_indexer(a.split_group)
    assert labels.min()>=0
    meta = a.iloc[i][K+['parent_key','y','split_group','QS']].reset_index(drop=True)
    for k in ('parent_key','y','split_group','QS'):
        meta[k+'_other'] = a[k].values[j]
    meta['same_call'] = same
    linked = labels[i]==labels[j]
    meta['shared_group'] = linked
    metrics = list(contributions(a,i,j))
    data = []
    for selection, keep in [('opposite',~same),('same',same),
                            ('opposite_unlinked',~same & ~linked),('same_unlinked',same & ~linked)]:
        values,fields = [],[]
        for model,content in metrics:
            for name,value in content.items():
                if selection.startswith('same') and name not in ('agreement','agreement_gap','term_tie'):
                    continue
                values.append(value)
                fields.append((model,name))
        x = np.stack(values,axis=1)
        assert np.isfinite(x).all()
        tasks = []
        for task,idx in meta[keep].groupby(K[:2]).groups.items():
            idx = np.asarray(idx)
            weight = draw[:,labels[i[idx]]].astype(np.float64)*draw[:,labels[j[idx]]]
            with np.errstate(invalid='ignore'):
                avg = (weight@x[idx])/weight.sum(1,keepdims=True)
            np.testing.assert_allclose(avg[0],x[idx].mean(axis=0),atol=1e-13)
            tasks.append((*task,len(idx),avg))
        assert len(tasks)==12 and sum(t[2] for t in tasks)==int(keep.sum())
        segments = [(c,e,n,z,1) for c,e,n,z in tasks]
        for c in ('HepaRG','MCF7','all'):
            take = [(n,z) for cell,_,n,z in tasks if cell==c or c=='all']
            segments.append((c,'mean',sum(n for n,_ in take),np.mean([z for _,z in take],axis=0),len(take)))
        for c,e,n,z,size in segments:
            for model,_ in metrics:
                if selection.startswith('same') and model=='three':
                    continue
                row = dict(context=c,endpoint=e,subset=selection,tasks=size,pairs=n,arm=model)
                for col,(key,field) in enumerate(fields):
                    if key==model:
                        row.update(ci(z[:,col],field))
                if 'correct' in row:
                    assert np.isclose(row['corrected']-row['new_error'],row['gain'])
                    assert np.isclose(row['correct']-row['fixed'],row['gain'])
                data.append(row)
    return meta,pd.DataFrame(data)


def main():
    raw = load()
    fitted = refit(raw)
    matched,result = analyse(raw,fitted)
    for k,t in [('culture_terms',fitted),('culture_pairs',matched)]:
        t.to_csv(OUT/(k+'.tsv.gz'),index=False,sep='\t',
                 compression={'method':'gzip','mtime':0})
    result.to_csv(OUT/'culture_orders.tsv',index=False,sep='\t')
    print(len(fitted),'fitted contributions',len(matched),'complete pairs',len(result),'contrasts')
    print(result.query('context=="all" and arm in ["one","three","eight"]')
          [['subset','arm','pairs','agreement','agreement_gap','correct','fixed','gain',
            'repeat_correction','repeat_error','one_minus_v','three_minus_v']].to_string(index=False))


if __name__=='__main__':
    main()
