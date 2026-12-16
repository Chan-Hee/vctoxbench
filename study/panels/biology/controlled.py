"""Compare pathway recovery and classification with the same chemicals in two screens.

The assay classifiers see the same training and evaluation chemicals. Response
models keep their original unlabelled training data. In the common panel,
pathway selection uses only shared training profiles from both screens.
Other panels estimate the sensitivity to the choice of pathways.
"""
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import itertools
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads

from pathway_readout import (R, OUT, CELLS, MODELS, LABELS, SOURCES, Split, readout,
                             original, panels, groups, folds, build_stacker,
                             matrix, Resample, aucs, ci)
from matched_response import PAIRS, train
from rank_utils import recovery
from repeatability import pathway_order

PANELS = ('common16','screen16','all62')
N = 2000
SEED = 713381


@lru_cache(maxsize=2)
def cultures(cell):
    a = original(cell)
    with np.load(R/'input'/f'{cell}.npz') as z:
        return pd.Index(a['index'][a['complete']]), {p:z['X_'+p] for p in PAIRS}


@lru_cache(maxsize=1)
def common():
    return np.intersect1d(*(cultures(c)[0] for c in CELLS))


@lru_cache(maxsize=25)
def selected(outer, inner):
    shared = common()
    v = ~np.isin(folds[shared,outer],[0,inner])
    assert not np.intersect1d(groups[shared[v]],groups[shared[~v]]).size
    rho = []
    for c in CELLS:
        ix = cultures(c)[0].get_indexer(shared[v])
        a = original(c)
        assert ix.min()>=0 and np.array_equal(a['names'],original(CELLS[0])['names'])
        vals = [a['Ref_'+str(j)][ix] for j in (1,2,3)]
        rho.append(pathway_order(vals,a['names'])[0])
    avg = np.mean(rho,axis=0)
    cols = np.sort(np.lexsort((a['names'], -avg))[:16])
    return cols, np.array(rho), int(v.sum())


def choices(cell,outer,inner):
    return (selected(outer,inner)[0],panels(cell,outer,inner)[0][1],np.arange(62))


def fit_job(job):
    endpoint, outer = job
    task = Split('both',endpoint,outer)
    with patch.object(readout,'W',R/'input'):
        t = build_stacker(task)
    assert (task.y[task.test]==-1).all()
    ix = np.isin(task.test,common())
    idx = task.test[ix]
    n = t.training_n
    struct = np.column_stack([t.pred[v] for v in t.ensemble['QS']])
    cv = struct[:n]
    final = struct[n:][ix]
    reports = []
    for cell in CELLS:
        stub = SimpleNamespace(cohort=cell,i=outer,fold=task.fold)
        pairs,obs = cultures(cell)
        pos = pairs.get_indexer(idx)
        assert pos.min()>=0
        parts = [pd.DataFrame(dict(assay=endpoint,setting=cell,outer=outer,panel=tag,
                                  idx=idx,QS=t.scores['QS'][ix])) for tag in PANELS]
        for source in SOURCES:
            scores = np.full((len(PANELS),n),np.nan)
            for j in range(1,5):
                tr,query = task.parts((j,))
                blocks = [k for k in task.blocks if k!=j]
                keys = np.concatenate([task.blocks[k] for k in blocks])
                np.testing.assert_array_equal(np.sort(keys),tr)
                z = np.concatenate([matrix(stub,source,(j,k),task.blocks[k])
                                    for k in blocks])[np.argsort(keys)]
                u = matrix(stub,source,(j,),query)
                loc = np.searchsorted(task.tr,query)
                assert np.array_equal(task.tr[loc],query) and np.isnan(scores[:,loc]).all()
                for a,cols in enumerate(choices(cell,outer,j)):
                    scores[a,loc] = readout.logit(z[:,cols],task.y[tr],u[:,cols])
            assert np.isfinite(scores).all()
            keys = np.concatenate(list(task.blocks.values()))
            np.testing.assert_array_equal(np.sort(keys), task.tr)
            x = np.concatenate([matrix(stub,source,(k,),task.blocks[k])
                                 for k in task.blocks])[np.argsort(keys)]
            target = ({p:obs[p][pos] for p in PAIRS} if source=='M' else
                      {source:matrix(stub,source,(),idx)})
            for a,cols in enumerate(choices(cell,outer,0)):
                clf = train(x[:,cols],task.y[task.tr])
                cal = train(np.column_stack((cv,scores[a])),task.y[task.tr])
                for name,m in target.items():
                    u = clf.predict_proba(m[:,cols])[:,1]
                    parts[a]['path_'+name] = u
                    parts[a]['QS_'+name] = cal.predict_proba(np.column_stack((final,u)))[:,1]
        reports += parts
    return pd.concat(reports,ignore_index=True)


def estimate_ranks(d,wt,cell,method):
    base = original(cell)
    idx = d.idx.to_numpy()
    pos,obs = cultures(cell)
    ix = pos.get_indexer(idx)
    ix_all = pd.Index(base['index']).get_indexer(idx)
    assert min(ix)>=0 and min(ix_all)>=0
    num = np.zeros((len(SOURCES),len(wt)))
    mass = np.zeros(len(wt))
    for fold in range(1,6):
        f = (d.outer.to_numpy()==fold)
        cols = choices(cell,fold,0)[PANELS.index(method)]
        preds = {m:base['X_'+m][ix_all[f]][:,cols] for m in MODELS}
        w = np.ascontiguousarray(wt[:,f])
        count = w.sum(1) * (np.count_nonzero(w,axis=1)>=2)
        mass += count
        for j,p in enumerate(PAIRS,1):
            ref = base['Ref_'+str(j)][ix[f]][:,cols]
            preds['M'] = obs[p][ix[f]][:,cols]
            out = recovery(idx[f],{'ref':ref},preds,w,strata=np.ones(f.sum(),int))
            for i,m in enumerate(SOURCES):
                num[i] += out[m,'ref'].mean(axis=0)*count/3
    assert mass[0]==len(d) and mass.min()>0
    return num/mass


def calc(data, bootstrap, largest):
    rows = []
    def save(method,cell,ep,n,mass):
        for i,src in enumerate(SOURCES):
            q = dict(panel=method,setting=cell,assay=ep,n=int(n),source=src)
            for j,key in enumerate(['rho','delta_auroc','delta_ap']):
                r = mass[i,:,j]
                diff = mass[-1,:,j]-r
                name=key.replace('delta_','')
                q.update(ci(r[:-1],key))
                q.update(ci(diff[:-1],name+'_gap'))
                q[name+'_omit'] = r[-1]
                q[name+'_gap_omit'] = diff[-1]
            rows.append(q)

    for method in PANELS:
        comp = []
        for ep in LABELS:
            paired = data[(data.panel==method)&(data.assay==ep)]
            out = []
            for cell in CELLS:
                q = paired[paired.setting==cell].sort_values('idx')
                if cell==CELLS[0]:
                    pair = q
                    w = bootstrap(q.split_group)
                    weights = np.vstack([w,(q.split_group!=largest).astype('i2').to_numpy()])
                else:
                    for k in ('idx','y','QS','split_group','outer'):
                        np.testing.assert_array_equal(pair[k],q[k])
                rho = estimate_ranks(q,weights,cell,method)
                qs = aucs(q.y,q.QS,weights)
                aug = [aucs(q.y,q['QS_'+m],weights) for m in MODELS]
                aug.append(np.mean([aucs(q.y,q['QS_'+p],weights) for p in PAIRS],axis=0))
                gain = np.stack(aug)-qs[None,:,:]
                z = np.concatenate((rho[:,:,None],gain),axis=2)
                out.append(z)
            comp.append(np.stack(out))
            for cell,z in zip(CELLS+['MCF7_minus_HepaRG'],out+[out[1]-out[0]]):
                save(method,cell,ep,len(pair),z)
        m = np.mean(comp,axis=0)
        for cell,z in zip(CELLS+['MCF7_minus_HepaRG'],[m[0],m[1],m[1]-m[0]]):
            save(method,cell,'macro',data.idx.nunique(),z)
        print(method,'scores and ranks compared',flush=True)
    return pd.DataFrame(rows)


def run(jobs):
    with mp.get_context('fork').Pool(jobs) as pool:
        result = pool.map(fit_job, itertools.product(LABELS,range(1,6)))
    # Test labels enter only after the probabilities have been generated.
    keys = ['setting','idx','outer','assay']
    pred = pd.concat(result,ignore_index=True)
    saved = pd.read_table(OUT/'shared_predictions.tsv.gz',float_precision='round_trip')
    q = pred.merge(saved[keys+['QS']],on=keys,validate='m:1',suffixes=('','_common'))
    assert len(pred)==len(q) and not pred.duplicated(keys+['panel']).any()
    np.testing.assert_allclose(q.QS,q.QS_common,atol=1e-11,rtol=0)
    labels = pd.read_table(R.parent/'ranking/input/outer.tsv.gz',float_precision='round_trip')
    data = pred.merge(labels[keys+['parent_key','split_group','y']],on=keys,validate='m:1')
    assert len(data)==len(pred) and data.notna().all().all()
    assert set(data.idx)==set(saved.idx).intersection(common())
    data.to_csv(OUT/'controlled_scores.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    selection = []
    for outer in range(1,6):
        for inner in range(5):
            picks,rho,n = selected(outer,inner)
            a = original(CELLS[0])
            for j,signature in enumerate(a['names']):
                selection.append(dict(outer=outer,inner=inner,n=n,signature=signature,
                                      HepaRG=rho[0,j],MCF7=rho[1,j],selected=j in picks))
    pd.DataFrame(selection).to_csv(OUT/'controlled_panels.tsv',sep='\t',index=False)
    print('Matched test set',len(data)//6,'assay calls in each setting,',
          data.idx.nunique(),'chemicals,',data.split_group.nunique(),'groups',flush=True)
    largest = data.drop_duplicates('idx').split_group.value_counts().index[0]
    print('Largest group for evaluation sensitivity',largest,flush=True)
    set_num_threads(min(config.NUMBA_NUM_THREADS,max(1,int(os.getenv('THREADS','4')))))
    out = calc(data,Resample(data.split_group,N,SEED),largest)
    out.to_csv(OUT/'controlled_effects.tsv',sep='\t',index=False)
    print(out.query("assay=='macro' and source=='ExPO'")[[
        'panel','setting','rho_gap','rho_gap_lo','rho_gap_hi','auroc_gap','auroc_gap_lo','auroc_gap_hi'
    ]].round(4).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-j',type=int,default=3)
    args=p.parse_args()
    if args.j<1 or not __debug__:
        raise ValueError('Use at least one worker and enable Python assertions.')
    run(args.j)
