"""Agreement with QSAR inside each observed activity class.

No model is selected, fitted or scored with the test call. We use the call
only to define strata of the rank statistic on fixed held-out predictions.
"""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from numba import config, set_num_threads
from scipy.stats import rankdata
from rank_utils import recovery
from readout_order import PRED, BOOT, SEED, OUT, SOURCES
from inference import Resample, ci


def explicit(x, strata, w):
    """Reconstruct replicates by duplicating rows, independent of rankboot."""
    out = np.zeros(x.shape[1]-1)
    n = 0
    for level in np.unique(strata):
        loc = np.flatnonzero(strata==level)
        take = np.repeat(loc,w[loc].astype(int))
        if np.unique(take).size < 2:
            continue
        a = rankdata(x[take], axis=0)
        a -= a.mean(0)
        d = np.linalg.norm(a,axis=0)
        ok = d[1:]*d[0]
        u = np.divide(a[:,0] @ a[:,1:],ok,out=np.zeros_like(out),where=ok>0)
        out += u*len(take)
        n += len(take)
    return out/max(1,n)


def calculate(task, w):
    x = task[['QS', *['path_'+k for k in PRED[1:]]]].to_numpy()
    fold = task.outer.to_numpy(dtype=int)
    y = task.y.to_numpy(dtype=int)
    assert set(y)=={0,1} and set(fold)==set(range(1,6))
    ref = {'base':x[:,:1]}
    tests = {m:x[:,j:j+1] for j,m in enumerate(PRED) if j}
    out = []
    for strata in [fold, 2*fold+y]:
        eligible = sum((np.count_nonzero(w[:,strata==s],axis=1)>=2)*w[:,strata==s].sum(1)
                       for s in np.unique(strata))
        assert eligible.min()>0
        z = recovery(np.arange(len(task)),ref,tests,w,strata=strata)
        a = np.array([z[m,'base'][0] for m in PRED[1:]])
        for i in range(4):
            np.testing.assert_allclose(explicit(x,strata,w[i]),a[:,i],atol=1.e-12,rtol=0)
        out.append(np.vstack((a[:-3],a[-3:].mean(0))))
    return np.stack(out,axis=-1), int(eligible[0])


def run():
    set_num_threads(min(config.NUMBA_NUM_THREADS, max(1,int(os.environ.get('THREADS','4')))))
    raw = pd.read_table(OUT/'controlled_scores.tsv.gz',float_precision='round_trip')
    boot = Resample(raw.split_group,BOOT,seed=SEED)
    prior = pd.read_table(OUT/'readout_order.tsv',float_precision='round_trip').set_index(
        ['panel','setting','assay','source'])
    rows = []

    def write(panel,cell,assay,n,n_eligible,vals):
        for i,m in enumerate(SOURCES[1:]):
            row = dict(panel=panel,setting=cell,assay=assay,source=m,records=n,eligible=n_eligible)
            for k,tag in enumerate(['overall','within_call']):
                a = vals[i,:,k]
                row.update(ci(a,tag), **ci(a-vals[-1,:,k],tag+'_minus_measured'))
            p = prior.loc[(panel,cell,assay,m)]
            for suffix in ['', '_lo','_hi']:
                np.testing.assert_allclose(row['overall'+suffix],p['structure_rho'+suffix],
                                           atol=1.e-11,rtol=0)
            rows.append(row)
    for (panel,cell),block in raw.groupby(['panel','setting']):
        vals, count = [], 0
        for ep,t in block.groupby('assay'):
            q = t.sort_values('idx')
            a, n = calculate(q, boot(q.split_group))
            write(panel,cell,ep,len(q),n,a)
            vals.append(a)
            count += n
        assert len(vals)==6
        write(panel,cell,'macro',len(block),count,np.mean(vals,axis=0))
    d = pd.DataFrame(rows)
    assert len(d)==378 and d.within_call_B.eq(BOOT).all()
    d.to_csv(OUT/'within_call.tsv',sep='\t',index=False)
    cols = ['source','setting','overall','within_call','within_call_minus_measured',
            'within_call_minus_measured_lo','within_call_minus_measured_hi']
    print(d.query("assay=='macro' and panel=='common16'")[cols].round(4).to_string(index=False))


if __name__=='__main__':
    run()
