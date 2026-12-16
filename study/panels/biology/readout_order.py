"""Order chemicals by the held-out pathway classifier before combining it with QSAR.

All comparisons are within test folds. A tied pair contributes one half.
Full and narrow-gap comparisons use the same pre-existing 0.01 cutoff and
bootstrap weights as the other rankings, applied to the common test set.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from numba import config, set_num_threads
from rank_utils import recovery
from inputs import CELLS, MODELS

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
sys.path[:0] = [str(HERE.parent),str(HERE.parent/'ranking')]
from inference import Resample, ci
from sampling import bootstrap_pairs

SOURCES = ['QS',*MODELS,'M']
PRED = ['QS', *MODELS, '23', '13', '12']
BOOT = 2000
SEED = 713381


def analyse(q,w):
    y = q.y.to_numpy()
    f = q.outer.to_numpy()
    ix = np.arange(len(y))
    scores = q[['QS',*['path_'+k for k in PRED[1:]]]].to_numpy()
    target = scores[:,0:1]
    raw = {m:scores[:,i:i+1] for i,m in enumerate(PRED)}
    ranks = recovery(ix,{'qs':target},raw,w,strata=f)
    rho = np.stack([ranks[k,'qs'][0] for k in PRED])
    assert np.isfinite(rho).all()
    p,n = np.where((y[:,None]==1)&(y[None,:]==0)&(f[:,None]==f[None,:]))
    assert len(p)>0
    d = scores[p]-scores[n]
    flag = np.abs(d[:,0])<=0.01
    assert 0<flag.sum()<len(d)
    correct = np.ascontiguousarray((d>0)+.5*(d==0))
    values = []
    for mask in (np.full(len(p),True),flag):
        hit = bootstrap_pairs(w,p[mask],n[mask],correct[mask])
        np.testing.assert_allclose(hit[0],correct[mask].mean(0),atol=5e-13,rtol=0)
        values.append(hit.T)
    x = np.stack([*values,rho],axis=-1)
    return len(p),int(flag.sum()),np.concatenate([x[:-3],x[-3:].mean(0,keepdims=True)])


def run():
    data=pd.read_table(OUT/'controlled_scores.tsv.gz',float_precision='round_trip')
    assert data.idx.nunique()==677 and len(data)==2952*6
    boot = Resample(data.split_group, BOOT, seed=SEED)
    rows=[]
    def record(panel,cell,ep,n,allpairs,closepairs,values):
        for j,m in enumerate(SOURCES):
            r=dict(panel=panel,setting=cell,assay=ep,n=n,source=m,pairs=allpairs,close_pairs=closepairs)
            for k,stat in enumerate(['correct','close','structure_rho']):
                a = values[j,:,k]
                r.update(ci(a,stat))
                r.update(ci(values[-1,:,k]-a,stat+'_gap'))
                r.update(ci(a-values[0,:,k],stat+'_minus_qs'))
            rows.append(r)
    prior = {}
    for (panel,cell), block in data.groupby(['panel','setting']):
        total = []
        counts = np.zeros(2,int)
        for ep,task in block.groupby('assay'):
            q = task.sort_values('idx')
            w = boot(q.split_group)
            a,c,result = analyse(q,w)
            scores=q[['idx','y','outer','QS']].to_numpy()
            if ep in prior:
                np.testing.assert_array_equal(prior[ep][0], scores)
                assert prior[ep][1:]==(a,c)
            prior[ep] = (scores,a,c)
            counts += [a,c]
            total.append(result)
            record(panel,cell,ep,len(q),a,c,result)
        assert len(total)==6
        record(panel,cell,'macro',block.idx.nunique(),*counts,np.mean(total,axis=0))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'readout_order.tsv',sep='\t',index=False)
    print(z.query("assay=='macro' and panel=='common16'")[[
        'setting','source','pairs','close_pairs','correct','structure_rho','close','close_lo','close_hi',
        'close_gap','close_gap_lo','close_gap_hi']].round(3).to_string(index=False))


if __name__=='__main__':
    if not __debug__: raise ValueError('Use Python with assertions enabled.')
    set_num_threads(min(4,config.NUMBA_NUM_THREADS))
    run()
