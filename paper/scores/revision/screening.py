"""Rebuild the expanded 7-capacity screen, including ties and resampled quotas."""
from hashlib import sha256
import numpy as np
import pandas as pd
from numba import njit
from common import draws,read,stats,indexes,close,KEY
ARMS = ('structure','eight','measured')
LEVELS = (2,5,10,15,20,25,30)

@njit
def count(w,order,y,perfold):
    # Fill positions by traversing repeated records, avoiding score interpolation.
    hits = np.zeros((len(w),len(order)),dtype=np.int32)
    slots = np.zeros(len(y),np.int32)
    for i in range(len(w)):
        k = perfold[i]
        if not k:
            continue
        locked = k//2
        before = 0
        fixed = 0
        slots[:] = 0
        for j in order[0]:
            after = before+w[i,j]
            if before < locked:
                fixed += y[j]*(min(after,locked)-before)
            slots[j] = max(0,min(after,locked+k)-max(before,locked))
            before = after
            if after >= locked+k:
                break
        for a in range(len(order)):
            hits[i,a] = fixed
            left = k-locked
            for j in order[a]:
                if slots[j] > 0:
                    m = min(slots[j],left)
                    hits[i,a] += m*y[j]
                    left -= m
                    if not left:
                        break
            assert left==0
    return hits

def allocate(sizes,percent):
    n = sizes.sum(1)
    k = (n*percent+99)//100
    quotient,remainder = np.divmod(k[:,None]*sizes,n[:,None])
    # Earlier outer-fold number breaks a tie in fractional parts.
    order = np.argsort(np.argsort(-remainder,axis=1,kind='stable'),axis=1)
    assigned = quotient+(order<(k-quotient.sum(1))[:,None])
    assert np.array_equal(assigned.sum(1),k)
    return assigned

def analyse(d):
    lists = read('data/lists.tsv.gz').rename(columns={'context':'setting','endpoint':'assay','outer_fold':'outer'})
    keys = KEY+['outer','parent_key','y']
    q = lists.loc[lists.design=='all',keys+['structure','eight','measured']]
    d = d.merge(q,on=keys,validate='1:1')
    assert len(d)==11097
    close(d.eight,d.QS_full_V8)
    close(d.measured,d.QS_full_M)
    # QS_full (Fig. 2d) expands fitting alone. Fig. 6 expands calibration too.
    assert not np.allclose(d.structure,d.QS_full)
    f = read('figures/Fig6/d_capacity.tsv')
    f = f[(f.design=='all')&(f.context=='all')&(f.policy=='cutoff')].set_index(['percent','arm'])
    g,w = draws(d.split_group,seed=20261221)
    bag = {p:[] for p in LEVELS}
    for (cell,ep),z in d.groupby(KEY):
        chunks = []
        for _,t in z.groupby('outer'):
            labels = np.array([sha256(k.encode()).hexdigest() for k in t.parent_key])
            # The expanded reference is calibrated on all available labels.
            # The two RNA combinations use only the paired calibration records.
            order = np.stack([np.lexsort((labels,-t[c].values)) for c in
                              ['structure','QS_full_V8','QS_full_M']])
            chunks.append((np.ascontiguousarray(w[:,indexes(g,t.split_group)]),order,t.y.values.astype(int)))
        sizes = np.column_stack([b[0].sum(1) for b in chunks])
        for pc in LEVELS:
            k = allocate(sizes,pc)
            raw = sum(count(*b,k[:,i]) for i,b in enumerate(chunks))
            bag[pc].append((k[0].sum(),raw[0],100*raw/k.sum(1)[:,None]))
    rows = []
    for pc in LEVELS:
        n,found,rates = zip(*bag[pc])
        values = np.mean(rates,axis=0)
        for arm,ref in [(1,0),(2,0),(2,1)]:
            s = f.loc[(pc,ARMS[arm])]
            key = 'vs_eight' if ref==1 else 'gain'
            diff = values[:,arm]-values[:,ref]
            info = stats(diff)
            close([info['change'],info['change_lo'],info['change_hi']],
                  [s[key],s[key+'_lo'],s[key+'_hi']])
            a = sum(found)
            assert a[arm]==s.hits and sum(n)==s.tests
            # A basic interval is a diagnostic, not the prespecified percentile interval.
            rows.append(dict(percent=pc,arm=ARMS[arm],reference=ARMS[ref],
                 tests=sum(n),active=int(a[arm]),other_active=int(a[ref]),**info,
                 basic_lo=2*diff[0]-info['change_hi'],basic_hi=2*diff[0]-info['change_lo']))
    return {'screening':pd.DataFrame(rows)}
