"""Compare chemical ranks in an independent HepaRG study.

Shared parents evaluate repeatability between studies. New scaffolds assess
rank transfer. For all fitted models compute the statistic for each training
fold before averaging, sharing the same group counts across comparisons.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import config, set_num_threads

R = Path(__file__).resolve().parent
B = Path(os.environ.get('VC_BENCHMARK', R.parents[1]/'benchmark'))
A = Path(os.environ.get('VC_ANALYSIS',B.parent/'analysis'))
OUT = R/'results'
INP = R/'inputs'
sys.path[:0] = [str(R.parent/'biology'),str(R.parent)]
from rank_utils import recovery
from inference import Resample, ci

MODELS = ['PR','LDM','DIC','CPA','ExPO','LPM','DCE','CG']
BOOT = 2000
SEED = 618276


def read(p):
    return pd.read_table(p,keep_default_na=False,float_precision='round_trip')


def groups():
    """Link test structures to any alternate scaffold of a discovery parent."""
    loc = B/'study/analysis'
    f = read(loc/'panel/compounds.tsv')
    flags = read(loc/'checks/tier_eligibility.tsv')
    variants = read(loc/'panel/structural_variants.tsv')
    assert np.array_equal(f.parent_key,flags.parent_key)
    ext = read(B/'profiles/external/flags.tsv').set_index('parent_key')
    assert len(ext)==310 and ext.index.is_unique
    data = read(B/'raw/external_HepaRG.tsv')
    assert data.groupby('parent_key').smiles.nunique().eq(1).all()
    ext['query_smiles'] = data.drop_duplicates('parent_key').set_index('parent_key').smiles
    links = {}
    def root(k):
        while k != links.get(k, k):
            k = links[k]
        return k
    def join(parent, scaffold):
        a, b = root('P_'+parent), root('S_'+scaffold)
        links[max(a,b)] = min(a,b)
    for df in (f, variants):
        for row in df.itertuples():
            join(row.parent_key, row.scaffold_key)
            join(row.parent_key, row.split_group)
    for parent, sc in ext.scaffold_key.items():
        join(parent,sc)
    known = {root('P_'+k) for k in f.loc[flags.either.eq(1),'parent_key']}
    ext['block'] = [root('P_'+k) for k in ext.index]
    ext['new'] = ~ext.block.isin(known)
    ext['shared'] = ext.index.isin(f.loc[flags.HepaRG.eq(1),'parent_key'])
    ext['original_fold'] = f.set_index('parent_key').outer_fold.reindex(ext.index).fillna(0).astype(int)
    ext['same'] = ext.query_smiles.eq(f.set_index('parent_key').smiles.reindex(ext.index))
    ext['strict'] = ext['new'] & ext.strict_three.astype(bool)
    assert (ext['new'] <= ext.unique_scaffold).all() and ext.shared.sum() == 64
    assert not (ext['new'] & ext.shared).any()
    assert not ext.loc[ext['new'],'block'].isin(known).any()
    assert ext.groupby('scaffold_key').block.nunique().max()==1
    return ext


def statistic(test, reference, w, folds):
    """Weight fold-specific rank recoveries by eligible chemical counts."""
    complete = np.zeros(len(w),bool)
    for fold in np.unique(folds):
        complete |= (np.count_nonzero(w[:,folds == fold],axis=1) >= 2)
    ans = recovery(np.arange(len(folds)),reference,test,w,strata=folds)
    for z in ans.values():
        z[:, ~complete] = np.nan
    assert complete[0]
    return ans


def report(pop, condition, selection, n, ng, values, names, output, detail):
    for (model, target), x in values.items():
        assert x.shape == (len(names),BOOT+1)
        baseref = values['M',target]
        tags = dict(population=pop,level=condition,aggregation=selection,
                    n=n,groups=ng,source=model,target=target)
        output.append(dict(**tags,**ci(x.mean(0),'rho'),
                           **ci((baseref-x).mean(0),'measured_gap')))
        detail.extend(dict(**tags, pathway=name,rho=val) for name,val in zip(names,x[:,0]))


def run(validation_only=None):
    set_num_threads(min(config.NUMBA_NUM_THREADS,max(1,int(os.getenv('THREADS','4')))))
    OUT.mkdir(exist_ok=True)
    with np.load(validation_only or INP/'independent.npz') as z:
        x = dict(z)
    with np.load(INP/'shared.npz') as z:
        old = dict(z)
    panel = groups().loc[x['ids']].copy()
    dose = read(A/'transfer/doses.tsv').set_index('parent_key').loc[old['ids']]
    assert set(old['ids']) == set(panel[panel.shared].index)
    ratio = dose[['low','mid','high']].values / old['dose']
    panel['aligned'] = False
    panel.loc[old['ids'],'aligned'] = (np.maximum(ratio,1/ratio) <= 1.1).all(1)
    panel['aligned'] &= panel.same
    names = x['names']
    info = read(INP/'coverage.tsv')
    np.testing.assert_array_equal(info.loc[info.included,'signature'], names)
    np.testing.assert_array_equal(names, old['names'])
    assert len(names)==59 and len(set(names))==len(names)
    print('Population sizes',panel[['shared','aligned','new','strict']].sum().to_dict(),flush=True)
    output, detail = [], []
    for pop in (['shared','aligned'] if validation_only else ['shared','aligned','new','strict']):
        use = panel[pop].to_numpy()
        q = panel.loc[use]
        n, ng = len(q), q.block.nunique()
        assert n > 2 and ng > 1
        weights = Resample(q.block,BOOT,seed=SEED)(q.block)
        for j, level in enumerate(('integrated','high')):
            if pop in ['shared','aligned']:
                pos = pd.Index(old['ids']).get_indexer(q.index)
                assert pos.min() >= 0
                test = {k:old[k][j,pos] for k in [*MODELS,'M','other']}
                target = dict(external_other=x['reference'][j,use],
                              external_landmarks=x['study'][j,use],
                              original_other=old['other'][j,pos])
                for name,folds in [('within',q.original_fold.to_numpy()),('pooled',np.ones(n,int))]:
                    val = statistic(test,target,weights,folds)
                    report(pop,level,name,n,ng,val,names,output,detail)
            else:
                target = dict(external_other=x['reference'][j,use],
                              external_landmarks=x['study'][j,use])
                # The measurement is from the target study and shares cultures
                # with these references. Its self-correlation is a coding check.
                frozen = {k:x[k][j,use] for k in MODELS[:3]}
                frozen['M'] = x['study'][j,use]
                val = statistic(frozen,target,weights,np.ones(n,int))
                for source in MODELS[3:]:
                    all_folds = {k:x[f'{source}_{k}'][j,use] for k in range(1,6)}
                    folds = statistic(all_folds,target,weights,np.ones(n,int))
                    for gene_set in target:
                        val[source,gene_set] = np.mean([folds[k,gene_set] for k in all_folds],0)
                report(pop,level,'fold_mean',n,ng,val,names,output,detail)
    df = pd.DataFrame(output)
    print(df.loc[(df.target=='external_other') & (df.level=='integrated') &
                 (df.aggregation!='pooled'),['population','n','source','rho','rho_lo','rho_hi']].round(4).to_string(index=False))
    store = validation_only.parent if validation_only else OUT
    df.to_csv(store/'transfer_ranks.tsv',index=False,sep='\t')
    pd.DataFrame(detail).to_csv(store/'transfer_paths.tsv',index=False,sep='\t')
    panel[['block','shared','aligned','new','strict','original_fold']].to_csv(store/'transfer_eligibility.tsv',sep='\t')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat-only',type=Path)
    run(p.parse_args().repeat_only)
