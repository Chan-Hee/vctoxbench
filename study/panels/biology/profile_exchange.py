"""Exploratory exchange of whole profiles within structural risk strata.

This diagnoses sensitivity of the Fig. 5 group contrast to chemical assignment.
The assay groups and each reference culture remain fixed. The exchange
distribution is neither a confidence interval nor a test of incremental value.
"""
from pathlib import Path
from multiprocessing import get_context
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from inputs import MODELS, CELLS, R
from stress_link import getfull

N = 5000
SEED = 753551
SWAP_SEED = 920517
SETTINGS = [("fold",1), ("paired",5), ("paired",10), ("paired",20),
            ("expanded",10), ("separate",3)]
SOURCE = ["M2"]+MODELS
OUT = R/"results"


def sample(cell):
    all_rows, data = getfull()
    subset = all_rows[all_rows.ARE==all_rows.MMP].sort_values("idx").copy()
    with np.load(R/"input"/(cell+"_cultures.npz")) as z, np.load(R/"input"/(cell+".npz")) as a:
        sub = subset[subset.idx.isin(z["index"])].reset_index(drop=True)
        ix = pd.Index(z["index"]).get_indexer(sub.idx)
        jx = pd.Index(a["index"]).get_indexer(sub.idx)
        assert min(ix.min(),jx.min()) >= 0 and np.array_equal(z["names"],a["names"])
        ref = np.stack([z["Ref_"+k][ix] for k in "123"],axis=1)
        landmark = np.stack([z["X_"+k][ix] for k in ("23","13","12")],axis=1)
        models = np.stack([a["D_"+m][jx] for m in MODELS],axis=1)
    assert (len(sub),sub.ARE.sum()) == ((446,54) if cell=="MCF7" else (471,58))
    mat = np.concatenate([ref,landmark,models],axis=1)
    assert mat.shape==(len(sub),14,3,62) and np.isfinite(mat).all()
    risk = pd.read_table(R.parent/"ranking/input/structural_reference.tsv.gz",
                         float_precision="round_trip",keep_default_na=False)
    ids = ["parent_key","outer","assay","y"]
    ex = risk.rename(columns={"outer_fold":"outer","endpoint":"assay","context":"setting"})
    d = data[(data.setting==cell)&data.assay.isin(["ARE","MMP"])].merge(
        ex[ex.setting==cell][ids+["QS_all"]],on=ids,validate="one_to_one")
    def scores(name):
        v = d.pivot(index="idx",columns="assay",values=name).reindex(sub.idx)[["ARE","MMP"]]
        assert v.notna().all().all()
        return v.to_numpy()
    assert np.array_equal(scores("y"),sub[["ARE","MMP"]].to_numpy())
    return sub, scores("QS"), scores("QS_all"), mat


def stratify(folds, paired, expanded, mode, bins):
    groups = []
    # Stable row order breaks any structural ties.
    for f in np.unique(folds):
        ix = np.flatnonzero(folds==f)
        def parts(values):
            return np.array_split(ix[np.argsort(values[ix],kind="stable")],bins)
        if mode=="fold":
            groups.append(ix)
        elif mode=="separate":
            classes = []
            for col in paired.T:
                b = np.full(len(col),-1,dtype=int)
                for k,g in enumerate(parts(col)):
                    b[g] = k
                classes.append(b)
            label = (bins*classes[0]+classes[1])[ix]
            groups.extend(ix[label==v] for v in np.unique(label))
        else:
            score = expanded if mode=="expanded" else paired
            groups.extend(parts(score.mean(axis=1)))
    assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(len(folds)))
    assert all(np.ptp(folds[g])==0 for g in groups)
    return groups


def assignments(y,groups):
    # Permuting labels on the candidate side alone is identical to assigning
    # intact profiles to different compounds. Every gene set and rotation
    # receives exactly the same assignment in each replicate.
    rng = np.random.default_rng(SEED)
    out = np.empty((N+1,len(y)),np.int8)
    out[0] = y
    for g in groups:
        v = rng.permuted(np.tile(y[g],(N,1)),axis=1)
        assert np.all(v.sum(1)==y[g].sum())
        out[1:,g] = v
    hits = (out[1:,y==1]==0).sum(axis=1)
    assert np.array_equal(hits,(out[1:,y==0]==1).sum(axis=1))
    expected = sum(y[g].sum()*(1-y[g].mean()) for g in groups)
    mixed = [g for g in groups if np.ptp(y[g])>0]
    meta = dict(strata=len(groups), mixed=len(mixed), available=sum(len(g) for g in mixed),
                eligible_active=int(sum(y[g].sum() for g in mixed)), active_swapped=hits.mean(),
                expected_swapped=expected)
    assert abs(expected-hits.mean())<0.25
    return out,meta


def match_swaps(y,fold,actual):
    """Within each fold move the same number of actives, ignoring QSAR."""
    # Permuting within each original class preserves how many profiles
    # cross from one class to the other, not which profiles cross.
    rng = np.random.default_rng(SWAP_SEED)
    controls = actual.copy()
    for f in np.unique(fold):
        for cl in (0,1):
            ix = np.flatnonzero((fold==f)&(y==cl))
            controls[1:,ix] = rng.permuted(actual[1:,ix],axis=1)
            assert np.array_equal(controls[:,ix].sum(1),actual[:,ix].sum(1))
    return controls


def signed_ranks(x,fold,y):
    # Each active contributes 2*midrank - n - 1. Summing over active
    # chemicals gives wins minus losses against within-fold inactives.
    z = np.empty_like(x)
    total = 0
    for h in np.unique(fold):
        use = (fold==h)
        z[use] = 2*rankdata(x[use],axis=0)-use.sum()-1
        active = y[use].sum()
        total += active*(use.sum()-active)
    assert np.all(z.sum(axis=0)==0) and total>0
    return z,total


def unit_rank(x):
    a = rankdata(x,axis=-1)
    a -= a.mean(axis=-1,keepdims=True)
    den = np.sqrt((a*a).sum(axis=-1,keepdims=True))
    return np.divide(a,den,out=np.full_like(a,np.nan),where=den>0)


def run_one(job):
    cell, dose = job
    sub, paired, expanded, mat = sample(cell)
    y, folds = sub.ARE.to_numpy(int), sub.outer.to_numpy(int)
    r, den = signed_ranks(mat[:,:,[1,10,100].index(dose)],folds,y)
    ref = unit_rank(np.tensordot(y,r[:,:3],axes=1))
    assert np.isfinite(ref).all()
    candidate = np.ascontiguousarray(r[:,3:].reshape(len(y),-1))
    def agreement(assign):
        # The common denominator is constant across pathways, hence
        # irrelevant to their ranks. The comparison culture is fixed.
        v = (assign.astype(float) @ candidate).reshape(N+1,11,62)
        signals = unit_rank(v)
        measured = (signals[:,:3]*ref[None,:,:]).sum(-1).mean(1)
        models = signals[:,3:] @ ref.mean(axis=0)
        statistics = np.column_stack([measured,models])
        assert statistics.shape == (N+1,9)
        return statistics

    def summary(values):
        valid = values[np.isfinite(values)]
        if not len(valid):
            return (np.nan,np.nan,np.nan,0)
        low,mid,high = np.quantile(valid,[.025,.50,.975])
        return mid,low,high,len(valid)

    rows,examples = [],[]
    for mode,k in SETTINGS:
        groups = stratify(folds,paired,expanded,mode,k)
        active,meta = assignments(y,groups)
        obs = agreement(active)
        # The fold-only condition itself ignores QSAR.
        control = (agreement(match_swaps(y,folds,active)) if mode!="fold"
                   else np.full_like(obs,np.nan))
        for m,draws,other in zip(SOURCE,obs.T,control.T):
            mid,low,high,valid = summary(draws[1:])
            mc,lc,hc,nc = summary(other[1:])
            delta,dl,dh,nd = summary(draws[1:]-other[1:])
            rows.append(dict(setting=cell,dose=dose,source=m,score=mode,bins=k,
                  n=len(y),positive=int(y.sum()),pairs=int(den),**meta,observed=draws[0],
                  exchange_median=mid,exchange_p025=low,exchange_p975=high,
                  difference=draws[0]-mid,valid=valid,draws=N,seed=SEED,
                  random_median=mc,random_p025=lc,random_p975=hc,random_valid=nc,
                  exchange_minus_random=delta,contrast_p025=dl,contrast_p975=dh,
                  contrast_valid=nd,random_seed=SWAP_SEED if mode!="fold" else None))
            if mode=="paired" and k==10 and dose==100:
                examples.append(pd.DataFrame(dict(setting=cell,dose=dose,source=m,
                     draw=np.arange(1,N+1),swaps=(active[1:,y==1]==0).sum(1),
                     exchange=draws[1:],random=other[1:])))
    print(cell,dose,len(y),len(rows),flush=True)
    return rows,examples


def main():
    assert not sys.flags.optimize
    jobs = [(c,dose) for c in CELLS for dose in (1,10,100)]
    with get_context("fork").Pool(min(4,int(os.environ.get("THREADS","2")))) as pool:
        entries = pool.map(run_one,jobs,chunksize=1)
    result = pd.DataFrame([row for part,_ in entries for row in part])
    draws = pd.concat([item for _,items in entries for item in items],ignore_index=True)
    assert len(draws)==90000 and draws.groupby(["setting","draw"]).swaps.nunique().eq(1).all()
    draws.to_csv(OUT/"exchange_draws.tsv.gz",sep="\t",index=False,compression={"method":"gzip","mtime":0})
    assert len(result)==324
    keys = ["setting","dose","source"]
    assert result.groupby(keys)["observed"].nunique(dropna=False).eq(1).all()
    print(result.query("setting=='MCF7' and dose==100 and score=='paired' and bins==10")[
        ["source","observed","exchange_median","exchange_p025","exchange_p975","random_median",
         "active_swapped","eligible_active"]].round(5).to_string(index=False))
    result.to_csv(OUT/"profile_exchange.tsv",sep="\t",index=False)


if __name__=="__main__":
    main()
