"""Paired global scaffold resampling with fixed outer predictions, including selection.
Requires only the included validation, selection and outer tables. No benchmark imports.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import get_context
from sklearn.metrics import roc_auc_score, average_precision_score

SRC = Path(__file__).resolve().parent / "source_data"
FAMS = ["PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG"]
bases = ["Q", "QS", "QS_full"]


def auc_boot(y, values, weights):
    # Weighted Mann–Whitney statistic with half credit for ties.
    perm = np.argsort(values)
    starts = np.r_[0, np.flatnonzero(np.diff(values[perm])) + 1]

    def score(z):
        w = z[:, perm]
        pos = np.add.reduceat(w * y[perm], starts, axis=1)
        neg = np.add.reduceat(w, starts, axis=1) - pos
        numerator = (pos * (2 * neg.cumsum(axis=1) - neg)).sum(axis=1)
        return numerator / (2 * pos.sum(axis=1) * neg.sum(axis=1))

    ans = np.concatenate([score(x) for x in np.array_split(weights, 40)])
    assert abs(ans[0] - roc_auc_score(y, values)) < 1e-12 and np.isfinite(ans).all()
    return ans


def observed(y, values, outer):
    ap = average_precision_score(y, values)
    pairs = []
    auc = []
    for fold in range(1, 6):
        v = outer == fold
        k = y[v].sum()
        pairs.append(k * (v.sum() - k))
        auc.append(roc_auc_score(y[v], values[v]))
    return np.array([ap, np.mean(auc), np.average(auc, weights=pairs)])


def one(job):
    (c, e), z = job
    w = resampling[:, levels.get_indexer(z.split_group)]
    y = z.y.to_numpy(int)
    out = {}
    for base in bases:
        pool = FAMS + ["V8", "M"] + (["V", "V3"] if base != "QS_full" else [])
        raw = {"reference": z[base].to_numpy()}
        raw.update({m: z[base + "_" + m].to_numpy() for m in pool})
        own = raw["V8"]
        for m in FAMS:
            assert np.all(own[z.selected == m] == raw[m][z.selected == m])
        values = {k: auc_boot(y, v, w) for k, v in raw.items()}
        secondary = {k: observed(y, v, z.outer.to_numpy()) for k, v in raw.items()}
        for m in pool:
            for ref in ["reference", "V8"] if m == "M" else ["reference"]:
                out[(base, m, ref)] = (values[ref], values[m], secondary[m] - secondary[ref])
    return (c, e, len(z), int(y.sum())), out


def summarise(meta, k, scores):
    c, e, n, pos = meta
    base, m, ref = k
    q, p, other = scores
    change = p - q
    lo, hi = np.quantile(change[1:], [0.025, 0.975])
    return dict(
        setting=c,
        assay=e,
        n=n,
        active=pos,
        base=base,
        method=m,
        reference=ref,
        base_auc=q[0],
        combined_auc=p[0],
        delta=change[0],
        lo=lo,
        hi=hi,
        delta_ap=other[0],
        delta_fold_mean=other[1],
        delta_within=other[2],
    )


def main():
    global levels, resampling
    pred = pd.read_table(SRC / "outer.tsv.gz", float_precision="round_trip")
    decisions = pd.read_table(SRC / "selections.tsv")
    raw = pd.read_table(SRC / "validation.tsv")
    by = ["setting", "assay", "outer"]
    gains = raw.groupby(by + ["method"]).gain.mean().unstack()[FAMS]
    assert len(raw) == 1920 and raw.groupby(by + ["method"]).inner.nunique().eq(4).all()
    assert (gains.round(12).idxmax(axis=1) == decisions.set_index(by).selected.sort_index()).all()
    assert (
        pred[by + ["selected"]]
        .drop_duplicates()
        .merge(decisions, on=by + ["selected"], validate="1:1")
        .shape[0]
        == 60
    )
    assert pred.groupby("split_group").outer.nunique().eq(1).all()
    assert len(pred) == 11097 and pred.idx.nunique() == 1839
    levels = pd.Index(np.sort(pred.split_group.unique()))
    assert len(levels) == 1068
    rng = np.random.default_rng(20261218)
    resampling = np.ones((5001, len(levels)), np.int16)
    for i in range(1, len(resampling)):
        resampling[i] = np.bincount(
            rng.integers(len(levels), size=len(levels)), minlength=len(levels)
        )
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, list(pred.groupby(["setting", "assay"], sort=False)), chunksize=1)
    assert len(res) == 12
    rows = pd.DataFrame(
        [summarise(meta, k, v) for meta, models in res for k, v in models.items()]
    )
    means = []
    for key in res[0][1]:
        values = [x[1][key] for x in res]
        report = summarise(
            ("Mean", "All", None, None), key, [np.mean(z, axis=0) for z in zip(*values)]
        )
        report["positive_deltas"] = sum(a[0] < b[0] for a, b, _ in values)
        means.append(report)
    mean = pd.DataFrame(means).drop(columns=["setting", "assay", "n", "active"])
    assert abs(mean.iloc[0].base_auc - 0.7195520868356348) < 1e-12
    primary = pd.read_table(SRC / "original_primary.tsv")
    old = rows.query("base=='Q' and method=='V'").merge(
        primary, left_on=["setting", "assay"], right_on=["context", "endpoint"]
    )
    assert len(old) == 12 and np.allclose(
        old.delta, old.delta_auroc_qv_minus_q, rtol=0, atol=1e-12
    )
    rows.to_csv(SRC / "tasks.tsv", sep="\t", index=False)
    mean.to_csv(SRC / "summary.tsv", sep="\t", index=False)
    print(mean.query("base=='Q' or method in ['V8','M']").round(5).to_string(index=False))
    print(
        rows.query("base=='Q' and method in ['V8','M'] and reference=='reference'")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
