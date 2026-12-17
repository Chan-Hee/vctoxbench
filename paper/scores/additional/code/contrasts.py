"""Paired changes in AUROC. One weight per scaffold group across every task in a draw."""

from pathlib import Path
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from numba import njit
from itertools import combinations
from scipy.stats import spearmanr


@njit(cache=True)
def auc(y, z, order, wt):
    r = np.empty(len(wt))
    for k in range(len(wt)):
        a, b = 0, 0
        pairs = 0.0
        i = 0
        while i < len(order):
            start = i
            pos, neg = 0, 0
            while i < len(order) and z[order[i]] == z[order[start]]:
                j = order[i]
                if y[j] == 1:
                    pos += wt[k, j]
                else:
                    neg += wt[k, j]
                i += 1
            pairs += pos * (b + neg * 0.5)
            b += neg
            a += pos
        r[k] = pairs / (a * b) if a * b > 0 else np.nan
    return r


def joint(d, seed=20261218):
    u = pd.Index(np.sort(d.split_group.unique()))
    rng = np.random.default_rng(seed)
    weights = np.ones((5001, len(u)), np.int16)
    for r in range(1, len(weights)):
        weights[r] = np.bincount(rng.integers(len(u), size=len(u)), minlength=len(u))
    return u, weights


def get_auc(x, columns, groups, weights):
    y = x.y.to_numpy(np.int32)
    wt = np.ascontiguousarray(weights[:, groups.get_indexer(x.split_group)])
    out = {}
    for k in columns:
        z = x[k].to_numpy("f8")
        assert np.isfinite(z).all()
        ans = auc(y, z, np.argsort(z), wt)
        for r in [0, 1, 5000]:
            if np.isfinite(ans[r]):
                assert abs(ans[r] - roc_auc_score(y, z, sample_weight=wt[r])) < 1e-11
        out[k] = ans
    return out


def estimate(v):
    q = v[1:][np.isfinite(v[1:])]
    return [float(v[0]), *np.quantile(q, [0.025, 0.975]).tolist(), len(q)]


def frame(df, seed, contrasts, which):
    keys = list(dict.fromkeys([x for t in contrasts for x in t]))
    levels, weights = joint(df, seed)
    assert (
        df.groupby("split_group").outer_fold.nunique().max() == 1
        and df.groupby("parent_key").split_group.nunique().max() == 1
    )
    assert not df.duplicated(["context", "endpoint", "parent_key"]).any()
    res = {}
    for (c, e), f in df.groupby(["context", "endpoint"]):
        o = get_auc(f, keys, levels, weights)
        res[c, e] = {k: o[k[0]] - o[k[1]] for k in contrasts}
        for k in contrasts:
            per.append(
                [
                    which,
                    c,
                    e,
                    len(f),
                    int(f.y.sum()),
                    *k,
                    o[k[1]][0],
                    o[k[0]][0],
                    *estimate(res[c, e][k]),
                ]
            )
    return res


def avg(res, k, terms=None):
    return np.asarray([z[k] for (c, e), z in res.items() if terms is None or e in terms]).mean(
        0
    )


def store(a, t, arm, ref, v):
    means.append([a, t, arm, ref, *estimate(v)])


def get(name):
    return pd.read_table(root / (name + ".tsv.gz"), float_precision="round_trip")


def plate():
    d = get("plate_by_concentration")
    comp = [("QS+" + m + s, "QS" + s) for s in ("", "_held") for m in ("M", "Lower", "High")]
    comp.extend([("QS+High" + s, "QS+Lower" + s) for s in ("", "_held")])
    z = frame(d, 198112, comp, "plate")
    for k in comp:
        store("plate", "12 tasks", *k, avg(z, k))
    for a, b in [*comp[:3], comp[-2]]:
        store(
            "plate",
            "change in gain",
            a + " held minus shared",
            b,
            avg(z, (a + "_held", b + "_held")) - avg(z, (a, b)),
        )


def image():
    d = get("imaging_scores")
    comp = [("QS+" + k, "QS") for k in ["M", "Image", "V8", "High", "Lower"]]
    comp += [("QS+Image+" + m, "QS+Image") for m in ("M", "V8", "High", "Lower")]
    comp += [("QS+Image+M", "QS+Image+V8"), ("QS+Image+M", "QS+M"), ("QS+Image+M", "QS+V8")]
    z = frame(d, 20261218, comp, "imaging")
    for k in comp:
        store("imaging", "MCF-7", *k, avg(z, k))
    v = get("imaging_features")
    assert v.parent_key.nunique() == 1621
    for lev, sub in v.groupby("dose_level"):
        for c in v.columns[2:5]:
            corr.append([lev, c, len(sub), spearmanr(sub[c], sub.mean_abs_RNA).statistic])


def assays():
    d = get("scores28")
    comp = [("QS_M", "QS"), ("QS_V", "QS"), ("QS_M", "QS_V")]
    z = frame(d, 20261218, comp, "assays")
    A = ["ARE", "MMP", "ATAD5", "HSE", "p53"]
    B = ["AhR", "ERa", "AR", "AR_LBD", "ER_LBD", "PPARg", "Aromatase"]
    extra = ["ATAD5", "HSE", "p53", "AR", "AR_LBD", "ER_LBD", "PPARg", "Aromatase"]
    assert len(z) == 28 and set(e for c, e in z) == set(A + B + ["LDH", "Ames"])
    sets = {
        "SR": A,
        "NR": B,
        "additional": extra,
        "in pilot": ["HSE", "p53"],
        "absent from pilot": [e for e in extra if e not in ["p53", "HSE"]],
    }
    for k in comp:
        for e in A + B + ["LDH", "Ames"]:
            store("assays", e, *k, avg(z, k, [e]))
        for g, eps in sets.items():
            store("assays", g, *k, avg(z, k, eps))
        store("assays", "SR minus NR", *k, avg(z, k, A) - avg(z, k, B))
        for e in A + B:
            store(
                "assays",
                "SR minus NR omitting " + e,
                *k,
                avg(z, k, [t for t in A if t != e]) - avg(z, k, [t for t in B if t != e]),
            )
        store(
            "assays",
            "SR without HSE and p53 minus NR",
            *k,
            avg(z, k, ["MMP", "ARE", "ATAD5"]) - avg(z, k, B),
        )


def sensitivity():
    d = get("scores12")
    comp = [
        (x, k)
        for k in ("Q", "QS", "QS_full")
        for x in d
        if x.startswith(k + "_")
        and x[len(k) + 1 :]
        in ["M", "V", "V3", "V8", "PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "CG", "DCE"]
    ]
    comp += [(x, "QS") for x in d if x.startswith("QS+")]
    comp += [
        ("Q+W", "Q"),
        ("Q+W", "Q_M"),
        ("QS+W", "QS_M"),
        ("QS+High", "QS+NoHigh"),
        ("QS+Sim+Magnitude+M", "QS+Sim+Magnitude"),
        ("QS+Sim+Magnitude", "QS+VSim+VMagnitude"),
        ("QS+Sim+Magnitude", "QS_M"),
        ("QS+Sim+Magnitude", "QS+Magnitude"),
    ]
    z = frame(d, 20261218, comp, "main")
    assert len(z) == 12
    for k in comp:
        store("main", "equal", *k, avg(z, k))
        if k[0] in ("Q_V", "Q_V8", "Q_M", "QS_V8", "QS_M", "QS_full_V8", "QS_full_M"):
            a = np.array([t[k] for t in z.values()])
            w = 1 / np.var(a[:, 1:], axis=1, ddof=1)
            store("main", "inverse variance", *k, np.average(a, weights=w, axis=0))
            for j, b in enumerate(z):
                store("main", "leave out " + " ".join(b), *k, np.delete(a, j, axis=0).mean(0))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    per = []
    means = []
    corr = []
    for func in [plate, image, assays, sensitivity]:
        func()
        summary = pd.DataFrame(
            means,
            columns=[
                "analysis",
                "subset",
                "augmented",
                "reference",
                "delta",
                "lower",
                "upper",
                "valid",
            ],
        )
        summary.to_csv(root / "contrasts.tsv", sep="\t", index=False)
        print(
            summary[
                (summary.analysis == means[-1][0])
                & ~summary.subset.str.contains("omitting|leave out")
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )
    pd.DataFrame(
        per,
        columns=[
            "analysis",
            "context",
            "endpoint",
            "n",
            "active",
            "augmented",
            "reference",
            "base_auc",
            "combined_auc",
            "delta",
            "lower",
            "upper",
            "valid",
        ],
    ).to_csv(root / "by_task.tsv", sep="\t", index=False)
    pd.DataFrame(corr, columns=["level", "quantity", "n", "rho"]).to_csv(
        root / "imaging_correlation.tsv", sep="\t", index=False
    )
