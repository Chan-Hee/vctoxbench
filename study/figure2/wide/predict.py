"""Evaluate one extra RNA channel jointly with the expanded structure ensemble.

Set W to the benchmark root and X to the directory with expanded-label
out-of-fold chemical predictions. Optional REF is the historical baseline
AUROC table. Use the same Python environment as the underlying benchmark.
"""

from pathlib import Path
import os, sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
here = Path(__file__).resolve().parent
root = Path(os.environ.get("W", here.parents[2])).resolve()
x = (
    Path(os.environ["X"])
    if "X" in os.environ
    else Path(os.environ["RC"]) / "work" / "verified_analyses"
)
ref = Path(os.environ.get("REF", here / "reference.tsv"))
sys.path.insert(0, str(root / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import combine as b

RNA = ["M", "PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG"]
PARTS = ["core", "CPA", "ExPO", "LPM", "CG", "DCE"]


def chemical(s, t):
    """Select within every chemical family using its fold-specific utilities."""
    path = x / "outofsample/chemical" / f"AllLabels_{s.ep}_{s.i}.npz"
    with np.load(path) as z:
        ix, raw, u = z["index"], z["raw"], z["utility"]
        assert z["columns"].tolist() == b.qnames + ["DMP"]
    available = np.flatnonzero(b.f[s.ep].notna().to_numpy())
    f = s.fold[available]
    assert np.array_equal(ix, np.r_[available[f > 0], available[f == 0]])
    loc = pd.Index(ix).get_indexer(t.order)
    assert loc.min() >= 0 and np.array_equal(s.fold[ix[loc]], t.source)
    assert not np.intersect1d(b.groups[ix[s.fold[ix] > 0]], b.groups[s.test]).size
    assert np.isfinite(u).all() and u.shape == (5, 13) and (u >= 0).all()
    p = [raw[loc, k + u[:, k : k + 3].argmax(1)[t.source]] for k in (0, 3, 6, 9)]
    p.append(raw[loc, 12])
    return np.column_stack(p)


def predict(cell, ep, outer):
    s = b.Split(cell, ep, outer)
    h = b.contexts(cell)
    t = b.Stacker(s, PARTS)
    assert (s.y[s.test] == -1).all()
    chem = chemical(s, t)
    n = len(s.tr)
    out = dict(setting=cell, assay=ep, outer=outer, idx=s.test)
    for tag in ["QS_full"] + RNA:
        features = chem if tag == "QS_full" else np.column_stack((chem, t.pred[h + tag]))
        out[tag] = b.logit(features[:n], s.y[s.tr], features[n:])
    # Cross-check all shared scores against the previously locked benchmark.
    errors = {}
    original = x / "scores" / (s.key + ".npz")
    with np.load(original) as z:
        assert np.array_equal(z["index"], s.test)
        names = z["columns"].tolist()
        for tag in ["QS_full", "M", "PR", "LDM", "DIC"]:
            col = "QS" if tag == "QS_full" else "QS+" + h + tag
            err = np.max(abs(z["pred"][:, names.index(col)] - out[tag]))
            assert err < 1e-10, (s.key, tag, err)
            errors[tag] = err
    return pd.DataFrame(out), dict(
        setting=cell,
        assay=ep,
        outer=outer,
        n_outer_test=len(s.test),
        n_paired_calibration=n,
        n_all_training=int(((s.fold > 0) & b.f[ep].notna()).sum()),
        **errors,
    )


def main():
    batches, checks = zip(
        *(predict(c, e, o) for c in b.cells for e in b.eps for o in range(1, 6))
    )
    tab = pd.concat(batches, ignore_index=True)
    assert not tab.duplicated(["setting", "assay", "idx"]).any()
    assert len(tab) == 11097 and tab.idx.nunique() == 1839
    tab.to_csv(here / "pred.tsv", sep="\t", index=False)
    check = pd.DataFrame(checks)
    check.to_csv(here / "verification.tsv", sep="\t", index=False)
    print(
        "Maximum error for 300 comparisons",
        check[["QS_full", "M", "PR", "LDM", "DIC"]].to_numpy().max(),
    )
    # Only at this point unmask the outer labels for the aggregate benchmark check.
    metrics = []
    for (c, e), d in tab.groupby(["setting", "assay"]):
        y = b.f.loc[d.idx, e].to_numpy(int)
        metrics.append(
            dict(
                setting=c,
                assay=e,
                n=len(d),
                **{k: roc_auc_score(y, d[k]) for k in ["QS_full"] + RNA},
            )
        )
    met = pd.DataFrame(metrics)
    met.to_csv(here / "auroc.tsv", sep="\t", index=False)
    a = met.QS_full.mean()
    m = met.M.mean()
    print(
        "n, unique compounds, structural, +measured, gain",
        len(tab),
        tab.idx.nunique(),
        a,
        m,
        m - a,
    )
    if ref.is_file():
        old = pd.read_table(ref).query("structure == 'More labels' and method == 'M'").iloc[0]
        assert abs(a - old.auroc_base) < 1e-12 and abs(m - old.auroc_combined) < 1e-12


if __name__ == "__main__":
    main()
