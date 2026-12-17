"""Refit concentration-specific readouts in the complete culture cohort, with and without shared plate groups.
Pass the original directory with benchmark/ and analysis/ as --archive. Run with --jobs N from a CPU environment.
"""

from pathlib import Path
import os, sys, argparse, multiprocessing as mp

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.simplefilter("error", ConvergenceWarning)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    return p.parse_args()


def initialise(args):
    global b, r, cb, src, cache
    src = args.archive.resolve()
    root = src / "benchmark"
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True, parents=True)
    cache = args.out.parent / "cache" / "structural"
    os.environ.update(
        MS=str(root / "study"), DD=str(root / "design"), PR=str(root / "upstream")
    )
    sys.path.insert(0, str(root / "src"))
    import base as b, readout as r, combine as cb

    r.outpath = cb.outpath = lambda s, k: cache / k / (s.key + ".npz")
    assert b.N == 11459
    return src


def read(p):
    return pd.read_csv(p, sep="\t", float_precision="round_trip")


def chemical(s):
    r.read_chemical(s)
    q = cb.Stacker(s, ["chemical"])
    q.choose()
    design = np.full((b.N, 5), np.nan)
    design[q.order] = np.column_stack([q.pred[k] for k in cb.qfams])
    return design


def panels(c):
    with np.load(src / f"benchmark/study/cache_inputs/{c}.npz") as z:
        ids = b.pos(z["ids"])
        v = z["delta"]
        x = b.ranked_delta(v)
    all3 = x.mean(1)
    with np.load(src / ("benchmark/matrix/" + ("H" if c == "HepaRG" else "F") + "M.npz")) as z:
        assert np.array_equal(ids, z["index"]) and np.array_equal(all3, z["x"])
    loc = np.full(b.N, -1, int)
    loc[ids] = np.arange(len(ids))
    return loc, {"M": all3, "Lower": x[:, :2].mean(1), "High": x[:, 2]}, v


def fit(x, y, z):
    assert np.isfinite(x).all() and np.isfinite(z).all() and set(np.unique(y)) == {0, 1}
    return (
        make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000)
        )
        .fit(x, y)
        .predict_proba(z)[:, 1]
    )


def outer(c, e, o, loc, inputs, valid, groups, variants, arms):
    s = b.Split(c, e, o)
    scores = chemical(s)
    train = s.tr[valid[s.tr]]
    test = s.test[valid[s.test]]
    records = []
    for plate in [0, *np.unique(groups[test])] if variants else [0]:
        a = train[groups[train] != plate] if plate else train
        t = test[groups[test] == plate] if plate else test
        assert np.all(s.y[t] == -1) and not np.intersect1d(b.groups[a], b.groups[t]).size
        if plate:
            assert not np.intersect1d(groups[a], groups[t]).size
        p = {k: np.full(b.N, np.nan) for k in inputs}
        for j in range(5):
            tr = a[s.fold[a] != j] if j else a
            te = a[s.fold[a] == j] if j else t
            assert loc[tr].min() >= 0 and loc[te].min() >= 0
            assert not np.intersect1d(b.groups[tr], b.groups[te]).size
            for k, x in inputs.items():
                p[k][te] = fit(x[loc[tr]], s.y[tr], x[loc[te]])
        vals = {}
        for base, names in arms.items():

            def joined(inds):
                return np.column_stack([scores[inds]] + [p[k][inds] for k in names])

            vals[base] = fit(joined(a), s.y[a], joined(t))
        records.append(
            pd.DataFrame(
                dict(
                    parent_key=b.ids[t],
                    context=c,
                    endpoint=e,
                    outer_fold=o,
                    group=groups[t],
                    holdout=bool(plate),
                    **vals,
                )
            )
        )
    return pd.concat(records, ignore_index=True)


def refit(job):
    c, e, o = job
    loc, inputs, valid, plates = design[c]
    return outer(
        c,
        e,
        o,
        loc,
        inputs,
        valid,
        plates,
        True,
        {"QS": (), "QS+M": ("M",), "QS+Lower": ("Lower",), "QS+High": ("High",)},
    )


def run(args):
    global design
    initialise(args)
    design = {}
    plate = read(src / "analysis/results/culture_design.tsv")
    for c, n in [("MCF7", 1468), ("HepaRG", 1105)]:
        d = plate[plate.context.eq(c)]
        assert d.groupby("parent_key").group.nunique().max() == 1
        assert d.groupby("parent_key").size().eq(9).all()
        g = d.groupby("parent_key").group.first()
        assert len(g) == n
        loc, inputs, v = panels(c)
        pg = np.full(b.N, -1, int)
        pg[b.pos(g.index)] = g.values
        design[c] = (loc, inputs, pg > 0, pg)
    jobs = [
        (c, e, o)
        for c in design
        for e in ("Ames", "LDH", "MMP", "ARE", "AhR", "ERa")
        for o in range(1, 6)
    ]
    records = []
    with mp.get_context("fork").Pool(args.jobs, maxtasksperchild=8) as pool:
        for i, frame in enumerate(pool.imap_unordered(refit, jobs)):
            records.append(frame)
            print(
                i + 1,
                "of",
                len(jobs),
                frame.context.iloc[0],
                frame.endpoint.iloc[0],
                frame.outer_fold.iloc[0],
                len(frame) // 2,
                flush=True,
            )
    d = pd.concat(records, ignore_index=True)
    keys = ["context", "endpoint", "parent_key", "outer_fold", "group"]
    ref = read(src / "analysis/results/summary_plate_scores.tsv")
    assert len(d) == 20414 and len(ref) == 10207
    d = (
        d[~d.holdout]
        .drop(columns="holdout")
        .merge(
            d[d.holdout].drop(columns="holdout"),
            on=keys,
            validate="one_to_one",
            suffixes=("", "_held"),
        )
        .sort_values(keys)
    )
    d = d.merge(
        ref[keys + ["y", "split_group", "QS", "QS+M", "QS_held", "QS+M_held"]],
        on=keys,
        validate="one_to_one",
        suffixes=("", "_ref"),
    )
    assert len(d) == len(ref)
    for k in ["QS", "QS+M", "QS_held", "QS+M_held"]:
        err = (d[k] - d[k + "_ref"]).abs().max()
        print("Check vs archived scores", k, err)
        assert err < 1e-9
        del d[k + "_ref"]
    d.to_csv(
        args.out / "plate_by_concentration.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    run(parse())
