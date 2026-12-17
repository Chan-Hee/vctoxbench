"""Refit identical outer and inner readouts with the high concentration or mean of the lower two.
Source selection remains the original selection using three concentrations.
"""

import holdouts as h
from pathlib import Path
import argparse, numpy as np, pandas as pd, multiprocessing as mp
from functools import lru_cache

fixed = ["PR", "LDM", "DIC"]
trained = {"CPA": "chemCPA", "LPM": "LPM", "ExPO": "ExPO", "DCE": "DeepCE", "CG": "CellGemma"}
models = fixed + list(trained) + ["M"]


@lru_cache(maxsize=12)
def response(c, j, model, excluded):
    if model not in trained:
        return invariant[c, model]
    k = h.r.key(excluded)
    path = paths.rna / trained[model] / str(j) / k / "response.npz"
    with np.load(path) as z:
        assert not np.intersect1d(z["tr"], z["te"]).size
        mask = z["ctx"] == int(c == "MCF7")
        ids = z["mol"][mask]
        x = z["mean"][mask]
    assert np.all(np.diff(ids) > 0) and x.shape == (len(ids), 3, 969)
    s = h.b.Split(c, None, j)
    assert set(s.fold[ids]) == (set(excluded) or {0})
    return ids, x


def fetch(c, j, model, excluded, requested):
    ids, x = response(c, j, model, tuple(sorted(excluded)))
    ix = np.searchsorted(ids, requested)
    assert np.array_equal(ids[ix], requested)
    return x[ix]


def job(task):
    c, e, j = task
    s = h.b.Split(c, e, j)
    qs = h.chemical(s)
    choose = sel.loc[(c, e, j)]
    assert choose in models[:-1] and np.all(s.y[s.test] == -1)
    results = {"QS": h.fit(qs[s.tr], s.y[s.tr], qs[s.test])}
    source = base.loc[(c, e, j)].loc[h.b.ids[s.test]]
    assert np.array_equal(source.selected.unique(), [choose])
    for m in models:
        raw = {u: np.full(h.b.N, np.nan) for u in ["All", "Lower", "High"]}
        for t in range(5):
            ex = (t,) if t else ()
            tr, te = s.parts(ex)
            assert not np.intersect1d(h.b.groups[tr], h.b.groups[te]).size
            train = np.empty((len(tr), 3, 969), dtype="f4")
            for g, inds in s.blocks.items():
                if g == t:
                    continue
                rows = np.searchsorted(tr, inds)
                assert np.array_equal(tr[rows], inds)
                train[rows] = fetch(c, j, m, ex + (g,), inds)
            test = fetch(c, j, m, ex, te)
            for key, fun in [
                ("All", lambda z: z.mean(1)),
                ("Lower", lambda z: z[:, :2].mean(1)),
                ("High", lambda z: z[:, 2]),
            ]:
                raw[key][te] = h.fit(fun(train), s.y[tr], fun(test))
        for key, feature in raw.items():
            X = np.column_stack([qs, feature])
            pred = h.fit(X[s.tr], s.y[s.tr], X[s.test])
            results[m + "_" + key] = pred
            if key == "All":
                diff = abs(pred - source["QS_" + m].values).max()
                assert diff < 1.0e-8, (task, m, diff)
            if m == choose:
                results["V8_" + key] = pred
        response.cache_clear()
    assert abs(source.QS.values - results["QS"]).max() < 1.0e-8
    return pd.DataFrame(
        dict(
            context=c,
            endpoint=e,
            outer_fold=j,
            parent_key=h.b.ids[s.test],
            selected=choose,
            **results,
            split_group=source.split_group.values,
            y=source.y.values,
        )
    )


def run():
    global sel, paths, invariant, base
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("archive", "rna", "out"):
        p.add_argument("--" + x, required=True, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    paths = p.parse_args()
    src = h.initialise(paths)
    sel = (
        h.read(src / "figure2/source_data/selections.tsv")
        .set_index(["setting", "assay", "outer"])
        .selected
    )
    base = (
        h.read(src / "figure2/source_data/outer.tsv.gz")
        .set_index(["setting", "assay", "outer", "parent_key"])
        .sort_index()
    )
    invariant = {}
    for c in ["MCF7", "HepaRG"]:
        for m in fixed + ["M"]:
            if m == "M":
                with np.load(src / f"benchmark/study/cache_inputs/{c}.npz") as z:
                    ids, x = h.b.pos(z["ids"]), z["delta"]
            else:
                ids, x = h.r.gen("matched", c, m)
            v = h.b.ranked_delta(x)
            invariant[c, m] = ids, v
            with np.load(
                src / "benchmark/matrix" / (("F" if c == "MCF7" else "H") + m + ".npz")
            ) as z:
                assert (
                    np.array_equal(z["index"], ids) and np.max(abs(z["x"] - v.mean(1))) < 1.0e-8
                )
    frames = []
    with mp.get_context("fork").Pool(paths.jobs, maxtasksperchild=6) as pool:
        for n, out in enumerate(pool.imap_unordered(job, list(sel.index))):
            frames.append(out)
            if (n + 1) % 5 == 0:
                print("Validated and refitted", n + 1, "of", len(sel), flush=True)
    keys = ["context", "endpoint", "parent_key", "outer_fold"]
    d = pd.concat(frames, ignore_index=True).sort_values(keys)
    cols = ["QS"] + [m + "_" + x for m in models + ["V8"] for x in ("All", "Lower", "High")]
    d = d[keys + ["selected", "split_group", "y"] + cols]
    old = h.read(src / "analysis/results/dose_scores_verified.tsv")
    y = d.merge(old[keys + ["QS+High", "QS+NoHigh"]], on=keys, validate="1:1")
    assert len(y) == len(d) == 11097
    for k, kk in [("M_High", "QS+High"), ("M_Lower", "QS+NoHigh")]:
        print("Measurement check", k, abs(y[k] - y[kk]).max())
        assert abs(y[k] - y[kk]).max() < 1.0e-8
    d.to_csv(
        paths.out / "dose_models.tsv.gz",
        sep="	",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    run()
