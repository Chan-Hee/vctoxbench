"""Rebuild the complete MCF-7 screen with a parallel imaging score. Each readout is trained within fold."""

import holdouts as h
from pathlib import Path
import argparse, hashlib, multiprocessing as mp
import pandas as pd, numpy as np
from scipy.stats import spearmanr


def join_imaging(file):
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "3d690712ea38c622e4ab3eea655103a3626813b9e738092d212069a4cc2f3be3"
    )
    img = pd.read_csv(file, float_precision="round_trip")
    keys = ["epa_sample_id", "dose_level"]
    fields = ["mean_norm_cell_count", "mean_perc_resp_pi", "mean_perc_resp_casp"]
    assert img.groupby(keys)[["dtxsid"] + fields].nunique().eq(1).all().all()
    assert img[fields].notna().all().all()
    match = h.read(src / "benchmark/study/cache_inputs/matched_MCF7.tsv")
    ids = h.read(src / "benchmark/study/cache_rna/MCF7/profiles.tsv")
    x = match.merge(
        ids[keys + ["dtxsid", "parent_key"]], on=keys + ["parent_key"], validate="1:1"
    )
    assert len(x) == len(match) == 5127
    z = x.merge(img, on=keys + ["dtxsid"], how="left", validate="1:m")
    assert z.conc_unit.eq("uM").all()
    assert z.conc.notna().all() and abs(z.conc - z.dose_uM).max() < 0.000001
    z = z.drop_duplicates(keys)
    assert len(z) == len(match) and z.groupby("epa_sample_id").size().eq(3).all()
    z = z.groupby(["parent_key", "dose_level"])[fields].mean().sort_index()
    assert set(z.index.levels[1]) == {4, 6, 8}
    print("matched stocks", len(x) // 3, "profiles", len(z) // 3)
    return z


def run_one(job):
    c = "MCF7"
    e, j = job
    s = h.b.Split(c, e, j)
    qs = h.chemical(s)
    proj = sel.loc[(e, j)]
    k = "core" if proj in ["PR", "LDM", "DIC"] else proj
    order = np.r_[s.tr, s.test]
    with np.load(base / k / (s.key + ".npz")) as z:
        assert np.array_equal(z["index"], order)
        ypred = z["raw"][:, z["columns"].tolist().index("F" + proj)]
    assert np.all(s.y[s.test] == -1)
    raw = {"V8": np.full(h.b.N, np.nan)}
    raw["V8"][order] = ypred
    for lev in range(5):
        tr, te = s.parts((lev,) if lev else ())
        assert not np.intersect1d(h.b.groups[tr], h.b.groups[te]).size
        assert loc[tr].min() >= 0 and loc[te].min() >= 0
        for tag, X in inputs.items():
            if tag not in raw:
                raw[tag] = np.full(h.b.N, np.nan)
            raw[tag][te] = h.fit(X[loc[tr]], s.y[tr], X[loc[te]])
    result = {}
    for tag in (
        "",
        "Image",
        "V8",
        "M",
        "High",
        "Lower",
        "Image+M",
        "Image+V8",
        "Image+High",
        "Image+Lower",
    ):
        vals = np.column_stack([qs] + [raw[n] for n in tag.split("+") if n])
        result["QS" + ("+" + tag if tag else "")] = h.fit(vals[s.tr], s.y[s.tr], vals[s.test])
    cc = pd.DataFrame(
        dict(
            parent_key=h.b.ids[order],
            endpoint=e,
            outer_fold=j,
            block=s.fold[order],
            **{k: qs[order, t] for t, k in enumerate(h.cb.qfams)},
            **{k: v[order] for k, v in raw.items()},
        )
    )
    return pd.DataFrame(
        dict(
            parent_key=h.b.ids[s.test],
            context=c,
            endpoint=e,
            outer_fold=j,
            chosen=proj,
            **result,
        )
    ), cc


def main():
    global src, base, sel, loc, inputs
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "out", "imaging", "readouts"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    src = h.initialise(a)
    base = a.readouts
    v = join_imaging(a.imaging)
    sel = (
        h.read(src / "figure2/source_data/selections.tsv")
        .query("setting=='MCF7'")
        .set_index(["assay", "outer"])
        .selected
    )
    assert len(sel) == 30 and sel.index.is_unique
    loc, inputs, d = h.panels("MCF7")
    assert np.array_equal(
        v.index.get_level_values(0)[::3], h.b.ids[loc >= 0]
    ) and np.array_equal(loc[loc >= 0], np.arange(1621))
    inputs["Image"] = v.to_numpy().reshape(1621, 9)
    v = v.copy()
    v["mean_abs_RNA"] = np.mean(np.abs(d.astype("f8")), axis=-1).ravel()
    v["split_group"] = np.repeat(h.b.f.split_group.values[loc >= 0], 3)
    v.reset_index().to_csv(
        a.out / "imaging_features.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    for lev, x in v.groupby(level=1):
        print(
            "level",
            lev,
            [(c, round(spearmanr(x[c], x.mean_abs_RNA).statistic, 4)) for c in x.columns[:3]],
        )
    keys = ["context", "endpoint", "parent_key", "outer_fold"]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        y = pool.map(run_one, list(sel.index))
    scores, meta = [pd.concat(rows, ignore_index=True) for rows in zip(*y)]
    ref = (
        h.read(src / "figure2/source_data/outer.tsv.gz")
        .rename(
            columns={
                "setting": "context",
                "assay": "endpoint",
                "outer": "outer_fold",
                "QS_M": "QS+M",
                "QS_V8": "QS+V8",
                "selected": "chosen",
            }
        )
        .query("context=='MCF7'")
    )
    cols = ["QS", "QS+V8", "QS+M"]
    o = scores.merge(
        ref[keys + cols + ["chosen", "split_group", "y"]],
        on=keys + ["chosen"],
        validate="1:1",
        suffixes=("", "_ref"),
    )
    assert len(ref) == len(o) == len(scores) and len(meta) == 5 * len(o)
    for c in cols:
        q = (o[c] - o.pop(c + "_ref")).abs().max()
        print(c, "max deviation from Fig.2", q)
        assert q < 1.0e-9
    o.to_csv(
        a.out / "imaging_scores.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    meta.to_csv(
        a.out / "imaging_calibration.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
