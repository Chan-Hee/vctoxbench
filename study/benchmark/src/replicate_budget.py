"""Additional sensitivity to replicate availability for a new chemical.
Train on the original split. Change only the held-out measurements.
"""

import argparse
import itertools
import multiprocessing as mp
from base import *
from sklearn.metrics import roc_auc_score

folder = W / "profiles/budget"
val = W / "validation"
picks = ["1", "2", "3", "12", "13", "23"]
panels = ["M", "Whole"]


def prepare(cell, split=False):
    folder.mkdir(exist_ok=True, parents=True)
    cc = MS / "cache_rna" / cell
    raw = pd.read_table(cc / "profiles.tsv")
    query = pd.read_table(C / f"matched_{cell}.tsv")
    cols = ["parent_key", "cell", "epa_sample_id", "dose_level", "dose_uM", "exposure_h"]
    meta = query[cols].merge(raw, how="left", on=cols, validate="one_to_one")
    assert meta.row_id.notna().all()
    g = meta.groupby("parent_key")
    meta = meta[
        (g.dose_level.transform("size") == 3) & (g.n_replicates.transform("min") == 3)
    ].copy()
    meta["set3"] = meta.plate_ids.map(lambda v: tuple(sorted(v.split(";"))))
    meta = meta[meta.groupby("parent_key").set3.transform("nunique").eq(1)].copy()
    meta = meta.sort_values(["parent_key", "dose_level"]).reset_index(drop=True)
    keys = meta.parent_key.unique().astype(str)
    assert meta.groupby("parent_key").epa_sample_id.nunique().eq(1).all()
    assert np.array_equal(meta.dose_level, np.tile([4, 6, 8], len(keys)))
    assert meta.culture_ids.map(lambda z: len(set(z.split(";")))).eq(3).all()
    ordplate = [
        dict(zip(z.plate_ids.split(";"), z.culture_ids.split(";"))) for z in meta.itertuples()
    ]
    assert ordplate[0::3] == ordplate[1::3] == ordplate[2::3]
    lm = (
        pd.read_table(A / "rna/landmark_map.tsv")
        .query("both_observed")
        .sort_values("model_gene_index")
    )
    genes = pd.read_table(A / "rna/common_genes.tsv")
    loc = genes[cell + "_index"].values
    land = pd.Index(genes.hgnc_id).get_indexer(lm.hgnc_id)
    assert len(land) == 969 and (land >= 0).all() and len(loc) == 18917
    fi = pd.read_table(A / f"rna/{cell}_files.tsv").set_index("pg_id")
    df = pd.read_table(cc / "libraries.tsv").set_index("sample_id")
    tx = np.empty((len(meta), 3, len(loc)), dtype="f4")
    bs = np.empty_like(tx)
    for pg, m in meta.groupby("pg_id"):
        path = MS / "cache_rna/_stage" / cell / f"v1-{int(pg):02}-{fi.loc[pg, 'md5']}.npz"
        with np.load(path) as r:
            lib = r["sample_id"]
            q = df.loc[lib]
            sf = q.size_factor.to_numpy()
            ctrl = q.vehicle & q.qc
            assert q.pg_id.eq(pg).all() and (sf[ctrl] > 0).all()
            x = r["counts"][loc].T.astype("f4", order="C")
            np.divide(x, sf[:, None], out=x, where=sf[:, None] > 0)
            np.log2(x + 0.5, out=x)
            wells = {k: i for i, k in enumerate(lib)}
            veh = {
                k: x[[wells[v] for v in t.index]].mean(0)
                for k, t in q[ctrl].groupby("plate_id")
                if len(t) >= 2
            }
            for row in m.itertuples():
                samples = row.sample_ids.split(";")
                plates = row.plate_ids.split(";")
                assert q.loc[samples].plate_id.tolist() == plates and len(set(plates)) == 3
                for j, k in enumerate(np.argsort(plates)):
                    tx[row.Index, j] = x[wells[samples[k]]]
                    bs[row.Index, j] = veh[plates[k]]
    ref = np.load(cc / "common_delta.npy", mmap_mode="r")
    ix = pos(keys)
    if not split:
        np.save(folder / (cell + "_index.npy"), ix)
        meta.drop(columns="set3").to_csv(folder / (cell + "_sources.tsv"), sep="\t", index=False)

    def delta(rows, k):
        y = tx[rows][:, k].mean(1) - bs[rows][:, k].mean(1)
        return y.reshape(-1, 3, len(loc))

    err = 0.0
    for rows in np.array_split(np.arange(len(meta)), 48):
        q = tx[rows].mean(1) - bs[rows].mean(1)
        err = max(err, float(np.abs(q - ref[meta.row_id.values[rows]]).max()))
    assert err < 1e-5
    print(cell, len(keys), "one stock in triplicate, max difference from original", err, flush=True)
    if split:
        from signature_profiles import physical

        return physical(cell, ix, land, delta)
    for choice in picks:
        k = [int(j) - 1 for j in choice]
        outs = {
            m: np.empty((len(ix), width), dtype="f4") for m, width in zip(panels, [969, len(loc)])
        }
        for subset in np.array_split(np.arange(len(ix)), max(1, len(ix) // 50)):
            rows = (3 * subset[:, None] + np.arange(3)).ravel()
            d = delta(rows, k)
            outs["M"][subset] = ranked_delta(d[:, :, land]).mean(1)
            outs["Whole"][subset] = ranked_delta(d).mean(1)
        for m, y in outs.items():
            assert np.isfinite(y).all()
            np.save(folder / f"{cell}_{m}_{choice}.npy", y)
        print(cell, "wrote", choice, flush=True)


def predict_one(task):
    from combine import (
        Split,
        Stacker,
        read_x,
        local_index,
        short,
        make_pipeline,
        StandardScaler,
        LogisticRegression,
    )

    cell, e, o, stage = task
    s = Split(cell, e, o)
    h = short[cell]
    st = Stacker(s, ["chemical", "core", "whole"])
    st.choose()
    st.add("Q")
    st.add("Q", h + "V")
    n = len(s.tr)
    valid = np.load(folder / (cell + "_index.npy"))
    ok = np.isin(s.test, valid)
    sel = local_index(valid, s.test[ok])
    test_ix = s.test[ok]
    rec = pd.DataFrame(
        dict(
            parent_key=ids[test_ix],
            cell=cell,
            endpoint=e,
            outer=o,
            Q=st.scores["Q"][ok],
            QV=st.scores["Q+" + h + "V"][ok],
        )
    )
    tests = []
    with np.load(W / "scores" / stage / (s.key + ".npz")) as z:
        assert np.array_equal(z["index"], s.test)
        ref = dict(zip(z["columns"].astype(str), z["pred"].T))

    def fit(a):
        return make_pipeline(StandardScaler(), LogisticRegression(**cfg["fixed_readout"])).fit(
            a, s.y[s.tr]
        )

    for m in panels:
        key = h + m
        st.add("Q", key)
        ii, x = read_x(key)
        rm = fit(x[local_index(ii, s.tr)])
        comb = np.column_stack([st.pred[j] for j in ["Q", key]])
        cal = fit(comb[:n])
        err_read = float(
            np.max(np.abs(rm.predict_proba(x[local_index(ii, s.test)])[:, 1] - comb[n:, 1]))
        )
        err_cal = float(np.max(np.abs(cal.predict_proba(comb[n:])[:, 1] - st.scores["Q+" + key])))
        err_ref = max(float(np.max(np.abs(ref[k] - p))) for k, p in st.scores.items())
        assert max(err_read, err_cal, err_ref) < 1e-9, (s.key, err_read, err_cal, err_ref)
        tests.append(
            dict(
                cell=cell,
                endpoint=e,
                outer=o,
                n=len(sel),
                panel=m,
                error_readout=err_read,
                error_combination=err_cal,
                error_reference=err_ref,
            )
        )
        for j in picks:
            y = np.load(folder / f"{cell}_{m}_{j}.npy", mmap_mode="r")[sel]
            me = rm.predict_proba(y)[:, 1]
            rec[m + "_" + j] = cal.predict_proba(np.column_stack([comb[n:, 0][ok], me]))[:, 1]
        rec[m + "_123"] = st.scores["Q+" + key][ok]
    return rec, tests


def predict(j, stage):
    with mp.Pool(j) as pool:
        result = pool.map(
            predict_one, itertools.product(cells, eps, range(1, 6), [stage]), chunksize=1
        )
    data = pd.concat([z[0] for z in result], ignore_index=True)
    pd.DataFrame([t for _, tests in result for t in tests]).to_csv(
        val / "replicate_checks.tsv", sep="\t", index=False
    )
    assert not data.duplicated(["cell", "endpoint", "parent_key"]).any()
    data.to_csv(
        val / "replicate_scores.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print("out-of-fold predictions", len(data), flush=True)


def summarize():
    from estimate import resample, bootstrap_scores, interval

    z = pd.read_table(val / "replicate_scores.tsv.gz", float_precision="round_trip")
    cols = ["Q", "QV"] + [m + "_" + i for m in panels for i in picks + ["123"]]
    assert (
        np.isfinite(z[cols].values).all() and z[cols].min().min() >= 0 and z[cols].max().max() <= 1
    )
    rows = []
    choices = []
    for (c, e), a in z.groupby(["cell", "endpoint"], sort=False):
        a = a.sort_values("parent_key")
        ix = pos(a.parent_key)
        g = pd.factorize(f.iloc[ix].split_group, sort=True)[0]
        assert np.array_equal(f.iloc[ix].outer_fold, a.outer)
        y = f.iloc[ix][e].to_numpy(int)
        assert len(ix) == len(set(ix)) and set(y) == {0, 1}
        w = resample(g)
        w = w[(w[:, y == 1].sum(1) > 0) & (w[:, y == 0].sum(1) > 0)]
        assert len(w) > 1900
        info = dict(
            context=c, endpoint=e, n=len(y), positive=y.sum(), groups=g.max() + 1, valid=len(w)
        )
        auc = {}
        bt = {}
        for col in cols:
            p = a[col].values
            auc[col] = roc_auc_score(y, p)
            bt[col] = bootstrap_scores(y, p, w)
            choices.append(dict(**info, configuration=col, auroc=auc[col]))
        for m in ["Q", "QV"] + panels:
            for num in [0] if m in ["Q", "QV"] else [1, 2, 3]:
                sel = [m] if not num else [m + "_" + k for k in picks + ["123"] if len(k) == num]
                avg = np.mean([auc[j] for j in sel])
                r = np.mean([bt[j] for j in sel], axis=0)
                lo, hi = interval(r - bt["Q"])
                ref = m + "_123" if num else m
                rl, rh = interval(r - bt[ref])
                rows.append(
                    dict(
                        **info,
                        arm=m,
                        replicates=num,
                        choices=len(sel),
                        auroc=avg,
                        gain=avg - auc["Q"],
                        gain_lo=lo,
                        gain_hi=hi,
                        change_vs_three=avg - auc[ref] if num else np.nan,
                        change_lo=rl if num else np.nan,
                        change_hi=rh if num else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    assert len(out) == 96
    out.to_csv(W / "stats/replicate_budget.tsv", sep="\t", index=False)
    pd.DataFrame(choices).to_csv(W / "stats/replicate_choices.tsv", sep="\t", index=False)
    print(out.groupby(["arm", "replicates"]).gain.mean())


def macro(n=5000):
    """Equal weights for the 12 tasks. One common draw of chemical groups per iteration."""
    from estimate import bootstrap_scores, interval

    z = pd.read_table(val / "replicate_scores.tsv.gz", float_precision="round_trip")
    ix = pos(np.unique(z.parent_key))
    groups = pd.Index(np.sort(f.iloc[ix].split_group.unique()))
    rng = np.random.default_rng(20261218)
    w = np.empty((n + 1, len(groups)), dtype=np.int16)
    w[0] = 1
    for j in range(1, n + 1):
        w[j] = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
    cols = ["Q", "QV"] + [m + "_" + i for m in panels for i in picks + ["123"]]
    estimates = []
    for (cell, e), df in z.groupby(["cell", "endpoint"], sort=False):
        df = df.sort_values("parent_key")
        zz = f.iloc[pos(df.parent_key)]
        g = groups.get_indexer(zz.split_group)
        assert (g >= 0).all() and np.array_equal(zz.outer_fold, df.outer)
        y = zz[e].to_numpy(int)
        ww = w[:, g]
        assert np.all(ww[:, y == 1].sum(1)) and np.all(ww[:, y == 0].sum(1))
        values = {a: bootstrap_scores(y, df[a].values, ww) for a in cols}
        assert max(abs(values[k][0] - roc_auc_score(y, df[k])) for k in cols) < 1.0e-12
        estimates.append(values)
    assert len(estimates) == 12
    b = {k: np.mean([q[k] for q in estimates], axis=0) for k in cols}
    for m in panels:
        for num in (1, 2, 3):
            b[(m, num)] = np.mean(
                [b[m + "_" + i] for i in picks + ["123"] if len(i) == num], axis=0
            )
    records = []
    ref = pd.read_table(W / "stats/replicate_budget.tsv")
    for m in panels:
        for num in (1, 2, 3):
            v = b[(m, num)]
            row = dict(
                arm=m,
                replicates=num,
                tasks=len(estimates),
                union_n=len(ix),
                union_groups=len(groups),
                draws=n,
            )
            for name, x in [
                ("auroc", v),
                ("gain", v - b["Q"]),
                ("vs_three", v - b[m + "_123"]),
                ("vs_one", v - b[(m, 1)]),
                ("vs_landmarks", v - b[("M", num)]),
                ("vs_three_landmarks", v - b[("M", 3)]),
            ]:
                row[name] = x[0]
                row[name + "_lo"], row[name + "_hi"] = interval(x[1:])
            assert (
                abs(row["gain"] - ref.loc[(ref.arm == m) & (ref.replicates == num), "gain"].mean())
                < 1e-10
            )
            records.append(row)
    out = pd.DataFrame(records)
    out.to_csv(W / "stats/replicate_macro.tsv", sep="\t", index=False)
    print(
        out[["arm", "replicates", "gain", "gain_lo", "gain_hi", "vs_one", "vs_one_lo", "vs_one_hi"]]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--stage", default="all")
    p.add_argument("-j", type=int, default=4)
    args = p.parse_args()
    if args.prepare:
        with mp.Pool(2) as pool:
            pool.map(prepare, cells)
    if args.predict:
        predict(args.j, args.stage)
    if args.summarize:
        summarize()
        macro()
