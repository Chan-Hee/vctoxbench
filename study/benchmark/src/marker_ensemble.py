"""Sensitivity of fixed marker programmes to the five-family structural comparator."""

from marker_transport import *


def transfer(key):
    e, o, stage = key
    s = Split("both", e, o)
    st = Stacker(s, ["chemical"])
    st.choose()
    st.add("QS")
    ix = select(s)
    q = np.column_stack([predict_q(s, st, ix, k)[0] for k in qfams])
    pred = read("both", e, stage)[0].loc[s.test, "QS"].to_numpy()
    n = len(s.tr)
    train = np.column_stack([st.pred[k][:n] for k in qfams])
    m = len(s.test)
    y = s.y[s.tr]
    test_all = np.r_[s.test, ix]
    check = logit(train, y, q)[:m]
    assert max(abs(pred - check)) < 1.0e-8 and max(abs(pred - st.scores["QS"])) < 1.0e-8
    out = []
    for c in cells:
        mask = cohort_mask(c)[test_all]
        it = test_all[mask]
        values = panel(c)

        def combine(*ks):
            return logit(
                np.column_stack([train] + [values[k][s.tr] for k in ks]),
                y,
                np.column_stack([q[mask]] + [values[k][it] for k in ks]),
            )

        z = pd.DataFrame(dict(context=c, endpoint=e, outer=o, parent_key=ids[it], QS=combine()))
        for prog in names:
            z[prog] = combine(prog)
            if prog != "Magnitude":
                z["Magnitude+" + prog] = combine("Magnitude", prog)
        out.append(z)
    print(s.key, "max error", max(abs(pred - check)), flush=True)
    return pd.concat(out)


def summarize(stage):
    data = pd.read_table(W / "validation/marker_ensemble.tsv.gz", float_precision="round_trip")
    assert not data.duplicated(["context", "endpoint", "parent_key"]).any()
    rows = []
    for (c, e), t in data.groupby(["context", "endpoint"]):
        t = t.sort_values("parent_key")
        ix = pos(t.parent_key)
        assert np.array_equal(ix, np.flatnonzero(cohort_mask(c, e)))
        assert np.array_equal(t.outer, f.iloc[ix].outer_fold)
        valid = cohort_mask("both")[ix]
        groups_new = ~np.isin(groups[ix], groups[cohort_mask("both")])
        ref = read("both", e, stage)[0]
        assert np.max(abs(ref.QS.values - t.QS.values[valid])) < 1e-8
        for typ, ix0 in [("both", valid), ("single", ~valid), ("new_group", groups_new)]:
            ii = ix[ix0]
            y = f.iloc[ii][e].values.astype(int)
            w, n = boot_groups(y, f.iloc[ii].split_group)
            ok = min(sum(y), len(y) - sum(y)) >= 10
            scores = {}
            boot = {}
            for arm in ["QS", "Magnitude"] + [k for k in list(t)[5:] if k != "Magnitude"]:
                p = t[arm].values[ix0]
                r = "Magnitude" if arm.startswith("Magnitude+") else "QS"
                scores[arm] = roc_auc_score(y, p) if len(set(y)) > 1 else np.nan
                if ok:
                    boot[arm] = bootstrap_scores(y, p, w)
                a, b = interval(boot[arm] - boot[r]) if ok else (np.nan, np.nan)
                rows.append(
                    dict(
                        context=c,
                        endpoint=e,
                        subset=typ,
                        n=len(y),
                        positive=y.sum(),
                        groups=n,
                        valid=len(w) if ok else 0,
                        arm=arm,
                        reference=r,
                        example=arm.split("+")[-1] == example[e],
                        ref_auroc=scores[r],
                        auroc=scores[arm],
                        gain=scores[arm] - scores[r],
                        gain_lo=a,
                        gain_hi=b,
                    )
                )
    pd.DataFrame(rows).to_csv(W / "stats/marker_ensemble.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    if a.replay:
        replay(full=True)
    elif a.predict:
        with mp.get_context("fork").Pool(a.j) as pool:
            result = pool.map(transfer, [(e, o, a.stage) for e in eps for o in range(1, 6)])
        pd.concat(result, ignore_index=True).to_csv(
            W / "validation/marker_ensemble.tsv.gz",
            sep="\t",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        summarize(a.stage)
    else:
        summarize(a.stage)
