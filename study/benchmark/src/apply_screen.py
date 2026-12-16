"""Transport the profiled-cohort fits without using any screening labels in training.
Re-check all source predictions before evaluating the screening set.
"""

from combine import *
from qclassical import kernel, KNeighborsClassifier, RandomForestClassifier, SVC, expit, cfgq
from kernel_controls import centered
from estimate import run_est, ST, interval

D = W / "transfer_screen"


def classic(s, a, ix, kt, ke):
    # Include the discovery assessment set before all transferred rows as a numerical check.
    q = {}
    tr = s.tr
    y = s.y[tr]
    test = np.r_[s.test, ix]
    n = len(s.test)
    for arm in qfams:
        if arm == "DMP":
            with np.load(D / "graph" / (s.key + ".npz")) as g:
                assert np.array_equal(ix, g["ix"]) and np.max(g["error"]) <= 1.0e-6
                q[arm] = np.r_[a.pred[arm][-n:], g["pred"].mean(0)]
            continue
        code = a.choices[arm]["selected"][0]
        if arm == "LR":
            fit = make_pipeline(
                StandardScaler(), LogisticRegression(C=float(code[2:]), max_iter=3000)
            )
            q[arm] = fit.fit(desc[tr], y).predict_proba(desc[test])[:, 1]
        if arm == "KNN":
            fit = KNeighborsClassifier(n_neighbors=int(code[3:]), metric="precomputed").fit(
                1 - kt, y
            )
            q[arm] = fit.predict_proba(1 - ke)[:, 1]
        if arm == "SVM":
            fit = SVC(C=float(code[3:]), kernel="precomputed", cache_size=500).fit(kt, y)
            q[arm] = expit(fit.decision_function(ke))
        if arm == "RF":
            z = []
            for seed in seeds:
                fit = RandomForestClassifier(
                    n_estimators=cfgq["rf_trees"],
                    min_samples_leaf=int(code[2:]),
                    n_jobs=1,
                    random_state=seed,
                )
                z.append(fit.fit(fp[tr].astype("f4"), y).predict_proba(fp[test].astype("f4"))[:, 1])
            q[arm] = np.mean(z, axis=0)
    choice = a.choices["Q"]["selected"][0]
    pick = next(b for b in qfams if ("kNN" if b == "KNN" else b) in choice)
    assert pick == "DMP" or a.choices[pick]["selected"][0] == choice
    q["Q"] = q[pick]
    return q


def inputs(h, m, s, ix):
    tr, x = read_x(h + m)
    sc, z = read_x("S" + h + m)
    ok = np.isin(ix, sc)
    assert ok.all() or (
        s.ep == "Ames" and m in ["DIC", "Gcn"] and list(ids[ix[~ok]]) == ["NSQLIUXCMFBZME"]
    )
    train = x[local_index(tr, s.tr)]
    test = np.concatenate([x[local_index(tr, s.test)], z[local_index(sc, ix[ok])]])
    return train, test, np.r_[np.ones(len(s.test), bool), ok]


def kern(s, h, mat, kt, ke, arm, part):
    with np.load(outpath(s, part)) as b:
        t = int(b["idx"][0, list(b["columns"]).index(arm)])
        wt = float(b["weight"][t])
        cost = float(b["cost"][t])
        name = str(b["method"][t])
    ok = mat["DIC"][2]
    if wt == 0:
        assert name == "SVM"
        km = kt
        kx = ke[ok]
    else:
        assert name in ["DIC", "Gcn"]
        x, z, v = mat[name]
        assert np.array_equal(ok, v)
        t = x.astype(float)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        b = z.astype(float)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        u = t @ t.T
        r = b @ t.T
        if "Bal" in arm:
            u, r, _ = centered(u, r, 1.0 - kt.mean(dtype=float))
        km = (1.0 - wt) * kt + wt * u
        kx = (1.0 - wt) * ke[ok] + wt * r
    mod = SVC(C=cost, kernel="precomputed", cache_size=500).fit(km, s.y[s.tr])
    pred = np.full(len(ke), np.nan)
    pred[ok] = expit(mod.decision_function(kx))
    return pred


def assess(job):
    c, e, i = job
    s = Split(c, e, i)
    path = D / "scores" / (s.key + ".npz")
    if path.exists():
        return (s.key, "cached")
    tic = time.time()
    h = short[c]
    ix = np.flatnonzero((s.fold == 0) & f.screening.eq(1).to_numpy() & f[e].notna().to_numpy())
    assert len(ix) > 0 and (s.y[ix] == -1).all() and not np.isin(groups[ix], groups[s.tr]).any()
    a = Stacker(s, ["chemical", "core", "gcn", "kernels", "cmix"])
    a.process()
    n = len(s.test)
    tr = fp[s.tr].astype("f4")
    kt = kernel(tr, tr)
    ke = kernel(fp[np.r_[s.test, ix]].astype("f4"), tr)
    raw = classic(s, a, ix, kt, ke)
    mats = {}
    for m in ["PR", "LDM", "DIC", "Gcn"]:
        mats[m] = inputs(h, m, s, ix)
        x, z, b = mats[m]
        v = np.full(n + len(ix), np.nan)
        v[b] = logit(x, s.y[s.tr], z)
        raw[h + m] = v
    best = a.choices[h + "V"]["selected"][0]
    raw[h + "V"] = raw[best]
    for name, part in [
        ("MixDIC", "kernels"),
        ("MixGcn", "cmix"),
        ("BalDIC", "cmix"),
        ("BalGcn", "cmix"),
    ]:
        raw[h + name] = kern(s, h, mats, kt, ke, h + name, part)
    q = ["Q", "QS", "SVM"] + [h + m for m in ["V", "PR", "LDM", "DIC", "Gcn"]]
    for base in ["Q", "QS"]:
        q += [base + "+" + h + m for m in ["V", "PR", "LDM", "DIC", "Gcn"]]
    q += ["Q+" + h + "Gcn+" + h + "DIC"]
    q += [h + pre + m for pre in ["", "Swap"] for m in ["MixDIC", "MixGcn", "BalDIC", "BalGcn"]]
    check = []
    score = []
    for arm, vec in raw.items():
        delta = np.max(np.abs(vec[:n] - a.pred[arm][-n:]))
        assert delta < 1.0e-6, (s.key, arm, delta)
        check.append(delta)
    for arm in q:
        cols = sum((a.ensemble.get(k, [k]) for k in arm.split("+")), [])
        u = np.column_stack([a.pred[k][: len(s.tr)] for k in cols])
        z = np.column_stack([raw[k] for k in cols])
        ok = np.isfinite(z).all(1)
        assert ok[:n].all()
        v = np.full(len(z), np.nan)
        v[ok] = logit(u, s.y[s.tr], z[ok])
        delta = np.max(np.abs(v[:n] - a.scores[arm]))
        assert delta < 1.0e-6, (s.key, arm, delta)
        check.append(delta)
        score.append(v[n:])
    save_npz(
        path,
        ids=ids[ix],
        ix=ix,
        err=check,
        choice=a.choices["Q"]["selected"][0],
        generator=best,
        train_n=len(s.tr),
        pred=np.column_stack(score),
        names=q,
    )
    return (s.key, len(ix), max(check), round(time.time() - tic, 1))


def evaluate(job):
    c, e = job
    ee = []
    records = []
    audit = []
    names = None
    for i in range(1, 6):
        with np.load(D / "scores" / f"{c}_{e}_{i}.npz") as z:
            at = z["ix"]
            if names is None:
                names = list(z["names"])
            assert (
                names == list(z["names"])
                and np.all(folds[at, 0] == i)
                and np.array_equal(z["ids"], ids[at])
            )
            v = pd.DataFrame(z["pred"], index=at, columns=names)
            v["outer_fold"] = i
            records.append(v)
            audit.append(
                dict(
                    cohort=c,
                    endpoint=e,
                    fold=i,
                    train=z["train_n"].item(),
                    test=len(v),
                    Q=z["choice"].item(),
                    generator=z["generator"].item(),
                    max_error=np.max(z["err"]),
                )
            )
    a = pd.concat(records).sort_index()
    target = f.screening.eq(1) & f[e].notna()
    assert np.array_equal(a.index, np.flatnonzero(target))
    a["y"] = f.loc[target, e].to_numpy(int)
    a["split_group"] = f.loc[target, "split_group"]
    keys = [k for k in names if a[k].notna().all()]
    for label, cols, rows in [("full", keys, a), ("graph", names, a.dropna())]:
        if len(keys) == len(names) and label == "graph":
            continue
        if label == "graph":
            assert e == "Ames" and len(rows) == len(a) - 1
        file = D / "boot" / f"{c}_{e}_{label}.npz"
        t = run_est(rows, cols, file)
        t["cohort"] = c
        t["endpoint"] = e
        t["support"] = label
        t = t.set_index("arm")
        h = short[c]
        with np.load(file) as z:
            boots = pd.DataFrame(z["boot"], columns=z["arm"])
        for k in cols:
            if "Swap" in k or k.startswith("QS+"):
                ref = "QS"
            elif "Mix" in k or "Bal" in k:
                ref = "SVM"
            else:
                ref = "Q"
            if k == "Q+" + h + "Gcn+" + h + "DIC":
                ref = "Q+" + h + "Gcn"
            t.at[k, "reference"] = ref
            t.at[k, "delta"] = t.at[k, "auc"] - t.at[ref, "auc"]
            t.at[k, "lo"], t.at[k, "hi"] = interval(boots[k].values - boots[ref].values)
        ee.append(t.reset_index())
    print(c, e, len(a), len(keys), flush=True)
    return pd.concat(ee), pd.DataFrame(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["one", "partial", "full"])
    cli.add_argument("-j", type=int, default=6)
    o = cli.parse_args()
    if o.mode == "one":
        print(assess(("HepaRG", "LDH", 1)))
    else:
        jobs = tasklist(cells)
        if o.mode == "partial":
            jobs = [x for x in jobs if (D / "graph" / ("_".join(map(str, x)) + ".npz")).exists()]
        with mp.get_context("fork").Pool(o.j) as pool:
            for y in pool.imap_unordered(assess, jobs):
                print(y, flush=True)
        if o.mode == "full":
            with mp.get_context("fork").Pool(min(4, o.j)) as pool:
                a = pool.map(evaluate, [(c, e) for c in cells for e in eps])
            summary = pd.concat([x[0] for x in a])
            checks = pd.concat([x[1] for x in a])
            assert len(checks) == 60 and checks.max_error.max() <= 1.0e-6
            checks.to_csv(W / "validation/transfer_screen.tsv", sep="\t", index=False)
            summary.to_csv(ST / "transfer_screen.tsv", sep="\t", index=False)
