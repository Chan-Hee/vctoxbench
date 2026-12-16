"""Apply the shared-compound models to parents measured in only one of the screens."""

from combine import *
from markers import programmes, panel, example, names, boot_groups
from qclassical import cfgq, kernel, RandomForestClassifier, KNeighborsClassifier, expit, SVC
from estimate import read, resample, bootstrap_scores, interval

folder = W / "validation/marker_graph"
outputs = W / "validation/marker_transport.tsv.gz"


def select(s):
    target = np.flatnonzero(
        (s.fold == 0)
        & (cohort_mask("HepaRG", s.ep) | cohort_mask("MCF7", s.ep))
        & ~cohort_mask("both")
    )
    assert (
        not np.isin(groups[target], groups[s.tr]).any() and not np.intersect1d(target, s.sel).size
    )
    return target


def replay(full=False):
    from apply_graph import project, training, Runner, GraphData

    run = Runner(GraphData(training.graph_table(f.smiles)))
    run.check(np.random.default_rng(1234).permutation(N))
    for e in eps:
        for o in range(1, 6):
            s = Split("both", e, o)
            st = Stacker(s, ["chemical"])
            st.choose()
            if full or st.choices["Q"]["selected"][0] == "DMP":
                project(run, s, select(s), folder)


def predict_q(s, st, ix, arm="Q"):
    code = st.choices[arm]["selected"][0] if arm != "DMP" else arm
    tr = s.tr
    test = np.r_[s.test, ix]
    y = s.y[tr]
    if code.startswith("LR"):
        fit = make_pipeline(StandardScaler(), LogisticRegression(C=float(code[2:]), max_iter=3000))
        p = fit.fit(desc[tr], y).predict_proba(desc[test])[:, 1]
    elif code.startswith("SVM") or code.startswith("kNN"):
        v = fp[tr].astype("f4")
        kt = kernel(v, v)
        ke = kernel(fp[test].astype("f4"), v)
        if code.startswith("kNN"):
            p = (
                KNeighborsClassifier(n_neighbors=int(code[3:]), metric="precomputed")
                .fit(1 - kt, y)
                .predict_proba(1 - ke)[:, 1]
            )
        else:
            p = expit(
                SVC(C=float(code[3:]), kernel="precomputed", cache_size=500)
                .fit(kt, y)
                .decision_function(ke)
            )
    elif code.startswith("RF"):
        pred = []
        for seed in seeds:
            clf = RandomForestClassifier(
                n_estimators=cfgq["rf_trees"],
                min_samples_leaf=int(code[2:]),
                n_jobs=1,
                random_state=seed,
            )
            pred.append(clf.fit(fp[tr].astype("f4"), y).predict_proba(fp[test].astype("f4"))[:, 1])
        p = np.mean(pred, axis=0)
    else:
        assert code == "DMP"
        with np.load(folder / (s.key + ".npz")) as z:
            assert np.array_equal(z["ix"], ix) and np.max(z["error"]) <= 1e-6
            p = np.r_[st.pred[arm][len(tr) :], z["pred"].mean(0)]
    err = np.max(np.abs(p[: len(s.test)] - st.pred[arm][len(tr) :]))
    assert err < 1e-8, (s.key, err)
    return p, code


def scored(key):
    e, o, stage = key
    s = Split("both", e, o)
    ix = select(s)
    st = Stacker(s, ["chemical", "core", "nested_shared"])
    st.choose()
    q, code = predict_q(s, st, ix)
    n = len(s.tr)
    m = len(s.test)
    pred = read("both", e, stage)[0].loc[s.test]
    ref = pd.read_table(W / "stats/marker_probabilities.tsv", float_precision="round_trip")
    out = []
    checks = []
    for c in cells:
        h = short[c]
        keep = cohort_mask(c)[ix]
        test = np.r_[s.test, ix[keep]]
        orig = (
            ref[(ref.context == c) & (ref.endpoint == e)].set_index("parent_key").loc[ids[s.test]]
        )
        train_q = st.pred["Q"][:n]
        qte = np.r_[q[:m], q[m:][keep]]

        def mix(tr=(), te=()):
            return logit(np.column_stack([train_q, *tr]), s.y[s.tr], np.column_stack([qte, *te]))

        scores = {"Q": mix()}
        for k in ["V", "M", "Whole"]:
            arm = h + k
            arm0 = st.choices[arm]["selected"][0] if k == "V" else arm
            ii, x = read_x(arm0)
            p = logit(x[local_index(ii, s.tr)], s.y[s.tr], x[local_index(ii, test)])
            assert np.max(abs(p[:m] - st.pred[arm][n:])) < 1e-8
            scores["Q+" + k] = mix([st.pred[arm][:n]], [p])
        vals = panel(c)
        for prog in names:
            scores[prog] = mix([vals[prog][s.tr]], [vals[prog][test]])
            if prog != "Magnitude":
                scores["Magnitude+" + prog] = mix(
                    [vals[k][s.tr] for k in ("Magnitude", prog)],
                    [vals[k][test] for k in ("Magnitude", prog)],
                )
        for k, p in scores.items():
            expected = pred[k.replace("Q+", "Q+" + h)] if k.startswith("Q") else orig[k]
            error = float(np.max(abs(p[:m] - expected.values)))
            assert error < 1e-8, (s.key, k, error)
            checks.append(
                dict(context=c, endpoint=e, outer=o, arm=k, selected=code, reference_error=error)
            )
        key = test[m:]
        z = pd.DataFrame({k: p[m:] for k, p in scores.items()})
        for col, v in [("parent_key", ids[key]), ("context", c), ("endpoint", e), ("outer", o)]:
            z.insert(0, col, v)
        out.append(z)
    return pd.concat(out), pd.DataFrame(checks)


def summarize():
    data = pd.read_table(outputs, float_precision="round_trip")
    assert not data.duplicated(["parent_key", "endpoint"]).any()
    rows = []
    for (c, e), q in data.groupby(["context", "endpoint"]):
        q = q.sort_values("parent_key")
        idx = pos(q.parent_key)
        assert np.array_equal(idx, np.flatnonzero(cohort_mask(c, e) & ~cohort_mask("both")))
        assert np.array_equal(q.outer, f.iloc[idx].outer_fold)
        mapping = np.isin(groups[idx], groups[cohort_mask("both")])
        for grp, test in [("single", np.ones(len(idx), bool)), ("new_group", ~mapping)]:
            ix = idx[test]
            y = f.iloc[ix][e].to_numpy(int)
            w, n = boot_groups(y, f.iloc[ix].split_group)
            ok = min(sum(y), len(y) - sum(y)) >= 10
            vals = {}
            bt = {}
            for arm in ["Q", "Magnitude"] + [k for k in list(q)[4:] if k not in ("Q", "Magnitude")]:
                p = q.loc[test, arm].values
                vals[arm] = roc_auc_score(y, p) if len(set(y)) > 1 else np.nan
                if ok:
                    bt[arm] = bootstrap_scores(y, p, w)
                ref = "Magnitude" if arm.startswith("Magnitude+") else "Q"
                assert ref in vals
                lo, hi = interval(bt[arm] - bt[ref]) if ok else (np.nan, np.nan)
                rows.append(
                    dict(
                        context=c,
                        endpoint=e,
                        subset=grp,
                        n=len(y),
                        positive=sum(y),
                        groups=n,
                        valid=len(w) if ok else 0,
                        arm=arm,
                        reference=ref,
                        example=arm.split("+")[-1] == example[e],
                        ref_auroc=vals[ref],
                        auroc=vals[arm],
                        gain=vals[arm] - vals[ref],
                        gain_lo=lo,
                        gain_hi=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(W / "stats/marker_transfer.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    if a.replay:
        replay()
    elif a.predict:
        with mp.get_context("fork").Pool(a.j) as pool:
            result = pool.map(scored, [(e, o, a.stage) for e in eps for o in range(1, 6)])
        pd.concat([q[1] for q in result]).to_csv(
            W / "validation/marker_transfer_checks.tsv", sep="\t", index=False
        )
        obs = pd.concat([q[0] for q in result])
        obs.to_csv(outputs, sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
        print(len(obs), "projections checked", flush=True)
        summarize()
    else:
        summarize()
