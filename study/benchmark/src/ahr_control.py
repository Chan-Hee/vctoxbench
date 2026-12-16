"""Post-hoc controls for the four-gene AhR example. Match both basal abundance ranks."""

from marker_transport import select, predict_q
from markers import programmes, markers, boot_groups
from combine import *
from estimate import interval, bootstrap_scores, read
from sklearn.linear_model import Ridge

out = W / "validation"
extra = 1000
ah = programmes["AhR"]


def prepare():
    tab = pd.read_table(out / "gene_panels.tsv")
    rng = np.random.default_rng(731123)
    indices = []
    for g in ah:
        r = tab.set_index("symbol").loc[g]
        same = (
            (tab.HepaRG_decile == r.HepaRG_decile)
            & (tab.MCF7_decile == r.MCF7_decile)
            & ~tab.symbol.isin(markers)
        )
        indices.append(rng.choice(tab.index[same], extra))
    ix = np.column_stack(indices)
    assert np.all(np.diff(np.sort(ix, axis=1), axis=1) > 0) and len(np.unique(ix, axis=0)) == extra
    panels = pd.DataFrame(tab.symbol.to_numpy()[ix], columns=ah)
    panels.insert(0, "draw", np.arange(1, extra + 1))
    panels.to_csv(out / "ahr_matched_sets.tsv", sep="\t", index=False)
    for c in cells:
        with np.load(W / "profiles/whole" / f"{c}.npz") as z:
            assert np.array_equal(z["genes"], tab.symbol)
            mat = z["delta"]
            it = pos(z["ids"])
        ctrl = np.empty((len(it), 3, extra), dtype="f4")
        for i in range(extra):
            ctrl[:, :, i] = mat[:, :, ix[i]].mean(2, dtype="f8")
        save_npz(out / f"ahr_inputs_{c}.npz", index=it, controls=ctrl)
        print(c, "matched controls", ctrl.shape, flush=True)


def worker(task):
    c, o = task
    s = Split("both", "AhR", o)
    st = Stacker(s, ["chemical"])
    st.choose()
    add = select(s)
    q, code = predict_q(s, st, add)
    keep = np.isin(add, np.flatnonzero(cohort_mask(c)))
    tr = s.tr
    te = np.r_[s.test, add[keep]]
    qte = np.r_[q[: len(s.test)], q[len(s.test) :][keep]]
    assert not np.isin(groups[te], groups[tr]).any()
    qt = st.pred["Q"][: len(tr)]
    y = s.y[tr]

    def fit(xtrain, xtest):
        return logit(np.column_stack([qt, xtrain]), y, np.column_stack([qte, xtest]))

    a = pd.read_table(out / "marker_measurements.tsv.gz", float_precision="round_trip")
    a = a[a.context == c].sort_values(["parent_key", "level"])
    obs = a[ah].values.reshape(-1, 3, 4)
    with np.load(out / f"ahr_inputs_{c}.npz") as z:
        it = z["index"]
        controls = z["controls"]
    assert np.array_equal(ids[it], a.parent_key.unique())
    t = local_index(it, tr)
    v = local_index(it, te)
    vals = obs.mean(2)
    scores = {"Q": logit(qt[:, None], y, qte[:, None]), "set": fit(vals[t], vals[v])}
    for i, g in enumerate(ah):
        scores[g] = fit(obs[t, :, i], obs[v, :, i])
        without = np.delete(obs, i, axis=2).mean(2)
        scores["omit_" + g] = fit(without[t], without[v])
    mi, matrix = read_x(short[c] + "M")
    assert np.array_equal(mi, it)
    lm = (
        pd.read_table(A / "rna/landmark_map.tsv")
        .query("both_observed")
        .sort_values("model_gene_index")
    )
    selected = lm.gene_symbol.isin(ah)
    assert list(lm.gene_symbol[selected]) == ["TIPARP"]
    inp = [
        ("structure_imputed", fp[it]),
        ("landmark_imputed", matrix),
        ("omit_TIPARP_imputed", matrix[:, ~selected.to_numpy()]),
    ]
    for lab in ["PR", "LDM", "DIC"]:
        check, virtual = read_x(short[c] + lab)
        assert np.array_equal(check, it)
        inp.append((lab + "_imputed", virtual))
    for k, features in inp:
        x = features.astype("f8")
        train = np.full((len(t), 3), np.nan)
        for j in range(1, 5):
            val = s.fold[tr] == j
            assert not np.isin(groups[tr[val]], groups[tr[~val]]).any()
            train[val] = (
                Ridge(alpha=1, solver="cholesky").fit(x[t[~val]], vals[t[~val]]).predict(x[t[val]])
            )
        test = Ridge(alpha=1, solver="cholesky").fit(x[t], vals[t]).predict(x[v])
        scores[k] = fit(train, test)
    pred = np.stack([fit(controls[t, :, j], controls[v, :, j]) for j in range(extra)], axis=1)
    print(c, o, "scores evaluated", len(te), code, flush=True)
    return te, o, pd.DataFrame(scores), pred


def predict(j):
    with mp.Pool(j) as pool:
        for c in cells:
            computed = pool.map(worker, [(c, o) for o in range(1, 6)])
            te = np.concatenate([v[0] for v in computed])
            assert set(te) == set(np.flatnonzero(cohort_mask(c, "AhR")))
            table = pd.concat([v[2] for v in computed], ignore_index=True)
            random = np.concatenate([v[3] for v in computed])
            save_npz(
                out / f"ahr_scores_{c}.npz",
                index=te,
                random=random,
                columns=table.columns.to_numpy(str),
                scores=table.values,
            )


def summarize(stage):
    rows = []
    ranks = []
    for c in cells:
        with np.load(out / f"ahr_scores_{c}.npz") as z:
            idx = z["index"]
            d = pd.DataFrame(z["scores"], index=idx, columns=z["columns"])
            random = pd.DataFrame(z["random"], index=idx)
        both = read("both", "AhR", stage)[0]
        ss = pd.read_table(W / "stats/marker_probabilities.tsv").query(
            'endpoint=="AhR" and context==@c'
        )
        assert np.max(abs(d.loc[pos(ss.parent_key), "set"].values - ss.AhR.values)) < 1e-9
        assert np.max(abs(d.loc[both.index, "Q"] - both.Q)) < 1e-9
        us = pd.read_table(out / "marker_transport.tsv.gz").query('endpoint=="AhR" and context==@c')
        for k, a in [("set", "AhR"), ("Q", "Q")]:
            assert np.max(abs(d.loc[pos(us.parent_key), k].values - us[a].values)) < 1e-9
        shared = cohort_mask("both")[idx]
        novel = ~np.isin(groups[idx], groups[cohort_mask("both")])
        for name, ok in [("both", shared), ("single", ~shared), ("new_group", novel)]:
            ii = np.sort(idx[ok])
            data = d.loc[ii]
            y = f.iloc[ii].AhR.to_numpy(int)
            w, n = boot_groups(y, f.iloc[ii].split_group)
            assert len(w) > 1900
            info = dict(context=c, subset=name, n=len(y), positive=y.sum(), groups=n, valid=len(w))
            q = {}
            boot = {}
            for arm in data.columns:
                x = data[arm].values
                q[arm] = roc_auc_score(y, x)
                boot[arm] = bootstrap_scores(y, x, w)
            for arm in data.columns:
                lo, hi = interval(boot[arm] - boot["Q"])
                sl, su = interval(boot[arm] - boot["set"])
                rows.append(
                    dict(
                        **info,
                        arm=arm,
                        auroc=q[arm],
                        gain=q[arm] - q["Q"],
                        gain_lo=lo,
                        gain_hi=hi,
                        vs_set=q[arm] - q["set"],
                        vs_set_lo=sl,
                        vs_set_hi=su,
                    )
                )
            rand = np.array([roc_auc_score(y, x) for x in random.loc[ii].values.T])
            ranks.append(
                pd.DataFrame(
                    dict(
                        **info,
                        draw=np.arange(1, extra + 1),
                        auroc=rand,
                        gain=rand - q["Q"],
                        set_gain=q["set"] - q["Q"],
                    )
                )
            )
            print(
                c,
                name,
                "reference gain",
                round(q["set"] - q["Q"], 4),
                "random median/95th",
                np.round(np.quantile(rand - q["Q"], [0.5, 0.95]), 4),
                "random sets reaching marker performance",
                int((rand >= q["set"]).sum()),
                flush=True,
            )
    pd.DataFrame(rows).to_csv(W / "stats/ahr_controls.tsv", sep="\t", index=False)
    pd.concat(ranks).to_csv(W / "stats/ahr_reference.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("--stage", default="all")
    p.add_argument("-j", type=int, default=5)
    a = p.parse_args()
    if a.prepare:
        prepare()
    if a.predict:
        predict(a.j)
    summarize(a.stage)
