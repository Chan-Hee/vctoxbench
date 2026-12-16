"""Post hoc dose and response variability controls, fixed before evaluating these checks."""

from marker_transport import *
from markers import markers
from sklearn.metrics import roc_auc_score

loc = W / "validation"
targets = programmes["AhR"]
nsets = 1000


def sample_reference(tab, c, rng):
    ix = []
    for name in targets:
        g = tab[tab.symbol == name].iloc[0]
        assert g.rms_sd > 0
        same = tab[tab.decile.eq(g.decile) & ~tab.symbol.isin(markers) & (tab.rms_sd > 0)].copy()
        same["distance"] = abs(np.log(same.rms_sd / g.rms_sd))
        close = same.sort_values(["distance", "hgnc_id"]).index.values[:25]
        assert len(close) == 25
        ix.append(close)
    sets = []
    seen = set()
    while len(sets) < nsets:
        z = tuple(pool[k] for pool, k in zip(ix, rng.integers(25, size=4)))
        if len(set(z)) == 4 and tuple(sorted(z)) not in seen:
            sets.append(z)
            seen.add(tuple(sorted(z)))
        assert len(seen) == len(sets)
    sets = np.asarray(sets)
    mat = pd.DataFrame(tab.symbol.values[sets], columns=targets)
    mat.insert(0, "draw", np.arange(1, nsets + 1))
    mat.insert(0, "context", c)
    contrasts = []
    for k, name in enumerate(targets):
        other = tab.rms_sd.values[ix[k]]
        v = tab.loc[tab.symbol.eq(name), "rms_sd"].iat[0]
        contrasts.append(
            dict(
                context=c,
                gene=name,
                unlabelled=int(tab.n.iloc[0]),
                target_sd=v,
                min_sd=other.min(),
                median_sd=np.median(other),
                max_sd=other.max(),
                candidate_count=len(other),
            )
        )
    return sets, mat, contrasts


def prepare():
    info = pd.read_table(loc / "gene_panels.tsv")
    rng = np.random.default_rng(873517)
    frames = []
    data = []
    summ = []
    for c in cells:
        with np.load(W / "profiles/whole" / f"{c}.npz") as z:
            assert np.array_equal(z["genes"], info.symbol)
            d = z["delta"]
            it = pos(z["ids"])
        unknown = np.flatnonzero(f.iloc[it].AhR.isna())
        assert len(unknown) == {"HepaRG": 160, "MCF7": 242}[c]
        sd = np.sqrt(d[unknown].astype("f8").var(0, ddof=1).mean(0))
        assert np.isfinite(sd).all() and np.all(sd >= 0)
        print(c, "constant genes", sum(sd == 0), flush=True)
        t = info[["hgnc_id", "symbol"]].copy()
        t["context"] = c
        t["decile"] = info[c + "_decile"]
        t["n"] = len(unknown)
        t["rms_sd"] = sd
        ix, frame, rows = sample_reference(t, c, rng)
        frames.append(frame)
        data.append(t)
        summ.extend(rows)
        z = np.empty((len(it), 3, nsets), dtype="f4")
        for j in range(nsets):
            z[:, :, j] = d[:, :, ix[j]].mean(2, dtype="f8")
        save_npz(loc / f"ahr_variable_{c}.npz", index=it, controls=z)
    pd.concat(frames).to_csv(loc / "ahr_variable_sets.tsv", sep="\t", index=False)
    pd.concat(data).to_csv(
        loc / "ahr_variable_pool.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(pd.DataFrame(summ).round(3).to_string(index=False), flush=True)


def fit(task):
    c, e, o = task
    s = Split("both", e, o)
    st = Stacker(s, ["chemical"])
    st.choose()
    add = select(s)
    q, code = predict_q(s, st, add)
    ix = cohort_mask(c)[add]
    tr = s.tr
    te = np.r_[s.test, add[ix]]
    qe = np.r_[q[: len(s.test)], q[len(s.test) :][ix]]
    qt = st.pred["Q"][: len(tr)]
    y = s.y[tr]
    assert not np.isin(groups[te], groups[tr]).any()

    def addmat(full):
        return logit(np.column_stack([qt, full[tr]]), y, np.column_stack([qe, full[te]]))

    x = panel(c)[example[e]]
    scores = pd.DataFrame(
        dict(
            parent_key=ids[te],
            context=c,
            endpoint=e,
            outer=o,
            Q=logit(qt[:, None], y, qe[:, None]),
            low_mid=addmat(x[:, :2]),
            high=addmat(x[:, 2:]),
            all_three=addmat(x),
        )
    )
    if e != "AhR":
        return scores, None
    with np.load(loc / f"ahr_variable_{c}.npz") as z:
        ii = z["index"]
        xx = z["controls"]
    a, b = local_index(ii, tr), local_index(ii, te)
    z = np.stack(
        [
            logit(np.column_stack([qt, xx[a, :, j]]), y, np.column_stack([qe, xx[b, :, j]]))
            for j in range(nsets)
        ],
        axis=1,
    )
    print(c, e, o, "predictions", z.shape, flush=True)
    return scores, z


def predict(j):
    with mp.Pool(j) as pool:
        todo = [(c, e, o) for c in cells for e in eps for o in range(1, 6)]
        result = pool.map(fit, todo, chunksize=1)
    pd.concat([a for a, b in result], ignore_index=True).to_csv(
        loc / "marker_doses.tsv.gz",
        sep="\t",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    for c in cells:
        pairs = [
            (pos(a.parent_key), b) for a, b in result if b is not None and a.context.iloc[0] == c
        ]
        save_npz(
            loc / f"ahr_variable_scores_{c}.npz",
            index=np.concatenate([a for a, b in pairs]),
            scores=np.vstack([b for a, b in pairs]),
        )


def summarize(stage):
    x = pd.read_table(loc / "marker_doses.tsv.gz", float_precision="round_trip")
    assert not x.duplicated(["context", "endpoint", "parent_key"]).any()
    shared = pd.read_table(W / "stats/marker_probabilities.tsv")
    single = pd.read_table(loc / "marker_transport.tsv.gz")
    data = pd.read_table(loc / "ahr_variable_pool.tsv.gz", float_precision="round_trip")
    frozen = pd.read_table(loc / "ahr_variable_sets.tsv")
    rng = np.random.default_rng(873517)
    audit = []
    rows = []
    matched = []
    for c in cells:
        pool = data[data.context == c].reset_index(drop=True)
        _, mat, info = sample_reference(pool, c, rng)
        assert mat.equals(frozen[frozen.context == c].reset_index(drop=True))
        audit.extend(info)
        with np.load(loc / f"ahr_variable_scores_{c}.npz") as z:
            rm = pd.DataFrame(z["scores"], index=z["index"])
            assert rm.index.is_unique and np.isfinite(rm.values).all()
        for e in eps:
            t = x.loc[(x.context == c) & (x.endpoint == e)].sort_values("parent_key")
            ix = pos(t.parent_key)
            assert np.array_equal(ix, np.flatnonzero(cohort_mask(c, e))) and np.array_equal(
                t.outer, f.iloc[ix].outer_fold
            )
            sh = cohort_mask("both")[ix]
            for tag, ok, prior in [("both", sh, shared), ("single", ~sh, single)]:
                ii = ix[ok]
                df = t.loc[ok]
                old = (
                    prior[(prior.context == c) & (prior.endpoint == e)]
                    .set_index("parent_key")
                    .loc[ids[ii]]
                )
                q = read("both", e, stage)[0].loc[ii] if tag == "both" else old
                assert np.max(abs(q.Q.values - df.Q.values)) < 1.0e-8
                assert np.max(abs(old[example[e]].values - df.all_three.values)) < 1.0e-8
                y = f.iloc[ii][e].values.astype(int)
                eligible = min(y.sum(), len(y) - y.sum()) >= 10
                w, n = boot_groups(y, f.iloc[ii].split_group)
                summary = dict(
                    context=c,
                    endpoint=e,
                    subset=tag,
                    n=len(y),
                    positive=y.sum(),
                    groups=n,
                    valid=len(w) if eligible else 0,
                    programme=example[e],
                )
                vals = {}
                boot = {}
                for arm in ["Q", "all_three", "low_mid", "high"]:
                    p = df[arm].values
                    vals[arm] = roc_auc_score(y, p)
                    if eligible:
                        boot[arm] = bootstrap_scores(y, p, w)
                    if arm == "Q":
                        continue
                    lo, hi = interval(boot[arm] - boot["Q"]) if eligible else (np.nan, np.nan)
                    al, ah = (
                        interval(boot[arm] - boot["all_three"]) if eligible else (np.nan, np.nan)
                    )
                    rows.append(
                        dict(
                            **summary,
                            arm=arm,
                            ref_auroc=vals["Q"],
                            auroc=vals[arm],
                            gain=vals[arm] - vals["Q"],
                            gain_lo=lo,
                            gain_hi=hi,
                            vs_all=vals[arm] - vals["all_three"],
                            vs_all_lo=al,
                            vs_all_hi=ah,
                        )
                    )
                if e == "AhR":
                    scores = np.array([roc_auc_score(y, v) for v in rm.loc[ii].values.T])
                    matched.append(
                        pd.DataFrame(
                            dict(
                                **summary,
                                draw=np.arange(1, nsets + 1),
                                auroc=scores,
                                gain=scores - vals["Q"],
                                set_gain=vals["all_three"] - vals["Q"],
                            )
                        )
                    )
                    print(
                        c,
                        tag,
                        "reference sets >= AhR",
                        sum(scores >= vals["all_three"]),
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(W / "stats/marker_doses.tsv", sep="\t", index=False)
    pd.concat(matched, ignore_index=True).to_csv(
        W / "stats/ahr_variable.tsv", sep="\t", index=False
    )
    pd.DataFrame(audit).to_csv(W / "stats/ahr_variable_balance.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("-j", type=int, default=4)
    args = p.parse_args()
    if args.prepare:
        prepare()
    if args.predict:
        predict(args.j)
    summarize(args.stage)
