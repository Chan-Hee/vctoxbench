"""Cross-study exposure readouts. Restrict test eligibility before running any model.
No GSE296254 response, structure, score or assay outcome is used to fit or select a rule.
"""

from combine import *
from qclassical import RandomForestClassifier, cfgq, kernel
from estimate import run_est, read, ST
from pack_profiles import reduce_rows
from assemble import COLS
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from prep_panel import identity, scaffold, rdBase

D = root / "external"
out = W / "validation/transfer"
out.mkdir(exist_ok=True, parents=True)


def chem(smiles):
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    mol = [Chem.MolFromSmiles(k) for k in smiles]
    a = np.stack([g.GetFingerprintAsNumPy(k) for k in mol]).astype("f4")
    b = np.array([[getattr(Descriptors, k)(m) for k in COLS] for m in mol])
    assert np.isfinite(b).all()
    return a, b


def data():
    q = pd.read_table(W / "raw/external_HepaRG.tsv")
    flags = pd.read_table(D / "flags.tsv").set_index("parent_key")
    with np.load(D / "M.npz") as z:
        keys = z["ids"]
        observed = z["delta"]
        genes = z["genes"]
    inv = pd.Index(keys)
    assert inv.is_unique and len(genes) == 835
    both = np.flatnonzero(cohort_mask("HepaRG") | cohort_mask("MCF7"))
    use = flags.index[flags.unique_scaffold.eq(True)].intersection(index)
    ext = (
        f.set_index("parent_key")
        .loc[use, ["scaffold_key", "smiles", "split_group", "screening"]]
        .copy()
    )
    ext = ext.loc[~ext.split_group.isin(f.split_group.iloc[both])].copy()
    ext["external_scaffold"] = flags.scaffold_key.loc[ext.index]
    ext["external_smiles"] = (
        q.drop_duplicates("parent_key").set_index("parent_key").loc[ext.index, "smiles"]
    )
    ext["exact"] = ext.smiles.eq(ext.external_smiles)
    assert len(ext) == 93 and not ext.index.isin(index[both]).any()
    assert not ext.external_scaffold.isin(f.scaffold_key.iloc[both]).any()
    # The external structure of a parent can differ from the master representative. Cluster conservatively using both.
    with rdBase.BlockLogs():
        for k, m in ext.iterrows():
            j, s = identity(m.external_smiles)
            assert k == j and scaffold(s, k) == m.external_scaffold
    nested = ext.groupby("external_scaffold").split_group.transform("min")
    clusters = ext.split_group.copy()
    for _ in range(len(ext)):
        z = clusters.copy()
        for v in [ext.external_scaffold, ext.split_group]:
            clusters = clusters.groupby(v).transform("min")
        if (clusters == z).all():
            break
    assert (
        max(clusters.groupby(ext.external_scaffold).nunique()) == 1
        and max(clusters.groupby(ext.split_group).nunique()) == 1
    )
    ext["cluster"] = clusters
    ext["pos"] = pos(ext.index)
    assert np.array_equal(ids[ext.pos], ext.index)
    erows = inv.get_indexer(ext.index)
    assert erows.min() >= 0
    training = {}
    test = {}
    with np.load(C / "HepaRG.npz") as z:
        h = pd.Index(z["genes"]).get_indexer(genes)
        assert min(h) >= 0 and len(set(h)) == 835
        training["HM"] = put(pos(z["ids"]), ranked_delta(z["delta"][:, :, h]).mean(1))
    test["HM"] = ranked_delta(observed[erows]).mean(1)
    for m in fixed:
        ii, x = gen("matched", "HepaRG", m)
        training["H" + m] = put(ii, ranked_delta(x[:, :, h]).mean(1))
        with np.load(D / (m + ".npz")) as z:
            assert np.array_equal(z["ids"], q.parent_key.values)
            g = pd.Index(z["genes"]).get_indexer(genes)
            assert g.min() >= 0
            check, raw = reduce_rows(q, z["delta"][:, g], [4, 6, 8])
            assert np.array_equal(check, keys)
            test["H" + m] = ranked_delta(raw[erows]).mean(1)
    fps, des = chem(ext.external_smiles)
    for k, x in zip([fp, desc], [fps, des]):
        ok = ext.exact.to_numpy()
        assert np.allclose(k[ext.pos.values[ok]], x[ok], atol=1.0e-7, rtol=1.0e-7)
    ext.to_csv(out / "eligibility.tsv", sep="\t")
    return ext, training, test, fps, des


def raw_q(s, code, ps, d):
    tr = s.tr
    if code.startswith("RF"):
        y = []
        x = np.vstack([fp[s.test], ps]).astype("f4")
        for seed in seeds:
            z = RandomForestClassifier(
                n_estimators=cfgq["rf_trees"],
                min_samples_leaf=int(code[2:]),
                n_jobs=1,
                random_state=seed,
            )
            z.fit(fp[tr].astype("f4"), s.y[tr])
            y.append(z.predict_proba(x)[:, 1])
        return np.mean(y, axis=0)
    if code.startswith("LR"):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=float(code[2:]), max_iter=3000))
        return clf.fit(desc[tr], s.y[tr]).predict_proba(np.vstack([desc[s.test], d]))[:, 1]
    raise AssertionError(code)


def assay(job):
    e, i = job
    s = Split("HepaRG", e, i)
    a = Stacker(s, ["chemical"])
    a.select("Q", qnames + ["DMP"])
    typ = a.choices["Q"]["selected"][0]
    raw = raw_q(s, typ, efp, ede)
    delta = max(abs(raw[: len(s.test)] - a.pred["Q"][a.training_n :]))
    assert delta < 1.0e-12, (s.key, typ, delta)
    extra = {"Q": raw[len(s.test) :]}
    for model, x in trmat.items():
        pred = np.full(N, np.nan)
        util = np.zeros(5)
        memo = {}
        for ex in exclusions:
            j, k = s.parts(ex)
            zx = x[k] if ex else np.vstack([x[k], evmat[model]])
            sc = logit(x[j], s.y[j], zx)
            if not ex:
                extra[model] = sc[len(k) :]
                sc = sc[: len(k)]
            memo[key(ex)] = (k, sc)
            if len(ex) < 2:
                pred[k] = sc
        for ex in exclusions[:5]:
            au = []
            for b, k in s.blocks.items():
                if b in ex:
                    continue
                ii, w = memo[key(ex + (b,))]
                au.append(roc_auc_score(s.y[k], w[local_index(ii, k)]))
            util[sum(ex)] = np.mean(au)
        a.pred[model] = pred[a.order]
        a.auc[model] = util
    a.select("HV", ["HPR", "HLDM"])
    v = a.choices["HV"]["selected"][0]
    extra["HV"] = extra[v]
    xr = {}
    d0 = read("HepaRG", e, "core")[0]
    err = 0.0
    for model in [
        "Q",
        "HV",
        "HDIC",
        "HPR",
        "HLDM",
        "HM",
        "Q+HV",
        "Q+HDIC",
        "Q+HPR",
        "Q+HLDM",
        "Q+HM",
    ]:
        cols = model.split("+")
        y = np.stack([a.pred[k] for k in cols], axis=1)
        g = np.stack([extra[k] for k in cols], axis=1)
        k = a.training_n
        pred = logit(y[:k], s.y[s.tr], np.vstack([y[k:], g]))
        if model == "Q":
            err = max(abs(d0.loc[s.test, model] - pred[: len(s.test)]))
            assert err < 1.0e-12, err
        xr[model] = pred[len(s.test) :]
    return (
        e,
        i,
        pd.DataFrame(xr, index=external.index),
        dict(
            endpoint=e,
            source_fold=i,
            n_train=len(s.tr),
            chemical=typ,
            predicted=v,
            raw_q_error=delta,
            calibrated_q_error=err,
        ),
    )


def main():
    global external, trmat, evmat, efp, ede
    external, trmat, evmat, efp, ede = data()
    eligible = []
    support = []
    for e in eps:
        y = f[e].iloc[external.pos]
        n = y.count()
        k = int(y.sum())
        go = min(n - k, k) >= 10
        support.append(dict(endpoint=e, n=int(n), positive=k, negative=int(n - k), eligible=go))
        if go:
            eligible.append(e)
    pd.DataFrame(support).to_csv(ST / "transfer_support.tsv", sep="\t", index=False)
    assert eligible == ["ARE", "MMP"]
    print(support, flush=True)
    # Before optimization, hold every external outcome absent in the scoring process.
    labels = f.loc[external.pos, eligible].copy()
    f.loc[external.pos, eps] = np.nan
    sheets = []
    scores = []
    traces = []
    with mp.get_context("fork").Pool(5) as pool:
        for e, i, r, k in pool.imap_unordered(
            assay, [(e, i) for e in eligible for i in range(1, 6)]
        ):
            assert np.isfinite(r.to_numpy()).all()
            scores.append((e, i, r))
            traces.append(k)
            print(k, flush=True)
    pd.DataFrame(traces).sort_values(["endpoint", "source_fold"]).to_csv(
        out / "folds.tsv", sep="\t", index=False
    )
    for e in eligible:
        frames = [s for _, _, s in sorted([x for x in scores if x[0] == e], key=lambda x: x[1])]
        assert len(frames) == 5
        tab = sum(frames) / 5
        cols = list(tab)
        tab["y"] = labels[e].to_numpy()
        tab["split_group"] = external.cluster
        # Single assessment sample. The five discovery fits are averaged and never counted as replicates.
        tab["outer_fold"] = 1
        tab = tab.dropna(subset=["y"]).copy()
        tab["y"] = tab.y.astype(int)
        assert len(tab) == 59
        tab.to_csv(out / f"{e}.tsv", sep="\t")
        for name, z in [
            ("new_scaffold", tab),
            ("exact_smiles", tab.loc[external.exact.loc[tab.index]]),
        ]:
            t = run_est(z, cols, out / (e + "_" + name + ".npz"), subgroup=name)
            t.insert(0, "endpoint", e)
            sheets.append(t)
    report = pd.concat(sheets, ignore_index=True)
    report.to_csv(ST / "transfer.tsv", sep="\t", index=False)
    print(
        report.loc[
            report.arm.isin(["Q", "Q+HV", "Q+HDIC", "Q+HM"]),
            ["group", "endpoint", "arm", "n", "positive", "auc", "gain", "gain_lo", "gain_hi"],
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
