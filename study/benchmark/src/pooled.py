"""Shared-group bootstrap of equally weighted comparisons.
This is an exploratory summary of the finite set of 12 assays/settings, conditional on the fitted pipelines.
Bootstrap a scaffold once in each draw, applying the same weight to all settings and tasks.
"""

from estimate import *
import itertools

tagset = {"Q", "QS", "QB", "SVM"}


def comparisons(stage):
    raw = [
        ("Q+*V", "Q"),
        ("Q+*M", "Q"),
        ("Q+*M", "Q+*V"),
        ("*V", "Q"),
        ("*M", "Q"),
        ("Q+*Whole", "Q"),
        ("Q+*Whole", "Q+*M"),
        ("Q+*ScaleWhole", "Q"),
        ("Q+*ScaleWhole", "Q+*Whole"),
        ("Q+*ScaleWhole", "Q+*M"),
        ("Q+*M+*V", "Q+*M"),
        ("Q+*Magnitude", "Q"),
        ("Q+*Magnitude+*M", "Q+*Magnitude"),
        ("Q+*Sim+*Magnitude+*M", "Q+*Sim+*Magnitude"),
        ("Q+*HighM", "Q"),
        ("Q+*LowM", "Q"),
        ("Q+*MidM", "Q"),
        ("Q+*Log", "Q"),
        ("Q+*ConcatM", "Q"),
        ("Q+*V3", "Q"),
        ("Q+*Seven", "Q"),
        ("Q+*DIC", "Q"),
        ("Q+*LDM", "Q"),
        ("Q+*PR", "Q"),
        ("Q+*V128", "Q"),
        ("Q+*Vc64", "Q"),
        ("Q+*RawV", "Q"),
        ("Q+*RawConcatV", "Q"),
        ("Q+*FlexV", "Q"),
        ("Q+*FlexM", "Q"),
        ("Q+*FlexV3", "Q"),
        ("Q+*GridV", "Q"),
        ("Q+*EightV", "Q"),
        ("Q+*EightM", "Q"),
        ("Q+*RNAV", "Q+*V"),
        ("Q+*LabelV", "Q+*V"),
        ("Q+*JointV", "Q+*V"),
        ("Q+*RV", "Q+*V"),
        ("Q+*RV", "Q"),
        ("Q+*RNAV", "Q"),
        ("Q+*JointV", "Q"),
        ("Q+*LabelV", "Q"),
        ("Q+*TuneV", "Q"),
        ("Q+*TuneV", "Q+*V"),
        ("Q+*CG", "Q"),
        ("Q+*LoRA", "Q"),
        ("Q+*LoRA", "Q+*CG"),
        ("Q+*CGMol", "Q"),
        ("Q+*CGMol+*CG", "Q+*CGMol"),
        ("Q+*Gcn", "Q"),
        ("Q+*ICLatent", "Q"),
        ("Q+*Gcn+*DIC", "Q+*Gcn"),
        ("Q+*Ridge", "Q"),
        ("Q+*kNN", "Q"),
        ("Q+*DirectFP", "Q"),
        ("Q+*Seven", "Q+*Ridge"),
        ("*MixV", "SVM"),
        ("*MixV3", "SVM"),
        ("*MixM", "SVM"),
        ("*HalfV", "SVM"),
        ("*HalfM", "SVM"),
        ("QS", "Q"),
        ("QB", "Q"),
    ]
    for readout in [
        "Dose",
        "Sim",
        "Sim1",
        "Sim+*Magnitude",
        "GeneShuffle",
        "LowV",
        "MidV",
        "HighV",
        "ConcatV",
    ]:
        raw.append(("Q+*" + readout, "Q"))
    for readout in ["M", "ConcatM", "Whole"]:
        s = "Q+*Sim+*Magnitude"
        raw.append((s + "+*" + readout, s))
        raw.append((s + "+*" + readout, "Q"))
    for k in ["PR", "LDM", "DIC"]:
        for h in ["R", "RNA", "Joint", "Label", "Tune"]:
            raw.extend([("Q+*" + h + k, "Q"), ("Q+*" + h + k, "Q+*" + k)])
        for ref in ["Q", "QS"]:
            v = ref + "+*"
            raw.extend([(v + "DirectFP", ref), (v + "Head" + k, ref), (v + "Head" + k, v + k)])
            for ty in ["Joint", "Label"]:
                score = v + ty + k + "head"
                raw.extend(
                    [
                        (score, ref),
                        (score, v + "Head" + k),
                        (score, v + k),
                        (score, v + ty + k),
                        (score, v + "DirectFP"),
                    ]
                )
        raw.extend([("Q+*R" + k, "Q+*R" + k + "Perm"), ("Q+*Tune" + k, "Q+*R" + k)])
    raw.extend([("Q+*sL", "Q+*DCE"), ("QS+*sL", "QS"), ("QS+*DCE", "QS")])
    raw.extend(
        [("Q+*sLPM", "Q+*LPM"), ("QS+*sLPM", "QS"), ("QS+*LPM", "QS"), ("Q+FP1+*sLPM", "Q+FP1")]
    )
    for k in ["CPA", "LPM", "sLPM", "ExPO", "sL", "DCE"]:
        raw.append(("Q+*" + k, "Q"))
    for ref in ["QB", "QS"]:
        for v in [
            "V",
            "V3",
            "M",
            "Whole",
            "Seven",
            "RV",
            "TuneV",
            "LoRA",
            "CG",
            "DIC",
            "PR",
            "LDM",
            "Gcn",
            "ICLatent",
        ]:
            raw.append((ref + "+*" + v, ref))
    from readout import trained

    for ref in ["Q", "QS", "QB"]:
        v = ref + "+*"
        for t in ["AllRNA", "AllDev"]:
            raw.append((v + t, ref))
        raw.extend([(v + "AllDev", v + "AllRNA"), (v + "AllRNA", v + "Seven")])
    for ref in ["Q", "QS", "QB"]:
        v = ref + "+*"
        for m, d in [("WideNN", "kNN"), ("WideRR", "Ridge"), ("Imputed", "M"), ("Size18_01", "M")]:
            raw.extend([(v + m, ref), (v + m, v + d), (v + "Whole", v + m)])
        for m in ["Whole", "Imputed", "Size18_01"]:
            raw.append((v + "M+*" + m, v + "M"))
    raw.append(("Q+*Prior", "Q"))
    for m in ["V", "M", "Whole", "Gcn", "DIC", "AllRNA"]:
        raw.append(("QS", "Q+*" + m))
    for ref in ["Q", "QS", "QB"]:
        v = ref + "+*"
        raw.extend(
            [
                (v + "M", v + "V"),
                (v + "M", v + "AllRNA"),
                (v + "Whole", v + "AllRNA"),
                (v + "Whole", v + "M"),
            ]
        )
    for name in trained:
        raw.extend([("Q+*Offset" + name, "Q"), ("Q+*Offset" + name, "Q+*" + name)])
    for chem in ["KNN", "SVM", "DMP", "RF", "LR"]:
        raw.append((chem + "+*V", chem))
    for col in ["M", "V", "PR", "LDM", "DIC"]:
        raw.extend([("Q+*Center" + col, "Q"), ("Q+*Center" + col, "Q+*" + col)])
    for typ in ["Mix", "Bal"]:
        for prepend, base in [("*", "SVM"), ("*Swap", "QS")]:
            name = prepend + typ
            for t in ["Ctrl", "Ctrl3", "Gcn", "DIC", "M", "V", "V3"]:
                raw.append((name + t, base))
            for t, c in [("V", "Ctrl"), ("V3", "Ctrl3"), ("DIC", "Gcn")]:
                raw.append((name + t, name + c))
    for m, c in [
        ("PR", "FFP"),
        ("LDM", "MoL"),
        ("DIC", "*Gcn"),
        ("CPA", "FP"),
        ("LPM", "FP1"),
        ("ExPO", "CB"),
        ("CG", "*CGMol"),
        ("LoRA", "*CGMol"),
    ]:
        raw.extend([("Q+" + c, "Q"), ("Q+*" + m, "Q+" + c), ("Q+" + c + "+*" + m, "Q+" + c)])
    return list(dict.fromkeys(raw))


def main(stage="panels", n=2000):
    cases = [(c, e) for c in cells for e in eps]
    common, tabs = None, []
    for c, e in cases:
        h = "H" if c == "HepaRG" else "F"
        tab, arms = read(c, e, stage)
        poss = {raw for pair in comparisons(stage) for raw in pair if raw.replace("*", h) in arms}
        common = poss if common is None else common & poss
        tabs.append(tab)
    con = [(a, b) for a, b in comparisons(stage) if a in common and b in common]
    if stage == "all":
        assert len(con) == len(comparisons(stage)), [p for p in comparisons(stage) if p not in con]
    universe = np.unique(np.concatenate([z.index for z in tabs]))
    assert len(universe) == 1839
    gr = f.loc[universe, "split_group"]
    labels = pd.Index(np.sort(gr.unique()))
    rng = np.random.default_rng(20261218)
    w = np.empty((n + 1, len(labels)), dtype=np.int16)
    w[0] = 1
    for j in range(1, n + 1):
        w[j] = np.bincount(rng.integers(len(labels), size=len(labels)), minlength=len(labels))
    bulk = {p: [] for p in con}
    for (c, e), tab in zip(cases, tabs):
        h = "H" if c == "HepaRG" else "F"
        g = labels.get_indexer(tab.split_group)
        assert min(g) >= 0
        ww = w[:, g]
        zz = tab.y.to_numpy(int)
        assert np.all(ww[:, zz == 1].sum(1)) and np.all(ww[:, zz == 0].sum(1))
        boot = {
            arm: bootstrap_scores(zz, tab[arm.replace("*", h)].values, ww) for arm in sorted(common)
        }
        for a, b in con:
            q = boot[a] - boot[b]
            bulk[(a, b)].append(q)
            assert (
                abs(
                    q[0]
                    - (
                        roc_auc_score(zz, tab[a.replace("*", h)])
                        - roc_auc_score(zz, tab[b.replace("*", h)])
                    )
                )
                < 1.0e-13
            )
        print(c, e, len(boot), flush=True)
    out = []
    for key, arrays in bulk.items():
        a, b = key
        data = np.stack(arrays)
        for subset, mat in [("all", data), ("HepaRG", data[:6]), ("MCF7", data[6:])]:
            vals = mat[:, 0]
            row = dict(
                subset=subset,
                arm=a,
                reference=b,
                tasks=len(mat),
                higher=int((vals > 0).sum()),
                min=vals.min(),
                max=vals.max(),
                union_groups=len(labels),
                union_n=len(universe),
                draws=n,
            )
            for estimator, func in [("mean", np.mean), ("median", np.median)]:
                summary = func(mat, axis=0)
                row[estimator] = summary[0]
                row[estimator + "_lo"], row[estimator + "_hi"] = np.quantile(
                    summary[1:], [0.025, 0.975]
                )
            out.append(row)
    z = pd.DataFrame(out)
    z.to_csv(ST / stage / "pooled.tsv", sep="\t", index=False)
    print(
        z.query("subset=='all'")
        .head(6)[
            ["arm", "reference", "mean", "mean_lo", "mean_hi", "median", "median_lo", "median_hi"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
