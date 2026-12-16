"""Assay discrimination and selection frequencies in the outer test partitions."""

from supstyle import *

order = [
    (
        "Structure",
        [
            ("LR", "Logistic"),
            ("KNN", "k-NN"),
            ("SVM", "SVM"),
            ("RF", "Random forest"),
            ("DMP", "D-MPNN"),
            ("Q", "Selected QSAR"),
            ("QS", "QSAR ensemble"),
            ("QB", "Extended ensemble"),
        ],
    ),
    (
        "Frozen",
        [("*PR", "PRnet"), ("*LDM", "LDM"), ("*DIC", "DeepICER"), ("*V", "Selected prediction")],
    ),
    (
        "RNA training",
        [
            ("*kNN", "1-NN"),
            ("*Ridge", "Ridge"),
            ("*RPR", "PRnet + adapter"),
            ("*RLDM", "LDM + adapter"),
            ("*RDIC", "DeepICER + adapter"),
            ("*CPA", "chemCPA"),
            ("*ExPO", "ExPO"),
            ("*LPM", "LPM"),
            ("*sLPM", "Scaled LPM"),
            ("*CG", "CellGemma"),
            ("*DCE", "DeepCE"),
            ("*sL", "DeepCE + scLong"),
        ],
    ),
    (
        "Tuned",
        [
            ("*TunePR", "PRnet"),
            ("*TuneLDM", "LDM"),
            ("*TuneDIC", "DeepICER"),
            ("*LoRA", "CellGemma + LoRA"),
        ],
    ),
    ("Measured", [("*M", "969 genes"), ("*Whole", "18,917 genes")]),
    (
        "Fusion",
        [("Q+*V", "QSAR + predicted"), ("Q+*M", "QSAR + 969"), ("Q+*Whole", "QSAR + 18,917")],
    ),
]


def matrix(p):
    p.panel(0.6, 2.92, "a")
    dat = []
    yl = []
    hd = []
    gaps = []
    for k, (family, models) in enumerate(order):
        hd.append((len(yl), family))
        for tag, name in models:
            yl.append(name)
            for c in cells:
                for e in eps:
                    arm = tag.replace("*", hs[c])
                    dat.append(dict(panel=family, label=name, **ainfo(c, e, arm)))
        if k < len(order) - 1:
            gaps.append(len(yl))
    z = pd.DataFrame(dat)
    assert len(z) == len(yl) * 12 and not z.duplicated(["cohort", "endpoint", "arm"]).any()
    assert 0.25 < z.auc.min() and z.auc.max() < 0.95, (z.auc.min(), z.auc.max())
    p.data("a", z)
    cm = mpl.colormaps["RdBu"]
    norm = mc.TwoSlopeNorm(0.50, 0.25, 0.95)
    top = 14.53
    ht = 123.55
    for i, (y, family) in enumerate(hd):
        p.label(1.47, top + (y + 0.5) * ht / len(yl), family, 6.13, ha="left")
    for j, c in enumerate(cells):
        a = p.axes(35.5 + j * 69.72, top, 67.07, ht)
        arr = z[z.cohort == c].auc.to_numpy().reshape(len(yl), 6)
        show_matrix(
            a,
            arr,
            [labels[e] for e in eps],
            yl if j == 0 else [""] * len(yl),
            norm,
            cm,
            lambda x: fmt(x, 2),
            yticksize=5.78,
            xticksize=6.07,
            annot_size=5.68,
            ydivisions=gaps,
            top=True,
            pad=2.81,
            stroke=0.174,
        )
        a.set_title(celldes[c], pad=4.66)
    p.label(75.55, 143.4, "AUROC", 6.06, ha="right")
    ramp(p, 78.4, 142.3, 52.54, 2.19, cm, norm, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def choice(p):
    sel = table(stage + "/selection.tsv")
    sel = sel[sel.cohort.isin(cells) & sel.excluded.eq(0) & sel.rule.isin(["Q", "HV", "FV"])].copy()
    assert len(sel) == 120 and not sel.duplicated(["cohort", "endpoint", "outer", "rule"]).any()
    colors = {
        "LR": "#5194ED",
        "RF": "#FDB462",
        "SVM": "#7FC97F",
        "DMP": "#BEAED4",
        "KNN": "#F18586",
        "PR": "#5BBDB4",
        "LDM": "#606EAA",
    }
    names = {
        "LR": "Logistic",
        "RF": "Random forest",
        "SVM": "SVM",
        "DMP": "D-MPNN",
        "KNN": "k-NN",
        "PR": "PRnet",
        "LDM": "LDM",
    }

    def reduce_choice(row):
        return (
            next(k for k in colors if row.choice.startswith(k))
            if row.rule == "Q"
            else row.choice[1:]
        )

    sel["selected"] = sel.apply(reduce_choice, axis=1)
    p.data("b", sel[sel.rule.eq("Q")])
    p.data("c", sel[sel.rule.ne("Q")])
    p.panel(0.6, 154.48, "b")
    p.panel(88.27, 154.48, "c")
    for k, models in enumerate([["LR", "RF", "SVM", "DMP", "KNN"], ["PR", "LDM"]]):
        x = 10.9 + 86.75 * k
        use = [m for m in models if m in sel.selected.values]
        for i, c in enumerate(cells):
            a = p.axes(x + 38.8 * i, 166.12, 35.16, 36.35)
            y = ylist(a, [labels[e] if i == 0 else "" for e in eps], size=6.05)
            d = sel[sel.cohort.eq(c) & sel.rule.eq(hs[c] + "V" if k else "Q")]
            start = np.zeros(len(eps))
            for m in use:
                v = d.loc[d.selected == m, "endpoint"].value_counts().reindex(eps, fill_value=0)
                a.barh(
                    y, v, height=0.64, left=start, fc=colors[m], edgecolor="white", linewidth=0.29
                )
                start += v.to_numpy()
            assert np.all(start == 5)
            a.set(xlim=(0, 5), xticks=range(6), title=cellname[c])
        p.label(
            x + 36.97,
            208.96,
            "Outer folds selecting a " + ("response model" if k else "QSAR model"),
        )
        legend(
            a,
            [Patch(fc=colors[m]) for m in use],
            [names[m] for m in use],
            x=-0.08,
            y=1.245,
            lh=1.25,
            cw=1.22,
            z=5.71,
        )


if __name__ == "__main__":
    p = page(6, 211.62)
    matrix(p)
    choice(p)
    p.save()
