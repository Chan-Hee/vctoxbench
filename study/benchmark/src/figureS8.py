"""Controls for representation, readout and fusion."""

from supstyle import *


def upstream(p, q):
    p.panel(0.62, 3.07, "a")
    arms = [
        ("PR", "FFP", "Feature Morgan"),
        ("LDM", "MoL", "MoLFormer"),
        ("DIC", "*Gcn", "Graph pool"),
        ("CPA", "FP", "Morgan, 2,048 bits"),
        ("ExPO", "CB", "ChemBERTa"),
        ("LPM", "FP1", "Morgan, 1,024 bits"),
        ("CG", "*CGMol", "SMILES tokens"),
        ("LoRA", "*CGMol", "SMILES tokens"),
    ]
    rows = []
    for i, (m, ctrl, txt) in enumerate(arms):
        n = "Q+" + ctrl
        a = "Q+*" + m
        for role, ar, ref in [
            ("control", n, "Q"),
            ("response", a, "Q"),
            ("conditional", n + "+*" + m, n),
            ("difference", a, n),
        ]:
            rows.append(
                dict(
                    model=mods[m],
                    feature=txt,
                    comparison=role,
                    arm=ar,
                    reference=ref,
                    **q.loc[ar, ref].to_dict(),
                )
            )
    z = pd.DataFrame(rows)
    p.data("a", z)
    a = p.axes(56.25, 13.17, 56.44, 45.0)
    b = p.axes(119.96, 13.17, 51.59, 45.0)
    vtitle(p, 12.21, 9.87, "RNA model")
    vtitle(p, 38.6, 9.87, "Chemical features")
    y = ylist(a, [""] * len(arms))
    ylist(b, [""] * len(arms))
    for i, (m, ctrl, txt) in enumerate(arms):
        row = 13.17 + (i + 0.5) * 45 / len(arms)
        p.label(1.48, row, mods[m], 5.97, ha="left")
        p.label(28.43, row, txt, 5.97, ha="left")
    hues = [navy, gcol["V"]]
    for i, (ax, compare, name) in enumerate(
        [
            (a, ["control", "response"], "Addition to QSAR"),
            (b, ["conditional"], "Predicted RNA after chemical features"),
        ]
    ):
        vzero(ax)
        ax.set(title=name, xlabel="Mean change in AUROC")
        for k, tag in enumerate(compare):
            r = z[z.comparison == tag]
            col = hues[i + k]
            whisker(
                ax,
                r["mean"],
                y if i else y + 0.167 - 0.334 * k,
                r.mean_lo,
                r.mean_hi,
                col,
                m="s" if i + k == 0 else "o",
                lw=0.52,
                cap=1.09,
                ms=3.21 if k + i == 0 else 3.61,
            )
        limits = (
            float(z.loc[z.comparison.isin(compare), "mean_lo"].min()),
            float(z.loc[z.comparison.isin(compare), "mean_hi"].max()),
        )
        delta = 0.02 if not i else 0.01
        l, h = np.floor(limits[0] / delta) * delta, np.ceil(limits[1] / delta) * delta
        ax.set(
            xlim=(l - 0.15 * delta, h + 0.15 * delta), xticks=np.arange(l, h + 0.01 * delta, delta)
        )
        ax.xaxis.set_major_formatter(decimals())
    legend(
        a,
        [pointkey(navy, 3.1, "s"), pointkey(hues[1])],
        ["Chemical features", "Predicted RNA"],
        x=0.5,
        y=1.174,
        cw=1.83,
    )


def readout(p, q):
    p.panel(0.62, 73.13, "b")
    data = []
    for g, (tag, title) in enumerate(
        zip(["V", "V3", "M"], ["PRnet or LDM", "PRnet, LDM or DeepICER", "Measured RNA"])
    ):
        ax = p.axes(12.66 + 54.64 * g, 84.0, 49.52, 43.35)
        hzero(ax)
        for k, c in enumerate(cells):
            h = hs[c]
            for i, e in enumerate(eps):
                r = perf(c, e)
                v = r.loc["Q+" + h + tag]
                w = r.loc["Q+" + h + "Flex" + tag]
                data.append(
                    dict(
                        cell=c,
                        endpoint=e,
                        method=tag,
                        n=v.n,
                        positive=v.positive,
                        logistic=v.gain,
                        tuned=w.gain,
                        delta=w.gain - v.gain,
                    )
                )
                x = np.arange(2) + (k - 0.5) * 0.34 + (i - 2.5) * 0.044
                ax.plot(
                    x,
                    [v.gain, w.gain],
                    lw=0.51,
                    c=cset[c],
                    alpha=0.74,
                    marker=["o", "s"][k],
                    ms=2.73,
                    mew=0,
                )
        for j, pre in enumerate(["", "Flex"]):
            r = q.loc["Q+*" + pre + tag, "Q"]
            v = np.mean([d[["logistic", "tuned"][j]] for d in data if d["method"] == tag])
            assert abs(v - r["mean"]) < 1.0e-12
            whisker(
                ax,
                j,
                r["mean"],
                r.mean_lo,
                r.mean_hi,
                K,
                orient="y",
                m="D",
                ms=3.51,
                lw=0.73,
                cap=1.7,
                edge="white",
            )
        ax.set(
            xlim=(-0.42, 1.42),
            xticks=[0, 1],
            xticklabels=["Logistic", "Selected classifier"],
            title=title,
            ylim=(-0.085, 0.115),
            yticks=np.arange(-0.05, 0.11, 0.05),
            ylabel="Change in AUROC" if g == 0 else "",
        )
        if g:
            ax.set_yticklabels([])
        else:
            ax.yaxis.set_major_formatter(decimals())
        if g == 1:
            legend(
                ax,
                [pointkey(cset[c], 3.45, m, alpha=0.8) for c, m in zip(cells, ["o", "s"])]
                + [pointkey(K, 3.43, "D")],
                ["HepaRG", "MCF-7", "Mean and 95% CI"],
                y=1.195,
                cw=1.82,
            )
    p.data("b", data)
    p.data(
        "b_means",
        q.loc[
            [("Q+*" + prefix + tag, "Q") for prefix in ("", "Flex") for tag in ["V", "V3", "M"]]
        ].reset_index(),
    )


def matrix(p, q):
    p.panel(0.62, 137.9, "c")
    data = []
    title = [
        "Two predictors",
        "Two chemical inputs",
        "Three predictors",
        "Three chemical inputs",
        "DeepICER",
        "DeepICER graph pool",
        "Measured RNA",
    ]
    tag = ["V", "Ctrl", "V3", "Ctrl3", "DIC", "Gcn", "M"]
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.007, -0.06, 0.06)
    for i, base in enumerate(["SVM", "QS"]):
        arr = np.zeros((len(tag), 2))
        for j, typ in enumerate(["Mix", "Bal"]):
            name = "*" + ("Swap" if i else "") + typ
            for k, s in enumerate(tag):
                arm = name + s
                v = q.loc[arm, base]
                arr[k, j] = v["mean"]
                assert abs(v["mean"]) < 0.06
                data.append(
                    dict(
                        baseline=base,
                        method=typ,
                        kernel=title[k],
                        arm=arm,
                        reference=base,
                        **v.to_dict(),
                    )
                )
                if k in [0, 2, 4]:
                    ref = name + tag[k + 1]
                    data.append(
                        dict(
                            baseline="matched input",
                            method=typ,
                            kernel=title[k],
                            arm=arm,
                            reference=ref,
                            **q.loc[arm, ref].to_dict(),
                        )
                    )
        ax = p.axes(36.32 + 54.1 * i, 148.72, 51.06, 42.0)
        show_matrix(
            ax,
            arr,
            ["Cosine", "Trace scaled"],
            title if not i else [""] * len(title),
            norm,
            cm,
            lambda v: fmt(v, 3, True),
            top=True,
            ydivisions=[2, 4, 6],
            stroke=0.224,
            annot_size=6.15,
            yticksize=6.07,
            xticksize=6.13,
        )
        ax.set_title("Tanimoto SVM" if i == 0 else "QSAR ensemble", pad=4.16)
    ramp(
        p,
        147.82,
        151.7,
        2.63,
        36.0,
        cm,
        norm,
        [-0.06, -0.02, -0.005, 0, 0.005, 0.02, 0.06],
        title="Mean change in AUROC",
        orientation="vertical",
    )
    p.data("c", data)


if __name__ == "__main__":
    p = page(8, 193.32)
    q = table(stage + "/pooled.tsv").query('subset=="all"').set_index(["arm", "reference"])
    upstream(p, q)
    readout(p, q)
    matrix(p, q)
    p.save()
