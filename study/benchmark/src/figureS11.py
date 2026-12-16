"""Dose coverage, descriptive summaries, panel identity and expansion of the gene space."""

from supstyle import *


def dose(p, q):
    p.panel(0.66, 3.1, "a")
    ax = p.axes(12.7, 10.61, 66.18, 45.15)
    x = np.array([0, 1, 2, 3.4, 4.4, 5.75])
    hzero(ax)
    rows = []
    for j, tag in enumerate(["V", "M"]):
        cols = ["Q+*" + prefix + tag for prefix in ["Low", "Mid", "High", "", "Eight", "Concat"]]
        z = q.loc[[(c, "Q") for c in cols]].reset_index()
        rows.append(z)
        xs = x + (j - 0.5) * 0.244
        assert z.mean_lo.min() > -0.021 and z.mean_hi.max() < 0.065
        ax.plot(xs[:3], z["mean"][:3], color=gcol[tag], lw=0.64)
        whisker(
            ax,
            xs,
            z["mean"],
            z.mean_lo,
            z.mean_hi,
            gcol[tag],
            orient="y",
            m=("o", "s")[j],
            ms=3.68 - 0.35 * j,
            cap=1.34,
        )
    ax.set(
        xlim=(-0.5, 6.23),
        xticks=x,
        xticklabels=["1", "10", "100", "3", "8", "3"],
        ylim=(-0.021, 0.065),
        yticks=np.arange(-0.02, 0.061, 0.02),
        ylabel="Mean change in AUROC",
    )
    ax.yaxis.set_major_formatter(decimals())
    tabular_groups(
        ax,
        None,
        [1.0, 3.9, 5.75],
        ["Single (µM)", "Averaged", "Joined"],
        base=-0.111,
        width=[2.77, 1.77, 0.88],
        gap=0.028,
        fontsize=5.93,
    )
    legend(
        ax,
        [pointkey(gcol["V"]), pointkey(gcol["M"], 3.24, "s")],
        ["Predicted", "Measured"],
        y=1.12,
        cw=1.88,
    )
    p.data("a", pd.concat(rows))


def summaries(p, q):
    p.panel(83.11, 3.1, "b")
    base = "Sim+*Magnitude"
    cats = [
        ("Dose", "Concentrations"),
        ("GeneShuffle", "Shuffled genes"),
        ("Magnitude", "Magnitude"),
        ("Sim1", "One correlation"),
        ("Sim", "Four correlations"),
        (base, "+ magnitude"),
        (base + "+*M", "+ 969 genes"),
        (base + "+*Whole", "+ 18,917 genes"),
    ]
    ax = p.axes(108.43, 10.61, 63.74, 45.15)
    y = ylist(ax, [r[1] for r in cats])
    u = q.loc[[("Q+*" + tag, "Q") for tag, _ in cats]].reset_index()
    u.insert(0, "label", [r[1] for r in cats])
    assert u.mean_lo.min() > -0.019 and u.mean_hi.max() < 0.09
    ax.barh(
        y,
        u["mean"],
        height=0.61,
        color=[light] * 2 + [aqua] * 3 + [ocean] * 2 + [pink],
        linewidth=0,
        alpha=0.88,
    )
    ax.errorbar(
        u["mean"],
        y,
        xerr=[u["mean"] - u.mean_lo, u.mean_hi - u["mean"]],
        fmt="none",
        color=K,
        elinewidth=0.56,
        capsize=1.51,
        capthick=0.48,
    )
    vzero(ax, lw=0.3)
    ax.set(xticks=np.arange(-0.02, 0.081, 0.02), xlim=(-0.02, 0.09), xlabel="Mean change in AUROC")
    ax.xaxis.set_major_formatter(decimals())
    p.data("b", u)
    p.data(
        "b_conditional",
        q.loc[
            [("Q+*" + base + "+*" + name, "Q+*" + base) for name in ["M", "Whole", "ConcatM"]]
        ].reset_index(),
    )


def panels(p, t):
    p.panel(0.66, 70.83, "c")
    d = t[t.genes.eq(969)]
    assert len(d) == 39 * 12 and d.gain.min() > -0.048 and d.gain.max() < 0.11
    ranks = []
    for j, c in enumerate(cells):
        ax = p.axes(12.7 + 81.68 * j, 81.94, 77.44, 44.01)
        g = d[d.cohort.eq(c)]
        pal = {"Disjoint": "#8BBAD5", "Abundance": "#F6B16F"}
        box = g[g.method.isin(pal)]
        sns.boxplot(
            data=box,
            x="endpoint",
            y="gain",
            hue="method",
            order=eps,
            hue_order=list(pal),
            legend=False,
            linewidth=0.41,
            saturation=0.93,
            palette=pal,
            ax=ax,
            gap=0.14,
            width=0.65,
            linecolor="#171717",
            boxprops=dict(alpha=0.84),
            flierprops=dict(
                marker="o",
                markeredgewidth=0.33,
                markeredgecolor=K,
                markersize=2.0,
                markerfacecolor=white,
            ),
        )
        hzero(ax)
        for k, e in enumerate(eps):
            z = g[(g.endpoint.eq(e)) & g.method.eq("Landmark")].gain.item()
            ax.plot(k, z, "D", color=pink, ms=3.97, mew=0.31, mec=white, zorder=8)
            for typ in pal:
                v = g[g.endpoint.eq(e) & g.method.eq(typ)].gain.to_numpy()
                assert len(v) == (18 if typ == "Disjoint" else 20)
                ranks.append(
                    dict(
                        cell=c,
                        endpoint=e,
                        method=typ,
                        landmark=z,
                        panels=len(v),
                        lower=int((v < z).sum()),
                        higher=int((v > z).sum()),
                    )
                )
        ax.set_xticks(range(6), [labels[e] for e in eps])
        ax.set(
            title=celldes[c],
            ylim=(-0.05, 0.11),
            yticks=[-0.04, 0, 0.04, 0.08],
            xlabel=None,
            ylabel="Change in AUROC" if not j else "",
        )
        if j:
            ax.set_yticklabels([])
        else:
            ax.yaxis.set_major_formatter(decimals())
            legend(
                ax,
                [Patch(fc=s, ec="black", lw=0.31, alpha=0.82) for s in pal.values()]
                + [pointkey(pink, 3.9, "D")],
                ["Disjoint panels (18)", "Abundance matched (20)", "Landmarks"],
                x=0.998,
                y=1.193,
                lh=1.48,
                cw=1.64,
            )
    p.data("c", d)
    p.data("c_summary", ranks)


def coverage(p, t):
    p.panel(0.66, 136.46, "d")
    sizes = [969, 1938, 2907, 5814, 8721, 17442, 18917]
    b = t[t.subset.eq("all") & t.reference.eq("Q")]
    ax = p.axes(12.7, 145.27, 70.46, 45.53)
    x = np.log2(np.array(sizes) / 969.0)
    x[-1] = 5.24
    for k, (typ, col) in enumerate(zip(["Fixed", "Scaled"], [ocean, sea])):
        d = b[b.method.isin([typ, "Disjoint"])].sort_values("genes")
        assert list(d.genes) == sizes and d.lo.min() >= 0 and d.hi.max() <= 0.075
        lo, v, hi = [d[z].to_numpy() for z in ["lo", "mean", "hi"]]
        ax.fill_between(x[:-1], lo[:-1], hi[:-1], color=col, alpha=0.16, lw=0)
        ax.plot(
            x[:-1],
            v[:-1],
            lw=0.84,
            color=col,
            marker=("o", "s")[k],
            ms=3.28 - k * 0.43,
            mec=col,
            mew=0.55,
            ls=("solid", "--")[k],
            mfc=white if k else col,
        )
        whisker(
            ax,
            x[-1] + (k - 0.5) * 0.22,
            v[-1],
            lo[-1],
            hi[-1],
            col,
            orient="y",
            m=("o", "s")[k],
            ms=3.41 - k * 0.37,
            cap=1.34,
        )
    vzero(ax, 4.69, lw=0.34)
    ax.set(
        xticks=x,
        xticklabels=["969", "1,938", "2,907", "5,814", "8,721", "17,442", "All"],
        xlim=(-0.2, 5.64),
        ylim=(0, 0.075),
        yticks=np.arange(0, 0.061, 0.02),
        ylabel="Mean change in AUROC",
        xlabel="Genes per panel",
    )
    ax.yaxis.set_major_formatter(decimals())
    legend(
        ax,
        [linekey(ocean, mark="o"), linekey(sea, ls="--", mark="s")],
        ["Fixed penalty", "Scaled penalty"],
        y=1.131,
        lh=1.64,
    )
    p.data("d", t)


def expansion(p, b):
    p.panel(88.2, 136.46, "e")
    pairs = [
        ("WideNN", "kNN", "1-NN"),
        ("WideRR", "Ridge", "Ridge"),
        ("Imputed", "M", "Imputed"),
        ("Whole", "M", "Measured"),
    ]
    data = []
    summ = []
    for i, (tag, ref, title) in enumerate(pairs):
        for c in cells:
            h = hs[c]
            for e in eps:
                a, v = "Q+" + h + tag, "Q+" + h + ref
                models = perf(c, e)
                u, z = models.loc[a], models.loc[v]
                assert u.n == z.n
                val = u.auc - z.auc
                assert -0.031 < val < 0.047
                data.append(
                    dict(
                        method=title,
                        cell=c,
                        endpoint=e,
                        arm=a,
                        reference=v,
                        n=int(u.n),
                        auc_wide=u.auc,
                        auc_landmark=z.auc,
                        change=val,
                    )
                )
        u = b.loc["Q+*" + tag, "Q+*" + ref]
        assert abs(u["mean"] - np.mean([v["change"] for v in data[-12:]])) < 1.0e-11
        summ.append(dict(method=title, arm="Q+*" + tag, reference="Q+*" + ref, **u.to_dict()))
    paired = b.loc["Q+*Whole", "Q+*Imputed"]
    direct = []
    for observed, imputed in zip(data[-12:], data[-24:-12]):
        assert all(
            observed[k] == imputed[k]
            for k in ["cell", "endpoint", "n", "reference", "auc_landmark"]
        )
        direct.append(
            dict(
                cell=observed["cell"],
                endpoint=observed["endpoint"],
                n=observed["n"],
                arm=observed["arm"],
                reference=imputed["arm"],
                auc=observed["auc_wide"],
                auc_imputed=imputed["auc_wide"],
                delta=observed["auc_wide"] - imputed["auc_wide"],
            )
        )
    assert abs(np.mean([u["delta"] for u in direct]) - paired["mean"]) < 1.0e-11
    ax = p.axes(101.0, 145.27, 70.83, 45.53)
    hzero(ax)
    d = pd.DataFrame(data)
    z = pd.DataFrame(summ)
    for h, c in enumerate(cells):
        for i, g in enumerate(z.method):
            v = d[d.cell.eq(c) & d.method.eq(g)].change.to_numpy()
            # Arrange observations symmetrically around the group, leaving the effect unchanged.
            xs = np.zeros(6)
            prev = []
            for u in np.argsort(v, kind="stable"):

                def free(j):
                    return all(
                        np.hypot((v[u] - v[k]) * 45.53 / 0.094, (j - xs[k]) * 70.83 / 4.12) > 1.05
                        for k in prev
                    )

                xs[u] = next(j for j in [0, 0.064, -0.064, 0.128, -0.128, 0.192, -0.192] if free(j))
                prev.append(u)
            ax.scatter(
                i + (2 * h - 1) * 0.239 + xs,
                v,
                color=cset[c],
                s=8.1,
                alpha=0.88,
                marker=("o", "s")[h],
                ec="none",
                zorder=4,
            )
    whisker(ax, np.arange(4), z["mean"], z.mean_lo, z.mean_hi, K, orient="y", m="D", cap=1.6)
    ax.set(
        xlim=(-0.56, 3.56),
        xticks=range(4),
        xticklabels=z.method,
        ylim=(-0.031, 0.063),
        yticks=[-0.02, 0, 0.02, 0.04, 0.06],
        ylabel="AUROC difference",
        xlabel="Expansion from 969 to 18,917 genes",
    )
    ax.yaxis.set_major_formatter(decimals())
    legend(
        ax,
        [pointkey(aqua, 3.28), pointkey(ocean, 3.08, "s"), pointkey(K, 3.38, "D")],
        ["HepaRG", "MCF-7", "Mean and 95% CI"],
        y=1.131,
    )
    ax.plot([2, 2, 3, 3], [0.047, 0.05, 0.05, 0.047], c=K, lw=0.32)
    ax.text(
        2.5,
        0.0523,
        f"{fmt(paired['mean'], 3, True)} ({fmt(paired.mean_lo, 3)}–{fmt(paired.mean_hi, 3)})",
        fontsize=5.72,
        ha="center",
        va="bottom",
    )
    summ.append(
        dict(
            method="Measured minus imputed",
            arm="Q+*Whole",
            reference="Q+*Imputed",
            **paired.to_dict(),
        )
    )
    p.data("e_paired", direct)
    p.data("e", d)
    p.data("e_summary", summ)


if __name__ == "__main__":
    p = page(11, 200.22)
    b = table(stage + "/pooled.tsv").query('subset=="all"').set_index(["arm", "reference"])
    dose(p, b)
    summaries(p, b)
    panels(p, table(stage + "/resolution_arms.tsv"))
    coverage(p, table(stage + "/resolution.tsv"))
    expansion(p, b)
    p.save()
