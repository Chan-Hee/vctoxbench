"""Model stability after changing group assignment, labels and representation of chemical structure."""

from supstyle import *


def block(x):
    return "repeats" if x in ["r1", "r2", "r3", "fp"] else stage


def estimates(prefix, c, e, extra):
    co = prefix + c
    r = table(block(prefix) + "/perf/" + co + "_" + e + ".tsv").set_index("arm")
    return dict(arm="Q+" + hs[c] + extra, **r.loc["Q+" + hs[c] + extra].to_dict())


def resplit(p):
    p.panel(0.63, 2.94, "a")
    rows = []
    for k, tag in enumerate(["V", "M"]):
        ax = p.axes(26.37 + 74.89 * k, 13.2, 70.32, 57.4)
        val = []
        for c in cells:
            for e in eps:
                v = []
                for pre in ["", "r1", "r2", "r3", "fp"]:
                    item = estimates(pre, c, e, tag)
                    rows.append(dict(scheme=pre or "original", **item))
                    v.append(item["gain"])
                val.append(v)
        z = np.asarray(val)
        y = ylist(ax, [labels[e] if k == 0 else "" for c in cells for e in eps])
        vzero(ax)
        ax.axhline(5.5, lw=0.31, c="0.8")
        ax.hlines(y, z[:, 1:4].min(1), z[:, 1:4].max(1), color=blue, lw=0.56)
        for j in range(3):
            ax.scatter(z[:, 1 + j], y, c=blue, s=7.7, alpha=0.74, edgecolors="none", zorder=2)
        ax.plot(z[:, 4], y - 0.259, "^", mfc=persimmon, mec="none", mew=0, ms=3.26)
        ax.plot(z[:, 0], y + 0.256, "D", mfc="white", mec=K, mew=0.46, ms=2.67)
        lim = (-0.055, 0.066) if not k else (-0.055, 0.095)
        assert z.min() > lim[0] and z.max() < lim[1], z.ravel()
        ax.set(
            title="Predicted RNA" if k == 0 else "Measured RNA",
            xlim=lim,
            xticks=np.arange(-0.04, 0.061 if not k else 0.081, 0.02),
            xlabel="Change in AUROC over QSAR",
        )
        ax.xaxis.set_major_formatter(decimals())
        if not k:
            legend(
                ax,
                [
                    pointkey(white, 2.98, "D", K, 0.46),
                    linekey(blue, mark="o", ms=2.75),
                    pointkey(persimmon, 3.52, "^"),
                ],
                ["Original", "Three reassignments", "Fingerprint grouping"],
                x=1.05,
                y=1.148,
                cw=1.68,
            )
            for j, c in enumerate(cells):
                p.label(1.57, 27.55 + j * 28.7, cellname[c], 6.25, ha="left")
    p.data("a", rows)


def rule(p):
    p.panel(0.63, 84.17, "b")
    rows = []
    cmap = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.014, -0.15, 0.15)
    cases = [
        ("", "Original"),
        ("omit", "Omit largest group"),
        ("clean", "One SMILES"),
        ("rep", "Replicates required"),
        ("ncats", "Concordant labels"),
        ("low", "Two doses"),
    ]
    for j, tag in enumerate(["V", "M"]):
        values = []
        yn = []
        for c in cells:
            for prefix, desc in cases:
                if c == "HepaRG" and prefix == "low":
                    continue
                yn.append(desc)
                r = []
                for e in eps:
                    if prefix == "ncats" and e in eps[:2]:
                        r.append(np.nan)
                        continue
                    z = estimates(prefix, c, e, tag)
                    r.append(z["gain"])
                    rows.append(dict(scheme=desc, **z))
                values.append(r)
        assert np.nanmax(abs(np.array(values))) < 0.15
        a = p.axes(34.52 + 70.26 * j, 94.89, 68.25, 51.37)
        show_matrix(
            a,
            values,
            [labels[e] for e in eps],
            yn if j == 0 else [""] * len(yn),
            norm,
            cmap,
            lambda v: fmt(v, 3, True),
            yticksize=5.84,
            xticksize=5.94,
            annot_size=5.72,
            ydivisions=[5],
            top=True,
            pad=2.63,
            stroke=0.2,
        )
        a.set_title(["Predicted RNA", "Measured RNA"][j], pad=4.14)
    for y, c in zip([106.59, 132.25], cells):
        p.label(1.57, y, cellname[c], 6.25, ha="left")
    ramp(p, 82.0, 150.5, 58.0, 2.29, cmap, norm, [-0.15, -0.05, -0.015, 0, 0.015, 0.05, 0.15])
    p.label(79.44, 151.57, "Change in AUROC over QSAR", 6.09, ha="right")
    p.data("b", rows)


def mixtures(p):
    p.panel(0.62, 162.2, "c")
    p.panel(114.39, 162.2, "d")
    rows = []
    schemes = ["", "r1", "r2", "r3", "fp", "omit"]
    contrast_data = {
        d: table(d + "/differences.tsv")
        .drop_duplicates(["cohort", "endpoint", "arm", "reference"])
        .set_index(["cohort", "endpoint", "arm", "reference"])
        .sort_index()
        for d in [stage, "repeats"]
    }
    for method in ["Mix", "Bal"]:
        for pre in schemes:
            for c in cells:
                co = pre + c
                key = hs[c] + "Swap" + method
                aa, bb = key + "DIC", key + "Gcn"
                for e in eps:
                    r = contrast_data[block(pre)].loc[(co, e, aa, bb)]
                    m = table(block(pre) + "/perf/" + co + "_" + e + ".tsv").set_index("arm")
                    q = m.at["QS", "auc"]
                    arm = m.at[aa, "auc"] - q
                    ref = m.at[bb, "auc"] - q
                    assert abs(arm - ref - r.auc) < 1.0e-13 and max(abs(arm), abs(ref)) < 0.046
                    rows.append(
                        dict(
                            cohort=co,
                            endpoint=e,
                            arm=aa,
                            reference=bb,
                            scheme=pre or "original",
                            method=method,
                            setting=c,
                            ensemble=q,
                            graph_gain=ref,
                            response_gain=arm,
                            **r.to_dict(),
                        )
                    )
    z = pd.DataFrame(rows)
    p.data("c", z)
    for k, (method, title) in enumerate([("Mix", "Cosine"), ("Bal", "Trace scaled")]):
        ax = p.axes(13.43 + 51.43 * k, 173.1, 45.55, 45.55)
        lim = (-0.047, 0.041)
        tks = np.arange(-0.04, 0.041, 0.02)
        hzero(ax, lw=0.27)
        vzero(ax, lw=0.27)
        ax.plot(lim, lim, c=K, lw=0.39)
        t = z[z.method == method]
        alt = t[t.scheme != "original"]
        ax.scatter(
            alt.graph_gain,
            alt.response_gain,
            color="#888888",
            s=8.52,
            alpha=0.47,
            edgecolors="none",
            zorder=2,
        )
        for c in cells:
            d = t[(t.scheme == "original") & t.setting.eq(c)]
            ax.scatter(
                d.graph_gain,
                d.response_gain,
                color=cset[c],
                s=12.18,
                alpha=0.98,
                edgecolors="white",
                lw=0.26,
                zorder=4,
            )
        ax.set(
            xlim=lim,
            ylim=lim,
            xticks=tks,
            yticks=tks,
            title=title,
            xlabel="Change with graph features",
            ylabel="Change with predicted RNA" if k == 0 else "",
        )
        if k:
            ax.set_yticklabels([])
        else:
            legend(
                ax,
                [pointkey(cset[c]) for c in cells] + [pointkey(gray, alpha=0.58)],
                ["HepaRG", "MCF-7", "Alternative splits and exclusions"],
                x=0.972,
                y=1.185,
                cw=1.14,
                z=5.86,
            )
    ax = p.axes(134.7, 173.1, 37.37, 45.55)
    y = ylist(
        ax, ["Original", "Split 1", "Split 2", "Split 3", "Fingerprint", "Omit largest"], size=5.83
    )
    g = z.groupby(["scheme", "method"]).auc.agg(["mean", "min", "max", "size"]).reset_index()
    assert g["size"].eq(12).all()
    names = ["original"] + schemes[1:]
    d = g.pivot(index="scheme", columns="method", values="mean").loc[names]
    assert d.max().max() < 0.013 and d.min().min() > -0.008
    vzero(ax)
    for yy, r in zip(y, d.itertuples()):
        ax.plot([r.Mix, r.Bal], [yy + 0.094, yy - 0.094], color=".56", lw=0.65)
    for i, (m, col) in enumerate([("Mix", indigo), ("Bal", persimmon)]):
        ax.plot(
            d[m],
            y + 0.094 - 0.188 * i,
            ls="none",
            marker=["o", "s"][i],
            mfc=col,
            ms=3.61 - i * 0.22,
            mec=white,
            mew=0.26,
        )
    ax.set(
        xlim=(-0.008, 0.013),
        xticks=[-0.005, 0, 0.005, 0.01],
        xlabel="Mean AUROC difference",
        title="Predicted RNA versus graph",
    )
    legend(
        ax, [pointkey(indigo), pointkey(persimmon, 3.24, "s")], ["Cosine", "Trace scaled"], y=1.185
    )
    p.data("d", g)


if __name__ == "__main__":
    p = page(13, 228.23)
    resplit(p)
    rule(p)
    mixtures(p)
    p.save()
