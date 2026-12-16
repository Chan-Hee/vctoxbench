"""Agreement with measured profiles, chemical specificity and the L1000 plate test."""

from journal import *
from matplotlib.patches import Patch
from matplotlib import transforms

baseline = ["Mean", "kNN", "Ridge", "PR", "LDM", "DIC", "Plate"]
descriptions = ["Mean", "1-NN", "Ridge", "PRnet", "LDM", "DeepICER", "Replicate"]


def summary(p):
    vals = fdata()
    raw = []
    sel = []
    for m in baseline:
        for c in cells:
            q = pd.read_table(W / "fidelity/per_parent" / f"{c}_{m}.tsv").query('level=="middle"')
            t = vals.loc[c, "middle", m]
            assert (
                len(q) == t.n
                and np.isclose(q.rho.mean(), t.rho)
                and abs(q.id.mean() - t.id) < 1e-10
            )
            raw.append(q[["cell", "model", "parent_key", "fold", "level", "rho", "id"]])
            sel.append(
                dict(
                    cell=c,
                    model=m,
                    level="middle",
                    n=t.n,
                    rho=t.rho,
                    id=t.id,
                    id_lo=t.id_lo,
                    id_hi=t.id_hi,
                )
            )
    q = pd.concat(raw, ignore_index=True)
    t = pd.DataFrame(sel)
    p.data("a", q)
    p.data("b", t)
    p.panel(0.65, 2.99, "a")
    p.panel(101.1, 2.99, "b")
    a = p.axes(12.1, 8.2, 84.8, 33.7)
    palette = {cells[0]: "#85CEC7", cells[1]: ocean}
    sns.violinplot(
        data=q,
        x="model",
        y="rho",
        order=baseline,
        hue="cell",
        hue_order=cells,
        palette=palette,
        saturation=1,
        inner=None,
        cut=0,
        density_norm="width",
        gap=0.07,
        bw_adjust=0.85,
        linewidth=0.33,
        linecolor="#222222",
        ax=a,
        legend=False,
    )
    for b in a.collections:
        b.set_alpha(0.91)
    for j, m in enumerate(baseline):
        for i, c in enumerate(cells):
            h = q.loc[(q.cell == c) & (q.model == m), "rho"]
            q1, med, q3 = h.quantile([0.25, 0.5, 0.75])
            a.plot(
                [j + (i - 0.5) * 0.4] * 2, [q1, q3], lw=1.1, c=K, zorder=4, solid_capstyle="butt"
            )
            a.plot(
                j + (i - 0.5) * 0.4, med, marker="o", c="white", mec=K, mew=0.22, ms=1.81, zorder=5
            )
    hzero(a, c="#666666", lw=0.31)
    a.set(
        xticks=np.arange(7),
        xticklabels=descriptions,
        xlabel=None,
        ylabel="Profile correlation (Spearman ρ)",
        yticks=np.arange(-1, 1.1, 0.5),
        ylim=(-1.0, 1.0),
    )
    a.legend(
        handles=[
            Patch(
                facecolor=palette[k],
                edgecolor="#202020",
                linewidth=0.3,
                alpha=0.92,
                label=cellname[k],
            )
            for k in cells
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=1.7,
        handlelength=1.55,
    )
    b = p.axes(118.2, 8.2, 53.5, 33.7)
    y = np.arange(7)[::-1]
    vzero(b, 50)
    for i, c in enumerate(cells):
        v = t[t.cell == c].set_index("model").loc[baseline]
        whisker(
            b,
            100 * v.id,
            y + (0.5 - i) * 0.35,
            100 * v.id_lo,
            100 * v.id_hi,
            cset[c],
            ms=3.6,
            lw=0.52,
            cap=1.18,
        )
    b.set(
        xlim=(48.25, 55.02),
        xticks=[49, 50, 51, 52, 53, 54, 55],
        ylim=(-0.53, 6.53),
        yticks=y,
        yticklabels=descriptions,
        xlabel="Correct identification (%)",
    )
    b.tick_params(axis="y", length=0, pad=2.2)
    b.spines.left.set_visible(False)
    b.legend(
        handles=[pointkey(cset[k]) for k in cells],
        labels=[cellname[k] for k in cells],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=1.55,
        handlelength=0.8,
    )


def shuffled(p):
    t = fdata()
    t2 = table("fidelity_contrasts.tsv")
    rows = []
    pairs = []
    for c in cells:
        for m in ["PR", "LDM", "DIC"]:
            for mark, v in zip(["Frozen", "Shuffled", "Matched"], [m, "R" + m + "Perm", "R" + m]):
                r = t.loc[c, "integrated", v]
                rows.append(dict(cell=c, base=m, model=v, training=mark, **r.to_dict()))
            pairs.extend(
                t2[
                    (t2.cell == c)
                    & (t2["first"] == "R" + m)
                    & (t2.endpoint == "all")
                    & t2["second"].isin([m, "R" + m + "Perm"])
                ].to_dict("records")
            )
    z = pd.DataFrame(rows)
    p.data("cd", z)
    p.data("cd_contrasts", pairs)
    assert len(z) == 18
    p.panel(0.65, 54.1, "c")
    p.panel(88.6, 54.1, "d")
    x = np.array([0.0, 1.0, 2.0, 3.42, 4.42, 5.42])
    pal = ["#ABABAB", "#F6B79B", "#009E73"]
    marks = ["Frozen", "Shuffled", "Matched"]
    for j, k in enumerate(["rho", "id"]):
        a = p.axes(12.1 + 87.8 * j, 60.2, 71.93, 34.55)
        offset = 0.237
        for i, (mark, col) in enumerate(zip(marks, pal)):
            d = z[z.training == mark]
            loc = x + offset * (i - 1)
            y = d[k].values * (100 if j else 1)
            lo = d[k + "_lo"].values * (100 if j else 1)
            hi = d[k + "_hi"].values * (100 if j else 1)
            if j:
                whisker(a, loc, y, lo, hi, col, orient="y", ms=3.8, lw=0.55, cap=1.35)
            else:
                a.bar(loc, y, width=0.209, color=col, edgecolor="none", linewidth=0, zorder=2)
                a.errorbar(
                    loc,
                    y,
                    yerr=np.vstack([y - lo, hi - y]),
                    fmt="none",
                    elinewidth=0.41,
                    c="#383838",
                    capsize=1.25,
                    capthick=0.4,
                    zorder=3,
                )
        if j:
            hzero(a, 50)
        else:
            a.axhline(0, lw=0.25, c=K, zorder=1)
        a.set(
            xticks=x,
            xticklabels=["PRnet", "LDM", "DeepICER"] * 2,
            xlim=(-0.55, 5.97),
            ylabel="Correct identification (%)" if j else "Mean profile correlation (ρ)",
        )
        if j:
            a.set(ylim=(48.0, 56.8), yticks=np.arange(48, 57, 2))
        else:
            a.set(ylim=(-0.052, 0.122), yticks=[-0.05, 0, 0.05, 0.10])
            a.yaxis.set_major_formatter(decimals())
        a.xaxis.set_tick_params(length=1.78)
        tr = blended_transform_factory(a.transData, a.transAxes)
        for mid, c in zip([1, 4.42], cells):
            a.plot(
                [mid - 1.48, mid + 1.48],
                [-0.183] * 2,
                transform=tr,
                clip_on=False,
                c="#404040",
                lw=0.26,
            )
            a.text(mid, -0.225, cellname[c], transform=tr, va="top", ha="center", fontsize=6.25)
        a.legend(
            handles=[(Patch(fc=v, ec="none") if not j else pointkey(v)) for v in pal],
            labels=marks,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.025),
            ncol=3,
            columnspacing=1.48,
            handlelength=0.84 if j else 1.5,
        )


def umap(p):
    p.panel(0.65, 111.46, "e")
    q = table("plate_projection.tsv").query("seed==101").copy()
    r = table("plate_neighbours.tsv").query('neighbours==15 and space=="genes"')
    assert q.groupby(["source", "plate"]).size().eq(355).all() and len(q) == 3195
    p.data("e", q)
    p.data("e_neighbours", r)
    cols = ["#3DADAC", "#F6A858", "#9474CD"]
    for i, c in enumerate(cols):
        p.point(27.64 + i * 15.0, 111.46, "Plate " + str(i + 1), c, 3.65)
    for j, (m, s) in enumerate(zip(["observed", "PR", "LDM"], ["Measured RNA", "PRnet", "LDM"])):
        a = p.axes(4.95 + 31.33 * j, 120.02, 29.73, 28.75, False)
        z = q[q.source == m].copy()
        a.set_aspect("equal", adjustable="datalim")
        for v, co in zip(sorted(z.plate.unique()), cols):
            df = z[z.plate == v]
            a.scatter(df.umap1, df.umap2, facecolor=co, alpha=0.62, edgecolors="none", s=2.04, lw=0)
        a.margins(x=0.047, y=0.047)
        a.set_title(s, pad=2.5)
        p.label(
            19.87 + 31.33 * j,
            154.68,
            fmt(100 * r.loc[r.source == m, "same_plate"].item(), 1) + "% within plate",
            5.93,
        )
    for end in [(10.74, 150.08), (3.64, 142.98)]:
        p.arrow(3.64, 150.08, *end, K, 0.34, 3.1)
    p.label(7.52, 151.65, "UMAP 1", 5.47)
    p.label(2.03, 146.91, "UMAP 2", 5.47, rot=90)


def contrast(p):
    p.panel(101.1, 111.46, "f")
    tab = table("lincs_plate_summary.tsv").query("shared==1")
    m = ["PR", "PR", "LDM", "LDM", "Mean"]
    tag = ["plate", "swap", "plate", "swap", "plate"]
    d = tab.set_index(["model", "drug"]).loc[list(zip(m, tag))].copy()
    assert d.n.eq(25197).all() and d.nplate.eq(125).all()
    p.data("f", d.reset_index())
    raw = table("plate_distribution.tsv").query("shared==1").copy()
    p.data("f_plates", raw)
    df = raw.melt(
        id_vars=["plate", "model", "drug"],
        value_vars=["id_plate", "id_mixed"],
        var_name="test",
        value_name="score",
    )
    lookup = {k: j for j, k in enumerate(zip(m, tag))}
    df["study"] = [lookup[v] for v in zip(df.model, df.drug)]
    df["percent"] = 100 * df.score
    assert len(df) == 1250
    a = p.axes(121.4, 116.9, 49.82, 33.0)
    vzero(a, 50, c="#666666", lw=0.45)
    pal = ["#7FCDBB", "#2C7FB8"]
    groups = ["id_plate", "id_mixed"]
    sns.boxplot(
        data=df,
        y="study",
        x="percent",
        hue="test",
        hue_order=groups,
        ax=a,
        orient="h",
        palette=pal,
        saturation=0.97,
        legend=False,
        fliersize=0,
        width=0.77,
        gap=0.07,
        linecolor="#161616",
        linewidth=0.33,
        whis=1.5,
        medianprops={"linewidth": 0.57, "color": "black"},
        boxprops={"alpha": 0.78},
    )
    rng = np.random.default_rng(8422)
    for i, mode in enumerate(groups):
        t = df[df.test == mode]
        y = t.study.values + (i - 0.5) * 0.385 + rng.uniform(-0.122, 0.122, len(t))
        a.scatter(
            t.percent, y, edgecolor="none", s=1.33, alpha=0.43, color=K, linewidth=0, zorder=3.6
        )
    a.set(
        yticks=np.arange(5),
        yticklabels=["PRnet", "PRnet, shuffled", "LDM", "LDM, shuffled", "Controls alone"],
        ylim=(4.5, -0.5),
        xticks=[25, 50, 75, 100],
        xlim=(19, 102),
        xlabel="Correct identification (%)",
        ylabel="",
    )
    a.tick_params(axis="y", length=1.7, pad=1.9)
    a.legend(
        handles=[Patch(fc=v, ec=K, linewidth=0.31, alpha=0.82) for v in pal],
        labels=["Within plate", "Mixed plates"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.37, 1.04),
        handlelength=1.5,
    )


def main():
    p = Plate("Fig2", 159.1)
    summary(p)
    shuffled(p)
    umap(p)
    contrast(p)
    p.save()


if __name__ == "__main__":
    main()
