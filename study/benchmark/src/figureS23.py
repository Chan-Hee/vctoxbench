"""Shared responses to ARE and MMP activity, followed by controls for co-activity."""

from supstyle import *

seq = [("HepaRG", "shared"), ("MCF7", "shared"), ("HepaRG", "single"), ("MCF7", "single")]


def shape(p):
    p.panel(0.65, 3.04, "a")
    p.panel(0.65, 55.23, "b")
    t = table("paired_pathway_similarity.tsv").query('source=="Whole"')
    assert len(t) == 24 and t.spearman_lo.min() > -0.595
    p.data("a", t)
    x = table("paired_pathway_distribution.tsv").query('source=="Whole" and level==8')
    v = table("paired_pathway_controls.tsv").query('source=="Whole" and level==8')
    assert len(x) == 16000 and x.rho.min() > -0.2 and x.rho.max() < 1.0
    p.data("b", x)
    p.data("b_summary", v)
    col = [ocean, persimmon]
    for j, (c, u) in enumerate(seq):
        top = p.axes(12.0 + 40.85 * j, 15.31, 37.2, 28.91)
        d = t[t.cell.eq(c) & t.population.eq(u)]
        n = d.n.iloc[0]
        hzero(top, lw=0.31)
        for k, tag in enumerate(["all", "exclusive"]):
            z = d[d.comparison.eq(tag)].sort_values("level")
            xx = np.arange(3) + (-0.061 + k * 0.122)
            top.plot(xx, z.spearman, color=col[k], lw=0.71)
            whisker(
                top,
                xx,
                z.spearman,
                z.spearman_lo,
                z.spearman_hi,
                col[k],
                orient="y",
                ms=3.47 - 0.27 * k,
                m="os"[k],
                lw=0.54,
                cap=1.27,
            )
        top.set(
            xticks=[0, 1, 2],
            xticklabels=["1", "10", "100"],
            xlim=(-0.305, 2.305),
            ylim=(-0.605, 1.043),
            yticks=[-0.5, 0, 0.5, 1],
            title=cellname[c] + (", shared" if j < 2 else " only") + f" (n = {n})",
        )
        if not j:
            top.set_ylabel("ARE–MMP correlation (ρ)")
            legend(
                top,
                [linekey(col[k], 0.8, "-", m, 3.43) for k, m in enumerate("os")],
                ["All labelled compounds", "Single-assay actives vs dual negatives"],
                x=2.08,
                y=1.334,
                cw=1.9,
                z=6.14,
            )
        else:
            top.set_yticklabels([])
        a = p.axes(12.0 + 40.85 * j, 63.31, 37.2, 30.52)
        r = x[x.cell.eq(c) & x.population.eq(u)]
        for k, tag in enumerate(["matched_n", "disjoint_negatives"]):
            data = r[r.check.eq(tag)]
            y, edges = np.histogram(data.rho, bins=np.linspace(-0.20, 1.0, 41), density=True)
            assert len(data) == 2000 and y.max() < 12.0
            a.stairs(y, edges, lw=0.01, fill=True, color=col[k], alpha=0.37)
            a.stairs(y, edges, lw=0.69, color=col[k])
        rho = d[d.level.eq(8) & d.comparison.eq("exclusive")].spearman.item()
        a.axvline(rho, ls=(0, (3, 2.25)), lw=0.68, c=K)
        a.set(
            xlim=(-0.205, 1.01),
            xticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1],
            yticks=[0, 4, 8, 12],
            ylim=(0, 12.44),
        )
        if not j:
            a.set_ylabel("Density")
            legend(
                a,
                [Patch(fc=blend("white", f, 0.45), ec=f, lw=0.56) for f in col]
                + [linekey(K, 0.75, (0, (3, 2)))],
                [
                    "Matched positive counts",
                    "Separate negative controls",
                    "Observed after excluding dual actives",
                ],
                x=2.08,
                y=1.177,
                cw=1.55,
                z=6.03,
            )
        else:
            a.set_yticklabels([])
    p.label(91.86, 50.78, "Nominal concentration (µM)")
    p.label(91.86, 100.42, "ARE–MMP correlation at 100 µM (ρ)")


def partial(p):
    p.panel(0.65, 108.14, "c")
    q = table("pathway_adjusted.tsv").query(
        "source=='Named' and level==8 and signature!='Magnitude'"
    )
    assert len(q) == 240 and q.standard.abs().max() <= 2.0
    p.data("c", q)
    order = ["ARE", "MMP", "AhR", "ERa"]
    sets = ["NRF2", "ISR", "AhR", "ER", "p53"]
    top, h = 123.49, 76.11
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.29, -2.0, 2.0)
    p.label(1.42, top - 2.56, "Assay", 6.11, ha="left")
    p.label(18.98, top - 2.56, "Markers", 6.11, ha="right")
    for i, e in enumerate(order):
        p.label(1.4, top + h * (5 * i + 2.5) / 20, labels[e], 6.1, ha="left")
        p.line(8.1, top + h * (5 * i) / 20 + 0.34, 8.1, top + h * (5 * i + 5) / 20 - 0.34, K, 0.26)
    for j, (c, u) in enumerate(seq):
        d = q[q.cell.eq(c) & q.population.eq(u)]
        z = d.pivot(index=["endpoint", "signature"], columns="adjustment", values="standard")
        z = z.loc[[(i, k) for i in order for k in sets], ["raw", "joint", "magnitude"]]
        a = p.axes(20.41 + 38.51 * j, top, 36.42, h)
        show_matrix(
            a,
            z,
            ["Raw", "Joint", "+ Global"],
            sets * 4 if not j else [""] * len(z),
            norm,
            cm,
            lambda v: fmt(v, 2),
            xticksize=6.0,
            yticksize=6.0,
            annot_size=5.83,
            ydivisions=[5, 10, 15],
            stroke=0.21,
            top=True,
            pad=2.79,
        )
        a.set_title(
            cellname[c] + (", shared" if j < 2 else " only") + f" (n = {d.n.iloc[0]})", pad=4.83
        )
    p.label(78.62, 205.76, "Standardized difference (s.d.)", 6.28, ha="right")
    ramp(p, 80.95, 204.58, 59.61, 2.39, cm, norm, [-2, -1, -0.4, 0, 0.4, 1, 2])


if __name__ == "__main__":
    p = page(23, 212.34)
    shape(p)
    partial(p)
    p.save()
