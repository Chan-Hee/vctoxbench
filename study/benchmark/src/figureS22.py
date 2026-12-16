"""Assay value of annotated responses across learners, footprint definitions and compression."""

from supstyle import *
from figureS20 import models, model_names

names = {
    **model_names,
    "LoRA": "CellGemma + LoRA",
    "M2": "Measured",
    "M": "Measured, 969",
    "Whole": "Measured, 18,917",
    "V": "Selected prediction",
}


def values():
    first = (
        table("signature_assay_macro.tsv")
        .query("cell=='combined' and mode!='RNA' and metric in ['gene_gain','gain']")
        .copy()
    )
    first["kind"] = first.metric.map({"gene_gain": "Genes", "gain": "Sig"})
    other = (
        table("signature_sensitivity_macro.tsv")
        .query("cell=='combined' and mode!='RNA' and metric=='gain'")
        .copy()
    )
    return pd.concat([first, other], ignore_index=True)


def effect(p):
    p.panel(0.65, 3.14, "a")
    p.panel(86.14, 3.14, "b")
    order = models[2:]
    q = (
        table("signature_recovery.tsv")
        .query("reference=='Comp' and collection=='All' and scope=='matched' and cell=='combined'")
        .copy()
    )
    z = q[q.source.isin(order)]
    assert len(z) == 68
    p.data("a", z)
    top, h = 16.84, 75.78
    a = p.axes(25.7, top, 55.72, h)
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.004, -0.035, 0.035)
    x = z.pivot(index="source", columns=["footprint", "minimum"], values="rho").loc[order]
    assert (
        list(x.columns) == [(500, 5), (500, 10), (1000, 5), (1000, 10)]
        and x.abs().max().max() < 0.035
    )
    show_matrix(
        a,
        x,
        ["≥5", "≥10"] * 2,
        [names[k] for k in order],
        norm,
        cm,
        lambda v: fmt(v, 3),
        xticksize=6.19,
        yticksize=5.97,
        annot_size=6.03,
        ydivisions=[3, 10, 13],
        xdivisions=[2],
        top=True,
        stroke=0.18,
    )
    for i, t in enumerate(["500 genes", "1,000 genes"]):
        p.label(39.58 + 27.86 * i, 6.97, t, 6.32)
        p.line(26.0 + 27.86 * i, 9.15, 53.28 + 27.86 * i, 9.15, K, 0.24)
    p.label(24.39, 6.97, "Footprint", ha="right")
    p.label(24.39, 14.05, "Minimum", ha="right")
    p.label(24.39, 98.79, "Mean ρ", ha="right")
    ramp(p, 26.2, 97.66, 55.22, 2.27, cm, norm, [-0.03, -0.01, -0.003, 0, 0.003, 0.01, 0.03])
    v = values()
    d = v[v.kind.eq("Sig") & v.source.isin(order)]
    assert len(d) == 34
    p.data("b", d)
    a = p.axes(86.32, top, 84.71, h)
    y = ylist(a, [""] * len(order))
    for i in [3, 10, 13]:
        a.axhline(y[i] + 0.5, c="#C5C5C5", lw=0.27)
    vzero(a)
    for j, base in enumerate(["Q", "QS"]):
        t = d[d["mode"].eq(base)].set_index("source").loc[order]
        assert t.lo.min() > -0.022 and t.hi.max() < 0.016
        whisker(
            a,
            t["mean"],
            y + 0.166 - j * 0.332,
            t.lo,
            t.hi,
            [aqua, navy][j],
            ms=3.71 - j * 0.36,
            m="os"[j],
            cap=1.12,
            lw=0.54,
        )
    a.set(
        xlim=(-0.022, 0.016),
        xticks=np.arange(-0.02, 0.0151, 0.005),
        xlabel="Mean change in AUROC over structure alone",
        title="Adding 62 pathway scores",
    )
    legend(
        a,
        [pointkey(aqua), pointkey(navy, 3.27, "s")],
        ["Selected QSAR", "QSAR ensemble"],
        y=1.129,
        cw=1.78,
        z=6.25,
    )


def conditions(p):
    p.panel(0.65, 108.99, "c")
    d = table("signature_recovery.tsv").query(
        "scope in ['within_plate','triplicate'] and reference=='Comp1' and minimum==5 and collection=='All' and cell!='combined'"
    )
    order = ["Ridge", "PR", "LDM", "DIC", "TuneDIC", "ExPO", "M2"]
    q = d[d.source.isin(order)]
    p.data("c", q)
    for j, c in enumerate(cells):
        a = p.axes(22.3 + 77.26 * j, 118.74, 70.59, 35.9)
        y = ylist(a, [names[m] if not j else "" for m in order], size=6.08)
        vzero(a)
        for k, tag in enumerate(["triplicate", "within_plate"]):
            t = q[q.cell.eq(c) & q.scope.eq(tag)].set_index("source").loc[order]
            assert t.lo.min() > -0.017 and t.hi.max() < 0.084
            whisker(
                a,
                t.rho,
                y + 0.153 - 0.306 * k,
                t.lo,
                t.hi,
                [gray, cset[c]][k],
                ms=3.55 - 0.35 * k,
                m="os"[k],
                lw=0.55,
                cap=1.18,
            )
        a.set(xlim=(-0.017, 0.084), xticks=[-0.01, 0, 0.02, 0.04, 0.06, 0.08], title=cellname[c])
        if not j:
            legend(
                a,
                [pointkey(gray)] + [pointkey(cset[c], 3.26, "s") for c in cells],
                [
                    "Within fold",
                    "Within plate set and fold, HepaRG",
                    "Within plate set and fold, MCF-7",
                ],
                x=1.028,
                y=1.213,
                cw=1.89,
                z=6.09,
            )
    p.label(96.01, 161.52, "Mean rank correlation (ρ)")


def projection(p):
    p.panel(0.65, 168.58, "d")
    d = values()
    order = ["PR", "LDM", "DIC", "V", "M", "Whole"]
    d = d[d.source.isin(order) & d.kind.ne("Nested")]
    assert len(d) == 36
    p.data("d", d)
    colors = [gray, sea, indigo]
    for j, base in enumerate(["Q", "QS"]):
        a = p.axes(22.3 + 77.26 * j, 178.62, 70.59, 36.48)
        y = ylist(a, [names[m] if not j else "" for m in order], size=6.04)
        vzero(a)
        for k, tag in enumerate(["Genes", "Sig", "PCA"]):
            q = d[d["mode"].eq(base) & d.kind.eq(tag)].set_index("source").loc[order]
            assert q.lo.min() > -0.019 and q.hi.max() < 0.072
            whisker(
                a,
                q["mean"],
                y + 0.23 - 0.23 * k,
                q.lo,
                q.hi,
                colors[k],
                m="os^"[k],
                ms=[3.07, 2.98, 3.37][k],
                lw=0.47,
                cap=0.97,
            )
        a.set(
            xlim=(-0.019, 0.072),
            xticks=[-0.01, 0, 0.02, 0.04, 0.06],
            title=["Selected QSAR", "QSAR ensemble"][j],
        )
        if not j:
            legend(
                a,
                [pointkey(col, 3.3, m) for col, m in zip(colors, "os^")],
                ["Genes", "62 pathway scores", "62 principal components"],
                x=1.032,
                y=1.215,
                cw=1.88,
                z=6.14,
            )
    p.label(96.01, 222.13, "Mean change in AUROC over structure alone")


if __name__ == "__main__":
    p = page(22, 225.28)
    effect(p)
    conditions(p)
    projection(p)
    p.save()
