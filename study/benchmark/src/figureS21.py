"""Specificity of pathway rankings for the experimental setting and for landmark membership."""

from supstyle import *
from figureS20 import models, model_names


def cellswitch(p):
    p.panel(0.65, 2.97, "a")
    p.panel(99.29, 2.97, "b")
    q = table("signature_transfer.tsv").query("collection=='All'")
    order = ["M2", "Mean"] + models
    assert q.n.eq(705).all() and len(q) == len(order) * 7 and q.k.eq(62).all()
    t = q[q.comparison.eq("direct")]
    p.data("a", t)
    x = t.pivot(index="source", columns=["prediction", "reference"], values="rho").loc[order]
    z = (
        q[~q.comparison.eq("direct")]
        .pivot(index="source", columns="comparison", values="rho")
        .loc[order]
    )
    assert np.allclose((x["HepaRG", "HepaRG"] + x["MCF7", "MCF7"]) / 2, z.matched)
    assert np.allclose((x["HepaRG", "MCF7"] + x["MCF7", "HepaRG"]) / 2, z.exchanged)
    assert np.allclose(z.matched - z.exchanged, z.difference)
    assert x.abs().max().max() < 0.061
    y = 16.45
    h = 89.67
    a = p.axes(26.26, y, 67.35, h)
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.008, -0.062, 0.062)
    head = ["Measured"] + [model_names[m] if m != "LoRA" else "CellGemma + LoRA" for m in order[1:]]
    assert list(x.columns) == [(i, j) for i in cells for j in cells]
    show_matrix(
        a,
        x,
        ["HepaRG", "MCF-7"] * 2,
        head,
        norm,
        cm,
        lambda v: fmt(v, 3),
        xticksize=6.22,
        yticksize=6.0,
        annot_size=5.93,
        ydivisions=[1, 4, 7, 14, 17],
        xdivisions=[2],
        top=True,
        pad=2.73,
        stroke=0.19,
    )
    for j, c in enumerate(cells):
        left = 26.26 + j * 33.675
        p.line(left + 0.28, 8.9, left + 33.4, 8.9, K, 0.25)
        p.label(left + 16.84, 6.52, celldes[c], 6.48)
    p.label(24.67, 6.52, "Source", 6.24, ha="right")
    p.label(24.67, 13.67, "Reference", 6.24, ha="right")
    p.label(33.3, 111.77, "Mean ρ", ha="right")
    ramp(p, 35.8, 110.47, 52.41, 2.25, cm, norm, [-0.06, -0.02, -0.006, 0, 0.006, 0.02, 0.06])
    u = q[~q.comparison.eq("direct")]
    p.data("b", u)
    a = p.axes(101.92, y, 69.48, h)
    r = u[u.comparison.eq("difference")].set_index("source").loc[order]
    ys = ylist(a, [""] * len(r))
    vzero(a)
    for k in [1, 4, 7, 14, 17]:
        a.axhline(ys[k] + 0.5, c="#D3D3D3", lw=0.26)
    assert r.lo.min() > -0.018 and r.hi.max() < 0.072
    for i, m in enumerate(order):
        b = r.loc[m]
        co = gcol["M"] if m == "M2" else (gray if m in ["kNN", "Ridge", "Mean"] else gcol["V"])
        whisker(a, b.rho, ys[i], b.lo, b.hi, co, ms=3.97, lw=0.61, cap=1.37)
    a.set(
        xlim=(-0.018, 0.072),
        xticks=[-0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
        xlabel="Mean difference in ρ",
    )
    a.set_title("Matched − exchanged settings", pad=3.99)


def programme(p):
    p.panel(0.65, 122.19, "c")
    q = table("signature_transfer_profiles.tsv").query(
        "comparison=='difference' and source in ['M2','ExPO']"
    )
    p.data("c", q)
    r = q.pivot(index="signature", columns="source", values="rho")
    a = p.axes(12.87, 129.22, 67.61, 54.54)
    hzero(a, lw=0.31)
    vzero(a, lw=0.31)
    a.scatter(r.M2, r.ExPO, color=K, s=8.08, alpha=0.71, linewidths=0)
    a.set(
        ylim=(-0.09, 0.285),
        xlim=(-0.074, 0.241),
        xticks=[-0.05, 0, 0.05, 0.10, 0.15, 0.20],
        yticks=[-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25],
        xlabel="Measured difference in ρ",
        ylabel="ExPO difference in ρ",
        title="Matched − exchanged settings",
    )
    notes = [
        ("HYPOXIA", "Hypoxia", 0.155, 0.253, "left"),
        ("EPITHELIAL_MESENCHYMAL_TRANSITION", "EMT", 0.044, 0.254, "right"),
        ("PI3K", "PI3K", 0.172, 0.186, "left"),
        ("TNFA_SIGNALING_VIA_NFKB", "TNFα via NF-κB", 0.224, 0.113, "right"),
        ("P53_PATHWAY", "p53 pathway", 0.057, -0.067, "left"),
    ]
    for k, title, x, y, ha in notes:
        v = r.loc[k]
        connect(a, title, v.M2, v.ExPO, x, y, ha=ha, size=5.91)
    a.text(
        0.045,
        0.943,
        "ρ = " + fmt(r.corr("spearman").iloc[0, 1], 2),
        transform=a.transAxes,
        fontsize=6.33,
        ha="left",
    )


def null(p):
    p.panel(86.44, 122.19, "d")
    q = table("signature_cultures_null.tsv").query("cell=='combined' and collection=='All'")
    p.data("d", q)
    a = p.axes(100.69, 129.22, 70.66, 54.54)
    order = ["PR", "LDM", "DIC", "ExPO", "M2"]
    d = q[q.assignment.gt(0)]
    assert q.rho.min() > -0.014 and q.rho.max() < 0.061 and len(q) == 505
    hzero(a, lw=0.33)
    sns.violinplot(
        data=d,
        ax=a,
        x="source",
        y="rho",
        order=order,
        cut=0,
        linewidth=0.43,
        width=0.74,
        inner="quart",
        inner_kws={"color": K, "linewidth": 0.42},
        color="#CED5E1",
        linecolor=DARK,
    )
    z = q[q.assignment.eq(0)].set_index("source").loc[order]
    a.scatter(
        range(5),
        z.rho,
        marker="D",
        s=14.2,
        c=persimmon,
        edgecolor="black",
        linewidths=0.36,
        zorder=5,
    )
    a.set(
        xlabel="",
        ylabel="Mean rank correlation (ρ)",
        xticks=range(5),
        xticklabels=["PRnet", "LDM", "DeepICER", "ExPO", "Measured"],
        ylim=(-0.014, 0.061),
        yticks=[-0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    )
    legend(
        a,
        [pointkey(persimmon, 3.55, "D", "black"), Patch(fc="#CED5E1", edgecolor=DARK, lw=0.35)],
        ["Annotated", "Matched gene permutations"],
        y=1.076,
        cw=1.75,
        z=6.14,
    )


if __name__ == "__main__":
    p = page(21, 193.89)
    cellswitch(p)
    programme(p)
    null(p)
    p.save()
