"""Breadth of measurement and replicate availability for the same held-out compounds."""

from supstyle import *

arms = ["M", "Whole"]
names = ["969 genes", "18,917 genes"]


def pooled(p):
    p.panel(0.65, 3.13, "a")
    g = table("replicate_macro.tsv")
    assert len(g) == 6 and g.draws.eq(5000).all()
    p.data("a", g)
    ax = p.axes(14.05, 12.44, 55.88, 46.76)
    for i, arm in enumerate(arms):
        b = g[g.arm.eq(arm)].sort_values("replicates")
        c = gcol[arm]
        ax.plot(b.replicates, b.gain, c=c, lw=0.76)
        whisker(
            ax,
            b.replicates,
            b.gain,
            b.gain_lo,
            b.gain_hi,
            c,
            "y",
            ms=4.24 - i * 0.55,
            m="os"[i],
            lw=0.63,
            cap=2.15,
        )
    ax.set(
        xlim=(0.72, 3.28),
        xticks=[1, 2, 3],
        ylim=(0, 0.075),
        yticks=[0, 0.02, 0.04, 0.06],
        xlabel="Replicates per concentration",
        ylabel="Mean change in AUROC over QSAR",
    )
    legend(
        ax,
        [linekey(gcol[m], 0.8, "-", v, 3.45) for m, v in zip(arms, "os")],
        names,
        y=1.073,
        cw=1.65,
        z=6.2,
    )
    p.panel(77.85, 3.13, "b")
    ax = p.axes(105.7, 12.44, 65.3, 46.76)
    ref = g.set_index(["arm", "replicates"])
    comp = (
        [("M", 3, "vs_one", "969 genes"), ("Whole", 3, "vs_one", "18,917 genes")]
        + [
            ("Whole", k, "vs_landmarks", str(k) + (" replicate" if k == 1 else " replicates"))
            for k in [1, 2, 3]
        ]
        + [("Whole", 1, "vs_three_landmarks", "1 vs 3")]
    )
    rows = []
    for m, k, tag, name in comp:
        v = ref.loc[(m, k)]
        rows.append(
            dict(
                arm=m,
                replicates=k,
                comparison=tag,
                description=name,
                delta=v[tag],
                lo=v[tag + "_lo"],
                hi=v[tag + "_hi"],
            )
        )
    b = pd.DataFrame(rows)
    p.data("b", b)
    y = ylist(ax, b.description, size=6.05)
    vzero(ax)
    for i, row in enumerate(b.itertuples()):
        whisker(
            ax,
            row.delta,
            y[i],
            row.lo,
            row.hi,
            gcol[row.arm] if i < 2 else navy,
            m="osoooo"[i],
            ms=3.8,
            lw=0.66,
            cap=1.62,
        )
        ax.text(row.hi + 0.00128, y[i], fmt(row.delta, 3, True), va="center", fontsize=5.73)
    ax.axhline(3.5, c="#949494", lw=0.27)
    p.line(87.5, 12.55, 87.5, 27.76, K, 0.25)
    p.line(87.5, 28.4, 87.5, 59.05, K, 0.25)
    p.label(85.0, 20.14, "3 vs 1", 6.03, rot=90)
    p.label(85.0, 43.72, "18,917 vs 969 genes", 6.03, rot=90)
    ax.set(
        xlim=(-0.002, 0.044),
        xticks=[0, 0.01, 0.02, 0.03, 0.04],
        xlabel="Mean paired difference in AUROC",
    )


def per_case(p):
    p.panel(0.65, 74.6, "c")
    q = table("replicate_choices.tsv").copy()
    b = q[q.configuration.eq("Q")].set_index(["context", "endpoint"]).auroc
    q = q[q.configuration.str.contains("_")].copy()
    q[["panel", "plates"]] = q.configuration.str.split("_", expand=True)
    q["replicates"] = q.plates.str.len()
    q["gain"] = q.auroc - q.set_index(["context", "endpoint"]).index.map(b)
    assert q.gain.min() > -0.033 and q.gain.max() < 0.118 and len(q) == 168
    p.data("c", q)
    p.label(2.05, 118.54, "Change in AUROC over QSAR", 6.54, rot=90)
    for i, c in enumerate(cells):
        for j, e in enumerate(eps):
            a = p.axes(15.3 + j * 25.67, 83.62 + i * 37.33, 22.51, 31.35)
            hzero(a)
            z = q[(q.context == c) & (q.endpoint == e)]
            for k, m in enumerate(arms):
                v = z[z.panel.eq(m)]
                x = v.replicates + (k - 0.5) * 0.22
                col = gcol[m]
                a.scatter(
                    x, v.gain, facecolor="white", edgecolor=col, linewidth=0.38, s=8.6, zorder=3
                )
                mean = v.groupby("replicates").gain.mean()
                a.plot(
                    mean.index + (k - 0.5) * 0.22,
                    mean,
                    c=col,
                    ms=2.88 - 0.18 * k,
                    marker="os"[k],
                    mew=0,
                    zorder=5,
                )
            a.set(xlim=(0.57, 3.43), xticks=[1, 2, 3], ylim=(-0.033, 0.118), yticks=[0, 0.05, 0.1])
            if not i:
                a.set_title(labels[e], pad=3.45)
            if j:
                a.tick_params(labelleft=False)
            if j == 5:
                p.label(172.24, 99.27 + i * 37.33, cellname[c], 6.27, rot=270)
    p.label(91.0, 159.12, "Replicates per concentration")
    legend(
        a,
        [pointkey("white", 3.02, "o", K, 0.45), linekey(K, 0.65, "-", "o", 3.13)],
        ["Individual plate choice", "Mean across choices"],
        x=-2.53,
        y=2.421,
        cw=1.75,
        z=6.1,
    )


def by_plate(p):
    p.panel(0.65, 165.67, "d")
    d = table("replicate_budget.tsv").query("replicates==1")
    assert len(d) == 24
    p.data("d", d)
    for i, c in enumerate(cells):
        a = p.axes(14.55 + 81.16 * i, 173.46, 73.62, 34.49)
        y = ylist(a, [labels[e] if not i else "" for e in eps], size=6.1)
        vzero(a)
        for j, m in enumerate(arms):
            x = d[d.context.eq(c) & d.arm.eq(m)].set_index("endpoint").loc[eps]
            whisker(
                a,
                -x.change_vs_three,
                y + 0.16 - 0.32 * j,
                -x.change_hi,
                -x.change_lo,
                gcol[m],
                ms=3.56 - j * 0.28,
                m="os"[j],
                cap=1.25,
                lw=0.56,
            )
        a.set(xticks=[-0.06, -0.03, 0, 0.03, 0.06], xlim=(-0.078, 0.068), title=cellname[c])
    p.label(91.34, 215.0, "Difference in AUROC between three and one replicate per concentration")


if __name__ == "__main__":
    p = page(18, 217.9)
    pooled(p)
    per_case(p)
    by_plate(p)
    p.save()
