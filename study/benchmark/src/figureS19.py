"""Assay increments for the same response models and sensitivity to fold-specific shifts."""

from supstyle import *

order = [
    "PR",
    "RPR",
    "TunePR",
    "LDM",
    "RLDM",
    "TuneLDM",
    "DIC",
    "RDIC",
    "TuneDIC",
    "CPA",
    "ExPO",
    "LPM",
    "sLPM",
    "CG",
    "LoRA",
    "DCE",
    "sL",
]
text = {
    **mods,
    **dict(
        RPR="PRnet + adapter",
        RLDM="LDM + adapter",
        RDIC="DeepICER + adapter",
        TunePR="PRnet + output tuning",
        TuneLDM="LDM + output tuning",
        TuneDIC="DeepICER + output tuning",
        Agreement="Select by correlation",
        Identification="Select by identification",
        Assay2="Select by assay (2)",
        Assay3="Select by assay (3)",
        Assay17="Select by assay (17)",
        V="Nested choice (2)",
        V3="Nested choice (3)",
        FamilyAverage="Mean across 8 families",
        AllRNA="Joint stack",
    ),
}


def variation(p):
    p.panel(0.67, 3.06, "a")
    d = (
        table("choice_macro.tsv")
        .query('relative_to=="reference" and method not in ["M","Whole"]')
        .copy()
    )
    assert len(d) == 52
    use = order + [
        "V",
        "V3",
        "Assay2",
        "Assay3",
        "Assay17",
        "Agreement",
        "Identification",
        "FamilyAverage",
        "AllRNA",
    ]
    p.data("a", d)
    for i, base in enumerate(["Q", "QS"]):
        a = p.axes(31.58 + 71.99 * i, 13.34, 66.47, 106.51)
        y = ylist(a, [text[m] if not i else "" for m in use], size=5.98)
        for row in [17, 24]:
            a.axhline(y[row] + 0.5, lw=0.29, c="#BBBBBB")
        vzero(a)
        r = d[d.base.eq(base)].set_index("method").loc[use]
        col = gcol["V"] if not i else navy
        assert r.lo.min() > -0.0378 and r.hi.max() < 0.02
        whisker(a, r["mean"], y + 0.106, r.lo, r.hi, col, ms=3.49, lw=0.6, cap=1.38)
        a.plot(
            r.within_gain,
            y - 0.17,
            mec=K,
            mfc="white",
            marker="D",
            mew=0.48,
            ms=2.48,
            linestyle="none",
            zorder=6,
        )
        a.set(
            xlim=(-0.0378, 0.02),
            xticks=[-0.03, -0.02, -0.01, 0, 0.01, 0.02],
            title=["Selected QSAR", "QSAR ensemble"][i],
        )
        if not i:
            legend(
                a,
                [pointkey(gcol["V"]), pointkey(navy), pointkey("white", 2.88, "D", K, 0.46)],
                ["Pooled vs selected QSAR", "Pooled vs QSAR ensemble", "Within outer folds"],
                x=1.018,
                y=1.075,
                cw=1.77,
                z=6.22,
            )
    p.label(100.7, 126.82, "Mean change in AUROC over structure alone")


def diagnostics(p):
    p.panel(0.67, 134.68, "b")
    p.panel(104.0, 134.68, "c")
    m = [k for k in order if k not in ["PR", "LDM", "DIC"]]
    t = pd.read_table(W / "validation/response_specificity.tsv")
    d = t[t.model.isin(m)].copy()
    assert len(d) == 140
    d["unique_fraction"] = d.integrated_unique / d.n
    p.data("b", d)
    left = 31.58
    height = 66.44
    for i, key in enumerate(["unique_fraction", "share"]):
        a = p.axes(left + 33.98 * i, 145.84, 29.51, height)
        y = ylist(a, [text[k] if not i else "" for k in m], size=5.97)
        for j, c in enumerate(cells):
            q = d[d.cell.eq(c)].groupby("model")[key].agg(["min", "max", "median"]).loc[m] * 100.0
            whisker(
                a,
                q["median"],
                y + 0.16 - 0.32 * j,
                q["min"],
                q["max"],
                cset[c],
                ms=3.66 - 0.28 * j,
                m="os"[j],
                lw=0.54,
                cap=1.1,
            )
        if not i:
            a.set(
                xlim=(-5, 105),
                xticks=[0, 25, 50, 75, 100],
                title="Distinct profiles (%)",
                xlabel="Fraction of compounds",
            )
            legend(
                a,
                [pointkey(aqua), pointkey(ocean, 3.31, "s")],
                ["HepaRG", "MCF-7"],
                x=1.0,
                y=1.12,
                cw=1.7,
                z=6.2,
            )
        else:
            a.set_xscale("asinh", linear_width=0.1)
            a.set(
                xlim=(-0.052, 140),
                xticks=[0, 0.1, 1, 10, 100],
                xticklabels=["0", "0.1", "1", "10", "100"],
                title="After centring (%)",
                xlabel="Fraction of sum of squares",
            )
            a.minorticks_off()
    q = table(stage + "/pooled.tsv")
    b = q[q.subset.eq("all") & q.arm.str.startswith("Q+*Offset") & q.reference.ne("Q")].copy()
    b["model"] = b.reference.str[3:]
    assert len(b) == len(m) and b.mean_lo.min() > -0.02 and b.mean_hi.max() < 0.01
    p.data("c", b)
    a = p.axes(109.05, 145.84, 60.68, height)
    y = ylist(a, [""] * len(m))
    b = b.set_index("model").loc[m]
    vzero(a)
    whisker(a, b["mean"], y, b.mean_lo, b.mean_hi, indigo, ms=3.77, lw=0.6, cap=1.4)
    a.set(
        xlim=(-0.02, 0.01),
        xticks=[-0.02, -0.01, 0, 0.01],
        title="Subtracting the training mean",
        xlabel="Mean change in AUROC",
    )
    # Match identical rows across b and c.
    p.line(103.94, 145.84, 103.94, 145.84 + height, "#B2B2B2", 0.23)


if __name__ == "__main__":
    p = page(19, 222.1)
    variation(p)
    diagnostics(p)
    p.save()
