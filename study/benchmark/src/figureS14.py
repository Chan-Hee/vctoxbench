"""Matched analyses with fixed exposure, additional input requirements or a public compound dictionary."""

from supstyle import *

pops = ["exact", "tsg", "xpHepaRG", "xpMCF7"]
titles = ["HepaRG, 10 µM at 24 h", "HepaRG, with KPGT", "HepaRG, XPert", "MCF-7, XPert"]
rows = [
    ["PR", "LDM", "DIC", "PN", "WAVE", "MDCP"],
    ["PR", "LDM", "DIC", "PN", "WAVE", "MDCP", "TSG"],
    ["PR", "LDM", "DIC", "XP"],
    ["PR", "LDM", "DIC", "XP"],
]
ncase = [1000, 198, 189, 261]


def counts(p):
    p.panel(0.63, 2.91, "a")
    p.label(1.34, 8.18, "Eligible panel", 6.3, ha="left")
    p.label(40.72, 8.18, "Total", 6.3)
    p.label(108.4, 2.87, "Labelled compounds (active)", 6.22)
    p.line(48.12, 5.12, 172.4, 5.12, K, 0.285)
    p.line(1.34, 10.72, 172.4, 10.72, K, 0.26)
    p.line(1.34, 30.95, 172.4, 30.95, K, 0.3)
    for j, e in enumerate(eps):
        p.label(57.4 + j * 20.81, 8.18, labels[e], 6.21)
    info = []
    for k, pop in enumerate(pops):
        y = 13.53 + k * 4.82
        p.label(1.34, y, titles[k], 6.05, ha="left")
        p.label(40.72, y, f"{ncase[k]:,}", 6.14)
        for j, e in enumerate(eps):
            a = ainfo(pop, e, "QS")
            info.append(dict(total=ncase[k], **a))
            p.label(57.4 + 20.81 * j, y, f"{a['n']} ({a['positive']})", 6.04)
    p.data("a", info)


def cohorts(p):
    p.panel(0.63, 37.09, "b")
    data = []
    fd = []
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.018, -0.15, 0.15)
    p.label(111.29, 37.13, "Change in AUROC over QSAR ensemble", 6.16, ha="right")
    ramp(p, 114.2, 36.0, 55.19, 2.21, cm, norm, [-0.15, -0.05, -0.015, 0, 0.015, 0.05, 0.15])
    y = 50.6
    pitch = 4.25
    for x, label0 in zip([1.38, 21.8], ["Panel", "Model"]):
        p.label(x, 46.73, label0, 6.13, ha="left")
    p.label(47.87, 46.73, "Mean ρ", 6.13)
    p.label(71.89, 46.73, "Identification (%)", 6.13)
    no = 0
    for k, pop in enumerate(pops):
        h = "F" if k == 3 else "H"
        t = table("fidelity.tsv")
        if k == 0:
            r = t[t.level.eq("exact10")].copy()
            r.model = r.model.str.removeprefix("exact")
            r["population"] = pop
        else:
            r = table(pop + "_expression.tsv")
            r = r[r.level.eq("exact10" if k == 1 else "integrated")]
        r = r.set_index("model")
        p.label(1.44, y + pitch / 2, ["10 µM", "KPGT", "XPert", "XPert"][k], 6.1, ha="left")
        p.label(1.44, y + 1.5 * pitch, "HepaRG" if k < 3 else "MCF-7", 5.91, ha="left")
        for j, m in enumerate(rows[k]):
            z = r.loc[m]
            assert z.n == ncase[k]
            p.label(21.8, y + (j + 0.5) * pitch, mods[m], 5.96, ha="left")
            p.label(47.87, y + (j + 0.5) * pitch, fmt(z.rho, 3), 5.83)
            assert 0.4475 <= z.id_lo < z.id_hi < 0.584
            fd.append(dict(model=m, **z.to_dict()))
            for i, e in enumerate(eps):
                arm = "QS+" + h + m
                v = diff(pop, e, arm, "QS")
                s = ainfo(pop, e, "Q+" + h + m)
                assert (
                    v["valid"] >= 1900
                    and abs(v.auc - (v.arm_auc - v.reference_auc)) < 1e-13
                    and abs(v.auc) < 0.15
                )
                data.append(
                    dict(
                        model=m,
                        **v.to_dict(),
                        single_auc=s["auc"] - s["gain"],
                        fusion_with_single=s["auc"],
                        gain_over_single=s["gain"],
                    )
                )
            no += 1
        y += pitch * len(rows[k])
    yy = pd.DataFrame(fd)
    z = pd.DataFrame(data)
    assert no == 21 and len(z) == 126
    p.data("b", z)
    p.data("b_expression", yy)
    ax = p.axes(55.76, 50.6, 32.34, y - 50.6)
    ys = ylist(ax, [""] * no)
    for m in [6, 13, 17]:
        ax.axhline(no - m - 0.5, color=".78", lw=0.28)
    vzero(ax, 50)
    color = ["#525F71" if m in ("PR", "LDM", "DIC") else sea for m in yy.model]
    for k, col in enumerate(color):
        z0 = yy.iloc[k]
        whisker(
            ax, 100 * z0.id, ys[k], 100 * z0.id_lo, 100 * z0.id_hi, col, cap=0.84, lw=0.49, ms=3.22
        )
    ax.set(xlim=(44.75, 58.42), xticks=[46, 50, 54, 58])
    ax = p.axes(91.18, 50.6, 81.17, y - 50.6)
    show_matrix(
        ax,
        z.auc.values.reshape(no, 6),
        [labels[e] for e in eps],
        [""] * no,
        norm,
        cm,
        lambda v: fmt(v, 3, True),
        xticksize=6.11,
        annot_size=5.81,
        ydivisions=[6, 13, 17],
        top=True,
        stroke=0.191,
        pad=6.77,
    )
    for k in [6, 13, 17]:
        p.line(1.42, 50.6 + k * pitch, 52.24, 50.6 + k * pitch, "0.78", 0.283)


def repeated(p):
    p.panel(0.63, 151.1, "c")
    p.panel(119.36, 151.1, "d")
    data = []
    rep = (
        table("xprepeat/differences.tsv")
        .drop_duplicates(["cohort", "endpoint", "arm", "reference"])
        .set_index(["cohort", "endpoint", "arm", "reference"])
    )
    for k, c in enumerate(cells):
        h = hs[c]
        a = "QS+" + h + "DrugXP"
        b = a + "+" + h + "XP"
        ax = p.axes(12.7 + 54.53 * k, 162.3, 48.56, 40.95)
        hzero(ax, lw=0.31)
        for i, e in enumerate(eps):
            d = diff("xp" + c, e, b, a)
            data.append(dict(split=0, setting=c, **d.to_dict()))
            assert -0.21 <= d.lo < d.hi <= 0.21
            whisker(
                ax,
                i - 0.185,
                d.auc,
                d.lo,
                d.hi,
                DARK,
                orient="y",
                m="D",
                ms=3.68,
                cap=1.49,
                lw=0.57,
            )
            for j in [1, 2, 3]:
                cx = "xp" + str(j) + c
                v = rep.loc[(cx, e, b, a)]
                assert -0.21 <= v.auc <= 0.21
                ax.plot(i + 0.151 + (j - 2) * 0.128, v.auc, marker="o", ms=2.61, mew=0, c=cset[c])
                data.append(
                    dict(
                        split=j, setting=c, cohort=cx, endpoint=e, arm=b, reference=a, **v.to_dict()
                    )
                )
        ax.set(
            xlim=(-0.49, 5.49),
            xticks=range(6),
            xticklabels=[labels[e] for e in eps],
            yticks=[-0.2, -0.1, 0, 0.1, 0.2],
            ylim=(-0.21, 0.21),
            title=celldes[c],
            ylabel="AUROC gain over QSAR and inputs" if not k else "",
        )
        if k:
            ax.set_yticklabels([])
        else:
            legend(
                ax,
                [pointkey(DARK, 3.5, "D"), pointkey(aqua), pointkey(ocean)],
                ["Original", "HepaRG, resplits", "MCF-7, resplits"],
                x=1.05,
                y=1.193,
                cw=1.45,
            )
    p.data("c", data)
    ax = p.axes(129.32, 162.3, 42.52, 40.95)
    records = []
    cols = [gray, sea, navy, persimmon]
    names = ["QSAR", "QSAR + PRnet", "Ensemble", "Ensemble + PRnet"]
    hzero(ax, 0.5, lw=0.35)
    for k, (arm, x0, col) in enumerate(
        zip(["Q", "Q+FPR", "QS", "QS+FPR"], [-0.263, -0.093, 0.093, 0.263], cols)
    ):
        vals = []
        for i in range(4):
            pop = "xpMCF7" if not i else f"xp{i}MCF7"
            t = table(("xprepeat" if i else stage) + "/perf/" + pop + "_Ames.tsv").set_index("arm")
            rec = t.loc[arm]
            assert rec.n == 99 and rec.positive == 19
            records.append(dict(split=i, arm=arm, **rec.to_dict()))
            vals.append(rec.auc)
        ax.bar(np.arange(4) + x0, vals, width=0.164, color=col, alpha=0.91, lw=0)
    ax.set(
        xlim=(-0.49, 3.49),
        xticks=range(4),
        xticklabels=["Original", "1", "2", "3"],
        yticks=np.arange(0, 1.01, 0.2),
        ylim=(0, 1),
        title="Ames, MCF-7 (19/99 active)",
        ylabel="AUROC",
    )
    legend(ax, [Patch(fc=co) for co in cols], names, col=2, y=1.184, lh=1.03, cw=1.01, z=5.77)
    p.data("d", records)


if __name__ == "__main__":
    p = page(14, 210.76)
    counts(p)
    cohorts(p)
    repeated(p)
    p.save()
