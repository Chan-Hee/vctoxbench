"""Comparison on the same parents, selected response programmes and two biological contrasts."""

from journal import *
from base import f, cohort_mask
from path_art import association


def data():
    src = W / "source/Fig6"
    src.mkdir(exist_ok=True, parents=True)
    a = []
    paired = []
    for e in eps:
        for key, width in [("M", 969), ("Whole", 18917)]:
            for h, c in zip("HF", cells):
                a.append(dict(context=c, panel_size=width, **ainfo("both", e, "Q+" + h + key)))
            row = diff("both", e, "Q+H" + key, "Q+F" + key)
            paired.append(dict(panel_size=width, **row.to_dict()))
    a = pd.DataFrame(a)
    b = table("marker_contrast.tsv").query("example and level>0").copy()
    assert len(b) == 36 and b.groupby("endpoint").n.first().equals(a.groupby("endpoint").n.first())
    raw = pd.read_table(W / "validation/marker_measurements.tsv.gz", float_precision="round_trip")
    use = f.loc[
        cohort_mask("both", "ARE") & cohort_mask("both", "MMP"), ["parent_key", "ARE", "MMP"]
    ]
    genes = ["DDIT3", "ASNS", "CHAC1", "PCK2"]
    c = use.merge(
        raw.query('context=="MCF7" and level==8')[["parent_key", "dose_uM"] + genes],
        on="parent_key",
        validate="one_to_one",
    )
    c["score"] = c[genes].mean(1)
    s = table("marker_coactivity.tsv").query('context=="MCF7" and level==8 and programme=="ISR"')
    assert len(c) == 582 and len(s) == 4
    assert np.allclose(
        c.groupby(["ARE", "MMP"]).score.mean(), s.sort_values(["ARE", "MMP"])["mean"].values
    )
    d = table("ahr_reference.tsv").query('context=="HepaRG" and subset in ["both","single"]')
    ds = table("ahr_controls.tsv").query(
        'context=="HepaRG" and subset in ["both","single"] and arm=="set"'
    )
    assert len(d) == 2000 and len(ds) == 2
    for row in ds.itertuples():
        assert np.allclose(row.gain, d.loc[d.subset.eq(row.subset), "set_gain"])
    for name, df in [
        ("a", a),
        ("a_paired", pd.DataFrame(paired)),
        ("b", b),
        ("c", c),
        ("c_summary", s),
        ("g", d),
        ("g_summary", ds),
    ]:
        df.to_csv(src / (name + ".tsv"), sep="\t", index=False)
    return src


def settings(p, tab):
    p.panel(0.65, 3.11, "a")
    d = tab("a_paired")
    a = p.axes(18.06, 9.83, 49.58, 40.57)
    vzero(a)
    y = np.arange(6)[::-1]
    for i, (panel, k) in enumerate(zip([969, 18917], ["M", "Whole"])):
        v = d[d.panel_size == panel].set_index("endpoint").loc[list(eps)]
        whisker(a, v.auc, y + (0.5 - i) * 0.356, v.lo, v.hi, gcol[k], ms=3.71, cap=1.21, lw=0.56)
    a.set(
        xticks=[-0.25, -0.20, -0.15, -0.1, -0.05, 0, 0.05, 0.1],
        xlim=(-0.271, 0.113),
        ylim=(-0.5, 5.5),
        yticks=y,
        yticklabels=[labels[e] + " (" + str(int(n)) + ")" for e, n in zip(eps, v.n)],
        xlabel="AUROC difference (HepaRG − MCF-7)",
    )
    a.xaxis.set_major_formatter(decimals(2))
    a.tick_params(axis="y", length=0, pad=2.2)
    a.spines.left.set_visible(False)
    a.legend(
        [pointkey(gcol[k]) for k in ["M", "Whole"]],
        ["969 genes", "18,917 genes"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.47, 1.047),
        columnspacing=1.37,
        handlelength=0.84,
    )


def dose(p, tab):
    p.panel(70.8, 3.11, "b")
    d = tab("b")
    order = ["LDH", "Ames", "AhR", "ARE", "ERa", "MMP"]
    desc = [
        "LDH, magnitude",
        "Ames, p53",
        "AhR, AhR targets",
        "ARE, NRF2",
        "ERα, ER targets",
        "MMP, stress response",
    ]
    for j, e in enumerate(order):
        k = j % 3
        row = j // 3
        a = p.axes(83.37 + 32.43 * k, 10.53 + 23.6 * row, 23.98, 16.25)
        hzero(a, lw=0.31)
        for i, c in enumerate(cells):
            q = d[(d.endpoint == e) & (d.context == c)].sort_values("level")
            x = np.arange(3) + (i - 0.5) * 0.068
            col = cset[c]
            a.plot(x, q["diff"], color=col, lw=0.81)
            whisker(a, x, q["diff"], q.lo, q.hi, col, orient="y", ms=2.86, lw=0.43, cap=1.08)
        a.set(
            xticks=[0, 1, 2], xticklabels=["1", "10", "100"] if row == 1 else [], xlim=(-0.19, 2.19)
        )
        a.set_title(desc[j], fontsize=5.98, pad=1.84)
        if k == 2:
            a.set(ylim=(-0.16, 1.58), yticks=[0, 0.5, 1, 1.5])
        else:
            a.set(ylim=(-0.116, 0.351), yticks=[-0.1, 0, 0.1, 0.2, 0.3])
        if j % 3 == 1:
            a.set_yticklabels([])
        if j == 0:
            a.legend(
                [linekey(cset[k], mark="o", ms=3.06) for k in cells],
                [cellname[k] for k in cells],
                loc="lower center",
                bbox_to_anchor=(1.68, 1.279),
                ncol=2,
                columnspacing=1.66,
                borderaxespad=0,
                handlelength=1.47,
            )
    p.label(72.96, 30.2, r"Response (active − inactive, log$_2$)", 6.35, rot=90).set_parse_math(
        True
    )
    p.label(127.9, 56.85, "Nominal concentration (µM)", 6.33)


def stress(p, tab):
    p.panel(0.65, 62.18, "c")
    d = tab("c")
    d["status"] = d.ARE + 2 * d.MMP
    a = p.axes(10.61, 67.66, 40.05, 41.53)
    hzero(a, lw=0.34)
    colors = ["#D4D4D4", "#92CECA", "#A1A5DB", "#EF987D"]
    sns.boxplot(
        data=d,
        x="status",
        y="score",
        hue="status",
        palette=colors,
        saturation=1,
        dodge=False,
        width=0.64,
        whis=1.5,
        ax=a,
        linecolor="#111111",
        linewidth=0.42,
        boxprops=dict(alpha=0.75),
        showfliers=False,
        legend=False,
        medianprops={"lw": 0.77},
    )
    rng = np.random.default_rng(12)
    a.scatter(
        d.status + rng.uniform(-0.242, 0.242, len(d)),
        d.score,
        color=K,
        edgecolors="none",
        lw=0,
        s=2.4,
        alpha=0.44,
        zorder=5,
    )
    a.set(
        xticks=np.arange(4),
        xticklabels=["Neither", "ARE", "MMP", "Both"],
        yticks=[-1, 0, 1, 2, 3],
        ylim=(-1.9, 3.38),
        ylabel=r"Stress response (log$_2$ change)",
        xlabel="Assay activity",
    )
    a.set_title("MCF-7, high concentration", pad=3.6)
    for i, v in enumerate([438, 38, 45, 61]):
        assert len(d[d.status == i]) == v
        a.text(i, 3.125, str(v), fontsize=5.71, va="center", ha="center")
    for i, k in enumerate(["all", "exclusive"]):
        p.panel(53.51 + i * 60.11, 62.18, "de"[i])
        a = p.axes(66.03 + i * 60.11, 67.66, 45.96, 41.53)
        association(p, a, "de"[i], k, i == 0, compact=True)


def ahr(p, tab):
    p.panel(0.65, 122.21, "f")
    u = f.loc[cohort_mask("both", "AhR"), ["parent_key", "AhR"]]
    d = (
        pd.read_table(W / "validation/marker_measurements.tsv.gz")
        .query('context=="HepaRG"')
        .merge(u, validate="many_to_one")
    )
    d = d[["parent_key", "level", "dose_uM", "CYP1A1", "AhR"]]
    assert len(d) == 717 * 3
    p.data("f", d)
    a = p.axes(10.61, 128.75, 40.05, 40.15)
    hzero(a, lw=0.28)
    cols = ["#7FCDBB", "#2C7FB8"]
    sns.violinplot(
        data=d,
        x="level",
        y="CYP1A1",
        hue="AhR",
        palette=cols,
        cut=0,
        inner=None,
        gap=0.05,
        linewidth=0.34,
        linecolor="#1C1C1C",
        density_norm="width",
        saturation=1,
        width=0.81,
        ax=a,
        legend=False,
        bw_adjust=0.89,
    )
    for q in a.collections:
        q.set_alpha(0.88)
    for j, lev in enumerate((4, 6, 8)):
        for i in range(2):
            sel = d[(d.AhR == i) & (d.level == lev)].CYP1A1
            u1, med, u3 = sel.quantile([0.25, 0.5, 0.75])
            x = j + (i - 0.5) * 0.405
            a.plot([x, x], [u1, u3], color=K, lw=1.04, zorder=4)
            a.plot(x, med, marker="o", color="white", ms=1.87, mec=K, mew=0.28, zorder=5)
    a.set(
        ylabel=r"$CYP1A1$ (log$_2$ change)",
        xticks=[0, 1, 2],
        xticklabels=["1", "10", "100"],
        ylim=(-4.65, 10.54),
        xlabel="Nominal concentration (µM)",
        yticks=[-4, -2, 0, 2, 4, 6, 8, 10],
    )
    a.legend(
        [pat.Patch(fc=v, ec=K, lw=0.28, alpha=0.88) for v in cols],
        ["Inactive (609)", "Active (108)"],
        loc="lower center",
        bbox_to_anchor=(0.43, 1.04),
        ncol=2,
        columnspacing=1.3,
        handlelength=1.4,
    )
    p.panel(53.51, 122.21, "g")
    n = tab("g")
    s = tab("g_summary")
    a = p.axes(65.24, 128.75, 44.65, 40.15)
    col = [ocean, aqua]
    for j, key in enumerate(["both", "single"]):
        q = n[n.subset == key]
        gain = s[s.subset == key].gain.item()
        a.hist(
            q.gain, bins=np.arange(-0.112, 0.173, 0.0065), fc=col[j], edgecolor="none", alpha=0.63
        )
        a.axvline(gain, c=col[j], lw=1.04, ls=(0, (3.0, 2.2)))
    a.set(
        xticks=[-0.1, 0, 0.1],
        xlim=(-0.121, 0.178),
        ylabel="No. of matched gene sets",
        xlabel="Change in AUROC over QSAR",
    )
    a.legend(
        [pat.Patch(fc=c, ec="none", alpha=0.7) for c in col],
        ["Shared (717)", "HepaRG only (282)"],
        loc="lower center",
        bbox_to_anchor=(0.47, 1.04),
        ncol=2,
        columnspacing=1.36,
        handlelength=1.23,
    )
    a.set_ylim(0, a.get_ylim()[1] * 1.02)
    a.text(0.122, 0.68 * a.get_ylim()[1], "AhR\ngenes", ha="center", va="center", fontsize=6.01)
    p.panel(112.59, 122.21, "h")
    a = p.axes(133.81, 128.75, 37.14, 40.15)
    keys = [
        "set",
        "CYP1A1",
        "CYP1B1",
        "landmark_imputed",
        "omit_TIPARP_imputed",
        "structure_imputed",
        "PR_imputed",
        "LDM_imputed",
        "DIC_imputed",
    ]
    lab = [
        "Four genes",
        r"$CYP1A1$",
        r"$CYP1B1$",
        "969 genes",
        "968 genes",
        "Structure",
        "PRnet",
        "LDM",
        "DeepICER",
    ]
    d = (
        table("ahr_controls.tsv")
        .query('context=="HepaRG" and subset=="single"')
        .set_index("arm")
        .loc[keys]
    )
    assert d.n.eq(282).all()
    p.data("h", d.reset_index())
    vzero(a)
    y = np.array([9, 8, 7, 5.6, 4.6, 3.6, 2.0, 1.0, 0.0])
    for j, k in enumerate(["Whole"] * 3 + ["M"] * 2 + ["Q"] + ["V"] * 3):
        r = d.iloc[j]
        whisker(a, r.gain, y[j], r.gain_lo, r.gain_hi, gcol[k], ms=3.51, lw=0.49, cap=1.19)
    a.set(
        ylim=(-0.5, 9.5),
        yticks=y,
        yticklabels=lab,
        xlim=(-0.093, 0.229),
        xticks=[-0.05, 0, 0.05, 0.1, 0.15, 0.2],
        xlabel="Change in AUROC over QSAR",
    )
    a.set_title("HepaRG only ($n$ = 282)", pad=4.0)
    a.tick_params(axis="y", length=0, pad=2.3)
    a.spines.left.set_visible(False)


def main():
    src = data()
    tab = lambda name: pd.read_table(src / (name + ".tsv"))
    p = Plate("Fig6", 177.82)
    settings(p, tab)
    dose(p, tab)
    stress(p, tab)
    ahr(p, tab)
    p.save()


if __name__ == "__main__":
    main()
