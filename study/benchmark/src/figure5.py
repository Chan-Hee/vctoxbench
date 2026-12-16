"""Test whether pathway rankings transfer to other genes, other plates and other assays."""

from journal import *
from matplotlib.patches import Patch
from matplotlib.colors import Normalize
from matplotlib.colorbar import ColorbarBase
from matplotlib.cm import ScalarMappable


def grids(p):
    p.panel(0.65, 2.91, "a")
    p.panel(95.65, 2.91, "b")
    models = ["M2shared", "M2", "ExPO"]
    z = table("signature_grid.tsv")
    z = z.loc[(z.cell == "combined") & z.source.isin(models)].copy()
    assert len(z) == 300 and z.conditional_draws.eq(2000).all()
    p.data("a", z[z.source != "ExPO"])
    p.data("b", z[z.reference == 10])
    names = ["Shared replicate", "Separate replicates", "ExPO"]
    cm = mpl.colormaps.get_cmap("RdBu_r")
    norm = mpl.colors.AsinhNorm(linear_width=0.14, vmin=-1.0, vmax=1.0)
    for j, (model, name) in enumerate(zip(models[:2], names)):
        t = z[z.source == model]
        mat = t.pivot(index="reference", columns="landmark", values="lift").values
        a = p.axes(11.32 + 36.65 * j, 8.51, 32.6, 32.6)
        assert 0.5 < mat.min() < mat.max() < 2.0
        x = np.arange(11) + 0.5
        a.pcolormesh(
            x,
            x,
            np.log2(mat),
            norm=norm,
            cmap=cm,
            edgecolors="face",
            linewidth=0.08,
            rasterized=False,
        )
        a.set(
            xticks=[1, 3, 5, 7, 10],
            yticks=[1, 3, 5, 7, 10],
            xlabel="Landmark decile",
            ylabel="Reference decile" if j == 0 else "",
        )
        a.tick_params(length=1.7, pad=1.17)
        if j:
            a.set_yticklabels([])
        a.set_title(name, pad=4.01)
    ax = p.axes(82.15, 10.48, 2.24, 28.61)
    sc = ColorbarBase(
        ax,
        norm=norm,
        cmap=cm,
        orientation="vertical",
        ticks=np.log2([0.5, 0.7, 0.9, 1, 1.1, 1.4, 2]),
    )
    sc.outline.set_visible(False)
    sc.ax.tick_params(length=1.55, pad=1.47, width=0.23)
    sc.ax.set_yticklabels(["0.5", "0.7", "0.9", "1", "1.1", "1.4", "2"])
    sc.ax.minorticks_off()
    sc.set_label("Observed / expected", fontsize=6.09, labelpad=1.58)
    cols = [orange, ocean, sea]
    a = p.axes(109.24, 8.51, 62.12, 32.6)
    hzero(a, 10, c="#676767", lw=0.44)
    for k, (model, col) in enumerate(zip(models, cols)):
        d = z[(z.source == model) & (z.reference == 10)].sort_values("landmark")
        line_ci(
            a,
            d.landmark,
            100 * d.conditional,
            100 * d.conditional_lo,
            100 * d.conditional_hi,
            col,
            alpha=0.23,
            lw=0.91,
            z=3 + k,
            marker="o",
            ms=2.96,
        )
    a.set(
        xticks=range(1, 11),
        yticks=[5, 10, 15, 20],
        ylim=(4, 21),
        xlim=(0.7, 10.31),
        xlabel="Landmark decile",
        ylabel="In top reference decile (%)",
    )
    a.legend(
        [linekey(v, mark="o", ms=2.87) for v in cols],
        names,
        loc="lower center",
        bbox_to_anchor=(0.47, 1.049),
        ncol=3,
        handlelength=1.14,
        columnspacing=1.14,
        fontsize=5.88,
    )


def specific(p):
    p.panel(0.65, 55.08, "c")
    v = table("signature_profiles.tsv").query(
        'cell=="combined" and footprint==500 and scope=="triplicate" and reference=="Comp1" and source in ["M2shared","M2"]'
    )
    assert len(v) == 124
    p.data("c", v)
    q = v.pivot(index="signature", columns="source", values="rho")
    a = p.axes(13.0, 60.27, 65.05, 45.02)
    hzero(a, lw=0.28)
    a.scatter(q.M2shared, q.M2, s=8.7, alpha=0.7, edgecolor="none", lw=0, color=K)
    a.set(
        xlim=(-0.29, 0.562),
        xticks=np.arange(-0.2, 0.51, 0.1),
        ylim=(-0.052, 0.259),
        yticks=np.arange(-0.05, 0.26, 0.05),
        ylabel="Separate replicates (ρ)",
        xlabel="Shared replicate (ρ)",
    )
    a.set_title("Agreement on disjoint genes", pad=3.6)
    a.yaxis.set_major_formatter(decimals())
    notes = [
        ("TNFA_SIGNALING_VIA_NFKB", "TNFα via NF-κB", 0.367, 0.231, "right"),
        ("G2M_CHECKPOINT", "G2/M checkpoint", 0.181, 0.203, "right"),
        ("E2F_TARGETS", "E2F targets", 0.531, 0.188, "right"),
        ("Hypoxia", "Hypoxia (PROGENy)", 0.537, -0.032, "right"),
        ("ANDROGEN_RESPONSE", "Androgen\nresponse", -0.248, 0.078, "left"),
        ("TNFa", "TNFα (PROGENy)", 0.126, 0.148, "right"),
    ]
    for key, label, x, y, ha in notes:
        r = q.loc[key]
        connect(a, label, r.M2shared, r.M2, x, y, ha=ha, size=5.77)


def recovery(p):
    p.panel(82.6, 55.08, "d")
    v = table("signature_recovery.tsv").query(
        'cell=="combined" and footprint==500 and scope=="triplicate" and reference=="Comp1" and collection=="All" and minimum==5'
    )
    keys = [
        "M2",
        "M1other",
        "ExPO",
        "TuneDIC",
        "kNN",
        "DIC",
        "Ridge",
        "CPA",
        "CG",
        "sL",
        "PR",
        "LPM",
        "LDM",
        "DCE",
    ]
    ids = [
        "Measured, two plates",
        "Measured, one plate",
        "ExPO",
        "DeepICER, tuned",
        "1-NN",
        "DeepICER",
        "Ridge",
        "chemCPA",
        "CellGemma",
        "DeepCE + scLong",
        "PRnet",
        "LPM",
        "LDM",
        "DeepCE",
    ]
    v = v.set_index("source").loc[keys]
    assert v.k.eq(62).all()
    p.data("d", v.reset_index())
    a = p.axes(106.47, 60.27, 65.21, 45.02)
    vzero(a)
    y = np.arange(len(v))[::-1]
    for i, (k, r) in enumerate(v.iterrows()):
        col = gcol["M"] if i < 2 else gray if k in ("kNN", "Ridge") else gcol["V"]
        whisker(a, r.rho, y[i], r.lo, r.hi, col, ms=3.67, cap=1.22, lw=0.51)
    a.set(
        ylim=(-0.68, len(v) - 0.32),
        yticks=y,
        yticklabels=ids,
        xlim=(-0.013, 0.0708),
        xticks=[-0.01, 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
        xlabel="Mean pathway rank correlation (ρ)",
    )
    a.xaxis.set_major_formatter(decimals())
    a.tick_params(axis="y", length=0, pad=2.15, labelsize=5.87)
    a.set_title("Independent reference plate", pad=3.6)
    a.spines.left.set_visible(False)


def compress(p):
    p.panel(0.65, 117.77, "e")
    v = table("signature_assay_macro.tsv").query(
        'cell=="combined" and mode=="Q" and source in ["M","V","Whole"]'
    )
    pcs = (
        table("signature_sensitivity_macro.tsv")
        .query(
            'cell=="combined" and mode=="Q" and kind=="PCA" and source in ["M","V","Whole"] and metric=="gain"'
        )
        .copy()
    )
    pcs["metric"] = "PC"
    pcs["draws"] = 5000
    w = pd.concat([v[v.metric.isin(["gain", "gene_gain"])], pcs[v.columns]], ignore_index=True)
    assert w.draws.eq(5000).all() and len(w) == 9
    p.data("e", w)
    a = p.axes(13.0, 123.04, 76.0, 37.32)
    cols = ["#B7B7B7", aqua, ocean]
    a.axhline(0, lw=0.28, c="black")
    for i, (v, col) in enumerate(zip(["gene_gain", "gain", "PC"], cols)):
        t = w[w.metric == v].set_index("source").loc[["V", "M", "Whole"]]
        x = np.arange(3) + 0.24 * (i - 1)
        a.bar(x, t["mean"], width=0.216, edgecolor="none", fc=col, linewidth=0, zorder=2)
        a.errorbar(
            x,
            t["mean"],
            yerr=[t["mean"] - t.lo, t.hi - t["mean"]],
            ecolor="#202020",
            capsize=1.51,
            capthick=0.48,
            fmt="none",
            elinewidth=0.45,
            zorder=3,
        )
    a.set(
        xlim=(-0.53, 2.53),
        xticks=[0, 1, 2],
        xticklabels=["Predicted\n969 genes", "Measured\n969 genes", "Measured\n18,917 genes"],
        ylim=(-0.011, 0.075),
        yticks=np.arange(0, 0.071, 0.02),
        ylabel="Change in AUROC over QSAR",
    )
    a.yaxis.set_major_formatter(decimals())
    a.legend(
        [Patch(fc=v, ec="none") for v in cols],
        ["Gene scores", "62 pathways", "62 principal components"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.49, 1.027),
        handlelength=1.42,
        columnspacing=1.17,
    )


def randomize(p):
    p.panel(93.4, 117.77, "f")

    def extract(f):
        return (
            table("signature_" + f + ".tsv")
            .query('cell=="combined" and mode=="Q" and source=="M"')
            .copy()
        )

    free = extract("assay_null").rename(columns={"mean_gain": "gain"})
    blocked = extract("matched_null")
    d = pd.concat([free.assign(control="any"), blocked.assign(control="expression matched")])
    assert d.assignment.eq(0).sum() == 2 and len(d) == 202
    true = d[d.assignment == 0].gain.values
    assert np.isclose(*true)
    p.data("f", d)
    a = p.axes(106.47, 123.04, 65.21, 37.32)
    for t, c in zip([free, blocked], [orange, sea]):
        x = t[t.assignment > 0].gain
        sns.kdeplot(
            x=x,
            fill=True,
            cut=1.3,
            alpha=0.39,
            linewidth=0.74,
            color=c,
            bw_adjust=1.03,
            ax=a,
            clip=(0, 0.044),
        )
        sns.rugplot(x=x, height=0.037, linewidth=0.33, alpha=0.6, color=c, ax=a)
    a.axvline(true[0], c=K, lw=0.85, ls=(0, (3.0, 2.0)))
    a.set(
        xlim=(0.002, 0.041),
        xticks=[0.01, 0.02, 0.03, 0.04],
        xlabel="Change in AUROC over QSAR",
        ylabel="Density",
    )
    a.set_ylim(0, a.get_ylim()[1] * 1.065)
    a.text(
        true[0] + 0.00082,
        a.get_ylim()[1] * 0.75,
        "Annotated\npathways",
        ha="left",
        va="center",
        fontsize=5.93,
    )
    a.xaxis.set_major_formatter(decimals())
    a.legend(
        [Patch(fc=to_rgba(c, 0.39), ec=c, lw=0.48) for c in (orange, sea)],
        ["Permuted genes", "Expression-matched"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.49, 1.027),
        columnspacing=1.27,
    )


def main():
    p = Plate("Fig5", 169.0)
    grids(p)
    specific(p)
    recovery(p)
    compress(p)
    randomize(p)
    p.save()


if __name__ == "__main__":
    main()
