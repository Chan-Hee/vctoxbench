"""Co-activity of the two stress assays."""

from journal import *
from scipy.stats import spearmanr


def association(p, ax, tag, which, first=True, meta=True, compact=False):
    def select(key):
        t = table("paired_pathway_" + key + ".tsv")
        return t[
            (t.cell == "MCF7")
            & (t.population == "shared")
            & (t.comparison == which)
            & (t.source == "Whole")
            & (t.level == 8)
        ].copy()

    t = select("contrasts")
    b = select("lines")
    stats = select("similarity")
    q = stats.iloc[0]
    assert len(t) == 62 and abs(spearmanr(t.ARE, t.MMP).statistic - q.spearman) < 1e-12
    p.data(tag, t)
    p.data(tag + "_trend", b)
    p.data(tag + "_correlation", stats)
    c = orange if first else sea
    line_ci(ax, b.x, b.fit, b.fit_lo, b.fit_hi, c, alpha=0.33 if first else 0.18, lw=1.03)
    sns.scatterplot(
        data=t,
        x="ARE",
        y="MMP",
        s=7.45,
        color="black",
        alpha=0.7,
        linewidth=0,
        edgecolor="none",
        legend=False,
        zorder=3,
        ax=ax,
    )
    ax.set(
        xlim=(-1.38, 1.41),
        ylim=(-1.59, 1.68),
        xticks=np.arange(-1, 1.1, 0.5),
        yticks=np.arange(-1.5, 1.6, 0.5),
        xlabel="ARE assay (active − inactive, s.d.)",
        ylabel="MMP assay (active − inactive, s.d.)",
    )
    if meta:
        ax.set_title(
            "All compounds ($n$ = 582)" if first else "Excluding dual actives ($n$ = 521)", pad=4.0
        )
    ax.text(
        0.036,
        0.941 if compact else 0.917,
        ("ρ = " if compact else "Spearman ρ = ") + fmt(q.spearman, 2),
        transform=ax.transAxes,
        fontsize=6.12,
        ha="left",
        va="top",
    )
    a = t.set_index("signature")
    if first:
        notes = [
            ("TNFA_SIGNALING_VIA_NFKB", "TNFα via NF-κB", 0.66, 1.46, "right"),
            ("E2F_TARGETS", "E2F targets", -0.58, -1.18, "left"),
            ("G2M_CHECKPOINT", "G2/M checkpoint", -1.32, -0.32, "left"),
            ("HYPOXIA", "Hypoxia", 0.64, 0.99, "right"),
        ]
    else:
        notes = [
            ("TNFA_SIGNALING_VIA_NFKB", "TNFα via NF-κB", 0.77, 1.38, "left"),
            ("E2F_TARGETS", "E2F targets", -0.66, -1.02, "right"),
            ("G2M_CHECKPOINT", "G2/M checkpoint", -1.32, 0.265, "left"),
            ("HYPOXIA", "Hypoxia", 0.90, 0.78, "left"),
        ]
    if compact:
        pos = (
            [
                (0.715, 1.49, "right"),
                (-0.51, -1.26, "left"),
                (-1.305, 0.28, "left"),
                (0.59, 1.017, "right"),
            ]
            if first
            else [
                (0.21, 1.44, "right"),
                (-1.30, -1.19, "left"),
                (-1.31, 0.779, "left"),
                (0.808, 0.765, "left"),
            ]
        )
        notes = [
            (note[0], note[1].replace("G2/M checkpoint", "G2/M\ncheckpoint"), *place)
            for note, place in zip(notes, pos)
        ]
    for key, label, x, y, ha in notes:
        t = a.loc[key]
        connect(ax, label, t.ARE, t.MMP, x, y, ha=ha, size=5.8 if compact else 6.0)
    sns.despine(ax=ax)


if __name__ == "__main__":
    p = Plate("StudyScatter", 63.0)
    for i, v in enumerate(["all", "exclusive"]):
        p.panel(1.0 + 87 * i, 3.16, "ab"[i])
        association(p, p.axes(14.2 + 87 * i, 7.4, 68.6, 45.0), "ab"[i], v, i == 0)
    p.save(False)
