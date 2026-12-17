"""Figure 2. Changes in toxicity prediction after adding a transcriptional response.
Run with Python from the directory containing the source_data folder.
"""

from pathlib import Path
import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797292800")
from journal import (
    Plate,
    gcol,
    whisker,
    vzero,
    hzero,
    decimals,
    labels,
    celldes,
)
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager

HERE = Path(__file__).resolve().parent
OUT = HERE / "proofs"
OUT.mkdir(exist_ok=True)
if (HERE / "fonts").exists():
    fontManager.ttflist[:] = [f for f in fontManager.ttflist if f.name != "Liberation Sans"]
for path in sorted((HERE / "fonts").glob("*.ttf")):
    fontManager.addfont(str(path))
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "text.color": "#0D1014",
        "axes.linewidth": 0.36,
        "axes.labelsize": 7.38,
        "axes.labelcolor": "#0D1014",
        "axes.titlesize": 7.35,
        "axes.titleweight": "regular",
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.width": 0.36,
        "ytick.major.width": 0.36,
        "xtick.major.pad": 1.75,
        "ytick.major.pad": 1.85,
        "legend.fontsize": 6.8,
        "savefig.transparent": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
# Model order follows the frozen predictors, followed by the five target-trained predictors.
FAMILIES = ["PR", "LDM", "DIC", "CPA", "ExPO", "LPM", "DCE", "CG"]
ASSAYS = ["LDH", "Ames", "ARE", "MMP", "AhR", "ERa"]
CELLS = ["HepaRG", "MCF7"]
V, M = gcol["V"], gcol["M"]
INK = "#0D1014"
EDGE = {V: "#157C74", M: "#304387"}


def read(name):
    return pd.read_table(HERE / "source_data" / (name + ".tsv"), float_precision="round_trip")


A = read("summary")
T = read("tasks")
D = read("selections")
A = A[A.reference == "reference"].set_index(["base", "method"])
T = T[T.reference == "reference"]
Q = "#6C7379"
EDGE[Q] = Q


def get(base, method):
    return (
        T[(T.base == base) & (T.method == method)]
        .set_index(["setting", "assay"])
        .loc[[(c, e) for c in CELLS for e in ASSAYS]]
    )


def key(p, x, y, colour, tag, mark="o", ms=3.84, fs=6.86):
    p.ax.plot(
        x,
        y,
        ls="",
        marker=mark,
        mfc="white" if colour == Q else colour,
        mec=EDGE[colour],
        mew=0.52 if colour == Q else 0.3,
        ms=ms,
        clip_on=False,
    )
    p.lt(x + 2.04, y, tag, fs, INK)


def heading(p, x, y, id, text):
    p.lt(x, y, id, 9.45, INK, True)
    if text:
        p.lt(x + 5.1, y + 0.15, text, 7.56, INK, True)


def forest(p):
    heading(p, 0.8, 2.95, "a", "Adding predicted RNA to QSAR across eight models")
    ticks = np.arange(8)
    tags = [
        "PRnet",
        "Perturbed-GE-LDM",
        "DeepICER",
        "chemCPA",
        "ExPO",
        "LPM",
        "DeepCE",
        "CellGemma E4B",
    ]
    ax = p.axes(34.1, 11.45, 51.9, 39.2)
    ax.set(
        xlim=(-0.0205, 0.0205),
        ylim=(7.5, -0.5),
        yticks=ticks,
        xticks=[-0.02, -0.01, 0, 0.01, 0.02],
        xlabel="Mean ΔAUROC",
    )
    ax.set_yticklabels(tags)
    ax.tick_params(axis="y", length=0, pad=3.55, labelsize=6.83)
    ax.xaxis.set_major_formatter(decimals())
    ax.spines.left.set_visible(False)
    vzero(ax)

    p.label(60.3, 8.60, "All 12 tasks", 7.03)
    sub = A.loc["Q"].loc[FAMILIES]
    whisker(
        ax,
        sub.delta.values,
        ticks,
        sub.lo.values,
        sub.hi.values,
        V,
        ms=4.37,
        m="o",
        lw=0.77,
        cap=1.62,
        edge=EDGE[V],
        ew=0.32,
    )
    for left, right, label in [(-0.42, 2.42, "Frozen"), (2.58, 7.42, "Fitted to RNA")]:
        yy = lambda val: 11.45 + (val + 0.5) / 8 * 39.2
        p.line(7.0, yy(left), 7.0, yy(right), "#474B50", 0.38)
        p.label(3.9, yy((left + right) / 2), label, 6.64, rot=90)
    data = T
    mat = data[(data.base == "Q") & data.method.isin(FAMILIES)].pivot(
        index="method", columns=["setting", "assay"], values="delta"
    )
    norm = mpl.colors.AsinhNorm(linear_width=0.008, vmin=-0.075, vmax=0.075)
    for j, cell in enumerate(CELLS):
        hx = p.axes(91.4 + 34.68 * j, 11.45, 33.84, 39.2)
        z = mat[cell].loc[FAMILIES, ASSAYS].values
        obj = hx.pcolormesh(
            np.arange(7) - 0.5,
            np.arange(9) - 0.5,
            z,
            cmap=mpl.colors.LinearSegmentedColormap.from_list(
                "blue_red",
                [
                    "#193F73",
                    "#4888B9",
                    "#99C5DC",
                    "#D5E9EF",
                    "#F8F8F6",
                    "#FBE0CE",
                    "#F3AB87",
                    "#DF6A57",
                    "#AC2735",
                ],
                N=512,
            ),
            norm=norm,
            edgecolors="face",
            linewidth=0.32,
            antialiased=False,
        )
        hx.set(ylim=(7.5, -0.5), xlim=(-0.5, 5.5))
        hx.set(yticks=[], xticks=ticks[:6], xticklabels=[labels[e] for e in ASSAYS])
        hx.tick_params(axis="x", length=0, labelsize=6.47, pad=2.3, labelrotation=45)
        hx.set_title(celldes[cell], fontsize=7.05, pad=4.55)
        xleft = 91.4 + 34.68 * j
        p.line(xleft, 10.69, xleft + 33.84, 10.69, SCREEN[cell], 0.92, round=False)
        for sp in hx.spines.values():
            sp.set_visible(False)
        hx.axhline(2.5, color="white", lw=0.7)
    cax = p.axes(161.00, 11.45, 2.09, 39.2)
    # Draw the smooth colour ramp at high resolution to prevent hairlines between vector cells.
    cax.imshow(
        np.broadcast_to(np.linspace(0.0, 1.0, 1350)[:,None], (1350,75)),
        cmap=obj.cmap,
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="none",
        origin="lower",
        extent=(0, 1, 0, 1),
    )
    cax.set(xticks=[], yticks=norm(np.array([-0.06, -0.015, 0, 0.015, 0.06])))
    cax.yaxis.tick_right()
    cax.tick_params(length=1.6, labelsize=6.15, pad=1.1)
    cax.set_yticklabels(["−0.06", "−0.015", "0", "0.015", "0.06"])
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_title("ΔAUROC", fontsize=6.47, pad=4.4)


# The same two screen colours identify the headings in a, the choices and bars in b, and the paired contrasts in c.
SCREEN = {"HepaRG": "#499BC1", "MCF7": "#EF9364"}
CELLNAME = {"HepaRG": "HepaRG", "MCF7": "MCF-7"}
SHORT = dict(
    zip(FAMILIES, ["PRnet", "LDM", "DeepICER", "chemCPA", "ExPO", "LPM", "DeepCE", "CellGemma"])
)
COUNTS = (
    D.groupby(["selected", "setting"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=FAMILIES, columns=CELLS)
)
RANK = COUNTS.sum(axis=1).sort_values(ascending=False, kind="stable").index.tolist()
GRAY = "#646A72"


def cell_key(p, x, y):
    for i, c in enumerate(CELLS):
        x0 = x + 22 * i
        p.mark(x0+1.62, y, SCREEN[c], "none", 4.89 if i==0 else 4.49, ("o","s")[i], 0)
        p.lt(x0 + 4.45, y, CELLNAME[c], 6.92, INK)


def selected(p, t):
    heading(p, 0.8, t + 3, "b", "Selection by validation gain over QSAR")
    cell_key(p, 110, t + 3.2)
    top = t + 12.5
    ht = 38.65
    ax = p.axes(21.6, top, 55.3, ht)
    counts = COUNTS.loc[RANK]
    y = np.arange(8)
    ax.set(xlim=(0, 27.8), ylim=(7.52, -0.52), yticks=y, xticks=np.arange(0, 26, 5))
    ax.set_yticklabels([SHORT[m] for m in RANK], fontsize=6.94)
    ax.set_xlabel("Number of selections")
    ax.tick_params(axis="y", length=0, pad=3.2)
    ax.set_title("Selections across 12 tasks (five folds each)", pad=3.8, fontsize=7.06)
    for i, (_, row) in enumerate(counts.iterrows()):
        for k, cell in enumerate(CELLS):
            sta = 0 if k == 0 else row.iloc[0]
            for a in range(int(row[cell])):
                loc = a + sta + 0.5
                ax.plot(loc, i, ("o","s")[k], mfc=SCREEN[cell], ms=(4.36,3.85)[k], mec="none")
        ax.text(
            row.sum() + 0.57,
            i,
            str(int(row.sum())),
            fontsize=6.83,
            ha="left",
            va="center",
            color=INK,
        )
    ax.spines.left.set_visible(False)
    ax = p.axes(94.7, top, 77.1, ht)
    rank = A.loc[("Q", "V8")]
    ax.set_title(
        f"Mean AUROC    QSAR {rank.base_auc:.3f}     QSAR + predicted RNA {rank.combined_auc:.3f}",
        pad=3.8,
        fontsize=7.06,
    )
    ax.set(
        xlim=(-0.55, 6.92),
        ylim=(-0.049, 0.025),
        xticks=np.r_[np.arange(6), 6.33],
        yticks=[-0.04, -0.02, 0, 0.02],
    )
    ax.axvline(5.63, color="#9EA4AC", lw=0.42)
    ax.errorbar(
        [6.33],
        [rank.delta],
        [[rank.delta - rank.lo], [rank.hi - rank.delta]],
        marker="D",
        ms=4.13,
        color="#3B444C",
        mew=0.63,
        elinewidth=0.91,
        capsize=1.9,
    )

    ax.set_xticklabels([labels[e] for e in ASSAYS] + ["Mean"], fontsize=6.9)
    ax.tick_params(axis="x", length=2.15, pad=2.6)
    ax.set_ylabel("ΔAUROC over QSAR")
    ax.yaxis.set_major_formatter(decimals(2))
    ax.axhline(0, c="#4F5358", lw=0.44, zorder=3)
    for k, c in enumerate(CELLS):
        z = get("Q", "V8").loc[c]
        ax.bar(
            np.arange(6) + (k - 0.5) * 0.33, z.delta, width=0.304, color=SCREEN[c], lw=0, zorder=2
        )


PAIRED = (
    read("tasks")
    .query("base=='Q' and method=='M' and reference=='V8'")
    .set_index(["setting", "assay"])
    .loc[get("Q", "V8").index]
)


def paired(p, t):
    heading(p, 0.8, t + 3.0, "c", "RNA source (969 genes)")
    p.lt(42.60, t + 3.2, "Mean AUROC", 6.87, INK)
    key(p, 63.5, t + 3.2, V, f"Predicted {A.loc[('Q','V8')].combined_auc:.3f}", "o", 3.30)
    key(p, 88.9, t + 3.2, M, f"Measured {A.loc[('Q','M')].combined_auc:.3f}", "s", 4.12)
    top = t + 12.0
    ht = 54.8
    y = np.arange(12, dtype=float)
    y[6:] += 0.62
    y = np.r_[y, y[-1] + 1.65]
    lim = y[-1] + 0.67, -0.62

    def yy(i):
        return top + ht * (i - lim[1]) / (lim[0] - lim[1])

    for i, j, c in [(0, 5, "HepaRG"), (6, 11, "MCF7")]:
        p.line(5.35, yy(y[i] - 0.38), 5.35, yy(y[j] + 0.38), SCREEN[c], 1.08)
        p.label(2.47, yy((y[i] + y[j]) / 2), CELLNAME[c], 6.95, rot=90)
    u = get("Q", "V8")
    m = get("Q", "M")
    ax = p.axes(25.15, top, 43.1, ht)
    gap = p.axes(73.65, top, 43.1, ht)
    for k, a in enumerate((ax, gap)):
        a.set(ylim=lim, yticks=[])
        a.spines["left"].set_visible(False)
        a.xaxis.set_major_formatter(decimals(2))
        vzero(a, c="#81898E", lw=0.48)
        a.axhline((y[5] + y[6]) / 2, color="#B2BBC2", lw=0.36)
        a.axhline((y[11] + y[12]) / 2, color="#929DA9", lw=0.39)
        a.tick_params(axis="x", labelsize=6.39, pad=2.15)
    ax.set(xlim=(-0.08, 0.114), xticks=[-0.05, 0, 0.05, 0.10], yticks=y)
    ax.set_yticklabels(
        [f"{labels[e]} ({n:,})" for (_, e), n in zip(u.index, u.n)] + ["Mean"], fontsize=6.54
    )
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.tick_params(axis="y", length=0, pad=2.1)
    ax.set_xlabel("ΔAUROC")
    ax.set_title("Change from QSAR alone", pad=3.6, fontsize=7.0)
    for i, (x1, x2) in enumerate(
        zip(np.r_[u.delta, u.delta.mean()], np.r_[m.delta, m.delta.mean()])
    ):
        # Draw the circle last so both shapes remain visible when the estimates coincide.
        ax.plot([x1, x2], [y[i], y[i]], color="#929EAA", lw=0.84, zorder=1)
        for x, col, mark, ms in [(x2, M, "s", 4.12), (x1, V, "o", 3.30)]:
            ax.plot(
                x,
                y[i],
                marker=mark,
                mfc=col,
                ms=ms,
                mec=EDGE[col],
                mew=0.3,
                zorder=4,
                ls="none",
            )
    gap.set(xlim=(-0.08, 0.114), xticks=[-0.05, 0, 0.05, 0.10])
    gap.set_xlabel("Paired difference in AUROC")
    gap.set_title("Measured − predicted", fontsize=7.0, pad=3.6)
    z = PAIRED
    for k, cell in enumerate(CELLS):
        s = z.loc[cell]
        col = SCREEN[cell]
        whisker(
            gap,
            s.delta.to_numpy(),
            y[6 * k : 6 * (k + 1)],
            s.lo.to_numpy(),
            s.hi.to_numpy(),
            col,
            m="D",
            ms=3.41,
            lw=0.75,
            cap=1.55,
            edge=mpl.colors.to_hex(np.array(mpl.colors.to_rgb(col)) * 0.72),
            ew=0.31,
        )

    aver = read("summary").query("base=='Q' and reference=='V8' and method=='M'")
    whisker(
        gap,
        aver.delta.to_numpy(),
        y[-1:],
        aver.lo.to_numpy(),
        aver.hi.to_numpy(),
        "#3B444C",
        m="D",
        ms=3.93,
        edge="#3B444C",
        lw=0.91,
        cap=1.75,
        ew=0.32,
    )

    gap.text(
        float(aver.hi.iloc[0]) + 0.007,
        y[-1],
        f"{aver.delta.iloc[0]:+.3f}",
        fontsize=6.47,
        color="#262D36",
        ha="left",
        va="center",
    )


def strength(p, t):
    heading(p, 119.75, t + 3.0, "d", "Stronger QSAR baselines")
    ax = p.axes(132.6, t + 12, 38.75, 54.8)
    ax.set(
        xlim=(-0.23, 2.32),
        ylim=(-0.016, 0.052),
        xticks=[0, 1, 2],
        yticks=[-0.01, 0, 0.01, 0.02, 0.03, 0.04],
    )
    ax.set_ylabel("Mean ΔAUROC")
    ax.yaxis.set_major_formatter(decimals(2))
    hzero(ax)
    for m, col, mark in [("V8", V, "o"), ("M", M, "s")]:
        sub = A.xs(m, level="method").loc[["Q", "QS", "QS_full"]]
        ax.plot([0, 1, 2], sub.delta, color=col, lw=1.02)
        whisker(
            ax,
            np.arange(3),
            sub.delta.to_numpy(),
            sub.lo.to_numpy(),
            sub.hi.to_numpy(),
            col,
            orient="y",
            ms=4.26 if m == "V8" else 3.92,
            m=mark,
            lw=0.67,
            cap=1.54,
            edge=EDGE[col],
            ew=0.32,
        )
    ax.set_xticklabels(
        [s + f"\n({a:.3f})" for s, a in zip(["Single", "Ensemble", "All labels"], sub.base_auc)],
        linespacing=1.22,
    )
    ax.tick_params(axis="x", labelsize=6.31, pad=2.35)
    ax.set_title("QSAR (mean AUROC)", fontsize=7.03, pad=3.4)
    for j, row in enumerate(sub.itertuples()):
        ax.text(
            j + 0.1 if j == 0 else j - 0.13 if j == 2 else j,
            row.hi + 0.00165,
            f"{row.delta:+.3f}",
            color=EDGE[M],
            fontsize=6.53,
            ha="center",
            va="bottom",
        )


def draw():
    p = Plate("Fig2", 199.5)
    forest(p)
    selected(p, 61.8)
    paired(p, 123.25)
    strength(p, 123.25)
    return p



def publication_type(fig):
    """Set consistent lettering at the final two-column width."""
    fig.canvas.draw()
    for artist in fig.findobj(mpl.text.Text):
        size = artist.get_fontsize()
        if not artist.get_text().strip():
            continue
        if size<7.7:
            artist.set_fontsize(8.12 if artist.get_weight()=='bold' else 8.0)
        elif 7.2<=size<8:
            artist.set_fontsize(8.05 if artist.get_weight()=='bold' else 8.0)

def export(p):
    fig = p.fig
    publication_type(fig)
    fig.canvas.draw()
    fig.savefig(
        OUT / "Fig2.pdf", dpi=800,
        metadata={
            "Title": "Virtual cell predictions and toxicity screening",
            "Author": "Chanhee Lee and Jae Yong Ryu",
        },
    )
    fig.savefig(OUT / "Fig2.svg", dpi=800)
    fig.savefig(OUT / "Fig2.png", dpi=240)
    fig.savefig(OUT / "Fig2_print.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    export(draw())
