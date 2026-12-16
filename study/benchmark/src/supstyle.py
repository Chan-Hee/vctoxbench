"""Shared functions for reporting uncertainty, numerical matrices and small multiples."""

from journal import *
from matplotlib.colorbar import ColorbarBase
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter
from matplotlib import patheffects


def page(i, h):
    return Plate("FigS" + str(i), h, supp=True)


def vtitle(p, x, y, s):
    p.label(x, y, s, 6.47)


def sxlabel(ax, labels, rotation=43, size=5.8):
    ax.set_xticks(
        np.arange(len(labels)),
        labels,
        ha="right" if rotation else "center",
        rotation=rotation,
        rotation_mode="anchor",
        fontsize=size,
    )


def ylist(ax, labels, limit=True, length=0, pad=2.42, size=5.89):
    y = np.arange(len(labels))[::-1]
    ax.set_yticks(y, labels, fontsize=size)
    if limit:
        ax.set_ylim(-0.5, len(labels) - 0.5)
    ax.tick_params(axis="y", length=length, pad=pad)
    ax.spines.left.set_visible(False)
    return y


def legend(
    a, marks, labels, col=None, x=0.5, y=1.054, lh=0.85, cw=1.25, z=5.93, loc="lower center", **kw
):
    return a.legend(
        marks,
        labels,
        ncol=col or len(marks),
        loc=loc,
        bbox_to_anchor=(x, y),
        borderaxespad=0.0,
        handlelength=lh,
        columnspacing=cw,
        fontsize=z,
        **kw,
    )


def ramp(p, x, y, w, h, cm, norm, ticks, labels=None, title=None, orientation="horizontal"):
    a = p.axes(x, y, w, h)
    q = ColorbarBase(a, cmap=cm, norm=norm, orientation=orientation, ticks=ticks)
    q.outline.set_visible(False)
    q.ax.tick_params(length=1.5, pad=1.2, width=0.22, labelsize=5.6)
    q.ax.minorticks_off()
    if labels is None:
        labels = [fmt0(v) for v in ticks]
    q.set_ticklabels(labels)
    if title:
        q.set_label(title, fontsize=6.14, labelpad=1.79)
    return a


def adaptive_color(c):
    return K if lum(c) > 0.179 else white


def show_matrix(
    ax,
    arr,
    columns,
    rows,
    norm,
    cmap,
    fmtfn=None,
    yticksize=5.82,
    xticksize=5.8,
    annot_size=5.6,
    ydivisions=(),
    xdivisions=(),
    rotation=0,
    top=False,
    pad=2.4,
    missing="–",
    stroke=0,
):
    a = np.asarray(arr, dtype=float)
    nr, nc = a.shape
    assert len(rows) == nr and len(columns) == nc
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    xx, yy = np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5
    ax.pcolormesh(
        xx,
        yy,
        a,
        cmap=cmap,
        norm=norm,
        edgecolors="white" if stroke else "face",
        linewidth=stroke or 0.062,
    )
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks(np.arange(nr), rows, fontsize=yticksize)
    ax.set_xticks(
        np.arange(nc),
        columns,
        fontsize=xticksize,
        rotation=rotation,
        rotation_mode="anchor",
        ha=("left" if top else "right") if rotation else "center",
    )
    ax.tick_params(length=0, pad=pad)
    if top:
        ax.xaxis.tick_top()
    for v in ydivisions:
        ax.axhline(v - 0.5, color="white", lw=1.28)
    for v in xdivisions:
        ax.axvline(v - 0.5, color="white", lw=1.28)
    for i, j in np.ndindex(a.shape):
        v = a[i, j]
        if np.isnan(v):
            if missing:
                ax.text(
                    j, i, missing, ha="center", va="center", fontsize=annot_size, color="#858585"
                )
        elif fmtfn:
            label = fmtfn(v)
            if label:
                ax.text(
                    j,
                    i,
                    label,
                    fontsize=annot_size,
                    va="center",
                    ha="center",
                    color=adaptive_color(cmap(norm(v))),
                )
    return ax


def tabular_groups(ax, x, centres, names, base=-0.16, width=1.0, gap=0.06, fontsize=6.16):
    t = blended_transform_factory(ax.transData, ax.transAxes)
    for i, (loc, title) in enumerate(zip(centres, names)):
        w = width[i] if isinstance(width, (list, np.ndarray, tuple)) else width
        ax.plot(
            [loc - w / 2, loc + w / 2],
            [base, base],
            lw=0.26,
            color="black",
            clip_on=False,
            transform=t,
        )
        ax.text(
            loc,
            base - gap,
            title,
            transform=t,
            ha="center",
            va="bottom" if base > 1 else "top",
            fontsize=fontsize,
        )


def paired_points(ax, values, ys, col, marker="o", other="white", ms=3.69):
    for y, (a, b) in zip(ys, values):
        ax.plot([a, b], [y, y], lw=0.56, c=col)
        for j, v in enumerate([a, b]):
            ax.plot(
                v,
                y,
                marker=marker,
                ms=ms,
                mfc=col if j else other,
                mec=col,
                mew=0.58,
                ls="",
                zorder=4,
            )


def no_title(a, s):
    a.set_title(s, pad=3.13)
