"""Line artwork and statistical plots at the final two-column size.
The graphs use Matplotlib and Seaborn. The absolute units only control figure composition.
"""

from art import *
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MaxNLocator, FixedLocator
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.transforms import blended_transform_factory
from matplotlib.patches import Polygon, Circle, Ellipse

# Source palettes documented in the analysis record. Use a single hue per quantity.
K = "#000000"
gray = "#858585"
light = "#C7C7C7"
DARK = "#4C4C4C"
persimmon = "#F1605D"
sea = "#009E73"
orange = "#F9AA74"
poppy = "#CD4071"
plum = "#721F81"
indigo = "#5C53A5"
navy = "#234E65"
darkteal = "#005659"
lilac = "#A059A0"
blue = "#3C78A8"
sand = "#F6CF71"
lavender = "#A5A5FF"
pink = "#C31A7D"
sunset = ["#F3E79B", "#FAC484", "#F8A07E", "#EB7F86", "#CE6693", "#A059A0", "#5C53A5"]
age = ["#A7C598", "#2A5F7B", "#353869"]
aqua = "#60B7AF"
ocean = "#5B6BA9"
butter = "#FAE2B6"
rose = "#F2AEB9"
ibd = ["#EDF8B1", "#7FCDBB", "#2C7FB8"]
gcol = {"Q": "#808080", "QS": navy, "V": "#4EAFA6", "M": "#495A9F", "Whole": pink}
cset = {"HepaRG": aqua, "MCF7": ocean}
kw = dict(
    font="Liberation Sans",
    context="paper",
    style="ticks",
    palette=[sea, orange, "#CC79A7", "#5890FF", "#56B4E9", indigo, lilac],
)
sns.set_theme(**kw)
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 6.5,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.cal": "Liberation Sans",
        "text.color": K,
        "axes.labelcolor": K,
        "axes.edgecolor": K,
        "axes.facecolor": "white",
        "axes.linewidth": 0.255,
        "axes.grid": False,
        "axes.titlesize": 6.55,
        "axes.titleweight": "normal",
        "axes.titlepad": 3.0,
        "axes.labelsize": 6.5,
        "axes.labelpad": 2.6,
        "xtick.labelsize": 5.85,
        "ytick.labelsize": 5.85,
        "xtick.color": K,
        "ytick.color": K,
        "xtick.major.width": 0.25,
        "ytick.major.width": 0.25,
        "xtick.major.size": 2.15,
        "ytick.major.size": 2.15,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.fontsize": 5.95,
        "legend.title_fontsize": 6.2,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 0.95,
        "legend.labelspacing": 0.32,
        "legend.handlelength": 1.56,
        "legend.frameon": False,
        "legend.borderpad": 0.22,
        "legend.borderaxespad": 0.28,
        "lines.linewidth": 0.79,
        "lines.markersize": 3.2,
        "lines.markeredgewidth": 0.35,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "VC-QSAR-2026",
        "pdf.compression": 6,
        "path.simplify": False,
        "text.hinting": "none",
        "text.kerning_factor": 0,
        "axes.unicode_minus": True,
    }
)


def fmt0(x, j=None):
    return ("%g" % round(float(x), 6)).replace("-", "−")


def decimals(n=2, zero=True):
    return FuncFormatter(lambda x, j: "0" if zero and abs(x) < 1e-10 else fmt(x, n))


def pointkey(col, ms=3.8, marker="o", mec="none", ew=0.28, alpha=1):
    return Line2D([], [], ls="", marker=marker, mfc=col, mec=mec, mew=ew, ms=ms, alpha=alpha)


def linekey(col, lw=0.95, ls="-", mark="", ms=2.8):
    return Line2D([], [], ls=ls, marker=mark, color=col, lw=lw, mec=col, mew=0, ms=ms)


def hzero(ax, v=0, c="#777777", lw=0.42):
    ax.axhline(v, c=c, lw=lw, zorder=0.6, ls=(0, (3.5, 2.85)))


def vzero(ax, v=0, c="#777777", lw=0.42):
    ax.axvline(v, c=c, lw=lw, zorder=0.6, ls=(0, (3.5, 2.85)))


def line_ci(ax, x, y, lo, hi, col, alpha=0.23, lw=0.93, marker=None, ms=2.65, z=2):
    ax.fill_between(x, lo, hi, facecolor=col, edgecolor="none", alpha=alpha, zorder=z - 1)
    ax.plot(x, y, color=col, marker=marker, ms=ms, mew=0, lw=lw, zorder=z)


def connect(ax, s, x, y, tx, ty, ha="left", size=5.95, color=K, offset=1.9):
    return ax.annotate(
        s,
        (x, y),
        xytext=(tx, ty),
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        arrowprops=dict(arrowstyle="-", lw=0.32, color="#444444", shrinkA=0.72, shrinkB=offset),
        zorder=7,
    )


def whisker(
    ax, x, y, lo, hi, c, orient="x", ms=3.65, m="o", lw=0.57, cap=1.3, edge="none", ew=0.32, z=3
):
    xy = np.asarray(x if orient == "x" else y)
    delta = np.stack([xy - np.asarray(lo), np.asarray(hi) - xy], axis=0)
    if np.any(delta < -1e-8) or np.ndim(xy) == 0:
        ax.plot(x, y, linestyle="none", color=c, marker=m, ms=ms, mec=edge, mew=ew, zorder=z)
        for a, b, l, r in zip(*map(np.atleast_1d, (x, y, lo, hi))):
            if orient == "x":
                ax.plot(
                    [l, r],
                    [b, b],
                    lw=lw,
                    color=c,
                    marker="|",
                    ms=2 * cap,
                    mec=c,
                    mew=lw,
                    zorder=z - 0.5,
                )
            else:
                ax.plot(
                    [a, a],
                    [l, r],
                    lw=lw,
                    color=c,
                    marker="_",
                    ms=2 * cap,
                    mec=c,
                    mew=lw,
                    zorder=z - 0.5,
                )
        return
    h = ax.errorbar(
        x,
        y,
        **{orient + "err": np.maximum(delta, 0)},
        fmt=m,
        linestyle="none",
        color=c,
        ms=ms,
        ecolor=c,
        elinewidth=lw,
        capsize=cap,
        capthick=lw,
        zorder=z,
    )
    h.lines[0].set_markeredgecolor(edge)
    h.lines[0].set_markeredgewidth(ew)
    for bar in h[1]:
        bar.set_markeredgewidth(lw)
    return h


class Plate(Page):
    min_type = 5.45
    min_stroke = 0.2

    def __init__(self, name, h, w=174.0, supp=False):
        super().__init__(name, h, w, supp)
        self.ax.set_zorder(12)
        self.ax.patch.set_visible(False)

    def label(self, x, y, s, z=6.45, c=K, ha="center", **kwargs):
        return self.txt(x, y, s, z, c, ha=ha, **kwargs)

    def panel(self, x, y, letter):
        return self.lt(x, y, letter, 8.65, K, True)

    def axes(self, l, t, w, h, show=True):
        ax = self.fig.add_axes([l / self.w, 1 - (t + h) / self.h, w / self.w, h / self.h])
        if not show:
            ax.axis("off")
        ax.xaxis.set_major_formatter(FuncFormatter(fmt0))
        ax.yaxis.set_major_formatter(FuncFormatter(fmt0))
        return ax

    def point(self, x, y, s, c, ms=3.7, m="o", z=6.02):
        self.mark(x, y, c, "none", ms, m, 0)
        self.label(x + 1.72, y, s, z, ha="left")
