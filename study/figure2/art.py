"""Print-scale primitives for the numerical plots. The data axes and page use millimetres, type and strokes use points."""

import os, sys, math, json
from pathlib import Path as File
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mc
from matplotlib import patches as pat
from matplotlib.path import Path
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from matplotlib import font_manager
from matplotlib.textpath import TextPath
from matplotlib.patches import FancyArrowPatch
from functools import lru_cache

W = File(__file__).resolve().parent
F = S = W / "proofs"
F.mkdir(exist_ok=True)


def data(fig, panel):
    return pd.read_table(
        W / "source" / ("Fig" + str(fig)) / (panel + ".tsv"), float_precision="round_trip"
    )


mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 8,
        "text.color": "#202632",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.48,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": "VC-QSAR",
        "pdf.compression": 6,
        "path.simplify": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.dash_capstyle": "butt",
        "lines.dash_joinstyle": "round",
        "text.kerning_factor": 0,
        "text.hinting": "none",
    }
)
INK = "#202632"
TEXT = "#35404D"
DIM = "#526070"
AXIS = "#465468"
GRID = "#CAD4DE"
HAIR = "#E0E7ED"
PALE = "#F1F5F8"
LIGHT = "#F7F9FB"
white = "#FFFFFF"
Q = "#336794"
Q0 = "#A8C9ED"
Q1 = "#24537E"
V = "#087967"
V0 = "#95DDC6"
V1 = "#006558"
M = "#794B96"
M0 = "#D3B6E6"
M1 = "#643E80"
H = "#B84936"
H0 = "#F9B09C"
H1 = "#AA412F"
B = "#594C9F"
B0 = "#B7AFF0"
B1 = "#514490"
OR = "#A05A1A"
OR0 = "#F9C78D"
Y = "#ECC44C"
GOLD = "#865311"
PR = "#00766D"
LDM = "#3562A0"
DIC = "#AB5020"
modcolor = {"PR": PR, "LDM": LDM, "DIC": DIC, "Mean": DIM, "Plate": M, "kNN": DIM, "Ridge": DIM}
panelcolor = {"HepaRG": (H, H0), "MCF7": (B, B0)}
hs = {"HepaRG": "H", "MCF7": "F"}
cellname = {"HepaRG": "HepaRG", "MCF7": "MCF-7"}
celldes = {"HepaRG": "HepaRG, 24 h", "MCF7": "MCF-7, 6 h"}
labels = {"ERa": "ERα", "LDH": "LDH", "Ames": "Ames", "ARE": "ARE", "MMP": "MMP", "AhR": "AhR"}
full = {
    "ERa": "ERα activation",
    "LDH": "LDH release",
    "Ames": "Ames test",
    "ARE": "ARE activation",
    "MMP": "MMP loss",
    "AhR": "AhR activation",
}
mods = {
    "PR": "PRnet",
    "LDM": "LDM",
    "DIC": "DeepICER",
    "M": "Measured",
    "V": "Predicted",
    "RPR": "PRnet",
    "RLDM": "LDM",
    "RDIC": "DeepICER",
    "Plate": "Plate split",
    "Mean": "Mean",
    "kNN": "1-NN",
    "Ridge": "Ridge",
    "sMean": "Mean",
    "sRidge": "Ridge",
    "CG": "CellGemma",
    "LoRA": "CellGemma + LoRA",
    "CPA": "chemCPA",
    "LPM": "LPM",
    "sLPM": "Scaled LPM",
    "ExPO": "ExPO",
    "PN": "PerturbNet",
    "WAVE": "WAVE",
    "XP": "XPert",
    "MDCP": "MultiDCP",
    "Zero": "No change",
    "Q": "QSAR",
    "QS": "QSAR stack",
    "QB": "Extended stack",
    "MMP": "MMP",
    "DCE": "DeepCE",
    "sL": "DeepCE + scLong",
    "TSG": "TranSiGen",
    "DMP": "D-MPNN",
    "KNN": "k-NN",
    "RF": "RF",
    "LR": "Logistic",
    "SVM": "SVM",
}
ord7 = ["RPR", "RLDM", "RDIC", "CPA", "ExPO", "LPM", "CG"]


def blend(a, b, amount=0.5):
    return mc.to_hex((1.0 - amount) * np.array(mc.to_rgb(a)) + amount * np.array(mc.to_rgb(b)))


def pal(c, a=0.5):
    return blend(white, c, a)


# Use a light, chromatic wash under a distinct fine contour. In transparent vector
# artwork, keep fill and stroke separate so aligned symbols darken where they meet.
pigments = {
    Q0: "#528FE6",
    V0: "#19BBA9",
    M0: "#B371DB",
    H0: "#FF775D",
    B0: "#796DE7",
    OR0: "#FFA83C",
}


def wash(c, amount=0.48):
    return mc.to_rgba(pigments.get(c, c), amount)


def soft(c, a=0.82):
    return mc.to_rgba(c, a)


def layer(fc, ec, lw, a):
    if isinstance(fc, str) and fc in pigments and ec is not None and ec != "none":
        return wash(fc, a), soft(ec, 0.77), max(0.34, lw * 0.87)
    return fc, ec, lw


def lum(color):
    x = np.array(mc.to_rgb(color))
    return np.array([0.2126, 0.7152, 0.0722]) @ np.where(
        x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4
    )


def contrast(a, b):
    k, l = sorted([lum(a) + 0.05, lum(b) + 0.05])
    return l / k


def over(bg):
    return INK if contrast(INK, bg) >= 4.5 else (white if contrast(white, bg) >= 4.5 else "#000000")


def fmt(x, n=2, sign=False, trim=False):
    if pd.isna(x):
        return "–"
    z = round(x, n)
    result = format(abs(z), "." + str(n) + "f")
    if trim and "." in result:
        result = result.rstrip("0").rstrip(".")
    return ("−" if z < 0 else "+" if sign and z > 0 else "") + result


def val(x):
    return fmt(x, 2, False, True)


def axis_fmt(x):
    return "0" if abs(x) < 1e-9 else fmt(x, 2)


def rgbmap(name, colors):
    return mc.LinearSegmentedColormap.from_list(name, colors, N=511)


signed = rgbmap("signed", ["#416FA9", "#90B8DF", "#FBFAF9", "#F6B29F", "#DF604E"])
delta = rgbmap(
    "gain", ["#B74847", "#F5A799", "#FFDDD2", "#FBFBF9", "#C4ECDE", "#70CAB3", "#007969"]
)
utility = rgbmap("utility", ["#D27761", "#F9C6B4", "#FBFAF9", "#BFD3ED", "#638ABD"])
intensity = rgbmap("intensity", ["#F5F7FA", "#BCDCE7", "#67BFC5", "#25888C", "#174E68"])


def colormap(cm, x, a=-1, b=1):
    return mc.to_hex(cm(float(np.clip((x - a) / (b - a), 0.0, 1.0))))


def scale(aa, bb, minimum, maximum):
    return lambda x: aa + (np.asarray(x) - minimum) * (bb - aa) / (maximum - minimum)


def shade(a, x, l, r):
    return blend(white, a, np.clip((x - l) / (r - l), 0.0, 1.0))


def cut(x, y, n):
    return np.linspace(x, y, n + 1)[:-1] + (y - x) / n * 0.5


def levels(x, y, values):
    return dict(zip(values, cut(x, y, len(values))))


class Page:
    def __init__(self, name, h, w=174.0, supp=False):
        self.h = h
        self.w = w
        self.name = name
        self.dir = S if supp else F
        assert w <= 174 and h <= 234
        self.fig = plt.figure(figsize=(w / 25.4, h / 25.4), dpi=200)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.set_axis_off()
        self.ax.set_aspect("equal", adjustable="box")
        self.labels = []
        self.source = {}
        self.shapes = []

    def data(self, key, df):
        if isinstance(df, (dict, list, tuple)):
            df = pd.DataFrame(df)
        assert key not in self.source, key
        self.source[key] = df.copy()

    def txt(
        self,
        x,
        y,
        s,
        z=8.0,
        c=INK,
        b=False,
        ha="center",
        va="center",
        rot=0,
        it=False,
        bg=white,
        qa=True,
        level=10,
        spacing=1.02,
    ):
        assert z >= getattr(self, "min_type", 7.35), (s, z)
        result = self.ax.text(
            x,
            y,
            str(s),
            fontsize=z,
            fontweight="bold" if b else "normal",
            color=c,
            ha=ha,
            va=va,
            fontstyle="italic" if it else "normal",
            rotation=rot,
            rotation_mode="anchor",
            zorder=level,
            linespacing=spacing,
            clip_on=False,
            parse_math=False,
        )
        self.labels.append((result, qa, bg))
        return result

    def lt(self, x, y, s, *args, **kw):
        return self.txt(x, y, s, *args, ha="left", **kw)

    def rt(self, x, y, s, *args, **kw):
        return self.txt(x, y, s, *args, ha="right", **kw)

    def panel(self, x, y, letter, title=None):
        self.lt(x, y - 0.12, letter, 11.6, "#161C26", True)
        if title:
            self.lt(x + 5.2, y, title, 9.1, INK, True)

    def line(self, x, y, r, b, c=AXIS, lw=0.52, dash=None, level=3, round=True):
        assert lw >= getattr(self, "min_stroke", 0.3)
        q = self.ax.plot(
            [x, r],
            [y, b],
            color=c,
            lw=lw,
            solid_capstyle="round" if round else "butt",
            zorder=level,
            clip_on=False,
        )[0]
        if dash:
            q.set_dashes(dash)
        return q

    def polyline(self, x, y, c=AXIS, lw=0.6, dash=None, level=4):
        q = self.ax.plot(x, y, lw=lw, color=c, zorder=level, clip_on=False)[0]
        if dash:
            q.set_dashes(dash)
        return q

    def area(self, x, y, v, c, edge="none", lw=0.35, level=1):
        return self.ax.fill_between(x, y, v, facecolor=c, edgecolor=edge, lw=lw, zorder=level)

    def polygon(self, x, y, c, edge="none", lw=0.35, level=1):
        c, edge, lw = layer(c, edge, lw, 0.45)
        return self.ax.fill(x, y, facecolor=c, edgecolor=edge, lw=lw, zorder=level, clip_on=False)

    def rect(self, x, y, w, h, c, edge="none", lw=0.4, r=0, level=1):
        assert min(w, h) >= 0
        c, edge, lw = layer(c, edge, lw, 0.45)
        if r:
            obj = pat.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=" + str(r),
                facecolor=c,
                edgecolor=edge,
                linewidth=lw,
                zorder=level,
                clip_on=False,
            )
        else:
            obj = pat.Rectangle(
                (x, y), w, h, linewidth=lw, edgecolor=edge, facecolor=c, clip_on=False, zorder=level
            )
        self.ax.add_patch(obj)
        return obj

    def arc(self, coords, c=AXIS, lw=0.62, level=3):
        path = Path(coords, [Path.MOVETO] + [Path.CURVE4] * 3 * (len(coords) // 3))
        return self.ax.add_patch(
            pat.PathPatch(
                path, facecolor="none", edgecolor=c, linewidth=lw, clip_on=False, zorder=level
            )
        )

    def arrow(self, x, y, r, b, c=AXIS, lw=0.6, sz=5.8, level=4):
        p = FancyArrowPatch(
            (x, y),
            (r, b),
            arrowstyle="-|>",
            mutation_scale=sz,
            shrinkA=0,
            shrinkB=0,
            fc=c,
            ec=c,
            lw=lw,
            clip_on=False,
            zorder=level,
        )
        return self.ax.add_patch(p)

    def mark(self, x, y, fc, edge=None, ms=4.3, marker="o", lw=0.65, level=6):
        if not edge:
            edge = fc
        fc, edge, lw = layer(fc, edge, lw, 0.60)
        return self.ax.plot(
            x,
            y,
            linestyle="None",
            marker=marker,
            mec=edge,
            mfc=fc,
            ms=ms,
            mew=lw,
            zorder=level,
            clip_on=False,
        )[0]

    def save(self):
        out = F / self.name
        self.fig.savefig(out.with_suffix(".pdf"))
        self.fig.savefig(out.with_suffix(".svg"))
        self.fig.savefig(out.with_suffix(".png"), dpi=200)
        plt.close(self.fig)
        print(out)
