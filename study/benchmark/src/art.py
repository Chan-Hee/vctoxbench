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
from hashlib import sha256


def select_liberation_sans():
    """Resolve duplicate system installations consistently across new font caches."""
    preferred = {
        "eb68deec6cd2c9305820e1807813d19063f6c854786f9afb23a254173841f7c8",
        "d008adbbb7f0b6991e8172883bcd540b4b1e76a455b3308fc836ad5b61fa2ab1",
        "1d1c68c5d13017777fcc96059dcca36f9720d3c3702de417bdd56d87fe493ec4",
        "9a2f432ebcc7618b6388a4d64ebf46d0bbf652270cc48f1e67ac8e8088ecb2e8",
    }
    fonts = font_manager.fontManager.ttflist
    candidates = []
    for font in fonts:
        if font.name != "Liberation Sans":
            continue
        path = File(font.fname)
        if not path.is_file():
            continue
        fingerprint = sha256(path.read_bytes()).hexdigest()
        # If the reference files are absent, prefer the second-generation face.
        priority = (fingerprint not in preferred, "liberation2" not in str(path), str(path))
        candidates.append((priority, font))
    if not candidates:
        raise RuntimeError(
            "Install the Liberation Sans family (fonts-liberation2) and refresh the Matplotlib font cache."
        )
    ordered = [font for _, font in sorted(candidates, key=lambda t: t[0])]
    fonts[:] = ordered + [f for f in fonts if f.name != "Liberation Sans"]
    font_manager.fontManager._findfont_cached.cache_clear()


select_liberation_sans()
from matplotlib.patches import FancyArrowPatch
from functools import lru_cache
from base import W, P, MS, A, C, DD, cells, eps, ids, pos, ranked_delta

dest = File(os.environ.get("DM", W / "deliverables"))
F = dest / "Figures"
S = dest / "Supplementary_Figures"
sd = dest / "Source_data"
stage = os.environ.get("VC_STAGE", "all")
st = W / "stats"
for d in [F, S, sd, W / "proofs", W / "source", W / "validation/art"]:
    d.mkdir(exist_ok=True, parents=True)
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

    def ci(
        self,
        s,
        y,
        a,
        b,
        c,
        col,
        fc=None,
        ms=4.6,
        marker="o",
        lw=0.76,
        outline=0.64,
        tips=0,
        level=5,
    ):
        if np.isfinite(b) and np.isfinite(c):
            self.line(s(b), y, s(c), y, col, lw, level=level)
            if tips:
                for v in [b, c]:
                    self.line(s(v), y - tips * 0.5, s(v), y + tips * 0.5, col, 0.52, level=level)
        self.mark(s(a), y, fc or col, col, ms=ms, marker=marker, lw=outline, level=level + 1)

    def key(self, x, y, s, c, fc=None, m="o", ms=4.7, b=False, z=8):
        self.mark(x, y, fc or c, c, ms, m)
        self.lt(x + 2.1, y, s, z, TEXT, b)

    def axis(
        self,
        x,
        r,
        y,
        d,
        ticks,
        formatter=val,
        title=None,
        baseline=None,
        ceiling=None,
        ticklen=0.98,
        dy=3.35,
        grid=None,
        zero=None,
        labelgap=8.05,
        z=8,
        visible=True,
    ):
        a, b = d
        v = scale(x, r, a, b)
        if visible:
            self.line(x, y, r, y, AXIS, 0.55)
        if baseline is None:
            baseline = y
        for j in ticks:
            k = v(j)
            if grid and ceiling is not None:
                self.line(k, ceiling, k, baseline, grid, 0.34, level=1.7)
            if visible:
                self.line(k, y, k, y + ticklen, AXIS, 0.48)
                self.txt(k, y + dy, formatter(j), z, TEXT)
        if zero is not None:
            self.line(v(zero), ceiling, v(zero), baseline, "#738394", 0.54, [1.65, 1.35], 2.6)
        if visible and title:
            self.txt((x + r) * 0.5, y + labelgap, title, 8.1, INK)
        return v

    def yaxis(
        self,
        x,
        y,
        b,
        d,
        ticks,
        formatter=val,
        title=None,
        r=None,
        grid=None,
        zero=None,
        z=8,
        gap=1.95,
        labelgap=11,
    ):
        v = scale(b, y, *d)
        self.line(x, y, x, b, AXIS, 0.55)
        for k in ticks:
            if grid and r:
                self.line(x, v(k), r, v(k), grid, 0.36, level=1.7)
            self.rt(x - gap, v(k), formatter(k), z, TEXT)
            self.line(x - 1.0, v(k), x, v(k), AXIS, 0.5)
        if title:
            self.txt(x - labelgap, (y + b) / 2, title, 8.1, rot=90)
        if zero is not None:
            self.line(x, v(zero), r, v(zero), "#738394", 0.54, [1.65, 1.35], 2.6)
        return v

    def ramp(self, x, y, w, h, cm, dom, ticks, formatter=val, z=8):
        n = 128
        for j in range(n):
            self.rect(x + w * j / n, y, w / n + 0.025, h, mc.to_hex(cm(j / (n - 1))))
        sc = scale(x, x + w, *dom)
        for a in ticks:
            self.line(sc(a), y + h, sc(a), y + h + 0.72, DIM, 0.4)
            self.txt(sc(a), y + h + 2.85, formatter(a), z, TEXT)

    def group(self, x, r, y, title, c=INK, b=True):
        self.txt((x + r) / 2, y, title, 8.2, c, b)
        self.line(x, y + 2.47, r, y + 2.47, blend(c, white, 0.22), 0.55)

    def proof(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        areas = []
        collisions = []
        for obj, qa, bg in self.labels:
            bb = obj.get_window_extent(renderer=renderer).transformed(self.ax.transData.inverted())
            lo, hi = sorted([bb.x0, bb.x1])
            top, bot = sorted([bb.y0, bb.y1])
            value = obj.get_text()
            cl = contrast(obj.get_color(), bg)
            item = dict(
                text=value,
                x=lo,
                y=top,
                r=hi,
                b=bot,
                color=mc.to_hex(obj.get_color()),
                background=mc.to_hex(bg),
                pt=obj.get_fontsize(),
                contrast=cl,
                check=qa,
            )
            if lo < -0.001 or hi > self.w + 0.001 or top < -0.001 or bot > self.h + 0.001:
                collisions.append(
                    "outside "
                    + str([value, round(lo, 2), round(top, 2), round(hi, 2), round(bot, 2)])
                )
            if cl < 4.5:
                collisions.append("contrast " + value + " " + str(round(cl, 2)))
            for a in areas:
                if not qa or not a["check"]:
                    continue
                iw = min(hi, a["r"]) - max(lo, a["x"])
                ih = min(bot, a["b"]) - max(top, a["y"])
                if iw > 0.10 and ih > 0.16:
                    collisions.append(f"{value} / {a['text']} {iw:.2f} x {ih:.2f}")
            areas.append(item)
        p = W / "validation/art" / self.name
        pd.DataFrame(areas).to_csv(p.with_suffix(".tsv"), sep="\t", index=False)
        p.with_suffix(".txt").write_text("\n".join(collisions))
        print(
            self.name, "text", len(areas), "collisions", len(collisions), collisions[:8], flush=True
        )
        return collisions

    def save(self, finish=None):
        risk = self.proof()
        preview = W / "proofs" / (self.name + ".png")
        self.fig.savefig(preview, dpi=194)
        self.fig.savefig(
            preview.with_suffix(".pdf"),
            metadata={
                "Title": self.name,
                "Creator": "Matplotlib " + mpl.__version__,
                "CreationDate": None,
            },
        )
        if finish is None:
            finish = os.environ.get("VC_FINAL") == "1"
        src = W / "source" / self.name
        src.mkdir(exist_ok=True, parents=True)
        for key, tab in self.source.items():
            tab.to_csv(src / (key + ".tsv"), sep="\t", index=False)
        if finish:
            if risk:
                raise ValueError(risk)
            prefix = self.dir / self.name
            import shutil

            shutil.copyfile(preview.with_suffix(".pdf"), prefix.with_suffix(".pdf"))
            self.fig.savefig(
                prefix.with_suffix(".svg"),
                metadata={"Title": self.name, "Creator": "Matplotlib " + mpl.__version__},
            )
            # PostScript has no live alpha. Use Cairo's high-resolution transparency fallback
            # on the PDF, retaining vector text and geometry where the device permits.
            from pdf_to_eps import export

            export(prefix.with_suffix(".pdf"), prefix.with_suffix(".eps"))
            self.fig.savefig(prefix.with_suffix(".png"), dpi=360)
            # Render on opaque sRGB for the journal's 600-dpi line/colour combination requirements.
            from PIL import Image

            self.fig.set_dpi(600)
            self.fig.canvas.draw()
            rgb = np.asarray(self.fig.canvas.buffer_rgba())
            assert rgb[..., 3].min() == 255
            Image.fromarray(np.ascontiguousarray(rgb[..., :3])).save(
                prefix.with_suffix(".tif"), dpi=(600, 600), compression="tiff_lzw"
            )
        plt.close(self.fig)


@lru_cache(maxsize=20)
def table(file):
    return pd.read_table(st / file)


@lru_cache(maxsize=8)
def perf(c, e):
    return table(stage + "/perf/" + c + "_" + e + ".tsv").set_index("arm")


def diff(c, e, a, b):
    table0 = table(stage + "/differences.tsv")
    tab = table0[
        (table0.cohort == c) & (table0.endpoint == e) & (table0.arm == a) & (table0.reference == b)
    ]
    if len(tab):
        return tab.iloc[0]
    t = perf(c, e)
    with np.load(st / stage / "bootstrap" / (c + "_" + e + ".npz")) as ar:
        frame = pd.DataFrame(ar["boot"], columns=ar["arm"])
    lo, hi = (np.nan, np.nan) if frame.empty else np.quantile(frame[a] - frame[b], [0.025, 0.975])
    return pd.Series(
        dict(
            cohort=c,
            endpoint=e,
            arm=a,
            reference=b,
            n=t.at[a, "n"],
            positive=t.at[a, "positive"],
            auc=t.at[a, "auc"] - t.at[b, "auc"],
            lo=lo,
            hi=hi,
        )
    )


def ainfo(c, e, a):
    return {"cohort": c, "endpoint": e, "arm": a, **perf(c, e).loc[a].to_dict()}


def fdata():
    return table("fidelity.tsv").set_index(["cell", "level", "model"])


def triplet(row, k="gain"):
    return [row[k], row[k + "_lo"], row[k + "_hi"]]


def difftriplet(row):
    return [row.auc, row.lo, row.hi]


def violin(page, v, y, raw, col, fill, side=1, h=3.0, m=True, edge=True, band=0.19):
    # A single density estimate per exposure group. Normalize within each half to compare locations and tails.
    raw = np.array(raw)
    a = np.min(raw)
    b = np.max(raw)
    xx = np.linspace(a, b, 180)
    dens = gaussian_kde(raw, bw_method=band)(xx)
    yy = y + h * side * dens / dens.max()
    page.area(v(xx), y, yy, wash(fill, 0.42), level=3)
    if edge:
        page.polyline(v(xx), yy, col, 0.4, level=4)
    if m:
        q1, med, q3 = np.quantile(raw, [0.25, 0.50, 0.75])
        page.line(v(q1), y + side * 0.50, v(q3), y + side * 0.50, col, 0.78, level=6)
        page.mark(v(med), y + side * 0.50, white, col, 2.95, "o", 0.63, 7)
