"""Vector drawing primitives used exclusively for the study overview.
The two-cell example is laid out in millimetres. Each element retains a record for
the editable slide. Raster assets are placed intact. Quantities are drawn from tables.
"""

from journal import *
from contextlib import contextmanager
from pathlib import Path as DiskPath


@lru_cache(maxsize=2)
def atlas(f):
    return plt.imread(f)


class Overview(Plate):
    def __init__(self, name, height, images=None):
        super().__init__(name, height)
        self.current = "Overview"
        self.live = []
        self.images = images

    def group(self, title):
        self.current = title

    def add(self, kind, level, **attrs):
        self.live.append(dict(group=self.current, type=kind, z=level, **attrs))

    def txt(
        self,
        x,
        y,
        s,
        z=6.5,
        c=K,
        b=False,
        ha="center",
        va="center",
        rot=0,
        it=False,
        bg=white,
        qa=True,
        level=10,
        spacing=1.08,
    ):
        self.add(
            "text",
            level,
            x=x,
            y=y,
            s=s,
            pt=z,
            c=c,
            b=b,
            ha=ha,
            va=va,
            rot=rot,
            it=it,
            spacing=spacing,
        )
        return super().txt(x, y, s, z, c, b, ha, va, rot, it, bg, qa, level, spacing)

    def line(self, x, y, r, b, c=K, lw=0.39, dash=None, level=3, round=True):
        self.add("line", level, x=x, y=y, r=r, b=b, c=c, lw=lw, dash=dash)
        return super().line(x, y, r, b, c, lw, dash, level, round)

    def arrow(self, x, y, r, b, c=K, lw=0.45, sz=4.35, level=4):
        self.add("arrow", level, x=x, y=y, r=r, b=b, c=c, lw=lw, sz=sz)
        return super().arrow(x, y, r, b, c, lw, sz, level)

    def rect(self, x, y, w, h, c, edge="none", lw=0.35, r=0, level=1):
        self.add("rect", level, x=x, y=y, w=w, h=h, c=c, edge=edge, lw=lw, r=r)
        return super().rect(x, y, w, h, c, edge, lw, r, level)

    def oval(self, x, y, w, h, c, ec="none", lw=0.36, level=6):
        self.add("ellipse", level, x=x - w / 2, y=y - h / 2, w=w, h=h, c=c, edge=ec, lw=lw)
        self.ax.add_patch(
            Ellipse((x, y), w, h, facecolor=c, edgecolor=ec, lw=lw, zorder=level, clip_on=False)
        )

    def pt(self, x, y, r, c, ec="none", lw=0.35, level=6):
        self.oval(x, y, r * 2, r * 2, c, ec, lw, level)

    def poly(self, xy, c="none", ec="none", lw=0.35, closed=True, level=5):
        xy = np.asarray(xy)
        self.add("poly", level, xy=xy.tolist(), c=c, edge=ec, lw=lw, closed=closed)
        self.ax.add_patch(
            Polygon(
                xy,
                closed=closed,
                facecolor=c,
                edgecolor=ec,
                lw=lw,
                zorder=level,
                joinstyle="round",
                capstyle="round",
                clip_on=False,
            )
        )

    def trace(self, xy, ec=K, lw=0.4, level=5):
        self.poly(xy, "none", ec, lw, False, level)

    def raster(self, path, x, y, w, h, label):
        a = plt.imread(path)
        sc = min(w / a.shape[1], h / a.shape[0])
        width = a.shape[1] * sc
        height = a.shape[0] * sc
        self.add(
            "image",
            5,
            x=x - width / 2,
            y=y - height / 2,
            w=width,
            h=height,
            file=path.name,
            label=label,
        )
        self.ax.imshow(
            a,
            extent=(x - width / 2, x + width / 2, y + height / 2, y - height / 2),
            interpolation="none",
            resample=False,
            zorder=5,
            origin="upper",
            aspect="equal",
        )
        self.ax.set(xlim=(0, self.w), ylim=(self.h, 0))

    def icon(self, name, x, y, w, h, label):
        if self.images is not None and self.images.suffix == ".json":
            # Place the intact illustration atlas through separate viewports. The
            # underlying PNG is also embedded verbatim in the editable slide.
            view = json.loads(self.images.read_text())
            path = self.images.parent / view["file"]
            img = atlas(str(path))
            my, mx = img.shape[:2]
            a, b, r, t = view["windows"][name]
            k = min(w / (r - a), h / (t - b))
            u = x - k * (r - a) / 2
            v = y - k * (t - b) / 2
            self.add(
                "image",
                5,
                x=u,
                y=v,
                w=(r - a) * k,
                h=(t - b) * k,
                file=path.name,
                window=[a / mx, b / my, 1 - r / mx, 1 - t / my],
                label=label,
            )
            extent = (u - k * a, u + k * (mx - a), v + k * (my - b), v - k * b)
            artist = self.ax.imshow(
                img,
                extent=extent,
                interpolation="none",
                resample=False,
                zorder=5,
                origin="upper",
                aspect="equal",
            )
            artist.set_clip_path(
                pat.Rectangle((u, v), (r - a) * k, (t - b) * k, transform=self.ax.transData)
            )
            self.ax.set(xlim=(0, self.w), ylim=(self.h, 0))
            return True
        if self.images is not None:
            self.raster(self.images / (name + ".png"), x, y, w, h, label)
            return True
        return False

    def save(self, finish=None):
        (W / "proofs" / (self.name + ".layout.json")).write_text(
            json.dumps(dict(w=self.w, h=self.h, items=self.live), default=lambda v: v.item())
        )
        super().save(finish)


def softline(p, x, y, r, color):
    p.line(x, y, r, y, color, 0.36, round=False)


def cross(p, x, y, size=1.0, color=K):
    p.line(x - size, y, x + size, y, color, 0.49)
    p.line(x, y - size, x, y + size, color, 0.49)


def stripe(p, x, y, n, colors, w, h):
    for i in range(n):
        p.rect(x + i * w / n, y, w / n + 0.016, h, colors[i])


def lattice(p, x, y, spacing=2.54):
    # Representative fully connected layers; no claims about a particular hidden width.
    pts = []
    for i, nv in enumerate([4, 6, 5, 3]):
        row = [
            (x + (i - 1.5) * spacing * 1.33, y + (i0 - (nv - 1) / 2) * spacing * 0.91)
            for i0 in range(nv)
        ]
        if pts:
            for u in pts:
                for v in row:
                    p.line(*u, *v, "#83B2BD", 0.24)
        for u in row:
            p.pt(
                *u,
                spacing * 0.268,
                ["#AFF0D9", "#87D6C9", "#5DAFC6", "#6584BA"][i],
                "#336976",
                0.33,
            )
        pts = row


def plate(p, x, y, w=18):
    # Perspective view of the wells, as a generic exposure design.
    dx = w / 14.4
    dy = dx * 0.77

    def at(i, j):
        return (x + (i - 5.5) * dx - (j - 3.5) * dx * 0.29, y + (j - 3.5) * dy)

    a, b, c, d = np.array(
        [at(i, j) for i, j in [(-0.8, -0.9), (11.8, -0.9), (11.8, 7.9), (-0.8, 7.9)]]
    )
    for u, v in [(b, c), (c, d)]:
        p.poly([u, v, v + [0, 1.4], u + [0, 1.4]], "#C6D9EA", "#6B839B", 0.3)
    p.poly([a, b, c, d], "#F4F7FA", "#6B839B", 0.37)
    for j in range(8):
        for i in range(12):
            p.oval(
                *at(i, j),
                0.77 * dx,
                0.75 * dy,
                "#F5A59D" if j in [3, 5, 7] else "#D7E6EF",
                "#93A9C0",
                0.21,
            )


def rna(p, x, y):
    ts = np.linspace(0, 1, 81)
    for j in range(3):
        xx = x - 5.3 + 10.6 * ts + (1 - j) * 0.53
        yy = y + (j - 1) * 2.67 + 0.68 * np.sin(2 * np.pi * (ts * 1.41 - 0.05 * j))
        p.trace(np.c_[xx, yy], ["#6B69B0", "#B5699C", "#519B9A"][j], 0.71, 6)
        for i in range(3, 80, 6):
            phi = np.arctan2(yy[i + 1] - yy[i - 1], xx[i + 1] - xx[i - 1])
            p.line(
                xx[i],
                yy[i],
                xx[i] + np.sin(phi) * 0.89,
                yy[i] - 0.89 * np.cos(phi),
                ["#7374BB", "#B86BA2", "#5CAAA8"][j],
                0.45,
            )


def readout(p, kind, x, y):
    """Assay schematics. Molecular shapes denote functions and are not measured structures."""
    label = full[kind]
    if p.icon(kind.lower() if kind != "ERa" else "er", x, y, 21, 12.0, label):
        return
    if kind == "LDH":
        # A discontinuity in the membrane and the appearance of extracellular LDH.
        ph = np.linspace(-0.22, 2 * np.pi - 1.21, 100)
        ring = np.c_[x - 1.25 + 4.81 * np.cos(ph), y + 0.46 + 4.7 * np.sin(ph)]
        p.poly(ring, "#FCE0D9")
        p.trace(ring, "#C46750", 0.77)
        p.oval(x - 2, y + 0.67, 4.0, 3.4, "#C3B4DA", "#9172AA", 0.4)
        p.pt(x - 2.37, y + 0.42, 0.67, "#A890C9")
        for u, v in [
            (-3.45, -1.70),
            (-0.25, -2.04),
            (-4.3, 1.79),
            (0.57, 2.48),
            (1.28, -0.59),
            (3.4, -2.72),
            (4.48, -4.68),
            (6.78, -3.83),
            (6.65, -1.38),
        ]:
            p.pt(x + u, y + v, 0.54, "#F19F6D", "#AC5141", 0.29)
        p.arrow(x + 2.04, y - 1.70, x + 6.15, y - 5.32, "#925145", 0.42, 3.90)
    elif kind == "Ames":
        # Colonies on a plate.
        p.oval(x, y + 0.84, 13.8, 8.5, "#EBC188", "#976438", 0.4)
        p.oval(x, y - 0.4, 13.8, 8.5, "#FFEFCC", "#976438", 0.43)
        p.oval(x, y - 0.33, 12.3, 7.2, "#F7D69C", "#CB945D", 0.24)
        for j in range(24):
            vox = (j + 1) ** 0.5
            th = j * np.pi * (3.0 - np.sqrt(5.0))
            p.oval(
                x + 1.1 * vox * np.cos(th),
                y - 0.33 + vox * 0.58 * np.sin(th),
                0.77 + 0.19 * (j % 2),
                0.52 + 0.11 * (j % 2),
                "#FFFAEB",
                "#D3A75B",
                0.24,
            )
    elif kind == "MMP":
        # A mitochondrial membrane and its cristae.
        u = np.linspace(0, 2 * np.pi, 160)

        def xy(xx, yy):
            return np.c_[x + xx * 0.930 + yy * 0.368, y + yy * 0.93 - xx * 0.368]

        xv = 7.6 * np.cos(u)
        yv = 4.31 * np.sin(u) + 1.0 * np.cos(u * 2)
        p.poly(xy(xv, yv), "#FCC1A2", "#C9685C", 0.59)
        p.poly(xy(xv * 0.89, yv * 0.82), "#E67A66", "#ECA082", 0.44, True, 6)
        a = np.linspace(-5.79, 5.79, 120)
        b = 1.69 * np.sin(a * 2) * np.sqrt(1 - (a / 6.3) ** 2) - 0.66 + 0.82 * (a / 5.79) ** 2
        p.trace(xy(a, b), "#FFE3BC", 1.04, 7)
        for u in (-4, 1, 5):
            cross(p, x + u, y + 4.2 - 0.3 * u, 0.43, "#C9584C")
    else:
        # Reporter response elements. Dimer symbols distinguish the reporter systems.
        t = np.linspace(-7.8, 7.8, 101)

        def phi(z):
            return y + 1.92 + 1.27 * np.sin(z * 0.71)

        for j in t[1::4]:
            p.line(x + j, phi(j), x + j, phi(-j), "#8DAFCA", 0.46)
        p.trace(np.c_[x + t, phi(t)], "#658FBD", 0.85)
        p.trace(np.c_[x + t, phi(-t)], "#99BFD4", 0.85)
        pairs = {
            "ARE": ("#79CDA2", "#8CD3C1"),
            "AhR": ("#928BC5", "#87BEBC"),
            "ERa": ("#C18DBF", "#C18DBF"),
        }
        for j, col in enumerate(pairs[kind]):
            f = -1 if j == 0 else 1
            t = np.linspace(0, 2 * np.pi, 81)
            r = 1 + 0.14 * np.cos(3 * t - 0.9) - 0.09 * np.sin(2 * t)
            cx = x + f * 2.06
            p.poly(
                np.c_[cx + f * r * 1.93 * np.cos(t), y - 1.52 + r * 2.68 * np.sin(t)],
                col,
                blend(col, "#192D4D", 0.35),
                0.49,
                True,
                7,
            )
            if kind == "ERa" or (not j and kind == "AhR"):
                p.pt(cx + 0.41 * f, y - 3.68, 1.03, "#FFC29E", "#C87164", 0.37, 9)
        if kind == "ARE":
            for a in [-1, 1]:
                p.line(x + 2.6 * a, y - 4.66, x + 3.12 * a, y - 5.26, "#468977", 0.63)
            p.line(x, y - 4.44, x, y - 5.36, "#468977", 0.64)
