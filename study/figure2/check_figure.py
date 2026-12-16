"""Check nested choices, uncertainty intervals, plot data and print dimensions."""

from itertools import combinations
from matplotlib.text import Text
import numpy as np
from plot_figure2 import A, T, D, CELLS, ASSAYS, FAMILIES, draw, get, read

raw = read("validation")
assert raw.readout_check.max() < 1e-7 and len(raw) == 1920
assert len(D) == 60 and D.groupby(["setting", "assay"]).size().eq(5).all()
assert raw.groupby(["setting", "assay", "outer", "inner"]).q_auc.nunique().eq(1).all()
assert np.allclose(raw.combined_auc - raw.q_auc, raw.gain, rtol=0, atol=1e-12)
assert D.selected.value_counts().reindex(FAMILIES).tolist() == [11, 5, 25, 5, 8, 1, 1, 4]
for (base, m), r in A.iterrows():
    assert abs(get(base, m).delta.mean() - r.delta) < 1e-12
    assert abs(r.combined_auc - r.base_auc - r.delta) < 1e-12
    assert r.lo <= r.delta <= r.hi
assert np.allclose(T.combined_auc - T.base_auc, T.delta, rtol=0, atol=1e-12)
assert T.groupby(["setting", "assay", "base"]).base_auc.nunique().max() == 1
assert T.groupby(["setting", "assay"]).n.nunique().max() == 1
old = read("original_primary")
assert len(old) == 12 and old.loc[old.p_holm < 0.05, "endpoint"].tolist() == ["ERa"]
assert (old.loc[old.p_holm < 0.05, "delta_auroc_qv_minus_q"] < 0).all()
page = draw()
fig = page.fig


def same(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-12)


def errors(axis, line, rows, vertical=False):
    same(
        line.lines[0].get_ydata() if vertical else line.lines[0].get_xdata(),
        rows.delta.to_numpy(),
    )
    ends = np.array(line.lines[2][0].get_segments())[:, :, int(vertical)]
    same(ends, rows[["lo", "hi"]].to_numpy())
    low, high = sorted(axis.get_ylim() if vertical else axis.get_xlim())
    assert np.min(ends) > low and np.max(ends) < high


a = fig.axes[1]
errors(a, a.containers[0], A.loc["Q"].loc[FAMILIES])
for ax, cell in zip(fig.axes[2:4], CELLS):
    vals = np.array([get("Q", m).loc[cell].delta.values for m in FAMILIES])
    same(ax.collections[0].get_array(), vals)
    assert ax.collections[0].norm.vmin <= vals.min() and ax.collections[0].norm.vmax >= vals.max()
from plot_figure2 import RANK, SCREEN, PAIRED, SHORT
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.colors import to_rgb

dot_axis, ab, source, gap, train = fig.axes[5:10]
assert len(dot_axis.lines) == 60
assert [z.get_text() for z in dot_axis.get_yticklabels()] == [SHORT[m] for m in RANK]
for n, m in enumerate(RANK):
    selected = D[D.selected == m]
    dots = [d for d in dot_axis.lines if d.get_ydata()[0] == n]
    assert len(dots) == len(selected) == int(dot_axis.texts[n].get_text())
    same([d.get_xdata()[0] for d in dots], np.arange(len(dots)) + 0.5)
    for c in CELLS:
        assert (
            sum(l.get_markerfacecolor() == SCREEN[c] for l in dots)
            == (selected.setting == c).sum()
        )

u = get("Q", "V8")
m = get("Q", "M")
bars = [b for b in ab.containers if isinstance(b, BarContainer)]
assert len(bars) == 2
for c, group in zip(CELLS, bars):
    same([p.get_height() for p in group], u.loc[c].delta)
    for p in group:
        same(p.get_facecolor()[:3], to_rgb(SCREEN[c]))
        assert min(ab.get_ylim()) < p.get_height() < max(ab.get_ylim())
errors(
    ab,
    next(h for h in ab.containers if isinstance(h, ErrorbarContainer)),
    A.loc[[("Q", "V8")]],
    True,
)
for marker, rows in [("o", u), ("s", m)]:
    plotted = [l.get_xdata()[0] for l in source.lines if l.get_marker() == marker]
    same(plotted, np.r_[rows.delta, rows.delta.mean()])
same(m.delta - u.delta, PAIRED.delta)
for k, c in enumerate(CELLS):
    errors(gap, gap.containers[k], PAIRED.loc[c])
avg = read("summary").query("base=='Q' and method=='M' and reference=='V8'")
errors(gap, gap.containers[2], avg)
assert f"{avg.delta.iloc[0]:+.3f}" == gap.texts[0].get_text()
for j, name in enumerate(["V8", "M"]):
    z = A.xs(name, level="method").loc[["Q", "QS", "QS_full"]]
    errors(train, train.containers[j], z, True)
assert [x.get_text() for x in train.texts] == [f"{x:+.3f}" for x in z.delta]
assert sum(m.delta > u.delta) == 10

assert set(
    u.loc[u.delta > 0].reset_index().groupby("assay").filter(lambda z: len(z) == 2).assay
) == {"ARE", "MMP"}

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
box = []
for t in fig.findobj(Text):
    if not t.get_text().strip() or not t.get_visible():
        continue
    r = Text.get_window_extent(t, renderer)
    if r.width < 0.1 or r.height < 0.1:
        continue
    assert min(r.x0, r.y0, fig.bbox.x1 - r.x1, fig.bbox.y1 - r.y1) > -0.01, t
    theta = np.deg2rad(t.get_rotation())
    t0 = t.get_rotation()
    t.set_rotation(0)
    rec = Text.get_window_extent(t, renderer)
    t.set_rotation(t0)
    xy = np.array([r.x0 + r.width / 2, r.y0 + r.height / 2])
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    corners = (
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [rec.width / 2, rec.height / 2] @ rot
        + xy
    )
    box.append((r, t.get_text(), rot, corners))
for (a, x, ra, ca), (b, y, rb, cb) in combinations(box, 2):
    overlap = a.intersection(a, b)
    if overlap and min(overlap.width, overlap.height) > 1.25:
        for normal in np.vstack([ra, rb]):
            left = ca @ normal
            right = cb @ normal
            if min(left.max(), right.max()) - max(left.min(), right.min()) <= 1.25:
                break
        else:
            raise ValueError((x, y, overlap))
for i, ax in enumerate(fig.axes[1:]):
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    for line in ax.lines:
        if line.get_transform() != ax.transData:
            continue
        x, y = line.get_data()
        assert (
            np.min(x) >= x0 - 1e-10
            and np.max(x) <= x1 + 1e-10
            and np.min(y) >= y0 - 1e-10
            and np.max(y) <= y1 + 1e-10
        ), (i, line)
print(
    "Checked 1,920 validations, 60 selections, 96 heatmap entries, 12 test bars, 13 paired rows, 28 intervals,",
    len(box),
    "text labels and all axis ranges.",
)
