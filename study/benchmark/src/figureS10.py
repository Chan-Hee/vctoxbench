"""Compound specificity and simulation depth for the frozen response predictors."""

from supstyle import *


def fraction(p):
    p.panel(0.63, 3.06, "a")
    methods = ["PR", "LDM", "DIC", "M"]
    out = []
    for m in methods:
        for cell in cells:
            h = hs[cell]
            with np.load(W / "matrix" / f"{h}{m}.npz") as z:
                X = z["x"].astype(float)
            base = X.mean(0)
            den = (X**2).sum()
            num = ((X - base) ** 2).sum()
            assert abs(num + len(X) * np.dot(base, base) - den) < den * 1.0e-10
            out.append(
                dict(
                    cell=cell, method=m, n=len(X), ss_total=den, ss_centered=num, fraction=num / den
                )
            )
    t = pd.DataFrame(out)
    p.data("a", t)
    ax = p.axes(13.0, 11.0, 57.55, 41.33)
    ys = ylist(ax, [mods[m] for m in methods])
    for k, cell in enumerate(cells):
        values = t.loc[t.cell.eq(cell), "fraction"].to_numpy() * 100.0
        pos = ys + 0.174 - 0.348 * k
        ax.plot(
            values,
            pos,
            linestyle="none",
            marker=["o", "s"][k],
            color=cset[cell],
            mew=0,
            ms=3.97 - k * 0.36,
        )
        for x, y in zip(values, pos):
            ax.text(
                x * (1.13 if x < 30 else 0.865),
                y,
                fmt(x, 2 if x < 10 else 1),
                ha="left" if x < 30 else "right",
                va="center",
                fontsize=5.88,
            )
    ax.set_xscale("log")
    ax.set(
        xlim=(0.44, 114),
        xticks=[0.5, 1, 2, 5, 10, 20, 50, 100],
        xticklabels=["0.5", "1", "2", "5", "10", "20", "50", "100"],
        xlabel="Profile sum of squares after centring (%)",
    )
    ax.minorticks_off()
    legend(
        ax,
        [pointkey(cset[c], 3.65, m) for c, m in zip(cells, ["o", "s"])],
        [cellname[c] for c in cells],
        y=1.097,
        lh=1.7,
        cw=1.8,
    )


def draws(p):
    p.panel(78.2, 3.06, "b")
    t = table("draw_stability.tsv")
    for j, m in enumerate(["PR", "LDM"]):
        ax = p.axes(92.3 + 41.53 * j, 11.0, 37.0, 41.33)
        for k, cell in enumerate(cells):
            r = t[(t.cell == cell) & (t.model == m)].sort_values("draws")
            assert list(r.draws) == [8, 16, 32, 64]
            a = np.arange(4) + (-0.045 if k == 0 else 0.045)
            b, lo, hi = [(1 - r["centered_" + i].values) * 1e4 for i in ("median", "q3", "q1")]
            assert lo.min() > 0 and hi.max() < (1.4, 8)[j]
            line_ci(
                ax, a, b, lo, hi, cset[cell], alpha=0.222, marker=("o", "s")[k], lw=0.83, ms=2.82
            )
        ax.set(
            xlim=(-0.21, 3.21),
            xticks=range(4),
            xticklabels=[8, 16, 32, 64],
            title=mods[m],
            ylim=(-0.02, [1.39, 8][j]),
            yticks=([0, 0.3, 0.6, 0.9, 1.2], [0, 2, 4, 6, 8])[j],
            xlabel="Draws per response",
            ylabel="Cosine distance × 10,000" if not j else "",
        )
        if not j:
            legend(
                ax,
                [linekey(cset[c], mark=m0) for c, m0 in zip(cells, ["o", "s"])],
                [cellname[c] for c in cells],
                x=1.06,
                y=1.169,
                lh=1.84,
                cw=1.8,
            )
    p.data("b", t)


def curves(p):
    p.panel(0.63, 66.03, "c")
    data = []
    for i, e in enumerate(eps):
        ax = p.axes(13.1 + 26.53 * i, 73.1, 23.43, 33.14)
        hzero(ax, lw=0.34)
        for k, cell in enumerate(cells):
            h = hs[cell]
            v = []
            dx = []
            for j in [4, 8, 16, 64, 128]:
                rec = ainfo(cell, e, "Q+" + h + "V" + (str(j) if j != 8 else ""))
                v.append(rec["gain"])
                dx.append(np.log2(j / 4))
                data.append(dict(draws=j, **rec))
            assert max(v) < 0.03 and min(v) > -0.012
            ax.plot(dx, v, color=cset[cell], lw=0.8, ms=2.72, mew=0, marker=("o", "s")[k])
        ax.set(
            xticks=[0, 1, 2, 4, 5],
            xticklabels=[4, 8, 16, 64, 128],
            xlim=(-0.29, 5.31),
            yticks=np.arange(-0.01, 0.031, 0.01),
            ylim=(-0.012, 0.03),
            title=labels[e],
            ylabel="Change in AUROC" if i == 0 else "",
        )
        if i:
            ax.set_yticklabels([])
        else:
            ax.yaxis.set_major_formatter(decimals())
    p.label(91.13, 112.99, "Draws per response")
    p.data("c", data)


def change(p):
    p.panel(0.63, 120.35, "d")
    t = table("fidelity.tsv").query('level=="integrated"').set_index(["cell", "model"])
    rows = []
    data = []
    order = ["PR", "LDM", "DIC"]
    for c in cells:
        h = hs[c]
        for m in order:
            for pre in ["", "Center"]:
                key = pre + m
                fi = t.loc[c, key]
                estimates = []
                for e in eps:
                    r = ainfo(c, e, "Q+" + h + key)
                    estimates.append(r["gain"])
                    data.append(dict(model=m, centered=bool(pre), **r))
                rows.append(
                    dict(
                        cell=c,
                        model=m,
                        centered=bool(pre),
                        id=fi.id * 100,
                        rho=fi.rho,
                        mean_auroc_gain=np.mean(estimates),
                    )
                )
    u = pd.DataFrame(rows)
    dt = [
        ("rho", "Mean Spearman ρ", (-0.026, 0.021), [-0.02, -0.01, 0, 0.01, 0.02]),
        ("id", "Identification (%)", (49.55, 53.79), [50, 51, 52, 53]),
        ("mean_auroc_gain", "Mean change in AUROC", (-0.005, 0.0165), [0, 0.005, 0.01, 0.015]),
    ]
    for k, (key, nm, rg, ticks) in enumerate(dt):
        ax = p.axes(16.6 + 52.57 * k, 126.6, 49.13, 33.79)
        y = ylist(ax, [mods[m] if k == 0 else "" for m in order], size=6.06)
        vzero(ax, 50 if k == 1 else 0)
        for j, c in enumerate(cells):
            w = u[u.cell.eq(c)].pivot(index="model", columns="centered", values=key).loc[order]
            assert w.columns.tolist() == [False, True]
            assert rg[0] < np.min(w.to_numpy()) and np.max(w.to_numpy()) < rg[1]
            paired_points(ax, w.to_numpy(), y + 0.173 - 0.346 * j, cset[c], ("o", "s")[j], ms=3.78)
        ax.set(xlim=rg, xticks=ticks, xlabel=nm)
        if k == 1:
            legend(
                ax,
                [
                    pointkey(white, mec=DARK, ew=0.53),
                    pointkey(DARK),
                    pointkey(cset[cells[0]]),
                    pointkey(cset[cells[1]], 3.3, "s"),
                ],
                ["Original", "Centred", "HepaRG", "MCF-7"],
                y=1.119,
                cw=1.63,
            )
    p.data("d", u.assign(id=u.id / 100))
    p.data("d_assay", data)


if __name__ == "__main__":
    p = page(10, 169.66)
    fraction(p)
    draws(p)
    curves(p)
    change(p)
    p.save()
