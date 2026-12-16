"""Cross-setting similarity, a separate MCF-7 serum series and the benefit of adding a second profile."""

from supstyle import *
import itertools


def profile(p):
    p.panel(0.63, 3.0, "a")
    t = table("context.tsv")
    u = t.query('level=="integrated"').set_index(["model", "subset"])
    order = ["PR", "LDM", "DIC", "M", "Whole"]
    for j in range(2):
        ax = p.axes(18.7 + 80.4 * j, 9.0, 72.33, 35.14)
        ys = ylist(
            ax,
            ["PRnet", "LDM", "DeepICER", "Measured, 969", "Measured, 18,917"]
            if j == 0
            else [""] * 5,
        )
        refs = (
            [("All", "rho", "Same compound", navy), ("All", "unmatched", "Other compounds", light)]
            if j == 0
            else [("All", "id", "All (816)", sea), ("Aligned", "id", "Aligned (700)", persimmon)]
        )
        for k, (sub, key, lab, col) in enumerate(refs):
            a = u.xs(sub, level=1).loc[order]
            v, lo, hi = [a[key + m].values * (100 if j else 1) for m in ("", "_lo", "_hi")]
            whisker(ax, v, ys + 0.173 - 0.346 * k, lo, hi, col, m=("o", "s")[k], ms=3.48 - 0.23 * k)
        vzero(ax, 50 if j else 0)
        ax.set(
            xlim=(46, 80.5) if j else (-0.03, 0.705),
            xticks=[50, 60, 70, 80] if j else [0, 0.2, 0.4, 0.6],
            xlabel="Cross-setting identification (%)"
            if j
            else "Cross-setting correlation (mean Spearman ρ)",
        )
        legend(
            ax,
            [pointkey(r[3], 3.6 - 0.27 * k, ("o", "s")[k]) for k, r in enumerate(refs)],
            [r[2] for r in refs],
            cw=1.52,
            y=1.105,
        )
    p.data("a", t)


def pilot(p):
    p.panel(0.63, 57.52, "b")
    z = table("time.tsv").query('minrep==2 and level=="integrated"')
    assert len(z) == 15 and set(z.n) == {40}
    a = z.set_index(["first", "second"])
    h = ["HI6", "HI12", "HI24", "CS6", "CS12", "CS24"]
    xlabels = [v[:2] + " " + v[2:] + " h" for v in h]
    for j, (key, title) in enumerate([("rho", "Mean Spearman ρ"), ("id", "Identification (%)")]):
        x = 16.53 + 83.25 * j
        arr = np.full((6, 6), np.nan)
        for i, k in itertools.combinations(range(6), 2):
            arr[i, k] = arr[k, i] = a.loc[h[i], h[k]][key] * (100 if j else 1)
        bounds = mc.Normalize(50, 81) if j else mc.Normalize(0, 0.2)
        cm = mpl.colormaps["GnBu" if j else "OrRd"]
        ax = p.axes(x, 64.13, 58.28, 37.51)
        show_matrix(
            ax,
            arr,
            xlabels,
            xlabels,
            bounds,
            cm,
            lambda v: fmt(v, 1 if j else 2),
            xticksize=5.67,
            ydivisions=[3],
            xdivisions=[3],
            stroke=0.17,
            annot_size=6.0,
        )
        ax.set_title(title)
        ramp(
            p,
            x + 60.64,
            68.33,
            2.03,
            29.5,
            cm,
            bounds,
            [50, 60, 70, 80] if j else [0, 0.05, 0.1, 0.15, 0.2],
            orientation="vertical",
        )
    p.data("b", z)


def pilot_by_dose(p):
    p.panel(0.63, 112.38, "c")
    u = table("time.tsv").query('minrep==2 and kind!="both" and level!="integrated"')
    assert len(u) == 27 and u.id_lo.min() > 0.38 and u.id_hi.max() < 0.85
    d = u.set_index(["first", "second", "level"])
    records = []
    for k, (lab, title) in enumerate(
        [
            ("HI", "Heat-inactivated serum"),
            ("CS", "Charcoal-stripped serum"),
            ("Both", "Between sera"),
        ]
    ):
        ax = p.axes(13.12 + 54.88 * k, 122.38, 48.42, 29.73)
        hzero(ax, 50)
        for j, (level, col) in enumerate(
            zip(["low", "middle", "high"], ["#60B7AF", "#5C53A5", "#CD4071"])
        ):
            vals = []
            for i in range(3):
                if k < 2:
                    t0, t1 = [(6, 12), (6, 24), (12, 24)][i]
                    a, b = lab + str(t0), lab + str(t1)
                else:
                    t = str([6, 12, 24][i])
                    a, b = "HI" + t, "CS" + t
                r = d.loc[a, b, level]
                vals.append(triplet(r, "id"))
                records.append(dict(first=a, second=b, level=level, **r.to_dict()))
            v, lo, hi = np.array(vals).T * 100
            whisker(
                ax,
                np.arange(3) + (j - 1) * 0.18,
                v,
                lo,
                hi,
                col,
                orient="y",
                ms=3.33,
                lw=0.51,
                cap=1.44,
            )
        ax.set(
            ylim=(38, 85),
            yticks=[40, 50, 60, 70, 80],
            xlim=(-0.46, 2.46),
            xticks=range(3),
            title=title,
            xticklabels=["6 vs 12 h", "6 vs 24 h", "12 vs 24 h"]
            if k < 2
            else ["6 h", "12 h", "24 h"],
            ylabel="Identification (%)" if k == 0 else "",
        )
        if k:
            ax.set_yticklabels([])
        if k == 1:
            legend(
                ax,
                [pointkey(c) for c in [aqua, indigo, poppy]],
                ["Low", "Middle", "High"],
                cw=1.86,
                y=1.247,
            )
    p.data("c", records)


def test(p):
    p.panel(0.63, 163.75, "d")
    data = []
    for i, (base, title) in enumerate(
        [
            ("H", "Both versus HepaRG"),
            ("F", "Both versus MCF-7"),
            ("One", "Both versus selected setting"),
        ]
    ):
        ax = p.axes(12.6 + 54.54 * i, 175.03, 49.94, 40.23)
        y = ylist(ax, [labels[e] if i == 0 else "" for e in eps], size=6.06)
        vzero(ax)
        for j, m in enumerate(["V", "M", "Whole"]):
            rr = []
            for e in eps:
                r = diff("both", e, "Q+H" + m + "+F" + m, "Q+" + base + m)
                assert -0.106 < r.lo < r.hi < 0.244
                rr.append(difftriplet(r))
                data.append(dict(comparison=base, **r.to_dict()))
            val, lo, hi = np.array(rr).T
            whisker(ax, val, y + (1 - j) * 0.244, lo, hi, gcol[m], ms=3.15, lw=0.515, cap=1.12)
        ax.set(
            xlim=(-0.108, 0.244), xticks=[-0.1, 0, 0.1, 0.2], title=title, xlabel="AUROC difference"
        )
        if i == 1:
            legend(
                ax,
                [pointkey(gcol[m]) for m in ["V", "M", "Whole"]],
                ["Predicted, 969", "Measured, 969", "Measured, 18,917"],
                cw=1.81,
                y=1.212,
            )
    p.data("d", data)


if __name__ == "__main__":
    p = page(12, 225.14)
    profile(p)
    pilot(p)
    pilot_by_dose(p)
    test(p)
    p.save()
