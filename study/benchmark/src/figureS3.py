"""Dose-resolved profiles and the effect of requiring repeatability on both sides of the comparison."""

from supstyle import *

classes = [
    ["Mean", "sMean", "kNN", "Ridge", "sRidge"],
    ["PR", "LDM", "DIC"],
    ["RPR", "RLDM", "RDIC"],
    ["CPA", "ExPO", "LPM", "sLPM", "CG", "DCE", "sL"],
    ["TunePR", "TuneLDM", "TuneDIC", "LoRA"],
    ["Plate"],
]
newnames = dict(
    RPR="PRnet + adapter",
    RLDM="LDM + adapter",
    RDIC="DeepICER + adapter",
    TunePR="PRnet tuned",
    TuneLDM="LDM tuned",
    TuneDIC="DeepICER tuned",
    sRidge="Ridge on ranks",
    sMean="Mean of ranks",
    Plate="Replicate",
)


def label(m):
    return newnames.get(m, mods.get(m, m))


def heat(p):
    p.panel(0.61, 2.93, "a")
    t = fdata()
    levels = ["low", "middle", "high", "integrated"]
    methods = [k for g in classes for k in g]
    order = pd.MultiIndex.from_product([cells, levels, methods], names=t.index.names)
    dt = t.reindex(order)
    missing = dt[dt.rho.isna()].reset_index()
    assert (
        len(missing) == 18
        and missing.model.isin(classes[2]).all()
        and not missing.level.eq("integrated").any()
    )
    p.data("a", dt.dropna(subset="rho").reset_index())
    cm = mpl.colormaps["RdBu_r"]
    specs = [
        (
            "rho",
            "Mean profile correlation (Spearman ρ)",
            1.0,
            0.0,
            0.16,
            0.037,
            [-0.04, 0, 0.04, 0.08, 0.16],
        ),
        ("id", "Identification (%)", 100.0, 50.0, 8.0, 1.0, [-2, 0, 2, 4, 8]),
    ]
    for i, (metric, title, f, ref, lim, w, ticks) in enumerate(specs):
        x = 27.0 + 74.8 * i
        norm = mc.AsinhNorm(w, -lim, lim)
        vtitle(p, x + 35.54, 3.0, title)
        for j, c in enumerate(cells):
            ax = p.axes(x + 36.76 * j, 13.15, 34.39, 93.4)
            arr = dt[metric].values.reshape(2, 4, len(methods))[j].T * f - ref
            assert np.nanmax(abs(arr)) <= lim
            show_matrix(
                ax,
                arr,
                ["Low", "Mid", "High", "Pool"],
                [label(m) if i == j == 0 else "" for m in methods],
                norm,
                cm,
                top=True,
                pad=2.76,
                ydivisions=np.cumsum([len(g) for g in classes[:-1]]),
                xdivisions=[3],
                stroke=0.174,
            )
            # Print pooled estimates only. The source table contains all dose-level estimates.
            for k, v in enumerate(arr[:, 3]):
                ax.text(
                    3,
                    k,
                    fmt(v + ref, 2 - i),
                    color=adaptive_color(cm(norm(v))),
                    va="center",
                    ha="center",
                    fontsize=5.65,
                )
            ax.set_title(cellname[c], pad=4.0)
        bounds = (ticks[0] - 0.01, ticks[-1]) if not i else (-2.8, 8.0)
        assert bounds[0] <= dt[metric].min() * f - ref <= dt[metric].max() * f - ref <= bounds[1]
        r = ramp(p, x + 10.7, 109.63, 49.65, 2.14, cm, norm, ticks, [fmt0(u + ref) for u in ticks])
        r.set_xlim(*bounds)


def matched(p):
    p.panel(0.61, 121.72, "b")
    a = fdata()
    d = table("fidelity_matched_repeats.tsv").set_index(["cell", "level", "model"])
    names = [m for g in classes[:-1] for m in g if m not in ("Mean", "sMean")]
    measurements = []
    for j, c in enumerate(cells):
        ax = p.axes(27.45 + j * 75.21, 131.85, 69.27, 77.05)
        ys = ylist(ax, [label(m) if j == 0 else "" for m in names])
        full = d.loc[c, "integrated", "Mean"]
        assert full.id == 0.5
        for i, (tab, colour, text, marker) in enumerate(
            zip([a, d], ["#818181", cset[c]], ["All", "Repeatable"], ["o", "s"])
        ):
            q = tab.loc[c, "integrated"].loc[names].copy()
            assert q.n.nunique() == 1
            measurements.append(q.reset_index().assign(cell=c, level="integrated", subset=text))
            assert q.id_lo.min() > 0.45 and q.id_hi.max() < 0.61
            whisker(
                ax,
                q.id * 100,
                ys + 0.178 - i * 0.356,
                q.id_lo * 100,
                q.id_hi * 100,
                colour,
                m=marker,
                ms=3.17,
                cap=0.8,
                lw=0.52,
            )
        vzero(ax, 50)
        ax.set(
            xlim=(45, 61), xticks=[45, 50, 55, 60], xlabel="Identification (%)", title=cellname[c]
        )
        legend(
            ax,
            [pointkey("#818181"), pointkey(cset[c], 3.48, "s")],
            [f"All ({int(full.n_assessed):,})", f"Repeatable ({int(full.n)})"],
            y=1.093,
            cw=1.87,
        )
    p.data("b", pd.concat(measurements))


if __name__ == "__main__":
    p = page(3, 218.97)
    heat(p)
    matched(p)
    p.save()
