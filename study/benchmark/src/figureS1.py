"""Observed assay combinations and structural group sizes."""

from supstyle import *
from base import f, cohort_mask, big, groups

cohs = cells + ["both", "screening"]
titles = ["HepaRG", "MCF-7", "Both", "Screening"]
cols = [aqua, ocean, orange, "#363636"]


def cohort(k):
    m = cohort_mask(k)
    return m & (f.screening.eq(1).to_numpy() if k == "screening" else True)


def upset(p):
    p.panel(0.65, 2.95, "a")
    d = f.loc[cohort("both"), eps]
    patterns = (
        d.notna()
        .astype(int)
        .groupby(eps, sort=True)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False, kind="stable")
    )
    patterns["degree"] = patterns[eps].sum(axis=1)
    patterns["shown"] = patterns.n > 10
    patterns["order"] = np.arange(1, 1 + len(patterns))
    obs = patterns[patterns.shown]
    assert (
        len(d) == 816
        and len(patterns) == 48
        and len(obs) == 14
        and obs.loc[obs.degree == 6, "n"].values[0] == 115
    )
    p.data("a_patterns", patterns)
    n = d.count().reindex(eps)
    p.data(
        "a_labels",
        pd.DataFrame(
            dict(endpoint=eps, all=n.values, positive=d.sum().reindex(eps).astype(int).values)
        ),
    )
    x = np.arange(len(obs))
    y = np.arange(6)[::-1]
    a = p.axes(51.64, 6.22, 119.82, 35.31)
    cm = [ocean if k == 6 else gray if k == 0 else aqua for k in obs.degree]
    a.bar(x, obs.n, color=cm, width=0.667, linewidth=0)
    a.set(
        xlim=(-0.5, len(x) - 0.5),
        ylim=(0, 219),
        yticks=[0, 50, 100, 150, 200],
        ylabel="No. of compounds",
        xticks=[],
    )
    for j, v in enumerate(obs.n):
        a.text(j, v + 5, str(v), va="bottom", ha="center", fontsize=6.0)
    a = p.axes(51.64, 43.24, 119.82, 32.09)
    for k in [1, 3, 5]:
        a.axhspan(k - 0.5, k + 0.5, fc="#F3F3F3", lw=0)
    for j, (_, r) in enumerate(obs.iterrows()):
        sel = r[eps].values.astype(bool)
        a.scatter(np.full(6, j), y, s=12.3, facecolor="#D6D6D6", edgecolors="none")
        if sel.any():
            a.plot([j, j], [y[sel].min(), y[sel].max()], color=K, lw=0.88)
            a.scatter(np.full(sel.sum(), j), y[sel], s=17, facecolor=K, edgecolors="none", zorder=4)
    a.set(
        xlim=(-0.5, len(x) - 0.5),
        ylim=(-0.5, 5.5),
        yticks=y,
        yticklabels=[labels[k] for k in eps],
        xticks=x,
        xticklabels=["All six" if k == 6 else "None" if k == 0 else "" for k in obs.degree],
        xlabel="Available assay labels",
    )
    a.tick_params(length=0)
    for z in a.spines.values():
        z.set_visible(False)
    b = p.axes(3.55, 43.24, 35.59, 32.09)
    b.barh(y, n, height=0.606, fc="#666666", lw=0)
    b.set(
        yticks=[],
        ylim=(-0.5, 5.5),
        xticks=[0, 200, 400, 600, 800],
        xlim=(800, 0),
        xlabel="No. of compounds",
    )
    b.spines.left.set_visible(False)
    p.label(21.87, 16.14, "Shared compounds", 6.46)
    p.label(21.87, 21.17, "816 across 48 patterns", 6.11)
    p.label(21.87, 28.5, "Patterns with n > 10", 6.46)
    p.label(21.87, 33.53, f"{obs.n.sum()} in 14 patterns", 6.11)


def coverage(p):
    p.panel(0.65, 87.21, "b")
    p.panel(86.63, 87.21, "c")
    rows = []
    s = []
    a = p.axes(11.26, 94.82, 68.65, 39.51)
    b = p.axes(98.8, 94.82, 72.33, 39.51)
    markers = ["o", "s", "D", "^"]
    for j, c in enumerate(cohs):
        included = cohort(c)
        dd = f.loc[included, eps].notna().sum(1)
        v = []
        for k in range(7):
            q = 100 * (dd >= k).mean()
            rows.append(
                dict(
                    population=c,
                    n=len(dd),
                    assays=k,
                    exact=(dd == k).sum(),
                    at_least=(dd >= k).sum(),
                    coverage_pct=q,
                )
            )
            if k:
                v.append(q)
        a.plot(
            np.arange(6) + 1,
            v,
            color=cols[j],
            lw=0.8,
            ms=3.35,
            marker=markers[j],
            mew=0.26,
            mec=white,
            label=titles[j],
        )
        for k in range(1, 6):
            sub = included & f.outer_fold.eq(k).to_numpy()
            n = int(sub.sum())
            large = int((sub & (groups == big)).sum())
            s.append(
                dict(
                    population=c,
                    fold=k,
                    n=n,
                    total=included.sum(),
                    pct=100 * n / len(dd),
                    groups=f.loc[sub].split_group.nunique(),
                    largest=large,
                )
            )
    p.data("b", rows)
    a.set(
        xticks=np.arange(1, 7),
        xlim=(0.84, 6.16),
        yticks=range(0, 101, 20),
        ylim=(-2.2, 103),
        xlabel="Minimum no. of assays",
        ylabel="Compounds with labels (%)",
    )
    a.legend(loc="lower center", bbox_to_anchor=(0.49, 1.027), ncol=4, columnspacing=1.17)
    d = pd.DataFrame(s)
    p.data("c", d)
    x = np.arange(len(d)) + (np.arange(len(d)) // 5) * 0.88
    top = 100 * d.largest / d.total
    b.bar(x, top, width=0.83, fc=orange, ec="none")
    b.bar(x, d.pct - top, bottom=top, width=0.83, fc=ocean, ec="none")
    b.set(
        ylim=(0, max(30, d.pct.max() * 1.07)),
        xlim=(-0.67, x[-1] + 0.67),
        xticks=x,
        xticklabels=d.fold.astype(str),
        ylabel="Share of compounds (%)",
    )
    tabular_groups(b, None, np.arange(4) * 5.88 + 2, titles, base=-0.122, width=4.78, gap=0.051)
    legend(
        b,
        [Patch(fc=c, ec="none") for c in (orange, ocean)],
        ["Largest group", "Other groups"],
        lh=1.38,
        y=1.043,
    )


if __name__ == "__main__":
    p = page(1, 145.2)
    upset(p)
    coverage(p)
    p.save()
