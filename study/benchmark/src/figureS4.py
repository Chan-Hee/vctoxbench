"""Compound and plate identity in the L1000 factorial comparisons."""

from supstyle import *

hues = ["#5279AE", "#E98558"]
keys = ["Shared controls", "Split controls"]


def example(p):
    p.panel(0.62, 2.9, "a")
    a = pd.read_table(W / "profiles/lincs/factorial_example.tsv")
    order = [
        ("plate", 1, "PRnet, shared controls"),
        ("swap", 1, "PRnet, shuffled input and shared controls"),
        ("plate", 0, "PRnet, split controls"),
    ]
    collected = []
    cm = mpl.colormaps["RdBu_r"]
    norm = mc.TwoSlopeNorm(0, -0.5, 0.65)
    for j, (mode, shared, title) in enumerate(order):
        sub = a[(a.model == "PR") & (a.drug == mode) & (a.shared == shared)]
        m = sub.pivot(
            index=["query_plate", "query_id"],
            columns=["candidate_plate", "candidate_id"],
            values="rho",
        ).values
        assert m.shape == (72, 72) and np.isfinite(m).all() and m.max() <= 0.65 and m.min() >= -0.5
        collected.append(sub)
        ax = p.axes(9.5 + 51.32 * j, 8.0, 47.37, 47.37)
        v = 12 + 24 * np.arange(3)
        ax.pcolormesh(
            np.arange(73),
            np.arange(73),
            m,
            cmap=cm,
            norm=norm,
            shading="flat",
            edgecolors="face",
            linewidth=0.062,
            antialiased=False,
        )
        ax.set(
            yticks=v,
            xticks=v,
            xticklabels=[1, 2, 3],
            yticklabels=[1, 2, 3],
            ylim=(72, 0),
            xlim=(0, 72),
            title=title,
            ylabel="Predicted profile by plate" if j == 0 else "",
            xlabel="Measured profile by plate",
        )
        ax.tick_params(length=0, pad=1.92)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for k in [24, 48]:
            ax.axvline(k, c="white", lw=0.71)
            ax.axhline(k, c="white", lw=0.71)
    ramp(
        p,
        162.15,
        13.4,
        2.42,
        36.92,
        cm,
        norm,
        [-0.4, -0.2, 0, 0.2, 0.4, 0.6],
        title="Spearman ρ",
        orientation="vertical",
    )
    p.data("a", pd.concat(collected))


def profiles(p):
    p.panel(0.62, 68.6, "b")
    d = pd.read_table(W / "profiles/lincs/factorial_by_parent.tsv")
    t = table("plate_factorial.tsv")
    take = []
    cols = ["rho_same", "rho_other_plate", "rho_other_compound", "rho_both_changed"]
    for j, (model, drug, name) in enumerate(
        [
            ("PR", "plate", "PRnet"),
            ("PR", "swap", "Shuffled PRnet"),
            ("Mean", "plate", "Control only"),
        ]
    ):
        q = d[(d.model == model) & (d.drug == drug)]
        expected = t[(t.model == model) & (t.drug == drug)].set_index("shared")
        assert np.allclose(q.groupby("shared")[cols].mean(), expected.loc[[0, 1], cols])
        take.append(q)
        z = q.melt(
            id_vars=["shared", "parent_index"], value_vars=cols, var_name="pair", value_name="rho"
        )
        ax = p.axes(10.9 + 54.74 * j, 79.68, 51.32, 39.15)
        hzero(ax, lw=0.33)
        sns.boxplot(
            data=z,
            x="pair",
            hue="shared",
            y="rho",
            order=cols,
            hue_order=[1, 0],
            legend=False,
            ax=ax,
            palette={1: hues[0], 0: hues[1]},
            linecolor="0.09",
            width=0.72,
            gap=0.14,
            saturation=1,
            fliersize=0.63,
            showfliers=True,
            flierprops=dict(
                marker=".", markersize=1.15, markerfacecolor="black", markeredgewidth=0, alpha=0.32
            ),
            linewidth=0.39,
            boxprops=dict(alpha=0.72),
        )
        ax.set(
            ylim=(-0.412, 0.68),
            yticks=np.arange(-0.4, 0.61, 0.2),
            title=name,
            xlabel="Match to query",
            ylabel="Mean profile correlation (ρ)" if j == 0 else "",
        )
        ax.set_xticks(range(4), ["Both", "Drug only", "Plate only", "Neither"])
        if j:
            ax.set_yticklabels([])
        if j == 1:
            legend(
                ax,
                [Patch(fc=v, ec="black", alpha=0.72, linewidth=0.31) for v in hues],
                keys,
                y=1.23,
                lh=1.6,
                cw=1.8,
            )
    p.data("b", pd.concat(take))


def factorial(p):
    p.panel(0.62, 134.0, "c")
    df = table("plate_factorial.tsv")
    p.data("c", df)
    t = df.set_index(["model", "drug", "shared"])
    loc = [
        ("PR", "plate", "PRnet"),
        ("PR", "swap", "Shuffled PRnet"),
        ("LDM", "plate", "LDM"),
        ("LDM", "swap", "Shuffled LDM"),
        ("Mean", "plate", "Control only"),
    ]
    for i, (col, title) in enumerate(
        [
            ("other_compound", "Same plate"),
            ("other_plate_identification", "New plate"),
            ("other_plate", "Same drug"),
            ("both_changed", "Different drugs"),
        ]
    ):
        x = 18.7 + 39.36 * i
        if i % 2 == 0:
            p.label(
                x + 37.47, 141.1, "Compound identification" if not i else "Plate identification"
            )
            p.line(x, 143.22, x + 74.84, 143.22, K, 0.28)
        ax = p.axes(x, 150.6, 35.39, 35.3)
        near = i < 2
        vs = (48.7, 51.3) if near else (46.8, 86)
        ticks = [49, 50, 51] if near else [50, 60, 70, 80]
        y = ylist(ax, [e[2] if not i else "" for e in loc])
        ax.set(xlim=vs, xticks=ticks, title=title)
        vzero(ax, 50)
        for j, (m, drug, _) in enumerate(loc):
            a, b = [100 * t.loc[(m, drug, z), col] for z in [1, 0]]
            assert vs[0] <= min(a, b) and max(a, b) <= vs[1]
            off = 0.128 if near else 0.0
            ax.plot([a, b], [y[j] + off, y[j] - off], color="0.7", lw=0.56)
            for k, val0 in enumerate([a, b]):
                ax.plot(
                    val0,
                    y[j] + off * (1 - 2 * k),
                    marker=("o", "D")[k],
                    mec=K,
                    mew=0.26,
                    mfc=hues[k],
                    ms=(3.8, 3.26)[k],
                )
    p.label(95.25, 192.2, "Correct pairwise choices (%)")
    for i in range(2):
        p.point(63 + 34.0 * i, 134.1, keys[i], hues[i], 3.76 - 0.48 * i, ("o", "D")[i])


if __name__ == "__main__":
    p = page(4, 195.3)
    example(p)
    profiles(p)
    factorial(p)
    p.save()
