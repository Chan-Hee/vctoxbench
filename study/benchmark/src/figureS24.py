"""Plate and gene controls for the AhR finding. All comparisons retain the original structural score."""

from supstyle import *
from base import f, cohort_mask

seq = [("HepaRG", "both"), ("MCF7", "both"), ("HepaRG", "single"), ("MCF7", "single")]
title = ["HepaRG, shared", "MCF-7, shared", "HepaRG only", "MCF-7 only"]
targets = ["CYP1A1", "CYP1B1", "AHRR", "TIPARP"]


def dose(p):
    p.panel(0.66, 3.08, "a")
    w = pd.read_table(W / "validation/ahr_plate_wells.tsv.gz", float_precision="round_trip")
    w["response"] = w.CYP1A1 - w.CYP1A1_veh
    z = w.groupby(["context", "parent_key", "level"]).response.mean().unstack()
    z["increase"] = z[8] - z[4]
    t = table("ahr_dose_pairs.tsv").query("gene=='CYP1A1'")
    p.data("a_summary", t)
    out = []
    for j, (c, u) in enumerate(seq):
        a = p.axes(11.55 + 40.98 * j, 14.92, 37.31, 37.91)
        vzero(a)
        sh = cohort_mask("both")
        d = (
            f.loc[sh if u == "both" else ~sh, ["parent_key", "AhR"]]
            .dropna()
            .set_index("parent_key")
        )
        b = z.loc[c].join(d, how="inner")
        out.append(b.reset_index().assign(context=c, subset=u))
        for y, col in enumerate([ocean, persimmon]):
            q = t[t.context.eq(c) & t.subset.eq(u) & t.active.eq(y)].iloc[0]
            x = np.sort(b.loc[b.AhR.eq(y), "increase"])
            assert (
                q.n == len(x)
                and np.sum(x > 0) == q.high_above_low
                and abs(q.delta - x.mean()) < 1.0e-10
            )
            assert -5.0 < x.min() and x.max() < 10.0
            a.step(
                np.r_[-5, x, 10],
                np.r_[0, np.arange(1, len(x) + 1) / len(x), 1],
                where="post",
                c=col,
                lw=0.82,
            )
        a.set(
            xlim=(-5, 10),
            xticks=[-4, 0, 4, 8],
            ylim=(-0.022, 1.022),
            yticks=[0, 0.25, 0.5, 0.75, 1],
            title=title[j],
        )
        if not j:
            a.set_ylabel("Cumulative fraction")
            legend(
                a,
                [linekey(ocean), linekey(persimmon)],
                ["AhR inactive", "AhR active"],
                x=2.12,
                y=1.243,
                lh=2.0,
                cw=1.75,
                z=6.16,
            )
        else:
            a.set_yticklabels([])
    p.data("a", pd.concat(out).rename(columns={4: "low", 6: "middle", 8: "high"}))
    p.label(
        91.14, 59.79, r"Change in $CYP1A1$ between 1 and 100 µM (log$_2$ units)"
    ).set_parse_math(True)


def controls(p):
    p.panel(0.66, 67.08, "b")
    q = table("ahr_variable_balance.tsv")
    p.data("b", q)
    for j, c in enumerate(cells):
        a = p.axes(16.52 + 37.34 * j, 79.56, 32.63, 31.84)
        y = ylist(a, [r"$" + g + "$" if not j else "" for g in targets], size=6.03)
        t = q[q.context.eq(c)].set_index("gene").loc[targets]
        whisker(a, t.median_sd, y - 0.11, t.min_sd, t.max_sd, "#8C8C8C", ms=3.74, cap=1.55, lw=0.76)
        a.scatter(
            t.target_sd,
            y + 0.117,
            marker="D",
            s=12.48,
            c=cset[c],
            linewidth=0.34,
            edgecolor=K,
            zorder=4,
        )
        a.set(xlim=(0.2, 1.85), xticks=[0.5, 1, 1.5], title=cellname[c])
        if not j:
            legend(
                a,
                [pointkey(gray), pointkey("white", 3.33, "D", K, 0.42)],
                ["25 candidates per gene", "Target"],
                x=1.03,
                y=1.287,
                cw=1.75,
                z=6.16,
            )
    p.label(51.68, 118.32, "Response variability (s.d.)")
    p.panel(91.59, 67.08, "c")
    r = table("ahr_variable.tsv")
    d = table("ahr_reference.tsv").query("subset!='new_group'")
    a = p.axes(105.54, 79.56, 65.94, 31.84)
    u = pd.concat([r.assign(control="variable"), d.assign(control="basal")], ignore_index=True)
    p.data("c", u)
    y = ylist(a, title, size=6.02)
    vzero(a)
    for j, k in enumerate(["basal", "variable"]):
        mat = [u[u.context.eq(c) & u.subset.eq(t) & u.control.eq(k)].gain for c, t in seq]
        assert all(len(v) == 1000 for v in mat)
        violin0 = a.violinplot(
            mat,
            positions=y + 0.165 - 0.33 * j,
            widths=0.27,
            orientation="horizontal",
            showextrema=False,
            bw_method="scott",
            points=130,
        )
        for obj in violin0["bodies"]:
            obj.set_facecolor([ocean, "#C17AB3"][j])
            obj.set_edgecolor([ocean, "#C17AB3"][j])
            obj.set_alpha(0.77)
            obj.set_linewidth(0.4)
    for j, (c, t) in enumerate(seq):
        score = u[u.context.eq(c) & u.subset.eq(t)].set_gain
        assert score.max() - score.min() < 1.0e-10
        a.plot(score.iloc[0], y[j], "D", ms=3.43, mew=0.32, mec=K, color=persimmon)
    a.set(
        xlim=(-0.12, 0.176),
        xticks=[-0.1, -0.05, 0, 0.05, 0.1, 0.15],
        xlabel="Change in AUROC over QSAR",
    )
    legend(
        a,
        [
            Patch(fc=ocean, alpha=0.77),
            Patch(fc="#C17AB3", alpha=0.77),
            pointkey(persimmon, 3.44, "D", K),
        ],
        ["Basal", "Basal and variability", "AhR genes"],
        y=1.281,
        cw=1.19,
        z=5.92,
        lh=1.1,
    )


def plates(p):
    p.panel(0.66, 126.34, "d")
    x = table("ahr_within_plates.tsv")
    p.data("d", x)
    order = [(c, t, k) for c, t in seq for k in ["plate", "plate_fold"]]
    for j, key in enumerate(["estimate", "gain"]):
        a = p.axes(42.67 + 66.55 * j, 138.16, 60.08, 41.72)
        y = ylist(a, ["Plate set", "Plate set and fold"] * 4 if not j else [""] * 8, size=6.0)
        for s in [1, 3, 5]:
            a.axhline(y[s] - 0.5, c="#CCCCCC", lw=0.27)
        if not j:
            for i, name in enumerate(title):
                p.label(1.67, 138.16 + 41.72 * (i + 0.5) / 4, name, 6.08, ha="left")
            q = x[x.arm.eq("programme")].set_index(["context", "subset", "matching"]).loc[order]
            vzero(a)
            for c in cells:
                use = q.index.get_level_values("context") == c
                b = q[use]
                whisker(
                    a, b.estimate, y[use], b.lo, b.hi, cset[c], ms=3.61, m="o", cap=1.23, lw=0.6
                )
            lo = min(-0.15, q.lo.min() - 0.07)
            hi = q.hi.max() + 0.1
            a.set(
                xlim=(lo, hi),
                xticks=np.arange(0, hi, 0.5),
                title="Four-gene response at 100 µM",
                xlabel=r"Active − inactive (log$_2$ units)",
            )
        else:
            vzero(a)
            for i, arm in enumerate(["Qplus", "QSplus"]):
                q = x[x.arm.eq(arm)].set_index(["context", "subset", "matching"]).loc[order]
                assert q.gain_lo.min() > -0.165 and q.gain_hi.max() < 0.381
                whisker(
                    a,
                    q.gain,
                    y + 0.172 - 0.344 * i,
                    q.gain_lo,
                    q.gain_hi,
                    [aqua, navy][i],
                    ms=3.53 - 0.36 * i,
                    m="os"[i],
                    cap=1.07,
                    lw=0.57,
                )
            a.set(
                xlim=(-0.165, 0.381),
                xticks=[-0.1, 0, 0.1, 0.2, 0.3],
                xlabel="Change in concordance",
                title="Adding the three concentration scores",
            )
            legend(
                a,
                [pointkey(aqua), pointkey(navy, 3.25, "s")],
                ["Selected QSAR", "QSAR ensemble"],
                cw=1.51,
                y=1.228,
                z=6.12,
            )


if __name__ == "__main__":
    p = page(24, 190.11)
    dose(p)
    controls(p)
    plates(p)
    p.save()
