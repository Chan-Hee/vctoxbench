"""Candidate marker programmes, nominal concentration and cross-screen transfer."""

from supstyle import *

order = ["Magnitude", "p53", "NRF2", "ISR", "AhR", "ER"]
nm = ["Global", "p53", "NRF2", "ISR", "AhR", "ER"]
yn = [labels[e] + ", " + n for e, n in zip(eps, nm)]


def matrix(p):
    p.panel(0.64, 3.1, "a")
    m = table("marker_contrast.tsv").query("level==8")
    assert len(m) == 72 and m["diff"].abs().max() < 1.2
    p.data("a", m)
    z = m.set_index(["context", "endpoint", "programme"])
    norm = mc.AsinhNorm(0.136, -1.2, 1.2)
    cm = mpl.colormaps["RdBu_r"]
    for i, c in enumerate(cells):
        a = p.axes(11.06 + 76.22 * i, 13.21, 70.44, 43.86)
        b = z.loc[c]
        x = b["diff"].unstack().loc[eps, order]
        assert np.array_equal(b.example.unstack().loc[eps, order].to_numpy(), np.eye(6, dtype=bool))
        show_matrix(
            a,
            x,
            nm,
            [labels[e] if not i else "" for e in eps],
            norm,
            cm,
            lambda v: fmt(v, 2),
            xticksize=6.08,
            yticksize=6.15,
            annot_size=6.05,
            top=True,
            stroke=0.195,
        )
        for j in range(6):
            a.add_patch(pat.Rectangle((j - 0.49, j - 0.49), 0.98, 0.98, fill=False, ec=K, lw=0.44))
        a.set_title(celldes[c], pad=4.0)
    ramp(
        p,
        161.07,
        15.05,
        2.54,
        40.35,
        cm,
        norm,
        [-1.2, -0.5, -0.2, 0, 0.2, 0.5, 1.2],
        title="Active − inactive (log$_2$)",
        orientation="vertical",
    )


def doses(p):
    p.panel(0.64, 63.38, "b")
    d = table("marker_doses.tsv").query('subset=="both"')
    assert (
        len(d) == 36
        and d.valid.min() > 1900
        and d.gain_lo.min() > -0.08
        and d.gain_hi.max() < 0.145
    )
    p.data("b", d)
    shades = [ocean, persimmon, sea]
    for j, c in enumerate(cells):
        ax = p.axes(19.83 + 78.63 * j, 74.46, 73.35, 45.77)
        y = ylist(ax, yn if not j else [""] * 6, size=6.09)
        vzero(ax)
        for k, tag in enumerate(["low_mid", "high", "all_three"]):
            q = d[d.context.eq(c) & d.arm.eq(tag)].set_index("endpoint").loc[eps]
            assert q.programme.tolist() == order
            whisker(
                ax,
                q.gain,
                y + 0.234 * (1 - k),
                q.gain_lo,
                q.gain_hi,
                shades[k],
                m=["o", "^", "s"][k],
                ms=[3.3, 3.7, 3.15][k],
                cap=1.1,
                lw=0.52,
            )
        ax.set(
            xlim=(-0.08, 0.145),
            xticks=[-0.05, 0, 0.05, 0.1],
            title=cellname[c],
            xlabel="Change in AUROC over QSAR",
        )
        if not j:
            legend(
                ax,
                [pointkey(co, 3.48, m) for co, m in zip(shades, ["o", "^", "s"])],
                ["1 and 10 µM", "100 µM", "All three concentrations"],
                x=1.032,
                y=1.176,
                cw=1.94,
            )


def carry(p):
    p.panel(0.64, 134.31, "c")
    x = table("marker_ensemble.tsv")
    d = x[x.example & ~x.arm.str.contains("[+]")]
    assert len(d) == 36
    p.data("c", d)
    for j, tag in enumerate(["both", "single", "new_group"]):
        ax = p.axes(19.83 + 52.42 * j, 145.48, 47.55, 46.24)
        y = ylist(ax, yn if not j else [""] * 6, size=6.09)
        vzero(ax)
        for k, c in enumerate(cells):
            d0 = d[d.context.eq(c) & d.subset.eq(tag)].set_index("endpoint").loc[eps]
            assert d0.arm.tolist() == order
            ix = d0.valid.to_numpy() > 0
            for yy in y[~ix]:
                ax.text(
                    -0.16,
                    yy + 0.169 - 0.338 * k,
                    "n.e.",
                    fontsize=5.69,
                    color="#424242",
                    ha="center",
                    va="center",
                )
            q = d0[ix]
            assert q.gain_lo.min() > -0.22 and q.gain_hi.max() < 0.22
            whisker(
                ax,
                q.gain,
                y[ix] + 0.169 - 0.338 * k,
                q.gain_lo,
                q.gain_hi,
                cset[c],
                m=["o", "s"][k],
                ms=3.68 - k * 0.29,
                lw=0.54,
                cap=1.2,
            )
        ax.set(
            xlim=(-0.22, 0.22),
            xticks=[-0.2, -0.1, 0, 0.1, 0.2],
            title=["Shared compounds", "One screen only", "Unshared scaffold groups"][j],
        )
        if j == 1:
            legend(
                ax,
                [pointkey(aqua), pointkey(ocean, 3.11, "s")],
                ["HepaRG", "MCF-7"],
                y=1.173,
                cw=1.85,
            )
    p.label(95.83, 198.71, "Change in AUROC over QSAR ensemble")


if __name__ == "__main__":
    p = page(16, 201.7)
    matrix(p)
    doses(p)
    carry(p)
    p.save()
