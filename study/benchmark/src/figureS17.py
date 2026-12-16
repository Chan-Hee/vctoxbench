"""Individual AhR target responses on the common chemical axis and contribution of each feature."""

from supstyle import *
from base import f, cohort_mask

genes = ["CYP1A1", "CYP1B1", "AHRR", "TIPARP"]


def response(p):
    p.panel(0.64, 3.23, "a")
    qs = mpl.colormaps["Greys"]
    expr = mpl.colormaps["RdBu_r"]
    norm = mc.AsinhNorm(0.65, vmin=-10.5, vmax=10.5)
    p.label(25.7, 3.32, "QSAR score", ha="right")
    ramp(p, 28.15, 2.12, 21.12, 2.45, qs, mc.Normalize(0, 1), [0, 0.5, 1])
    p.label(97.4, 3.32, r"Expression (log$_2$ change)", ha="right").set_parse_math(True)
    ramp(p, 99.6, 2.12, 64.84, 2.45, expr, norm, [-10, -4, -1, 0, 1, 4, 10])
    obs = pd.read_table(W / "validation/marker_measurements.tsv.gz", float_precision="round_trip")
    ix = np.flatnonzero(cohort_mask("both", "AhR"))
    src = f.iloc[ix][["parent_key", "AhR"]].copy()
    for c in cells:
        with np.load(W / "validation" / ("ahr_scores_" + c + ".npz")) as a:
            q = pd.Series(a["scores"][:, list(a["columns"]).index("Q")], index=a["index"])
        k = q.loc[ix]
        if "Q" in src:
            assert np.max(abs(k - src.Q)) < 1.0e-11
        else:
            src["Q"] = k
    ref = src.sort_values(["AhR", "Q", "parent_key"], ascending=[False, False, True])
    ref["position"] = np.arange(1, len(ref) + 1)
    obs = (
        obs[["parent_key", "context", "level", "dose_uM"] + genes]
        .merge(ref, on="parent_key", validate="many_to_one")
        .sort_values(["context", "level", "position"])
    )
    assert len(obs) == 717 * 6 and int(ref.AhR.sum()) == 108
    p.data("a", obs)
    assert np.abs(obs[genes]).max().max() < 10.5
    left, right = 26.21, 173.02
    p.label(24.88, 16.88, "QSAR score", 6.03, ha="right")
    p.label(10.21, 16.88, "µM", 6.03, ha="right")

    def strip(x, w, y, h, arr, cm, scale):
        ax = p.axes(x, y, w, h, show=False)
        ax.pcolormesh(
            arr, cmap=cm, norm=scale, edgecolors="face", linewidth=0.044, antialiased=False
        )
        ax.set_ylim(len(arr), 0)

    for call, head in [(1, "Active"), (0, "Inactive")]:
        sub = ref[ref.AhR == call]
        dx = (right - left - 1.21) / len(ref)
        w = len(sub) * dx
        x = left if call else right - w
        p.label(x + w / 2, 11.08, f"{head} ({len(sub)})", 6.32)
        p.line(x, 13.04, x + w, 13.04, K, 0.26)
        strip(x, w, 14.75, 3.68, sub.Q.to_numpy()[None, :], qs, mc.Normalize(0, 1))
        for j, cell in enumerate(cells):
            y0 = 19.69 + j * 45.9
            if call:
                p.label(2.01, y0 + 21.94, celldes[cell], 6.53, rot=90)
            for i, level in enumerate([4, 6, 8]):
                b = obs.loc[(obs.context == cell) & (obs.level == level) & (obs.AhR == call)]
                assert np.array_equal(b.parent_key, sub.parent_key)
                y = y0 + i * 14.87
                h = 14.04
                strip(x, w, y, h, b[genes].to_numpy().T, expr, norm)
                if call:
                    p.label(10.21, y + h / 2, ["1", "10", "100"][i], 6.24, ha="right")
                    p.line(11.46, y, 11.46, y + h, K, 0.25)
                    for a, g in enumerate(genes):
                        p.label(left - 1.12, y + h * (a + 0.5) / 4, g, 6.1, ha="right", it=True)


def controls(p):
    p.panel(0.64, 115.6, "b")
    detail = table("ahr_controls.tsv").query('arm!="Q" and subset!="new_group"')
    assert len(detail) == 60
    p.data("b", detail)
    q = detail.set_index(["context", "subset", "arm"])
    lst = (
        [("set", "Four genes")]
        + [(n, n) for n in genes]
        + [("omit_" + n, "Omit " + n) for n in genes]
        + [
            (n + "_imputed", title)
            for n, title in [
                ("landmark", "969 landmarks"),
                ("omit_TIPARP", "Without TIPARP"),
                ("structure", "Fingerprint"),
                ("PR", "PRnet"),
                ("LDM", "LDM"),
                ("DIC", "DeepICER"),
            ]
        ]
    )
    titles = (
        ["Four genes"]
        + [r"$" + n + "$" for n in genes]
        + [r"Omit $" + n + "$" for n in genes]
        + ["969 landmarks", r"Without $TIPARP$", "Fingerprint", "PRnet", "LDM", "DeepICER"]
    )
    top, h = 125.72, 78.55
    for j, tag in enumerate(["both", "single"]):
        ax = p.axes(29.56 + 74.45 * j, top, 68.57, h)
        y = ylist(ax, titles if not j else [""] * len(titles), size=6.01)
        vzero(ax)
        for b in [4.5, 8.5]:
            ax.axhline(y[int(b)] - 0.5, lw=0.29, color="#C0C0C0")
        if not j:
            for b, t, lab in [(0, 9, "Measured"), (9, 15, "Inferred")]:
                p.line(5.55, top + b * h / 15 + 0.24, 5.55, top + t * h / 15 - 0.24, K, 0.26)
                p.label(3.0, top + (b + t) * h / 30, lab, 6.39, rot=90)
        for k, c in enumerate(cells):
            a = q.loc[[(c, tag, label) for label, _ in lst]]
            assert -0.118 < a.gain_lo.min() and a.gain_hi.max() < 0.24
            whisker(
                ax,
                a.gain,
                y + 0.172 - 0.344 * k,
                a.gain_lo,
                a.gain_hi,
                cset[c],
                m=["o", "s"][k],
                ms=3.58 - k * 0.44,
                lw=0.55,
                cap=1.13,
            )
        ax.set(
            xlim=(-0.118, 0.24),
            xticks=[-0.1, 0, 0.1, 0.2],
            title=["Shared compounds", "One screen only"][j],
        )
        if not j:
            legend(
                ax,
                [pointkey(aqua), pointkey(ocean, 3.15, "s")],
                ["HepaRG", "MCF-7"],
                x=1.035,
                y=1.109,
                cw=2.0,
            )
    p.label(101.1, 211.12, "Change in AUROC over QSAR")


if __name__ == "__main__":
    p = page(17, 214.25)
    response(p)
    controls(p)
    p.save()
