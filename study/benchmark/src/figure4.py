"""Separate matched objectives from interventions on pretrained weights."""

from journal import *
from scipy.stats import spearmanr


def data():
    src = W / "source/Fig4"
    src.mkdir(exist_ok=True, parents=True)
    f = table("fidelity_contrasts.tsv").set_index(["cell", "first", "second", "endpoint"])
    g = table(stage + "/pooled.tsv").set_index(["subset", "arm", "reference"])
    methods = [("PR", "TunePR"), ("LDM", "TuneLDM"), ("DIC", "TuneDIC"), ("CG", "LoRA")]
    b = []
    bt = []
    c = []
    ct = []
    for k, (m, t) in enumerate(methods):
        obj = ["RNA", "Joint", "Label"] if k < 3 else []
        for v in obj:
            r = g.loc["all", "Q+*" + v + m, "Q+*" + m]
            bt.append(dict(model=mods[m], objective=v, **r.to_dict()))
        for s in cells:
            h = hs[s]
            a = "Q+" + h
            ref = a + m
            for e in eps:
                for v in obj:
                    r = diff(s, e, a + v + m, ref)
                    b.append(dict(model=mods[m], objective=v, **r.to_dict()))
            # Expression uses every held-out profile. AUROC averages the six labelled tasks in that setting.
            z = f.loc[s, t, m, "all"]
            d = dict(
                cell=s,
                model=mods[m],
                updated=t,
                baseline=m,
                n_rna=z.n,
                n_groups=z.n_groups,
                rho=z.rho,
                rho_lo=z.rho_lo,
                rho_hi=z.rho_hi,
                id_pp=100 * z.id,
                id_pp_lo=100 * z.id_lo,
                id_pp_hi=100 * z.id_hi,
            )
            pair = (s, "Q+*" + t, "Q+*" + m)
            if pair in g.index:
                q = g.loc[pair]
                val = []
                for e in eps:
                    r = diff(s, e, a + t, ref)
                    ct.append(dict(model=mods[m], **r.to_dict()))
                    val.append(r.auc)
                assert abs(np.mean(val) - q["mean"]) < 1.0e-12
                d.update(
                    delta=q["mean"], lo=q.mean_lo, hi=q.mean_hi, higher=q.higher, tasks=q.tasks
                )
            else:
                assert stage != "all" and os.environ.get("VC_FINAL") != "1"
                d.update(delta=np.nan, lo=np.nan, hi=np.nan, higher=np.nan, tasks=np.nan)
            c.append(d)
    b = pd.DataFrame(b)
    bt = pd.DataFrame(bt)
    for vv in bt.itertuples():
        vals = b.loc[(b.model == vv.model) & (b.objective == vv.objective), "auc"]
        assert len(vals) == 12 and abs(vals.mean() - vv.mean) < 1.0e-12
    params = pd.DataFrame(
        [
            (
                "Residual adapter",
                "PRnet, LDM, DeepICER",
                "assay and setting",
                "two projection layers with a width-32 bottleneck",
                "RNA, assay labels or both",
                "same calibrated logistic readout",
            ),
            (
                "Final projection",
                "PRnet, LDM, DeepICER",
                "all training profiles",
                "pretrained output layer with bias",
                "RNA",
                "same calibrated logistic readout",
            ),
            (
                "Low-rank update",
                "CellGemma",
                "all training profiles",
                "final MLP down-projection, rank 8 with quantitative decoder fixed",
                "RNA",
                "same calibrated logistic readout",
            ),
        ],
        columns=[
            "update",
            "models",
            "training_pool",
            "components",
            "objective",
            "assay_prediction",
        ],
    )
    paired = []
    for m in ["PR", "LDM", "DIC"]:
        for cell in cells:
            h = hs[cell]
            for e in eps:
                q = diff(cell, e, "Q+" + h + "R" + m, "Q+" + h + m)
                r = f.loc[cell, "R" + m, m, e]
                assert q.n == r.n
                paired.append(
                    dict(
                        model=mods[m],
                        cell=cell,
                        endpoint=e,
                        n=int(r.n),
                        delta_rho=r.rho,
                        delta_rho_lo=r.rho_lo,
                        delta_rho_hi=r.rho_hi,
                        delta_auc=q.auc,
                        delta_auc_lo=q.lo,
                        delta_auc_hi=q.hi,
                    )
                )
    for name, df in [
        ("a", params),
        ("b", pd.DataFrame(paired)),
        ("c", b),
        ("c_means", bt),
        ("d", pd.DataFrame(c)),
        ("d_assays", pd.DataFrame(ct)),
    ]:
        df.to_csv(src / (name + ".tsv"), sep="\t", index=False)
    return src


def model_graph(p):
    fix = "#B8C4D3"
    fc = "#426184"
    trained = "#7DD1C8"
    tc = "#04756B"
    rest = "#39434F"

    def nodes(x, y, n, fit=True, pitch=2.77, ms=5.55):
        yy = y + np.linspace(-0.5, 0.5, n) * pitch * (n - 1)
        for t in yy:
            p.mark(x, t, trained if fit else fix, tc if fit else fc, ms, "o", 0.42)
        return [(x, t) for t in yy]

    def dense(start, end, fit=True):
        for x, y in start:
            for xx, yy in end:
                p.line(
                    x, y, xx, yy, to_rgba(tc if fit else fc, 0.59 if fit else 0.39), 0.285, level=3
                )

    def plus(x, y):
        p.mark(x, y, white, K, 8.5, "o", 0.49)
        p.line(x - 0.80, y, x + 0.8, y, K, 0.56, level=7)
        p.line(x, y - 0.80, x, y + 0.8, K, 0.56, level=7)

    def skip(x, y, w, h):
        p.line(x, y, x, y - h + 1.0, rest, 0.43)
        p.arc([(x, y - h + 1), (x, y - h + 0.46), (x + 0.4, y - h), (x + 1, y - h)], rest, 0.43)
        p.line(x + 1, y - h, x + w - 1, y - h, rest, 0.43)
        p.arc(
            [(x + w - 1, y - h), (x + w - 0.46, y - h), (x + w, y - h + 0.46), (x + w, y - h + 1)],
            rest,
            0.43,
        )
        p.arrow(x + w, y - h + 1, x + w, y - 1.67, rest, 0.43, 4.39)

    def text(x, y, s, z=6.0):
        p.label(x, y, s, z)

    p.panel(0.65, 2.92, "a")
    for x, col, edge, s in [(71.4, fix, fc, "Fixed"), (89.7, trained, tc, "Updated")]:
        p.mark(x, 2.92, col, edge, 5.28, "o", 0.38)
        p.label(x + 1.9, 2.92, s, 6.14, ha="left")
    text(26.5, 8.25, "Residual adapter", 6.88)
    text(82.0, 8.25, "Output-layer tuning", 6.88)
    text(142.0, 8.25, "CellGemma LoRA", 6.88)
    y = 25.65
    x = 3.5
    p.arrow(x, y, 10.87, y, rest, 0.42, 4.0)
    p.mark(6.0, y, rest, rest, 2.25, "o", 0.22)
    skip(6.0, y, 34.05, 12.08)
    text(23.0, 16.03, "Identity", 5.77)
    a = nodes(12.5, y, 5, False)
    b = nodes(22.75, y, 3)
    c = nodes(33.0, y, 5)
    dense(a, b)
    dense(b, c)
    p.arrow(34.57, y, 38.41, y, rest, 0.42, 4.0)
    plus(40.05, y)
    p.arrow(41.62, y, 47.85, y, rest, 0.48, 4.26)
    out = nodes(49.31, y, 5, False)
    for xx, s in [(12.5, "969"), (22.75, "32"), (33.0, "969"), (49.31, "969")]:
        text(xx, 34.56, s)
    text(22.75, 19.27, "ReLU", 5.71)
    text(13.0, 38.52, "Predicted ranks")
    text(43.7, 38.52, "Adjusted ranks")
    # A frozen representation inside each predictor feeds the native output layer.
    mid = 82.4
    a = nodes(64.2, y, 4, False)
    b = nodes(70.95, y, 6, False)
    c = nodes(78.7, y, 4, False)
    d = nodes(91.6, y, 6)
    dense(a, b, False)
    dense(b, c, False)
    dense(c, d)
    text(71.65, 14.71, "Pretrained model")
    text(87.0, 14.71, "W, b", 6.25)
    p.arrow(93.0, y, 98.3, y, rest, 0.41, 4.4)
    text(102.1, y, "RNA")
    text(78.7, 34.86, "n", 6.08)
    text(91.6, 34.86, "969")
    text(mid, 38.52, "n = 128 (PRnet), 512 (LDM) or 1,024 (DeepICER)", 5.79)
    # A low-rank increment changes the final down projection before the fixed suffix.
    aa = nodes(116.0, 27.2, 5, False)
    bb = nodes(134.65, 27.2, 4, False)
    cc = nodes(125.4, 16.05, 2, True, pitch=2.8)
    dense(aa, bb, False)
    dense(aa, cc)
    dense(cc, bb)
    text(125.4, 11.45, "8", 6.0)
    text(118.3, 16.6, "A", 6.03)
    text(132.42, 16.6, "2B", 6.03)
    text(125.15, 33.45, "W", 6.0)
    text(116.0, 36.42, "10,240")
    text(134.65, 36.42, "2,560")
    p.arrow(136.32, 27.2, 149.85, 27.2, rest, 0.45, 4.22)
    text(142.98, 22.89, "Fixed layers")
    text(142.98, 30.57, "2 positions", 5.66)
    a = nodes(151.38, 27.2, 5, False)
    b = nodes(160.15, 27.2, 3, False)
    c = nodes(169.13, 27.2, 5, False)
    dense(a, b, False)
    dense(b, c, False)
    for xx, s in [(151.38, "5,120"), (160.15, "192"), (169.13, "969")]:
        text(xx, 36.42, s)
    text(160.15, 17.86, "RNA decoder")
    p.line(53.95, 11.0, 53.95, 39.75, "#B1B1B1", 0.26)
    p.line(108.82, 11.0, 108.82, 39.75, "#B1B1B1", 0.26)


def association(p, b):
    p.panel(0.65, 45.37, "b")
    a = p.axes(13.37, 50.91, 55.28, 41.2)
    assert len(b) == 36 and b.delta_rho.gt(0).all() and sum(b.delta_auc > 0) == 12
    hzero(a)
    v = spearmanr(b.delta_rho, b.delta_auc).statistic
    a.scatter(b.delta_rho, b.delta_auc, color="black", alpha=0.70, s=8.5, lw=0, edgecolors="none")
    a.set(
        xlim=(0.046, 0.147),
        xticks=[0.06, 0.08, 0.1, 0.12, 0.14],
        xlabel="Change in profile correlation (ρ)",
        ylim=(-0.043, 0.031),
        yticks=np.arange(-0.04, 0.031, 0.02),
        ylabel="Change in AUROC",
    )
    a.set_title("RNA training, all profiles", pad=3.45)
    a.yaxis.set_major_formatter(decimals())
    a.xaxis.set_major_formatter(decimals())
    a.text(0.04, 0.949, "Spearman ρ = " + fmt(v, 3), transform=a.transAxes, fontsize=6.16, va="top")
    for condition, txt, x, y, ha in [
        [("LDM", "HepaRG", "Ames"), "Ames, HepaRG", 0.0955, 0.0134, "right"],
        [("LDM", "MCF7", "Ames"), "Ames, MCF-7", 0.139, 0.0256, "right"],
        [("LDM", "HepaRG", "MMP"), "MMP, HepaRG", 0.087, -0.0324, "right"],
        [("LDM", "MCF7", "MMP"), "MMP, MCF-7", 0.137, -0.034, "right"],
    ]:
        item = b.set_index(["model", "cell", "endpoint"]).loc[condition]
        connect(a, txt, item.delta_rho, item.delta_auc, x, y, ha=ha, size=5.77)


def objective(p, c, w):
    p.panel(72.3, 45.37, "c")
    a = p.axes(86.15, 50.91, 85.48, 41.2)
    hzero(a)
    cols = [ocean, sea, orange]
    keys = ["RNA", "Joint", "Label"]
    models = ["PRnet", "LDM", "DeepICER"]
    for j, mo in enumerate(models):
        t = c[c.model == mo].pivot(index=["cohort", "endpoint"], columns="objective", values="auc")[
            keys
        ]
        assert len(t) == 12
        x = np.arange(3) + j * 3.66
        # Each trajectory links exactly one assay and exposure setting.
        for i, y in enumerate(t.values):
            a.plot(x, y, c=to_rgba("#555555", 0.3), marker="o", ms=2.57, mew=0, lw=0.37, zorder=2)
        for k, (obj, col) in enumerate(zip(keys, cols)):
            v = w[(w.model == mo) & (w.objective == obj)].iloc[0]
            xx = x[k]
            a.plot(xx, v["mean"], color="white", marker="o", ms=5.0, mew=0, zorder=2.8)
            whisker(
                a,
                xx,
                v["mean"],
                v.mean_lo,
                v.mean_hi,
                col,
                orient="y",
                ms=4.12,
                lw=0.81,
                cap=1.63,
                z=4,
            )
        tr = blended_transform_factory(a.transData, a.transAxes)
        a.plot([x[0] - 0.41, x[-1] + 0.41], [-0.15] * 2, transform=tr, lw=0.27, c=K, clip_on=False)
        a.text(x[1], -0.185, mo, transform=tr, ha="center", va="top", fontsize=6.14)
    a.set(
        ylim=(-0.072, 0.03),
        yticks=np.arange(-0.06, 0.031, 0.02),
        xlim=(-0.53, 9.85),
        xticks=[j * 3.66 + i for j in range(3) for i in range(3)],
        xticklabels=["RNA", "Both", "Assay"] * 3,
        ylabel="Change in AUROC",
    )
    a.yaxis.set_major_formatter(decimals())
    a.set_title("Training objective, matched compounds", pad=3.45)


def tuning(p, d):
    p.panel(0.65, 107.66, "d")
    assert len(d) == 8 and d.delta.notna().all()
    for k, (x, w, tag, lo, hi, xl, lim, ticks) in enumerate(
        [
            (
                23.93,
                43.55,
                "rho",
                "rho_lo",
                "rho_hi",
                "Change in profile correlation (ρ)",
                (-0.009, 0.177),
                [0, 0.05, 0.1, 0.15],
            ),
            (
                74.84,
                40.7,
                "id_pp",
                "id_pp_lo",
                "id_pp_hi",
                "Change in correct identification (pp)",
                (-1.8, 5.57),
                [-1, 0, 1, 2, 3, 4, 5],
            ),
            (
                123.13,
                47.71,
                "delta",
                "lo",
                "hi",
                "Change in mean AUROC",
                (-0.032, 0.011),
                [-0.03, -0.02, -0.01, 0, 0.01],
            ),
        ]
    ):
        a = p.axes(x, 113.54, w, 30.56)
        vzero(a)
        y = np.arange(4)[::-1]
        for j, cell in enumerate(cells):
            v = d[d.cell == cell]
            assert v.model.tolist() == ["PRnet", "LDM", "DeepICER", "CellGemma"]
            whisker(
                a,
                v[tag],
                y + (0.5 - j) * 0.37,
                v[lo],
                v[hi],
                cset[cell],
                ms=3.76,
                lw=0.57,
                cap=1.41,
            )
        a.set(xlim=lim, xticks=ticks, xlabel=xl, yticks=y, ylim=(-0.55, 3.55))
        if k == 0:
            a.set_yticklabels(["PRnet", "LDM", "DeepICER", "CellGemma"])
            a.tick_params(axis="y", pad=2.68)
        else:
            a.set_yticklabels([])
        a.spines.left.set_visible(False)
        a.tick_params(axis="y", length=0)
        if k == 1:
            a.legend(
                [pointkey(cset[c]) for c in cells],
                [cellname[c] for c in cells],
                ncol=2,
                loc="lower center",
                bbox_to_anchor=(0.40, 1.065),
                handlelength=0.8,
                columnspacing=1.68,
            )
        else:
            a.xaxis.set_major_formatter(decimals())
    p.line(6.6, 114.75, 6.6, 135.07, K, 0.34)
    p.label(4.1, 124.77, "Output layer", 5.72, rot=90)
    p.label(4.1, 140.14, "LoRA", 5.78)


def selection(p):
    from matplotlib.patches import Patch
    from selector_validation import families

    order = ["Agreement", "Identification", "Assay17"]
    titles = ["Profile correlation", "Identification", "Assay AUROC"]
    t = table("choice_decisions.tsv")
    names = {k: f for f, v in families.items() for k in v}
    rows = []
    for rule, label in zip(order, titles):
        a = t.loc[t.rule == rule].copy()
        assert a.ties.eq(1).all() and len(a) == 60
        if rule != "Assay17":
            assert a.groupby(["cell", "outer"]).selected.nunique().max() == 1
            a = a.drop_duplicates(["cell", "outer"]).assign(endpoint="all")
        a["family"] = a.selected.map(names)
        assert a.family.notna().all()
        a["family_group"] = a.family.where(a.family.isin(["DIC", "PR", "ExPO"]), "Other")
        rows.append(a)
    r = pd.concat(rows)
    p.data("e", r)
    p.panel(0.65, 158.5, "e")
    p.panel(86.12, 158.5, "f")
    ax = p.axes(26.38, 165.46, 53.35, 27.11)
    y = np.arange(3)[::-1]
    cols = ["#5D6FAC", "#73C1B2", "#F3A064", "#BEBEBE"]
    cats = ["DIC", "ExPO", "PR", "Other"]
    left = np.zeros(3)
    denom = r.groupby("rule").size().reindex(order).to_numpy()
    assert np.array_equal(denom, [10, 10, 60])
    for col, group in zip(cols, cats):
        z = (
            r[r.family_group == group]
            .groupby("rule")
            .size()
            .reindex(order, fill_value=0)
            .to_numpy()
        )
        width = 100 * z / denom
        ax.barh(y, width, height=0.57, left=left, fc=col, ec="white", lw=0.25)
        left += width
    ax.set(
        xticks=[0, 25, 50, 75, 100],
        xlim=(0, 100),
        xlabel="Model family selected (%)",
        yticks=y,
        ylim=(-0.51, 2.51),
        yticklabels=[f"{s} ({n})" for s, n in zip(titles, denom)],
    )
    ax.tick_params(axis="y", pad=2.52, length=0)
    ax.spines.left.set_visible(False)
    ax.legend(
        [Patch(fc=c) for c in cols],
        ["DeepICER", "ExPO", "PRnet", "Other"],
        handlelength=1.39,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.37, 1.121),
        columnspacing=1.48,
    )
    b = p.axes(112.27, 165.46, 58.61, 27.11)
    s = table("choice_macro.tsv")
    k = order + ["FamilyAverage"]
    z = s[s.method.isin(k) & s.relative_to.eq("reference")]
    p.data("f", z)
    vzero(b)
    for n, (base, c) in enumerate(zip(["Q", "QS"], [gcol["Q"], navy])):
        w = z[z.base.eq(base)].set_index("method").loc[k]
        assert -0.011 <= w.lo.min() and w.hi.max() <= 0.011
        whisker(
            b,
            w["mean"],
            np.arange(4)[::-1] + (0.5 - n) * 0.39,
            w.lo,
            w.hi,
            c,
            ms=3.55 - 0.27 * n,
            m="s" if n else "o",
            cap=1.22,
            lw=0.57,
        )
    b.set(
        xlabel="Mean change in AUROC",
        xlim=(-0.011, 0.011),
        xticks=[-0.01, -0.005, 0, 0.005, 0.01],
        yticks=np.arange(4)[::-1],
        ylim=(-0.56, 3.56),
        yticklabels=titles + ["Family average"],
    )
    b.tick_params(axis="y", pad=2.49, length=0)
    b.spines.left.set_visible(False)
    b.legend(
        [pointkey(gcol["Q"]), pointkey(navy, 3.2, "s")],
        ["QSAR", "QSAR ensemble"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.121),
        handlelength=0.93,
        columnspacing=1.42,
    )


def main():
    src = data()
    p = Plate("Fig4", 201.55)
    tab = lambda name: pd.read_table(src / (name + ".tsv"))
    model_graph(p)
    association(p, tab("b"))
    objective(p, tab("c"), tab("c_means"))
    tuning(p, tab("d"))
    selection(p)
    p.save()


if __name__ == "__main__":
    main()
