"""Screening estimates with one selection rule applied throughout. No merging of disparate label sets."""

from journal import *
from estimate import read
from sklearn.metrics import precision_recall_curve, average_precision_score


def make():
    root = W / "source/Fig7"
    root.mkdir(parents=True, exist_ok=True)
    a = []
    b = []
    inc = []
    compounds = set()
    for e in eps:
        x, cols = read("screening", e, stage)
        compounds.update(x.parent_key)
        t = perf("screening", e)
        y = x.y.to_numpy(int)
        k = int(sum(y))
        ok = min(k, len(y) - k) >= 10
        assert ok == (e != "LDH")
        inc.append(dict(endpoint=e, assessed=len(y), positive=k, negative=len(y) - k, estimable=ok))
        if not ok:
            continue
        for arm in ["OneV", "Q", "Q+OneV", "QS", "QS+OneV"]:
            r = t.loc[arm]
            assert len(y) == r.n and k == r.positive
            b.append(ainfo("screening", e, arm))
            if arm in ("Q", "OneV"):
                pr, re, _ = precision_recall_curve(y, x[arm])
                check = -np.sum(np.diff(re) * pr[:-1])
                assert (
                    abs(check - r.ap) < 1.0e-12
                    and abs(check - average_precision_score(y, x[arm])) < 1.0e-12
                )
                # Keep the exact empirical PR path, including threshold ties. Collapsed intervals have collinear endpoints.
                coords = np.stack([re, pr], axis=-1)
                m = (np.diff(re)[:-1] != 0) | (np.diff(re)[1:] != 0)
                coords = coords[np.r_[True, m, True]]
                assert abs(-np.sum(np.diff(coords[:, 0]) * coords[:-1, 1]) - r.ap) < 1.0e-12
                a.append(
                    pd.DataFrame(
                        dict(
                            endpoint=e,
                            arm=arm,
                            recall=coords[:, 0],
                            precision=coords[:, 1],
                            prevalence=y.mean(),
                            order=np.arange(len(coords)),
                            ap=r.ap,
                            n=r.n,
                            positive=k,
                        )
                    )
                )
    assert len(compounds) == 9361
    sc = table("shortlists.tsv").query('selection=="pooled" and arm in ["Q+OneV","QS"]').copy()
    assert len(sc) == 10

    effects = []
    for e in eps[1:]:
        for model, ref in [("Q+OneV", "Q"), ("QS", "Q"), ("QS+OneV", "QS")]:
            r = diff("screening", e, model, ref)
            if ref == "Q":
                d0 = perf("screening", e).loc[model]
                assert np.allclose([r.auc, r.lo, r.hi], triplet(d0))
            effects.append(r.to_dict())
    depth = table("screen_depth.tsv")
    z0 = depth[(depth.reference == "Q") & (depth.tested_pct == 10)].copy()
    assert len(z0) == 20 and np.allclose(z0.found, z0.found.round())
    for item in sc.itertuples():
        v = z0[(z0.endpoint == item.endpoint) & (z0.arm == item.arm)].iloc[0]
        assert np.allclose(
            [v.net, v.found, v.change_pp_lo, v.change_pp_hi],
            [item.net, item.found, item.change_pp_lo, item.change_pp_hi],
        )
    for name, d in [
        ("a", pd.concat(a)),
        ("b", pd.DataFrame(effects)),
        ("b_performance", pd.DataFrame(b)),
        ("c", z0),
        ("c_exchanges", sc),
        ("d", depth),
        ("eligibility", pd.DataFrame(inc)),
    ]:
        d.to_csv(root / (name + ".tsv"), sep="\t", index=False)
    return root


endpoints = list(eps)[1:]
arms = ["Q", "OneV", "Q+OneV", "QS", "QS+OneV"]
cc = {"Q": DARK, "OneV": aqua, "Q+OneV": sea, "QS": ocean, "QS+OneV": orange}


def curves(p, tab):
    z = tab("a")
    p.panel(0.65, 2.82, "a")
    for i, e in enumerate(endpoints):
        a = p.axes(11.45 + 33.12 * i, 12.02, 28.09, 28.1)
        for k in ["OneV", "Q"]:
            q = z[(z.endpoint == e) & (z.arm == k)].sort_values("order")
            assert np.isclose(-np.sum(np.diff(q.recall) * q.precision.values[:-1]), q.ap.iloc[0])
            a.step(q.recall, q.precision, where="post", color=cc[k], lw=0.62, alpha=0.95)
        hzero(a, v=q.prevalence.iloc[0], lw=0.39)
        a.set(
            xlim=(0, 1.006),
            ylim=(-0.01, 1.015),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            ylabel="Precision" if i == 0 else "",
            xlabel="Recall",
        )
        if i:
            a.set_yticklabels([])
        a.set_title(labels[e], pad=3.0)
        if i == 2:
            a.legend(
                [
                    linekey(cc["Q"]),
                    linekey(cc["OneV"]),
                    linekey("#777777", lw=0.52, ls=(0, (3.0, 2.0))),
                ],
                ["QSAR", "Predicted RNA", "Prevalence"],
                loc="lower center",
                bbox_to_anchor=(0.5, 1.221),
                ncol=3,
                columnspacing=1.63,
                borderaxespad=0.0,
            )


def effects(p, tab):
    p.panel(0.65, 52.34, "b")
    p.panel(74.9, 52.34, "c")
    t = tab("b")
    v = tab("c")
    y0, height = 64.3, 35.3
    a = p.axes(11.45, y0, 57.74, height)
    vzero(a)
    models = ["Q+OneV", "QS", "QS+OneV"]
    y = np.arange(5)[::-1]
    for i, k in enumerate(models):
        q = t[t.arm == k].set_index("endpoint").loc[endpoints]
        whisker(a, q.auc, y + (0.285 * (1 - i)), q.lo, q.hi, cc[k], lw=0.54, cap=1.19, ms=3.48)
    a.set(
        yticks=y,
        yticklabels=[labels[e] for e in endpoints],
        ylim=(-0.5, 4.5),
        xlim=(-0.011, 0.0385),
        xticks=[-0.01, 0, 0.01, 0.02, 0.03],
        xlabel="Change in AUROC",
    )
    a.xaxis.set_major_formatter(decimals())
    a.tick_params(axis="y", length=0, pad=2.19)
    a.spines.left.set_visible(False)
    a.legend(
        [pointkey(cc[k]) for k in models],
        ["Add RNA to QSAR", "Ensemble versus QSAR", "Add RNA to ensemble"],
        loc="lower center",
        ncol=1,
        bbox_to_anchor=(0.49, 1.038),
        handlelength=0.68,
        labelspacing=0.24,
        borderaxespad=0.0,
    )
    left = 77.2
    columns = [left + 5.2, 94.4, 104.5, 115.12, 126.46, 138.92, 151.48, 165.55]
    p.label(146.09, 54.54, "Active compounds recovered", 6.51)
    p.line(120.75, 56.82, 172.86, 56.82, K, 0.33)
    for x, title in zip(
        columns, ["Assay", "Total", "Active", "Tested", "QSAR", "+ RNA", "Ensemble", "+ RNA"]
    ):
        p.label(x, 60.09, title, 5.95)
    p.line(left, y0 - 0.44, 172.86, y0 - 0.44, K, 0.38)
    for i, e in enumerate(endpoints):
        row = v[v.endpoint == e].set_index("arm").loc[["Q"] + models]
        info = row.iloc[0]
        val = [info.n, info.positive, info.assayed] + row.found.tolist()
        for j, (x, z) in enumerate(zip(columns, [labels[e]] + [f"{k:,.0f}" for k in val])):
            p.label(x, y0 + height * (i + 0.5) / 5, z, 6.34)
    p.line(left, y0 + height, 172.86, y0 + height, K, 0.38)
    p.label(125.06, y0 + height + 4.55, "Test budget, 10% of each assay set", 6.23)


def depths(p, tab):
    p.panel(0.65, 111.29, "d")
    q = tab("d")
    for i, e in enumerate(endpoints):
        a = p.axes(11.45 + 33.12 * i, 120.33, 28.09, 29.95)
        hzero(a, lw=0.36)
        vzero(a, 10, c="#AAAAAA", lw=0.36)
        for k in ["Q+OneV", "QS"]:
            d = q[(q.endpoint == e) & (q.arm == k) & (q.reference == "Q")].sort_values("tested_pct")
            assert len(d) == 30
            line_ci(
                a,
                d.tested_pct,
                d.change_pp,
                d.change_pp_lo,
                d.change_pp_hi,
                cc[k],
                alpha=0.2,
                lw=0.79,
            )
            a.plot(
                10,
                d.change_pp.iloc[9],
                color=cc[k],
                marker="o",
                ms=3.26,
                mew=0.28,
                mec=white,
                zorder=4,
            )
        a.set(
            ylim=(-3.8, 10.15),
            yticks=[-2, 0, 2, 4, 6, 8, 10],
            xlim=(0, 30.5),
            xticks=[0, 10, 20, 30],
            ylabel="Change in recall (pp)" if i == 0 else "",
            xlabel="Compounds tested (%)",
        )
        if i:
            a.set_yticklabels([])
        a.set_title(labels[e], pad=2.87)
        if i == 2:
            a.legend(
                [linekey(cc[k], mark="o") for k in ["Q+OneV", "QS"]],
                ["QSAR + RNA versus QSAR", "Ensemble versus QSAR"],
                loc="lower center",
                bbox_to_anchor=(0.5, 1.20),
                ncol=2,
                columnspacing=1.81,
                borderaxespad=0,
            )


def triage(p):
    # The last row is an independent retrospective exercise in *profiled* chemicals.
    t = table("triage_mmp.tsv")
    assert len(t) == 123 and t.before.sum() == t.after.sum()
    assert (t.before == t.before_margin.gt(0)).all() and (t.after == t.after_margin.gt(0)).all()
    q = table("triage_macro.tsv").query('reference=="QS" and selection=="within" and split=="main"')
    assert len(q) == 12 and q.draws.eq(5000).all()
    p.data("e", t)
    p.data("f", q)
    alloc = table("allocation_macro.tsv")
    assert len(alloc) == 3 and alloc.draws.eq(5000).all()
    p.data("f_allocation", alloc)
    p.panel(0.65, 163.04, "e")
    p.panel(79.14, 163.04, "f")
    p.label(41.53, 163.0, "MCF-7, MMP (123 near the cutoff)", 6.53)
    p.label(130.64, 163.0, "Profiled compounds (six assays, two settings)", 6.53)
    ax = p.axes(12.81, 172.91, 57.8, 32.7)
    hzero(ax, c="#535353", lw=0.43)
    vzero(ax, c="#535353", lw=0.43)
    cols = [gray, blue]
    for i in [0, 1]:
        d = t[t.y == i]
        ax.scatter(
            d.before_margin,
            d.after_margin,
            facecolors=cols[i],
            alpha=0.65 if i else 0.59,
            lw=0,
            s=8.11,
            zorder=3 + i,
        )
    ax.set(
        xlim=(-0.23, 0.25),
        ylim=(-0.849, 0.536),
        xticks=[-0.2, -0.1, 0, 0.1, 0.2],
        yticks=[-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4],
        xlabel="Ensemble score − cutoff",
        ylabel="Score with RNA − cutoff",
    )
    ax.xaxis.set_major_formatter(decimals(1))
    ax.yaxis.set_major_formatter(decimals(1))
    for gained, word, x, y, ha in [
        (True, "Gained", -0.22, 0.48, "left"),
        (False, "Lost", 0.239, -0.79, "right"),
    ]:
        z = t[(t.after == gained) & (t.before != gained)]
        ax.text(
            x,
            y,
            word + " " + str(int(z.y.sum())) + "/" + str(len(z)),
            fontsize=6.02,
            ha=ha,
            va="top" if gained else "bottom",
            color=K,
        )
    ax.legend(
        [pointkey(cols[j], ms=3.45, alpha=0.9) for j in [1, 0]],
        ["Active", "Inactive"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=2,
        handlelength=0.8,
        columnspacing=1.47,
        borderaxespad=0,
    )
    ax = p.axes(91.42, 172.91, 80.17, 32.7)
    levels = ["sample", "boundary", "double", "fivefold", "all"]
    names = ["Sampled\n10%", "Near cutoff\n10%", "Top 20%", "Top 50%", "All"]
    hzero(ax, c="#353535", lw=0.36)
    for i, (method, name) in enumerate(
        zip(["V", "M", "Whole"], ["Predicted, 969", "Measured, 969", "Measured, 18,917"])
    ):
        z = (
            q[q.arm == method]
            .set_index("strategy")[["change_pp", "change_pp_lo", "change_pp_hi"]]
            .copy()
        )
        row = alloc[alloc.arm == method].iloc[0]
        assert abs(z.at["boundary", "change_pp"] - row.near_gain) < 1.0e-10
        z.loc["sample"] = [row["random_gain" + s] for s in ("", "_lo", "_hi")]
        z = z.loc[levels]
        x = np.arange(5) + (i - 1) * 0.24
        y = z.change_pp
        ax.bar(x, y, 0.221, fc=gcol[method], alpha=0.83, lw=0, label=name, zorder=2)
        ax.errorbar(
            x,
            y,
            yerr=[y - z.change_pp_lo, z.change_pp_hi - y],
            fmt="none",
            ecolor="#202020",
            elinewidth=0.44,
            capsize=1.4,
            capthick=0.4,
            zorder=3,
        )
    ax.set(
        xticks=np.arange(5),
        xticklabels=names,
        ylim=(-2.4, 17.5),
        yticks=[0, 5, 10, 15],
        xlim=(-0.5, 4.5),
        ylabel="Extra actives per 100 tests",
        xlabel="Compounds rescored with RNA",
    )
    ax.legend(
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.05),
        columnspacing=1.07,
        handlelength=1.17,
        handletextpad=0.42,
        borderaxespad=0,
        fontsize=5.89,
    )


def main():
    root = make()
    tab = lambda key: pd.read_table(root / (key + ".tsv"))
    p = Plate("Fig7", 216.73)
    curves(p, tab)
    effects(p, tab)
    depths(p, tab)
    triage(p)
    p.save()


if __name__ == "__main__":
    main()
