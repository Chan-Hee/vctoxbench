"""Screening performance and transfer of models trained on the profiled compounds."""

from supstyle import *

assays = eps[1:]


def budget(p):
    p.panel(0.64, 2.86, "a")
    levels = ["OneV", "Q", "Q+OneV", "QS"]
    names = ["Predicted RNA", "QSAR", "QSAR + RNA", "QSAR ensemble"]
    hues = [aqua, gray, sea, navy]
    s = table(stage + "/secondary.tsv").query("cohort=='screening'").set_index(["endpoint", "arm"])
    data = []
    ax = p.axes(11.39, 15.09, 77.25, 38.67)
    x = np.arange(5)
    for j, (arm, col) in enumerate(zip(levels, hues)):
        r = s.xs(arm, level=1).loc[assays]
        v, lo, hi = [100 * r["capture" + k].to_numpy() for k in ["", "_lo", "_hi"]]
        assert min(lo) >= 0 and max(hi) < 62
        a = x + (j - 1.5) * 0.196
        ax.bar(a, v, width=0.181, color=col, linewidth=0, alpha=0.9)
        ax.errorbar(
            a,
            v,
            yerr=[v - lo, hi - v],
            ecolor="#181818",
            elinewidth=0.51,
            capsize=1.03,
            capthick=0.43,
            fmt="none",
        )
        data.append(r.reset_index().assign(arm=arm))
    hzero(ax, 10, lw=0.36, c="0.32")
    ax.set(
        xlim=(-0.53, 4.53),
        ylim=(0, 62),
        yticks=[0, 20, 40, 60],
        xticks=x,
        xticklabels=[labels[e] for e in assays],
        ylabel="Actives recovered (%)",
    )
    legend(ax, [Patch(fc=v) for v in hues], names, col=2, lh=1.52, cw=1.82, y=1.13)
    p.data("a", pd.concat(data))


def pooled(p):
    p.panel(93.55, 2.86, "b")
    data = []
    for j, (tag, title) in enumerate([("Q+OneV", "Frozen"), ("Q+OneRNAV", "RNA adapted")]):
        ax = p.axes(104.85 + 35.62 * j, 15.09, 31.29, 38.67)
        vzero(ax)
        y = ylist(ax, [labels[e] if j == 0 else "" for e in assays], size=6.09)
        r = pd.DataFrame([ainfo("screening", e, tag) for e in assays])
        data.append(r)
        assert (
            r[["gain", "pair_gain"]].min().min() > -0.042
            and r[["gain", "pair_gain"]].max().max() < 0.0095
        )
        for k, v in enumerate(y):
            ax.plot([r.gain[k], r.pair_gain[k]], [v + 0.123, v - 0.123], lw=0.68, color="0.65")
        ax.plot(r.gain, y + 0.123, "o", ms=3.69, mew=0, mfc=sea)
        ax.plot(r.pair_gain, y - 0.123, "s", ms=3.09, mec=K, mew=0.48, mfc=white)
        ax.set(xlim=(-0.042, 0.0095), xticks=[-0.04, -0.02, 0], title=title)
        if not j:
            legend(
                ax,
                [pointkey(sea), pointkey(white, 3.22, "s", K, 0.47)],
                ["Pooled", "Within folds"],
                x=1.065,
                y=1.245,
                cw=2.02,
            )
    p.label(138.34, 60.42, "Change in AUROC over QSAR")
    p.data("b", pd.concat(data))


def graph(p):
    p.panel(0.64, 67.2, "c")
    data = []
    links = []
    for j, e in enumerate(assays):
        pop = "graphscreening" if e == "Ames" else "screening"
        ax = p.axes(13.19 + 32.38 * j, 78.36, 28.76, 39.52)
        hzero(ax)
        for k, c in enumerate(cells):
            h = hs[c]
            aa = "Q+" + h + "Gcn"
            bb = "Q+" + h + "DIC"
            cc = aa + "+" + h + "DIC"
            t = perf(pop, e)
            for i, (arm, ref) in enumerate([(aa, "Q"), (bb, "Q"), (cc, aa)]):
                if ref == "Q":
                    value, lo, hi = triplet(t.loc[arm])
                else:
                    value, lo, hi = difftriplet(diff(pop, e, arm, ref))
                assert (
                    -0.012 < lo <= hi < 0.035
                    and abs(value - t.at[arm, "auc"] + t.at[ref, "auc"]) < 1.0e-12
                )
                data.append(
                    dict(
                        cohort=pop,
                        endpoint=e,
                        setting=c,
                        arm=arm,
                        reference=ref,
                        arm_auc=t.at[arm, "auc"],
                        reference_auc=t.at[ref, "auc"],
                        delta=value,
                        lo=lo,
                        hi=hi,
                    )
                )
                whisker(
                    ax,
                    i + (k - 0.5) * 0.262,
                    value,
                    lo,
                    hi,
                    cset[c],
                    orient="y",
                    ms=3.56 - 0.27 * k,
                    m=("o", "s")[k],
                    lw=0.52,
                    cap=1.27,
                )
            links.append(dict(setting=c, **diff(pop, e, bb, aa).to_dict()))
        ax.set(
            xticks=range(3),
            xticklabels=["Graph", "RNA", "Both¹"],
            xlim=(-0.46, 2.46),
            ylim=(-0.012, 0.035),
            yticks=np.arange(-0.01, 0.031, 0.01),
            title=labels[e],
            ylabel="Change in AUROC" if not j else "",
        )
        if j:
            ax.set_yticklabels([])
        else:
            ax.yaxis.set_major_formatter(decimals())
        if j == 2:
            legend(
                ax,
                [pointkey(aqua), pointkey(ocean, 3.12, "s")],
                ["HepaRG", "MCF-7"],
                y=1.219,
                cw=1.85,
            )
    p.label(92.12, 124.65, "¹ Change after adding predicted RNA to QSAR and graph features", 5.95)
    p.data("c", data)
    p.data("c_direct", links)


def transfer(p):
    p.panel(0.64, 132.26, "d")
    data = []
    check = []
    score = table("transfer_screen.tsv").set_index(["cohort", "endpoint", "support", "arm"])
    items = [(c, e) for c in cells for e in assays]
    for c, e in items:
        h = hs[c]
        val = score.loc[c, e, "full", "Q"].auc
        for a in ["Q+" + h + "V", "QS"]:
            v = score.loc[c, e, "full", a]
            assert -0.022 <= v.lo <= v.hi <= 0.11
            data.append(
                dict(
                    setting=c,
                    endpoint=e,
                    arm=a,
                    reference="Q",
                    support="full",
                    n=v.n,
                    positive=v.positive,
                    auc=v.auc,
                    ref_auc=val,
                    delta=v.delta,
                    lo=v.lo,
                    hi=v.hi,
                )
            )
        name = "graph" if e == "Ames" else "full"
        a = h + "SwapBalDIC"
        b = h + "SwapBalGcn"
        d = score.loc[c, e, name, a]
        g = score.loc[c, e, name, b]
        with np.load(W / "transfer_screen/boot" / f"{c}_{e}_{name}.npz") as z:
            samples = pd.DataFrame(z["boot"], columns=z["arm"])
        assert (
            d.n == g.n
            and len(samples) == 2000
            and (d.n == perf("screening", e).at["Q", "n"] - (e == "Ames"))
        )
        lo, hi = np.quantile(samples[a] - samples[b], [0.025, 0.975])
        inc = d.auc - g.auc
        assert -0.014 < lo < hi < 0.028
        check.append(
            dict(
                setting=c,
                endpoint=e,
                arm=a,
                reference=b,
                support=name,
                n=d.n,
                positive=d.positive,
                auc=d.auc,
                ref_auc=g.auc,
                delta=inc,
                lo=lo,
                hi=hi,
            )
        )
    p.data("d", data)
    p.data("d_kernel", check)
    x = p.axes(35.53, 143.58, 72.25, 58.45)
    r = p.axes(115.44, 143.58, 56.26, 58.45)
    for ax in [x, r]:
        vzero(ax)
        y = ylist(ax, [""] * 10)
        ax.axhline(4.5, lw=0.28, color="0.69")
    b = pd.DataFrame(data)
    a = pd.DataFrame(check)
    for i, co in enumerate([sea, navy]):
        q = b.iloc[i::2]
        whisker(
            x,
            q.delta,
            y + 0.16 - 0.32 * i,
            q.lo,
            q.hi,
            co,
            ms=3.68 - i * 0.38,
            m=("o", "s")[i],
            cap=1.21,
        )
    x.set(
        xticks=np.arange(-0.02, 0.101, 0.02),
        xlim=(-0.022, 0.11),
        xlabel="Change in AUROC",
        title="Transfer from profiled compounds",
    )
    legend(
        x,
        [pointkey(sea), pointkey(navy, 3.31, "s")],
        ["QSAR + RNA", "QSAR ensemble"],
        y=1.145,
        cw=1.82,
    )
    whisker(r, a.delta, y, a.lo, a.hi, indigo, ms=3.51, cap=1.39)
    r.set(
        xticks=[-0.01, 0, 0.01, 0.02],
        xlim=(-0.014, 0.028),
        xlabel="AUROC difference",
        title="DeepICER versus graph kernel",
    )
    for u, lab in zip([1.56, 14.22, 24.41], ["Source", "Assay", "QSAR"]):
        p.label(u, 140.21, lab, 6.03, ha="left")
    for k, (c, e) in enumerate(items):
        yy = 143.58 + 58.45 * (k + 0.5) / 10
        if k % 5 == 0:
            p.label(1.56, yy, cellname[c], 6.1, ha="left")
        p.label(14.22, yy, labels[e], 6.04, ha="left")
        p.label(28.07, yy, fmt(data[k * 2]["ref_auc"], 3), 5.93)
    p.line(1.47, 172.805, 32.0, 172.805, "0.69", 0.28)


if __name__ == "__main__":
    p = page(15, 211.52)
    budget(p)
    pooled(p)
    graph(p)
    transfer(p)
    p.save()
