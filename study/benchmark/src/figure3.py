"""Does measuring a response resolve chemicals assigned similar structural scores?"""

from journal import *
from rdkit import Chem
from rdkit.Chem import rdDepictor
from matplotlib.patches import Patch

names = ["QSAR", "Predicted, 969", "Measured, 969", "Measured, 18,917"]
arms = ["Q", "V", "M", "Whole"]
active = "#DF674D"


def forest(p):
    p.panel(0.65, 2.88, "a")
    primary = table("primary.tsv").set_index(["context", "endpoint"])
    rows = []
    for c in cells:
        for e in eps:
            for arm in arms[1:]:
                row = ainfo(c, e, "Q+" + hs[c] + arm)
                row.update(QSAR_AUROC=perf(c, e).loc["Q"].auc, source=arm)
                if arm == "V":
                    q = primary.loc[c, e]
                    assert np.isclose(row["gain"], q.delta_auroc_qv_minus_q)
                    row["Holm_P"] = q.p_holm
                rows.append(row)
    d = pd.DataFrame(rows)
    assert (d.Holm_P < 0.05).sum() == 1
    p.data("a", d)
    for j, c in enumerate(cells):
        a = p.axes(20.17 + 87.1 * j, 10.25, 64.76, 43.02)
        vzero(a, 0)
        y = np.arange(len(eps))[::-1]
        for k, arm in enumerate(arms[1:]):
            r = d[(d.cohort == c) & (d.source == arm)].set_index("endpoint").loc[list(eps)]
            col = gcol[arm]
            u = y + (0.285 * (1 - k))
            whisker(a, r.gain, u, r.gain_lo, r.gain_hi, col, ms=3.65, lw=0.56, cap=1.22)
            for i, posi in enumerate(u):
                if r.Holm_P.iloc[i] < 0.05:
                    a.text(
                        r.gain_lo.iloc[i] - 0.009,
                        posi - 0.058,
                        "*",
                        ha="center",
                        va="center",
                        fontsize=8.7,
                    )
        a.set(
            yticks=y,
            yticklabels=[labels[e] + " (" + f"{n:,}" + ")" for e, n in zip(eps, r.n.astype(int))],
            ylim=(-0.58, 5.58),
            xlim=(-0.079, 0.147),
            xticks=[-0.05, 0, 0.05, 0.1],
            xlabel="Change in AUROC after adding RNA to QSAR",
        )
        a.xaxis.set_major_formatter(decimals())
        a.set_title(celldes[c], pad=3.45)
        a.tick_params(axis="y", length=0, pad=2.1)
        a.spines.left.set_visible(False)
        if j == 0:
            a.legend(
                [pointkey(gcol[k]) for k in arms[1:]],
                names[1:],
                handlelength=0.82,
                ncol=3,
                loc="lower center",
                bbox_to_anchor=(1.04, 1.113),
                columnspacing=2.4,
                borderaxespad=0.0,
            )


def separation(p):
    p.panel(0.65, 65.89, "b")
    q = table("mmp_ranks.tsv").set_index("parent_key")
    d = table("mmp_pairs.tsv")
    assert len(q) == 1230 and q.y.sum() == 264 and len(d) == 3692
    m = (
        table("within_structure.tsv")
        .query('context=="MCF7" and endpoint=="MMP" and reference=="Q" and bands==10')
        .set_index("arm")
    )
    assert m.pairs.eq(len(d)).all()
    z = d[["active", "inactive", "fold", "band"]].copy()
    p.data("b_compounds", q.reset_index())
    p.data("b_accuracy", m.reset_index())
    p.label(40.64, 66.87, "MMP pairs within QSAR deciles (MCF-7)", 6.47)
    p.label(84.51, 66.87, "Correctly ranked (%)", 6.27)
    for j, (k, arm) in enumerate(zip(arms[1:], ["FV", "FM", "FWhole"])):
        v = q.loc[d.active, "rank_" + arm].values - q.loc[d.inactive, "rank_" + arm].values
        assert np.all((v > 0) + 0.5 * (v == 0) == d[arm])
        assert np.isclose(d[arm].mean(), m.loc[k, "auroc"])
        z["margin_" + arm] = v
        a = p.axes(20.0, 71.57 + 14.05 * j, 50.15, 12.9)
        x = np.arange(-100, 100.01, 0.25)
        # Fixed bandwidth in percentile points, with reflection at the two rank bounds.
        kde = gaussian_kde(v, bw_method=6.0 / np.std(v, ddof=1))
        y = kde(x) + kde(200.0 - x) + kde(-200.0 - x)
        assert abs(np.trapezoid(y, x) - 1.0) < 0.0001
        a.fill_between(x, y, 0, where=x < 0.01, color="#B9B9B9", alpha=0.75, linewidth=0)
        a.fill_between(x, y, 0, where=x >= 0, color=gcol[k], alpha=0.63, linewidth=0)
        a.plot(x, y, lw=0.61, c=blend(K, gcol[k], 0.71))
        a.axvline(0, lw=0.39, ls=(0, (3.65, 2.7)), color=K, zorder=4)
        a.set(xlim=(-100, 100), ylim=(0, 0.01275), yticks=[], xticks=[-100, -50, 0, 50, 100])
        a.spines.left.set_visible(False)
        if j != 2:
            a.set_xticks([])
        else:
            a.set_xlabel("RNA score percentile (active − inactive)")
        cy = 78.94 + j * 14.05
        p.label(17.82, cy, names[j + 1].replace(", ", "\n"), 6.08, ha="right", spacing=1.16)
        h = m.loc[k]
        p.label(84.51, cy - 1.88, fmt(h.auroc * 100, 1), 6.63)
        p.label(84.51, cy + 1.48, "(" + fmt(h.lo * 100, 1) + "–" + fmt(h.hi * 100, 1) + ")", 5.83)
    p.data("b", z)


def ranking(p):
    p.panel(101.68, 65.89, "c")
    keep = ["reference", "V", "M", "Whole"]
    t = table("within_structure_macro.tsv")
    t = t[(t.reference == "Q") & t.arm.isin(keep)].copy()
    p.data("c", t)
    a = p.axes(115.3, 74.23, 56.39, 38.35)
    for j, (m, k) in enumerate(zip(keep, arms)):
        v = t[t.arm == m].sort_values("bands")
        assert v.bands.tolist() == [1, 2, 5, 10]
        col = gcol[k]
        x = np.arange(4) + 0.108 * (j - 1.5)
        a.plot(x, 100 * v.auroc, color=col, lw=0.73)
        whisker(
            a, x, 100 * v.auroc, 100 * v.lo, 100 * v.hi, col, orient="y", ms=3.63, lw=0.48, cap=1.24
        )
    hzero(a, 50)
    a.set(
        xlim=(-0.36, 3.36),
        ylim=(48.0, 79.9),
        yticks=np.arange(50, 80, 5),
        xticks=np.arange(4),
        xticklabels=["1", "2", "5", "10"],
        xlabel="QSAR strata per fold",
        ylabel="Correctly ranked pairs (%)",
    )
    a.legend(
        [linekey(gcol[k], 0.74, mark="o", ms=3.35) for k in arms],
        names,
        loc="lower center",
        bbox_to_anchor=(0.49, 1.046),
        ncol=2,
        columnspacing=1.26,
        borderaxespad=0,
    )


def similarity(p):
    p.panel(0.65, 124.81, "d")
    t = table("mmp_pairs.tsv")
    assert len(t) == 3692 and t.iloc[0].chosen and t.similarity.ge(0.5).sum() == 29
    p.data("d", t)
    a = p.axes(11.52, 130.76, 36.83, 30.21)
    edges = np.arange(0, 0.801, 0.025)
    a.hist(t.similarity, bins=edges, color=ocean, edgecolor="white", alpha=0.78, linewidth=0.25)
    a.set(
        xlim=(0, 0.8),
        xticks=np.arange(0, 0.81, 0.2),
        xlabel="Tanimoto similarity",
        ylabel="No. of MMP pairs",
    )
    a.set_ylim(0, a.get_ylim()[1] * 1.02)
    h = a.get_ylim()[1]
    mx = t.similarity.max()
    a.text(0.764, h * 0.93, "3,692 pairs", ha="right", va="top", fontsize=6.3)
    a.axvline(0.5, ls="--", lw=0.34, color=K)
    a.plot(mx, 1, "o", color=active, ms=3.1, mew=0, clip_on=False, zorder=7)
    connect(a, "0.72", mx, 1, 0.65, h * 0.294, ha="center", size=6.03)


def chemical(p, cx, cy, m):
    mol = Chem.MolFromSmiles(m.smiles)
    assert Chem.MolToInchiKey(mol).startswith(m.parent_key)
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol)
    points = mol.GetConformer().GetPositions()[:, :2] * np.array([3.02, -3.02])
    ring = mol.GetRingInfo().AtomRings()[0]
    center = points[list(ring)].mean(0)
    xy = points - center + [cx, cy]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        v, u = xy[i].copy(), xy[j].copy()
        if mol.GetAtomWithIdx(j).GetSymbol() == "N":
            u = u + (v - u) * 0.228
        p.line(*v, *u, K, 0.65)
        if b.GetBondTypeAsDouble() == 2:
            assert i in ring and j in ring
            a, c = [s * 0.835 + 0.165 * np.array([cx, cy]) for s in (v, u)]
            p.line(*a, *c, K, 0.59)
    for atom, z in zip(mol.GetAtoms(), xy):
        if atom.GetSymbol() == "N":
            assert atom.GetTotalNumHs() == 2
            x, y = z
            if x < cx - 1:
                p.label(x + 0.39, y - 0.32, r"H$_2$N", 7.09, "#234E92", ha="right").set_parse_math(
                    True
                )
            else:
                p.label(x - 0.93, y - 0.02, r"NH$_2$", 7.09, "#234E92", ha="left").set_parse_math(
                    True
                )


def example(p):
    p.panel(51.94, 124.81, "e")
    t = table("mmp_pair_example.tsv")
    p.data("e", t)
    for j, (_, m) in enumerate(t.iterrows()):
        x = 67.2 + j * 27.17
        p.label(x, 130.35, m["name"], 6.43)
        chemical(p, x, 142.03, m)
        p.mark(x - 7.25, 154.42, active if j == 0 else gray, "none", 3.51, "o", 0)
        p.label(x - 5.73, 154.42, "MMP " + ("active" if j == 0 else "inactive"), 6.24, ha="left")
        p.label(x, 159.13, "QSAR  " + fmt(m.Q, 3), 6.07)
        p.label(x, 163.33, "18,917 genes  " + fmt(m.FWhole, 3), 6.07)


def close_pairs(p):
    p.panel(109.91, 124.81, "f")
    z = table("mmp_ranks.tsv").set_index("parent_key")
    pairs = table("mmp_pairs.tsv").query("similarity>=.5").copy()
    assert pairs.chosen.sum() == 1 and len(pairs) == 29 and bool(pairs.chosen.iloc[0])
    a = p.axes(122.7, 130.76, 49.57, 30.21)
    rng = np.random.default_rng(3040)
    scores = []
    hzero(a)
    for j, (k, model) in enumerate(zip(arms, ["Q", "FV", "FM", "FWhole"])):
        v = z.loc[pairs.active, model].values - z.loc[pairs.inactive, model].values
        assert np.all(np.where(v == 0, 0.5, v > 0) == pairs[model])
        scores.append(
            pairs[["active", "inactive", "similarity", "chosen"]].assign(model=model, difference=v)
        )
        a.boxplot(
            [v],
            positions=[j],
            widths=0.53,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            boxprops=dict(lw=0.36, fc=to_rgba(gcol[k], 0.56), ec=K),
            whiskerprops=dict(lw=0.39, c=K),
            capprops=dict(lw=0.39, c=K),
            medianprops=dict(lw=0.66, c=K),
        )
        a.scatter(
            j + rng.uniform(-0.184, 0.184, 28),
            v[1:],
            color=K,
            alpha=0.61,
            s=3.9,
            edgecolor="none",
            zorder=4,
        )
        a.scatter(j, v[0], c=active, s=13.6, lw=0.24, edgecolors="white", zorder=6)
    p.data("f", pd.concat(scores))
    a.set(
        ylabel="MMP score (active − inactive)",
        xticks=np.arange(4),
        xlim=(-0.47, 3.47),
        xticklabels=["QSAR", "Predicted\n969", "Measured\n969", "Measured\n18,917"],
    )
    a.legend(
        handles=[pointkey(active, 3.72), pointkey(K, 3.17, alpha=0.65)],
        labels=["Pair in e", "Other pairs (28)"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.018),
        handlelength=0.83,
    )


def main():
    p = Plate("Fig3", 169.4)
    forest(p)
    separation(p)
    ranking(p)
    similarity(p)
    example(p)
    close_pairs(p)
    p.save()


if __name__ == "__main__":
    main()
