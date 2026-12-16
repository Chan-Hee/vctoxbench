"""Inspect structurally similar compounds among all discordant MMP pairs.
Selection uses a held-out QSAR stratum, labels and ECFP similarity, with no RNA.
"""

from estimate import *
from scipy.stats import rankdata


def ranked_mmp(tab):
    from pair_rank import draws

    out = tab[["parent_key", "outer_fold", "y", "Q", "FV", "FM", "FWhole", "split_group"]].copy()
    for name in ["Q", "FV", "FM", "FWhole"]:
        g = tab.groupby("outer_fold")[name]
        out["rank_" + name] = 100 * (g.rank("average") - 0.5) / g.transform("size")
    out["band"] = np.floor(out.rank_Q / 10).astype(int) + 1
    rw = draws(out.split_group.values, n=2000, seed=172648)
    rows = []
    for arm in ["FM", "FV"]:
        for y in [1, 0]:
            mask = out.y.to_numpy() == y
            u = out.loc[mask, "rank_Q"].values
            v = out.loc[mask, "rank_" + arm].values
            a = rw[:, mask]
            a /= a.sum(1, keepdims=True)
            mu = a @ u
            mv = a @ v
            slope = (a @ (u * v) - mu * mv) / (a @ (u * u) - mu * mu)
            intercept = mv - slope * mu
            assert np.allclose(np.polyfit(u, v, 1), [slope[0], intercept[0]])
            x = np.linspace(u.min(), u.max(), 121)
            m = intercept[:, None] + slope[:, None] * x
            lo, hi = np.quantile(m[1:], [0.025, 0.975], axis=0)
            rows.append(
                pd.DataFrame(
                    dict(arm=arm, y=y, n=sum(mask), x=x, fit=m[0], lo=lo, hi=hi, draws=len(a) - 1)
                )
            )
    out.drop(columns=["split_group"]).to_csv(ST / "mmp_ranks.tsv", sep="\t", index=False)
    pd.concat(rows).to_csv(ST / "mmp_trend.tsv", sep="\t", index=False)


def pairs(stage):
    tab, _ = read("MCF7", "MMP", stage)
    ranked_mmp(tab)
    tab["percentile"] = tab.groupby("outer_fold").Q.transform(
        lambda q: (q.rank(method="average") - 0.5) / len(q)
    )
    tab["band"] = (tab.percentile * 10).astype(int) + 1
    res = []
    for (fold, band), t in tab.groupby(["outer_fold", "band"]):
        i = t.index[t.y == 1].to_numpy()
        j = t.index[t.y == 0].to_numpy()
        if not len(i) or not len(j):
            continue
        a, b = fp[i].astype("i4"), fp[j].astype("i4")
        x = a @ b.T
        d = a.sum(1)[:, None] + b.sum(1)[None, :] - x
        assert d.min() > 0 and x.min() >= 0
        q, r = [v.ravel() for v in np.meshgrid(i, j, indexing="ij")]
        z = pd.DataFrame(
            dict(
                fold=fold,
                band=band,
                active=ids[q],
                inactive=ids[r],
                intersect=x.ravel(),
                union=d.ravel(),
                similarity=(x / d).ravel(),
                same_group=groups[q] == groups[r],
            )
        )
        res.append(z)
    pairs = pd.concat(res, ignore_index=True).sort_values(
        ["similarity", "active", "inactive"], ascending=[False, True, True]
    )
    assert len(pairs) == 3692 and not pairs.duplicated(["active", "inactive"]).any()
    pairs["chosen"] = np.arange(len(pairs)) == 0
    pairs = pairs.reset_index(drop=True)
    out = ST / "mmp_pairs.tsv"
    if out.exists():
        old = pd.read_table(out)
        pd.testing.assert_frame_equal(
            old[pairs.columns],
            pairs,
            check_dtype=False,
            check_exact=False,
            rtol=1.0e-13,
            atol=1.0e-14,
        )
    i = pos(pairs.active)
    j = pos(pairs.inactive)
    for tag in ["Q", "QS", "FM", "FV", "FWhole", "Q+FM", "Q+FV", "Q+FWhole"]:
        w = tab.loc[i, tag].values
        v = tab.loc[j, tag].values
        pairs[tag] = (w > v) + 0.5 * (w == v)
        print(tag, w[0], v[0], pairs[tag].mean())
    pairs.to_csv(out, sep="\t", index=False)
    p = pairs.iloc[0]
    example = f.iloc[[i[0], j[0]]][
        ["parent_key", "smiles", "scaffold_key", "LDH", "Ames", "ARE", "MMP", "AhR", "ERa"]
    ]
    assert example.parent_key.tolist() == ["AXNUJYHFQHQZBE", "UFFBMTHBGFGIHF"]
    ncats = pd.read_table(W / "validation/ncats_mask.tsv").set_index("parent_key")
    assert ncats.loc[example.parent_key, ["ARE", "MMP", "AhR"]].eq(1).all().all()
    example = example.copy()
    example["name"] = ["2,3-Diaminotoluene", "2,6-Dimethylaniline"]
    example["intersection"] = p.intersect
    example["union"] = p.union
    example["tanimoto"] = p.similarity
    example = example.join(
        tab[["Q", "FV", "FM", "FWhole", "Q+FV", "Q+FM", "Q+FWhole", "QS", "outer_fold", "band"]]
    )
    example.to_csv(ST / "mmp_pair_example.tsv", sep="\t", index=False)
    print(p.to_string())
    print(example.to_string(index=False))
    print(pairs.similarity.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]))
    for v in [0, 0.25, 0.35, 0.4, 0.5, 0.65, 0.7, 0.8, 0.85]:
        s = pairs[pairs.similarity >= v]
        print(v, len(s), s[["Q", "QS", "FM", "FV", "FWhole"]].mean().round(3).tolist())


if __name__ == "__main__":
    pairs(sys.argv[1] if len(sys.argv) > 1 else "all")
