"""Does the number or choice of measured genes matter? Paired group resampling for fixed panels.
Averaging the preselected panel AUROCs describes a panel size, not a classifier ensemble.
"""

from estimate import *


def menu():
    yield "Landmark", 1, 969, ["M"]
    yield "Abundance", 1, 969, [f"Matched{j + 1:02}" for j in range(20)]
    yield "Disjoint", 1, 969, [f"Uniform{j + 1:02}" for j in range(18)]
    for scaled in [False, True]:
        family = "Scaled" if scaled else "Fixed"
        prefix = "Scale" if scaled else ""
        for ratio in [2, 3, 6, 9, 18]:
            yield (
                family,
                ratio,
                ratio * 969,
                [prefix + f"Size{ratio:02}_{j + 1:02}" for j in range(18 // ratio)],
            )
        yield family, None, 18917, [prefix + "Whole"]


def main(stage="all", n=5000):
    cases = [(c, e) for c in cells for e in eps]
    tabs = [read(c, e, stage)[0] for c, e in cases]
    universe = np.unique(np.concatenate([z.index for z in tabs]))
    assert len(universe) == 1839
    keys = pd.Index(np.sort(f.loc[universe, "split_group"].unique()))
    rng = np.random.default_rng(20261218)
    w = np.ones((n + 1, len(keys)), dtype=np.int16)
    for j in range(1, n + 1):
        w[j] = np.bincount(rng.integers(len(keys), size=len(keys)), minlength=len(keys))
    bulk = {(m, ng): [] for m, _, ng, _ in menu()}
    out = []
    for (c, e), tab in zip(cases, tabs):
        h = "H" if c == "HepaRG" else "F"
        g = keys.get_indexer(tab.split_group)
        assert g.min() >= 0
        yy = tab.y.to_numpy(int)
        ww = w[:, g]
        assert np.min(ww[:, yy == 0].sum(1)) > 0 and np.min(ww[:, yy == 1].sum(1)) > 0
        ref = bootstrap_scores(yy, tab.Q.values, ww)
        for method, ratio, ng, cols in menu():
            gains = []
            for short in cols:
                name = "Q+" + h + short
                real = tab[name].to_numpy()
                gain = bootstrap_scores(yy, real, ww) - ref
                assert abs(gain[0] - (roc_auc_score(yy, real) - roc_auc_score(yy, tab.Q))) < 1.0e-12
                gains.append(gain)
                out.append(
                    dict(
                        cohort=c,
                        endpoint=e,
                        method=method,
                        genes=ng,
                        arm=name,
                        n=len(tab),
                        gain=gain[0],
                    )
                )
            bulk[method, ng].append(np.mean(gains, axis=0))
        print(c, e, flush=True)

    def summarize(a):
        return dict(mean=a[0], lo=np.quantile(a[1:], 0.025), hi=np.quantile(a[1:], 0.975), draws=n)

    groups = [("all", slice(0, 12)), ("HepaRG", slice(0, 6)), ("MCF7", slice(6, 12))]
    res = []
    for pop, ii in groups:
        vals = {k: np.mean(v[ii], axis=0) for k, v in bulk.items()}
        for method, ratio, ng, cols in menu():
            ref = [("Q", 0), ("Landmark", 969), ("Disjoint", 969)]
            if method == "Scaled":
                ref += [("Fixed", ng)]
            if ng == 18917:
                ref += [(method, 17442)]
            for base, size in ref:
                if (base, size) == (method, ng):
                    continue
                vec = vals[method, ng] - vals.get((base, size), 0.0)
                res.append(
                    dict(
                        subset=pop,
                        method=method,
                        genes=ng,
                        panels=len(cols),
                        reference=base,
                        ref_size=size,
                        **summarize(vec),
                    )
                )
    path = ST / stage
    pd.DataFrame(out).to_csv(path / "resolution_arms.tsv", sep="\t", index=False)
    pd.DataFrame(res).to_csv(path / "resolution.tsv", sep="\t", index=False)
    print(
        pd.DataFrame(res)
        .query("subset=='all' and reference=='Q'")[["method", "genes", "mean", "lo", "hi"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(*[k if j == 0 else int(k) for j, k in enumerate(sys.argv[1:])])
