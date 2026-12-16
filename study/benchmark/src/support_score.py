"""Compare models on identical compounds and conditions in restricted support analyses."""

from fidelity import *
from pair_rank import evaluate, draws


def run(pop):
    cell = "HepaRG" if pop == "tsg" else pop.removeprefix("xp")
    if pop == "tsg":
        series = ["TSG", "PR", "LDM", "DIC", "PN", "WAVE"]
        if (root / "exact/MDCP.npz").exists():
            series += ["MDCP", "MDCPdemo"]
        with np.load(root / "exact/M.npz") as f0:
            g = f0["genes"]
            v = pos(f0["ids"])
            truth = ranked_delta(f0["delta"])
        fn = lambda m: root / ("tsg" if m == "TSG" else "exact") / (m + ".npz")
    else:
        series = ["XP", "PR", "LDM", "DIC"]
        with np.load(C / (cell + ".npz")) as f0:
            g = f0["genes"]
            v = pos(f0["ids"])
            truth = f0["signed_rank"]
        fn = lambda m: (
            root
            / (
                "xpert/" + cell + ".npz"
                if m == "XP"
                else "main/matched_" + cell + "_" + fixed[m] + ".npz"
            )
        )
    ii = np.flatnonzero(cohort_mask(pop))
    y = truth[local_index(v, ii)]
    tags = pd.factorize(f.split_group.values[ii], sort=True)[0]
    w = draws(tags)[1:]
    w /= w.sum(1)[:, None]
    main = []
    per = []
    for m in series:
        with np.load(fn(m)) as z:
            jj = pos(z["ids"])
            assert np.array_equal(g, z["genes"])
            z0 = z["delta"][local_index(jj, ii)]
            pred = ranked_delta(z0)
        for k in [-2] if pop == "tsg" else [0, 1, 2, -1]:
            lev = ["low", "middle", "high", "exact10", "integrated"][k]
            vals = []
            bags = []
            for i in range(1, 6):
                ix = np.flatnonzero(folds[ii, 0] == i)
                assert len(ix) > 1
                a, b = [
                    (mat[ix] if k == -2 else mat[ix].mean(1) if k == -1 else mat[ix, k])
                    for mat in [pred, y]
                ]
                z, s = stats(a, b, with_pair=True)
                z["ix"] = ix
                z["fold"] = i
                bags.append((ix, s))
                vals.append(z)
            z = pd.concat(vals).set_index("ix").loc[np.arange(len(ii))]
            z["parent_key"] = ids[ii]
            z["cell"] = cell
            z["population"] = pop
            z["level"] = lev
            z["model"] = m
            per.append(z)
            estim = evaluate(bags, tags)
            row = dict(
                cell=cell, population=pop, model=m, level=lev, n=len(ii), n_groups=tags.max() + 1
            )
            for j, col in enumerate(["id", "foil", "specific", "rho", "top50", "mae"]):
                x = z[col].values
                boot = estim[1:, j] if j < 3 else w @ x
                if j < 3:
                    assert abs(x.mean() - estim[0, j]) < 1.0e-9
                row[col] = x.mean()
                row[col + "_lo"], row[col + "_hi"] = np.quantile(boot, [0.025, 0.975])
            main.append(row)
    pd.concat(per).to_csv(OUT / (pop + "_scores.tsv"), sep="\t", index=False)
    df = pd.DataFrame(main)
    df.to_csv(W / "stats" / (pop + "_expression.tsv"), sep="\t", index=False)
    print(
        df[df.level.isin(["exact10", "integrated"])][
            ["cell", "population", "model", "n", "rho", "id", "id_lo", "id_hi"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for pop in sys.argv[1:]:
        run(pop)
