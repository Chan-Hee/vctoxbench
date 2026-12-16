"""Additional scaffold assignments. A third sensitivity merges fingerprints identical across scaffold groups."""

from base import *
import prep_panel
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment


def labels():
    rows = [x.tobytes() for x in np.packbits(fp, axis=1)]
    binary = pd.factorize(pd.Series(rows))[0]
    offset = groups.max() + 1
    links = coo_matrix(
        (np.ones(N), (groups, binary + offset)), shape=(offset + binary.max() + 1,) * 2
    )
    n, keys = connected_components(links, directed=False)
    return keys[groups], binary


def main():
    linked, binary = labels()
    output = []
    for code, seed in [("r1", 20261215), ("r2", 20261216), ("r3", 20261217), ("fp", 20261218)]:
        panel = f.set_index("parent_key").copy()
        if code == "fp":
            names = pd.Series(panel.split_group.values).groupby(linked).transform("min")
            panel.split_group = names.values
        prep_panel.SEED = seed
        tab = prep_panel.split_panel(panel)
        assert tab.index.equals(panel.index)
        assert tab.groupby(groups).outer_fold.nunique().max() == 1
        if code == "fp":
            for col in foldnames:
                assert tab.groupby(binary)[col].nunique().max() == 1
        overlap = pd.crosstab(tab.outer_fold.to_numpy(), f.outer_fold.to_numpy()).to_numpy()
        independently = 1.0 - overlap[linear_sum_assignment(-overlap)].sum() / len(f)
        seen = 0
        for c in cells + ["both", "screening"]:
            for e in eps:
                labeled = cohort_mask(c, e)
                for i in range(1, 6):
                    v = tab["inner_" + str(i)].to_numpy()
                    for j in range(5):
                        subset = labeled & (v == j)
                        if c == "screening" and j == 0:
                            subset &= f.screening.eq(1).to_numpy()
                        y = f.loc[subset, e].values
                        n = len(y)
                        k = int(sum(y))
                        if j > 0 and min(k, n - k) == 0:
                            seen += 1
                        output.append(
                            dict(
                                code=code,
                                seed=seed,
                                outer=i,
                                inner=j,
                                cohort=c,
                                endpoint=e,
                                n=n,
                                positive=k,
                                n_groups=tab.loc[subset, "split_group"].nunique(),
                                same_fp_training=np.isin(
                                    binary[subset], binary[labeled & (v > 0) & (v != j)]
                                ).sum(),
                            )
                        )
        print(
            code,
            seed,
            "groups",
            panel.split_group.nunique(),
            "largest",
            panel.split_group.value_counts().max(),
            "moving",
            round(independently, 3),
            "inner deficiencies",
            seen,
        )
        tab.to_csv(W / "validation" / ("alternative_" + code + ".tsv"), sep="\t")
    df = pd.DataFrame(output)
    df.to_csv(W / "validation/resplit_manifest.tsv", sep="\t", index=False)
    bad = df[(df.inner > 0) & ((df.positive == 0) | (df.positive == df.n))]
    print(bad.head(6))


if __name__ == "__main__":
    main()
