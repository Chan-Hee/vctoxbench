"""Direct independent draws from the two strata in each of the 60 actual test folds.
Rank selected chemicals jointly with a Boolean mask. This never uses hypergeometric probabilities.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ST = Path(__file__).resolve().parents[1] / "stats"


def main():
    seed = np.random.default_rng(11993)
    inp = pd.read_table(ST / "triage_decisions.tsv", float_precision="round_trip").query(
        'reference=="QS"'
    )
    goal = pd.read_table(ST / "allocation_by_assay.tsv").set_index(["context", "endpoint", "arm"])
    rows = []
    for (cell, ep), s in inp.groupby(["context", "endpoint"]):
        n = 50000
        samples = np.zeros((3, n))
        for i, d in s.groupby("outer_fold"):
            d = d.sort_values("reference_rank")
            k = d.assay_slots.iat[0]
            d = d.iloc[: 2 * k]
            size = k - k // 2
            y = d.y.to_numpy(float)
            for x in range(0, n, 1250):
                sub = slice(x, x + 1250)
                indices = seed.random((1250, 2, k)).argsort(axis=2)
                picked = np.concatenate(
                    [indices[:, 0, :size], k + indices[:, 1, : k - size]], axis=1
                )
                retained = y[indices[:, 0, size:]].sum(axis=1)
                for j, m in enumerate(("V", "M", "Whole")):
                    rank = d[m + "_rank"].to_numpy()
                    selected = np.argsort(rank[picked], axis=1)[:, :size]
                    ids = np.take_along_axis(picked, selected, axis=1)
                    samples[j, sub] += retained + y[ids].sum(axis=1)
        for j, m in enumerate(("V", "M", "Whole")):
            mu = samples[j].mean()
            se = samples[j].std(ddof=1) / n**0.5
            expectation = goal.loc[(cell, ep, m), "expected_random_hits"]
            err = float(abs(mu - expectation))
            assert err <= 5 * se + 1.0e-10
            rows.append(
                dict(
                    context=cell,
                    endpoint=ep,
                    arm=m,
                    draws=n,
                    exact=expectation,
                    simulation_mean=mu,
                    mc_se=se,
                    absolute_error=err,
                    standard_errors=err / max(se, 1.0e-10),
                )
            )
    assert len(rows) == 36
    a = pd.DataFrame(rows)
    a.to_csv(ST.parent / "validation/allocation_mc.tsv", sep="\t", index=False)
    print(
        "Independent draws",
        n,
        "per fold;",
        len(rows),
        "comparisons. Maximum error in actives",
        a.absolute_error.max(),
        "Maximum standardized error",
        a.standard_errors.max(),
    )


if __name__ == "__main__":
    main()
