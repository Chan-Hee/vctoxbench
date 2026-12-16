"""Exchange of assay hits when the number tested is fixed.
Primary descriptive budget uses the pooled top decile. The same number of places
is also apportioned across folds to remove between-fold score offsets.
"""

from estimate import read, eps, ST
import argparse
import numpy as np
import pandas as pd

arms = ["Q", "OneV", "Q+OneV", "QS"]


def take(p, n):
    if n == 0:
        return np.zeros(len(p))
    threshold = np.partition(p, -n)[-n]
    keep = p > threshold
    tie = p == threshold
    fraction = (n - keep.sum()) / tie.sum()
    weights = keep.astype(float) + tie * fraction
    assert np.isclose(weights.sum(), n) and 0 < fraction <= 1
    return weights


def allocate(counts, target):
    expect = counts * target / counts.sum()
    out = np.floor(expect).astype(int)
    need = target - out.sum()
    out[np.argsort(out - expect, kind="stable")[:need]] += 1
    assert out.sum() == target
    return out


def main(stage):
    primary = pd.read_table(ST / stage / "secondary.tsv").query("cohort=='screening'")
    results = []
    per_fold = []
    for e in eps[1:]:
        x, _ = read("screening", e, stage)
        n = len(x)
        y = x.y.values
        k = int(y.sum())
        assert min(k, n - k) >= 10
        count = (n + 9) // 10
        fold = x.outer_fold.to_numpy(int)
        sizes = np.bincount(fold, minlength=6)[1:]
        assert sizes.min() > 0
        seats = allocate(sizes, count)
        for mode in ("pooled", "within"):
            for arm in arms:
                scores = x[arm].values
                if mode == "pooled":
                    selected = take(scores, count)
                else:
                    selected = np.zeros(n)
                    for o, num in enumerate(seats):
                        mask = fold == o + 1
                        selected[mask] = take(scores[mask], num)
                assert abs(sum(selected) - count) < 1.0e-8
                if arm == "Q":
                    base = selected.copy()
                # The observed pooled lists of Q, Q + V and QS have no boundary ties.
                if mode == "pooled" and arm != "OneV":
                    assert set(np.unique(selected)) <= {0, 1}
                # For a tied boundary, a common uniform rank within the tie gives these expected exchanges.
                introduced = np.maximum(selected - base, 0)
                dropped = np.maximum(base - selected, 0)
                assert abs(introduced.sum() - dropped.sum()) < 1e-8
                a = dict(endpoint=e, n=n, positive=k, selection=mode, assayed=count, arm=arm)
                gain = selected @ y - base @ y
                change = primary[(primary.endpoint == e) & (primary.arm == arm)].iloc[0]
                if mode == "pooled":
                    assert abs(selected @ y / count - change.precision) < 1.0e-11
                    assert abs(gain / k - change.capture_diff) < 1.0e-11
                assert abs(introduced @ y - dropped @ y - gain) < 1.0e-9
                results.append(
                    dict(
                        **a,
                        replaced=introduced.sum(),
                        retained=count - introduced.sum(),
                        positive_added=introduced @ y,
                        positive_lost=dropped @ y,
                        found=selected @ y,
                        found_q=base @ y,
                        net=gain,
                        capture=selected @ y / k,
                        precision=selected @ y / count,
                        change_pp=100 * gain / k,
                        change_pp_lo=100 * change.capture_diff_lo if mode == "pooled" else np.nan,
                        change_pp_hi=100 * change.capture_diff_hi if mode == "pooled" else np.nan,
                    )
                )
                for j in range(1, 6):
                    m = fold == j
                    per_fold.append(
                        dict(
                            **a,
                            outer=j,
                            fold_n=m.sum(),
                            fold_positive=y[m].sum(),
                            fold_selected=selected[m].sum(),
                            fold_found=selected[m] @ y[m],
                            fold_q_selected=base[m].sum(),
                            fold_q_found=base[m] @ y[m],
                        )
                    )
    pd.DataFrame(results).to_csv(ST / "shortlists.tsv", sep="\t", index=False)
    pd.DataFrame(per_fold).to_csv(ST / "shortlists_folds.tsv", sep="\t", index=False)
    print(
        pd.DataFrame(results)
        .query('arm in ["Q+OneV","QS"]')[
            [
                "endpoint",
                "arm",
                "selection",
                "assayed",
                "replaced",
                "positive_lost",
                "positive_added",
                "net",
            ]
        ]
        .round(1)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    main(p.parse_args().stage)
