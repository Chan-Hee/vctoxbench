"""Which single exposure setting should a testing list use?

The list, candidates and test quota are shared. The rule chooses between
two locked pipelines once per outer test fold. The numerical comparator
for a fair coin toss is the exact average of the two fixed-setting yields.
Calibration using the nested choice of setting is a separate sensitivity.
"""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from estimate import ST, W, read, f, eps
from triage import BOOT, SPLITS, seats_by_fold, naive

EXPOSURES = ("HepaRG", "MCF7")
PRIMARY = "QS"


def allocate(orders, labels, copies, places):
    """Vectorized allocation allowing a block to straddle a shortlist boundary."""

    def clip(ordered_counts, k):
        end = ordered_counts.cumsum(axis=1)
        return np.minimum(end, k) - np.minimum(end - ordered_counts, k)

    k = places[:, None]
    lock = k // 2
    order = orders[0]
    cnt = copies[:, order]
    assert np.all(cnt.sum(1) >= places + places // 2)
    retained = clip(cnt, lock)
    eligible = np.empty_like(copies)
    eligible[:, order] = clip(cnt, lock + k) - retained
    assert np.all(eligible.sum(1) == places)
    head = retained @ labels[order]
    scores = []
    for rank in orders:
        fill = clip(eligible[:, rank], k - lock)
        assert np.all(fill.sum(1) == places - places // 2)
        scores.append(head + fill @ labels[rank])
    hits = np.column_stack(scores)
    np.testing.assert_array_equal(hits[:, 0], clip(cnt, k) @ labels[order])
    for b in np.unique(np.linspace(0, len(places) - 1, 5, dtype=int)):
        reference, used = naive(labels, orders, copies[b], places[b], "boundary")
        assert used == places[b]
        np.testing.assert_array_equal(hits[b], reference)
    return hits


def decide(record, arm):
    methods = ["H" + arm, "F" + arm]
    selector = record["selection"]["One" + arm]
    assert selector["columns"] == methods
    scores = np.array([record["inner_auc"][k][0] for k in methods])
    chosen = int(np.argmax(scores))
    assert selector["selected"][0] == methods[chosen] and min(scores) >= 0
    return chosen, scores


def trial(a, stage, cohort, endpoint, arm, weights):
    groups = [np.flatnonzero(a.outer_fold == j) for j in range(1, 6)]
    quotas = seats_by_fold(np.column_stack([weights[:, i].sum(1) for i in groups]))
    assayed = quotas.sum(1)
    names = ["reference", *EXPOSURES, "nested", "selected"]
    columns = [PRIMARY, *[f"{PRIMARY}+{key}{arm}" for key in ["H", "F", "One"]]]
    estimates = a[columns].to_numpy()
    tie = np.array([sha256(x.encode("ascii")).hexdigest() for x in a.parent_key])
    counts = np.zeros((len(assayed), len(names)), dtype=np.int64)
    choices = []
    for j, ix in enumerate(groups, 1):
        rec = json.loads((W / "scores" / stage / f"{cohort}_{endpoint}_{j}.json").read_text())
        assert rec["outer"] == j and rec["endpoint"] == endpoint
        selected, auc = decide(rec, arm)
        order = np.stack([np.lexsort((tie[ix], -v)) for v in estimates[ix].T])
        y = a.y.to_numpy(dtype=np.int64)[ix]
        h = allocate(order, y, weights[:, ix], quotas[:, j - 1])
        h = np.column_stack([h, h[:, selected + 1]])
        counts += h
        choices.append(
            dict(
                fold=j,
                n=len(ix),
                tested=int(quotas[0, j - 1]),
                H_inner=auc[0],
                F_inner=auc[1],
                chosen=EXPOSURES[selected],
                **dict(zip(names, h[0])),
            )
        )
    precision = 100 * counts / assayed[:, None]
    rate = pd.DataFrame(precision, columns=names)
    rate["random"] = (rate.HepaRG + rate.MCF7) / 2
    for x in ["HepaRG", "MCF7", "selected", "random", "nested"]:
        rate[x + "_pp"] = rate[x] - rate.reference
    rate["choice_pp"] = rate.selected - rate.random
    assert np.all(rate.selected <= 100)
    return choices, rate


def report(df):
    out = {}
    for k in [
        "reference",
        "HepaRG_pp",
        "MCF7_pp",
        "selected_pp",
        "random_pp",
        "choice_pp",
        "nested_pp",
    ]:
        out[k] = df[k].iat[0]
        if len(df) > 1:
            out[k + "_lo"], out[k + "_hi"] = np.quantile(df[k].to_numpy()[1:], [0.025, 0.975])
    return out


def main():
    panels = {e: read("both", e, "all")[0] for e in eps}
    parents = np.unique(np.concatenate([p.index for p in panels.values()]))
    blocks = pd.Index(np.sort(f.loc[parents, "split_group"].unique()))
    rng = np.random.default_rng(20261228)
    weights = np.ones((BOOT + 1, len(blocks)), dtype=np.int16)
    for i in range(1, BOOT + 1):
        weights[i] = np.bincount(rng.integers(len(blocks), size=len(blocks)), minlength=len(blocks))
    details, results, summary = [], [], []
    for split in SPLITS:
        orig = split == "main"
        stage, cohort = ("all", "both") if orig else ("repeats", split + "both")
        current = panels if orig else {e: read(cohort, e, stage)[0] for e in eps}
        arms = ["V", "M", "Whole"] if orig else ["V", "M"]
        for arm in arms:
            rates = []
            key = dict(split=split, arm=arm)
            for e, x in current.items():
                assert x.index.equals(panels[e].index)
                if orig:
                    take = blocks.get_indexer(x.split_group)
                    assert min(take) >= 0
                    w = weights[:, take]
                else:
                    w = np.ones((1, len(x)), dtype=np.int16)
                choices, frame = trial(x, stage, cohort, e, arm, w)
                details.extend(dict(**key, endpoint=e, **k) for k in choices)
                rates.append(frame)
                counts = pd.DataFrame(choices)
                results.append(
                    dict(
                        **key,
                        endpoint=e,
                        n=len(x),
                        positives=int(x.y.sum()),
                        tested=counts.tested.sum(),
                        initial_hits=counts.reference.sum(),
                        selected_hits=counts.selected.sum(),
                        H_folds=counts.chosen.eq("HepaRG").sum(),
                        draws=len(w) - 1,
                        **report(frame),
                    )
                )
            summary.append(
                dict(
                    **key,
                    n=len(parents),
                    assays=len(rates),
                    draws=len(w) - 1,
                    **report(sum(rates) / len(rates)),
                )
            )
    tables = {
        "folds": pd.DataFrame(details),
        "cases": pd.DataFrame(results),
        "macro": pd.DataFrame(summary),
    }
    for suffix, table in tables.items():
        table.to_csv(ST / f"setting_{suffix}.tsv", sep="\t", index=False)
    for keys, data in tables["cases"].groupby(["split", "endpoint"]):
        assert data.initial_hits.nunique() == 1 and data.tested.nunique() == 1
    print(len(parents), "parents in", len(blocks), "linked groups.")
    print(
        tables["macro"][
            [
                "split",
                "arm",
                "selected_pp",
                "selected_pp_lo",
                "selected_pp_hi",
                "HepaRG_pp",
                "MCF7_pp",
                "choice_pp",
                "choice_pp_lo",
                "choice_pp_hi",
                "nested_pp",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        tables["cases"]
        .query('split=="main" and arm=="M"')[
            [
                "endpoint",
                "tested",
                "initial_hits",
                "selected_hits",
                "H_folds",
                "selected_pp",
                "selected_pp_lo",
                "selected_pp_hi",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
