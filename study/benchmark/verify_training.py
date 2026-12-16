"""Reconstruct early stopping, learning-rate selection and refit durations from loss traces.

The validation curves retain double precision. They do not contain test-set
outcomes, training batches or weights. Epoch zero is present only when the
unmodified initial predictor was eligible.
"""

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

ROOT = Path.cwd()
KEY = ["model", "cohort", "endpoint", "outer", "partition"]


def stopping_rule(losses, first, patience, delta):
    """Track the actual minimum independently of the patience threshold."""
    reference, minimum = math.inf, math.inf
    last, best = None, None
    for epoch, value in enumerate(losses, start=first):
        if value < minimum:
            minimum, best = value, epoch
        if reference - delta > value:
            reference, last = value, epoch
        if epoch - last >= patience:
            return epoch, last, best, minimum
    raise ValueError("Trace ends before reaching the patience criterion.")


def inspect(block, settings):
    directory = ROOT / "validation"
    table = pd.read_table(directory / f"training_{block}.tsv.gz", float_precision="round_trip")
    assert table.family.eq(block).all()
    with np.load(directory / "curves" / f"{block}.npz", allow_pickle=False) as z:
        offsets, history = z["offset"], z["validation"]
    assert np.isfinite(history).all() and offsets.shape == (len(table) + 1,)
    assert offsets[0] == 0 and offsets[-1] == len(history) and np.all(np.diff(offsets) >= 0)
    cv = table.loc[table.validation > 0].copy()
    refit = table.loc[table.validation == 0].copy()
    assert cv.status.eq("patience").all() and refit.status.eq("refit").all()
    assert (np.diff(offsets)[refit.index] == 0).all()
    assert (refit.epochs_completed == refit.best_epoch).all()
    assert np.all(cv.n_val > 0) and np.all(refit.n_val == 0)
    assert table.n.gt(0).all()
    assert np.isin(table.seed, settings["seeds"]).all()
    assert not table.duplicated(KEY + ["rate_index", "validation", "seed"]).any()
    # Decide when to stop by reading forward, before looking at the recorded decision.
    for row in cv.itertuples():
        start, end = offsets[row.Index : row.Index + 2]
        first = row.epochs_completed + 1 - (end - start)
        assert first in (0, 1)
        last_epoch, reset, best_epoch, loss = stopping_rule(
            history[start:end], int(first), settings["patience"], settings["min_delta"]
        )
        assert (last_epoch, reset, best_epoch) == (
            row.epochs_completed,
            row.last_reset,
            row.best_epoch,
        ), (block, row.Index)
        assert loss == row.loss and abs(row.restored - loss) == row.restore_error <= 1e-6
    # All seeds and all remaining validation blocks must be present for every candidate.
    excluded = cv.partition.str.len().to_numpy() - 1
    assert (
        cv.groupby(KEY + ["rate_index"]).seed.transform("size").values
        == (4 - excluded) * len(settings["seeds"])
    ).all()
    assert cv.validation.between(1, 4).all()
    for k in range(1, 5):
        assert not (cv.validation.eq(k) & cv.partition.str.contains(str(k))).any()
    by_rate = cv.groupby(KEY + ["rate_index"], sort=True)
    assert (by_rate.lr.nunique() == 1).all()
    candidates = by_rate.loss.mean().reset_index()
    winners = candidates.loc[candidates.groupby(KEY).loss.idxmin(), KEY + ["rate_index"]]
    test = table.merge(
        winners.rename(columns={"rate_index": "argmin"}), on=KEY, validate="many_to_one"
    )
    assert len(test) == len(table) and (test.argmin == test.selected_rate_index).all()
    assert np.array_equal(test.rate_index.eq(test.argmin), test.selected_rate)
    assert refit.selected_rate.eq(1).all()
    # Rounding is upwards when an even number of best epochs gives a half-integer.
    best = cv.loc[cv.selected_rate == 1].groupby(KEY + ["seed", "lr"])["best_epoch"].median()
    actual = refit.set_index(KEY + ["seed", "lr"])["epochs_completed"]
    assert actual.index.is_unique and best.index.equals(actual.sort_index().index)
    assert np.array_equal(np.ceil(best.to_numpy()), actual.reindex(best.index).to_numpy())
    return dict(
        family=block,
        fits=len(table),
        validation_fits=len(cv),
        values=len(history),
        refits=len(refit),
        above_100=int((cv.epochs_completed > 100).sum()),
        above_300=int((cv.epochs_completed > 300).sum()),
        maximum_stop=int(cv.epochs_completed.max()),
        maximum_restore_error=float(cv.restore_error.max()),
    )


def main():
    settings = json.loads((ROOT / "src" / "protocol.json").read_text())["fit"]
    rows = [inspect(block, settings) for block in ("structure", "assay", "response")]
    audit = pd.DataFrame(rows)
    assert audit.validation_fits.sum() == 147111 and audit.refits.sum() == 46860
    assert audit.above_100.sum() == 12078 and audit.above_300.sum() == 458
    audit.to_csv(ROOT / "stats" / "early_stopping.tsv", sep="\t", index=False)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
