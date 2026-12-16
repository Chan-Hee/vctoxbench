"""Paired inference on pooled outer-fold probabilities for Q versus Q+V.

Input TSV columns: context, endpoint, parent_key, split_group, outer_fold, y, q, qv.
One row per context/endpoint/parent, after averaging repeats with identical
membership. Supply the whole primary family in one file. Use --folds to check
against the final fold manifest. All intervals condition on the fitted models.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
M = PROTOCOL["metrics"]
FAMILY = M["primary_family_size"]
THRESHOLD = M.get("threshold", 0.5)
N_PERM = M.get("permutations", 10000)
ID = ["parent_key", "split_group", "outer_fold"]
PAIR = ["context", "endpoint"]
FIELDS = PAIR + ID + ["y", "q", "qv"]


def validate(frame, folds=None):
    if frame.empty or not frame.columns.is_unique or set(FIELDS) - set(frame):
        raise ValueError(f"Expected nonempty data with columns {FIELDS}")
    data = frame[FIELDS].copy()
    if data.isna().any().any():
        raise ValueError("Unpaired prediction, missing response or missing metadata")
    for col in ["parent_key", "split_group", *PAIR]:
        data[col] = data[col].astype(str).str.strip()
        if data[col].eq("").any():
            raise ValueError(f"Empty {col}")
    for col in ["outer_fold", "y", "q", "qv"]:
        data[col] = pd.to_numeric(data[col], errors="raise")
    if (
        not data.y.isin([0, 1]).all()
        or not data.outer_fold.isin(range(1, PROTOCOL["split"]["outer"] + 1)).all()
    ):
        raise ValueError("Invalid outcome or outer fold")
    if not all(data[col].between(0, 1).all() for col in ["q", "qv"]):
        raise ValueError("Both arms require probabilities, not raw margins")
    if (
        not data.endpoint.isin(PROTOCOL["primary"]).all()
        or not data.context.isin(PROTOCOL["settings"]).all()
    ):
        raise ValueError("Primary family requires a declared context and endpoint")
    if data.duplicated(PAIR + ["parent_key"]).any():
        raise ValueError("Duplicate parent within one paired comparison")
    for group, col in [
        ("parent_key", "split_group"),
        ("split_group", "outer_fold"),
        (["parent_key", "endpoint"], "y"),
    ]:
        if data.groupby(group)[col].nunique().max() > 1:
            raise ValueError(f"Inconsistent {col} within {group}")
    if folds is not None:
        link = data[ID].drop_duplicates().merge(folds[ID], on=ID, how="left", indicator=True)
        if not folds.parent_key.is_unique or not link._merge.eq("both").all():
            raise ValueError("Predictions disagree with fold manifest")
    return data.sort_values(PAIR + ["parent_key"]).reset_index(drop=True)


def group_effects(y, q, qv, groups):
    """Exact integer contributions whose sum equals 4*n_pos*n_neg*delta_AUROC.

    A positive/negative pair has signed effects D, C, -C, -D for the four
    possible arm swaps. Hence its contribution is linear in the two signs.
    Ranks against the pooled opposite class recover these effects including
    ties. Summing by group gives whole-scaffold swaps with no pair matrix.
    """
    out = np.zeros(groups.max() + 1, dtype=np.int64)
    for label in [1, 0]:
        ix = y == label
        ref = np.sort(np.r_[q[~ix], qv[~ix]])

        def ranks(x):
            return np.searchsorted(ref, x[ix], "left") + np.searchsorted(ref, x[ix], "right")

        np.add.at(out, groups[ix], (2 * label - 1) * (ranks(qv) - ranks(q)))
    return out


def permutation_p(effects, rng, n=N_PERM):
    observed = abs(effects.sum())
    exceed = 0
    for start in range(0, n, 128):
        signs = 2 * rng.integers(2, size=(min(n - start, 128), len(effects)), dtype=np.int8) - 1
        exceed += np.count_nonzero(np.abs(signs @ effects) >= observed)
    return (exceed + 1) / (n + 1)


def _weighted_auc(y, scores):
    order = np.argsort(scores)
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]

    def auc(weights):
        w = weights[:, order]
        pos = np.add.reduceat(w * y[order], starts, axis=1)
        neg = np.add.reduceat(w, starts, axis=1) - pos
        twice_u = (pos * (2 * neg.cumsum(axis=1) - neg)).sum(axis=1)
        return twice_u / (2 * pos.sum(axis=1) * neg.sum(axis=1))

    return auc


def bootstrap(y, q, qv, groups, rng, n=M["bootstrap"]):
    """Draw split groups, keeping both arms and every associated row together."""
    k = int(groups.max()) + 1
    a, b = _weighted_auc(y, q), _weighted_auc(y, qv)
    chunks = []
    for start in range(0, n, 64):
        ids = rng.integers(k, size=(min(n - start, 64), k))
        w = np.vstack([np.bincount(z, minlength=k) for z in ids])[:, groups]
        keep = (w[:, y == 1].sum(axis=1) > 0) & (w[:, y == 0].sum(axis=1) > 0)
        if keep.any():
            x, z = a(w[keep]), b(w[keep])
            chunks.append(np.stack([x, z, z - x], axis=1))
    return np.vstack(chunks) if chunks else np.empty((0, 3))


def summarize(pair):
    y = pair.y.to_numpy(dtype=int)
    q, qv = (pair[c].to_numpy(dtype=float) for c in ["q", "qv"])
    groups = pd.factorize(pair.split_group, sort=True)[0]
    npos, nneg = int(y.sum()), int((1 - y).sum())
    row = dict(
        n=len(y),
        positive=npos,
        negative=nneg,
        n_groups=int(groups.max() + 1),
        n_outer=pair.outer_fold.nunique(),
        valid_bootstraps=0,
        permutations=0,
        p_permutation=np.nan,
        threshold=THRESHOLD,
    )
    for c in ["q", "qv"]:
        row.update(
            {f"{c}_{k}": np.nan for k in ("auroc", "ap", "brier", "sensitivity", "specificity")}
        )
    row["delta_auroc_qv_minus_q"] = np.nan
    stat = ["q_auroc", "qv_auroc", "delta_auroc_qv_minus_q"]
    for name in stat:
        row[name + "_lo"] = row[name + "_hi"] = np.nan
    if min(npos, nneg) == 0:
        return dict(row, status="one_class")
    for c, score in [("q", q), ("qv", qv)]:
        row[c + "_auroc"] = roc_auc_score(y, score)
        row[c + "_ap"] = average_precision_score(y, score)
        row[c + "_brier"] = np.square(y - score).mean()
        row[c + "_sensitivity"] = np.mean(score[y == 1] >= THRESHOLD)
        row[c + "_specificity"] = np.mean(score[y == 0] < THRESHOLD)
    row[stat[2]] = row["qv_auroc"] - row["q_auroc"]
    if min(npos, nneg) < M["minimum_events_for_interval"] or row["n_groups"] < 2:
        return dict(row, status="descriptive")
    rng = np.random.default_rng(M["bootstrap_seed"])
    sample = bootstrap(y, q, qv, groups, rng)
    row["valid_bootstraps"] = len(sample)
    if not len(sample):
        return dict(row, status="no_valid_resamples")
    for name, vals in zip(stat, sample.T):
        row[name + "_lo"], row[name + "_hi"] = np.quantile(
            vals, [M["alpha"] / 2, 1 - M["alpha"] / 2]
        )
    effects = group_effects(y, q, qv, groups)
    if not np.isclose(effects.sum() / (4 * npos * nneg), row[stat[2]]):
        raise RuntimeError("Paired rank identity failed")
    prng = np.random.default_rng(M.get("permutation_seed", M["bootstrap_seed"]))
    row["p_permutation"] = permutation_p(effects, prng)
    return dict(row, status="estimated", permutations=N_PERM)


def holm(p):
    """Fixed-size family. Unavailable contrasts retain their slots."""
    p = np.asarray(p, float)
    if len(p) > FAMILY:
        raise ValueError("Too many contrasts")
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    order = order[np.isfinite(p[order])]
    result = np.full_like(p, np.nan)
    result[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * (FAMILY - np.arange(len(order))))
    )
    return result


def evaluate(frame, folds=None):
    data = validate(frame, folds)
    results = pd.DataFrame(
        [dict(context=c, endpoint=e, **summarize(pair)) for (c, e), pair in data.groupby(PAIR)]
    )
    results["p_holm"] = holm(results.p_permutation)
    results["family_size"] = FAMILY
    results["tested"] = results.p_permutation.notna().sum()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--folds", type=Path, help="Optional fold manifest to verify every parent and fold"
    )
    args = p.parse_args()
    data = pd.read_table(args.predictions)
    result = evaluate(data, pd.read_table(args.folds) if args.folds else None)
    result.to_csv(args.out, sep="\t", index=False, na_rep="NA")
