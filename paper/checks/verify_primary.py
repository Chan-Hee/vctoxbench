#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently reproduce Supplementary Table S4 from held-out predictions."""

import argparse
import csv
import hashlib
import io
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


# Pin the input tables, not the surrounding ZIP or any executable files.
DIGESTS = {
    "data/folds.tsv": "cbe3c25facf179b4d4e0e75cdadbd61a5b6f1a69587655d67d925ef6838aa85e",
    "data/primary_scores.tsv": "8ebdd46c3259dda7a2f5c27e87ba41103533f45a2b6b2b937db8458810584e6c",
    "data/primary.tsv": "1d99d572b60630d6c5ad1165d304e27a727f361378be86c1cfdbe3eb7fc6b62b",
    "tables/S4.tsv": "818b2ee59282d50865b6745ab2ac73814445f7fcfb19b67123498e51ffd1342d",
}
TASKS = [(cell, endpoint) for cell in ("HepaRG", "MCF7")
         for endpoint in ("LDH", "Ames", "ARE", "MMP", "AhR", "ERa")]
SEED = 8128
N_BOOT = 2000
N_SWAP = 10000
DELTA = "delta_auroc_qv_minus_q"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_tables(path):
    """Read only the four named tables. No extraction or imports from the ZIP."""
    if path.is_dir():
        root = path if (path / "data").is_dir() else path / "VCtoxBench"
        files = {name: (root / name).read_bytes() for name in DIGESTS}
    else:
        files = {}
        with zipfile.ZipFile(path) as archive:
            for name in DIGESTS:
                matches = [m for m in archive.infolist()
                           if m.filename in (name, "VCtoxBench/" + name)]
                require(len(matches) == 1, f"Missing or ambiguous input: {name}")
                require(matches[0].file_size < 4_000_000, f"Unexpected size: {name}")
                files[name] = archive.read(matches[0])
    tables = {}
    for name, data in files.items():
        require(hashlib.sha256(data).hexdigest() == DIGESTS[name],
                f"SHA-256 mismatch: {name}")
        tables[name] = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t"))
    return tables


def split_tasks(tables):
    folds, assignments, labels, seen = {}, {}, {}, set()
    for r in tables["data/folds.tsv"]:
        pid, group, outer = r["parent_key"], r["split_group"], r["outer_fold"]
        require(pid not in folds and pid and group, "Duplicate or missing identifier in folds")
        require(assignments.setdefault(group, outer) == outer, "Scaffold split across test folds")
        folds[pid] = (group, outer)
    blocks = defaultdict(list)
    for r in tables["data/primary_scores.tsv"]:
        task = (r["context"], r["endpoint"])
        pid, y = r["parent_key"], int(r["y"])
        require((task, pid) not in seen, f"Duplicate record for {task}")
        seen.add((task, pid))
        require(folds.get(pid) == (r["split_group"], r["outer_fold"]), "Fold mismatch")
        require(y in (0, 1) and labels.setdefault((pid, task[1]), y) == y, "Label mismatch")
        require(all(0 <= float(r[k]) <= 1 for k in ("q", "qv")), "Invalid probability")
        blocks[task].append(r)
    require(set(blocks) == set(TASKS) and len(seen) == 11097, "Unexpected task coverage")
    require(len({p for _, p in seen}) == 1839, "Unexpected number of chemicals")
    return blocks


def auc_with_weights(y, scores, weights):
    """Count negative scores below each positive, with half credit for ties."""
    positives = np.flatnonzero(y)
    negatives = np.flatnonzero(~y)
    negatives = negatives[np.argsort(scores[negatives], kind="stable")]
    lower = np.searchsorted(scores[negatives], scores[positives], side="left")
    upper = np.searchsorted(scores[negatives], scores[positives], side="right")
    cumulative = np.zeros((len(weights), len(negatives) + 1), dtype=np.int64)
    np.cumsum(weights[:, negatives], axis=1, out=cumulative[:, 1:])
    pos_weights = weights[:, positives]
    twice_wins = ((cumulative[:, lower] + cumulative[:, upper]) * pos_weights).sum(axis=1)
    return twice_wins / (2 * pos_weights.sum(axis=1) * cumulative[:, -1])


def confidence_intervals(y, q, qv, group, n_groups):
    """Use one common scaffold resample for both arms of a comparison."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    chunks = []
    for start in range(0, N_BOOT, 100):
        picks = rng.integers(n_groups, size=(min(100, N_BOOT - start), n_groups), dtype=np.int64)
        counts = np.stack([np.bincount(row, minlength=n_groups) for row in picks])
        w = counts[:, group]
        keep = (w[:, y].sum(axis=1) > 0) & (w[:, ~y].sum(axis=1) > 0)
        a = auc_with_weights(y, q, w[keep])
        b = auc_with_weights(y, qv, w[keep])
        chunks.append(np.column_stack([a, b, b - a]))
    replicates = np.vstack(chunks)
    return len(replicates), np.quantile(replicates, [0.025, 0.975], axis=0, method="linear")


def permutation_test(y, q, qv, group, n_groups, delta):
    """Count two-sided exceedances using exact integer pair contributions."""
    def wins(pos_arm, neg_arm):
        # This matrix awards 0, 1 or 2 for a loss, tie or win.
        return 1 + np.sign(pos_arm[y, None] - neg_arm[~y]).astype(np.int8)

    same = wins(qv, qv) - wins(q, q)
    mixed = wins(qv, q) - wins(q, qv)
    # For simultaneous scaffold swaps the two signs multiply these coefficients.
    # Their sum equals four times the change in the number of concordant pairs.
    effects = np.zeros(n_groups, dtype=np.int64)
    np.add.at(effects, group[y], (same + mixed).sum(axis=1))
    np.add.at(effects, group[~y], (same - mixed).sum(axis=0))
    observed = effects.sum()
    require(abs(observed / (4 * same.size) - delta) < 1e-12, "Pair-count identity failed")
    rng = np.random.Generator(np.random.PCG64(SEED))
    exceed = 0
    for first in range(0, N_SWAP, 128):
        draws = min(N_SWAP - first, 128)
        signs = 2 * rng.integers(2, size=(draws, n_groups), dtype=np.int8) - 1
        exceed += np.count_nonzero(np.abs(signs @ effects) >= abs(observed))
    return (exceed + 1) / (N_SWAP + 1)


def compute(task, records):
    records = sorted(records, key=lambda r: r["parent_key"])
    groups, g = np.unique([r["split_group"] for r in records], return_inverse=True)
    y = np.array([r["y"] == "1" for r in records])
    q, qv = [np.array([float(r[col]) for r in records]) for col in ("q", "qv")]
    weight = np.ones((1, len(y)), dtype=np.int64)
    a, b = [float(auc_with_weights(y, x, weight)[0]) for x in (q, qv)]
    valid, intervals = confidence_intervals(y, q, qv, g, len(groups))
    p = permutation_test(y, q, qv, g, len(groups), b - a)
    result = dict(context=task[0], endpoint=task[1], n=len(y), positive=int(y.sum()),
                  negative=int((~y).sum()), n_groups=len(groups),
                  n_outer=len({r["outer_fold"] for r in records}),
                  valid_bootstraps=valid, permutations=N_SWAP, family_size=len(TASKS),
                  tested=len(TASKS), q_auroc=a, qv_auroc=b, p_permutation=p)
    result[DELTA] = b - a
    for col, name in enumerate(("q_auroc", "qv_auroc", DELTA)):
        result[name + "_lo"], result[name + "_hi"] = intervals[:, col]
    return result


def check_results(rows, tables):
    reference = {(r["context"], r["endpoint"]): r for r in tables["data/primary.tsv"]}
    printed = {(r["Screen"].replace("-", ""), r["Assay"].replace("α", "a")): r
               for r in tables["tables/S4.tsv"]}
    require(set(reference) == set(printed) == set(TASKS), "Reference task mismatch")
    maximum = 0.0
    for task, row in rows.items():
        for key, value in row.items():
            if key in ("context", "endpoint"):
                continue
            err = abs(float(reference[task][key]) - value)
            require(math.isfinite(err) and err <= 1e-12, f"{task} {key}: discrepancy {err}")
            maximum = max(maximum, err)
        ci = f"{row[DELTA+'_lo']:.3f} to {row[DELTA+'_hi']:.3f}"
        expected = {"n": str(row["n"]), "n+": str(row["positive"]),
                    "QSAR": f"{row['q_auroc']:.3f}", "+ RNA": f"{row['qv_auroc']:.3f}",
                    "Δ": f"{row[DELTA]:+.3f}", "95% CI for Δ": ci,
                    "P": f"{row['p_permutation']:.3f}", "Holm P": f"{row['p_holm']:.3f}"}
        for field, value in expected.items():
            require(printed[task][field].replace("−", "-") == value, f"{task} S4: {field}")
    return maximum


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path, help="Score ZIP or unpacked VCtoxBench directory")
    cli.add_argument("--out", type=Path, help="Write a new TSV after all checks pass")
    args = cli.parse_args()
    tables = load_tables(args.scores)
    blocks = split_tasks(tables)
    rows = {key: compute(key, blocks[key]) for key in TASKS}
    running = 0.0
    for rank, row in enumerate(sorted(rows.values(), key=lambda r: r["p_permutation"])):
        running = max(running, min(1.0, (len(TASKS) - rank) * row["p_permutation"]))
        row["p_holm"] = running
    discrepancy = check_results(rows, tables)
    if args.out is not None:
        with args.out.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))), delimiter="\t",
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
    print("PASS: all 12 primary comparisons and Supplementary Table S4 agree.")
    print(f"Maximum absolute error: {discrepancy:.3g} | NumPy {np.__version__}")
    for r in rows.values():
        print(f"{r['context']:6} {r['endpoint']:4}  delta={r[DELTA]:+.6f}  "
              f"CI=[{r[DELTA+'_lo']:+.6f}, {r[DELTA+'_hi']:+.6f}]  "
              f"P={r['p_permutation']:.6f}  Holm P={r['p_holm']:.6f}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"Verification failed: {exc}")
