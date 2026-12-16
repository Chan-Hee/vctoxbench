"""Retrospective two-stage screening in the profiled cohorts only.

A decision uses structural scores and the combined scores on the requested
subset. Labels enter only after a shortlist has been chosen. Fractions of
the screening library and fractions of recovered actives have different
denominators. A compound in two assays does not count as two independent
draws in the bootstrap.
"""

import argparse, hashlib, multiprocessing as mp
import numpy as np
import pandas as pd
from numba import njit
from estimate import read, cells, eps, ST, f

POLICIES = ("boundary", "double", "fivefold", "all")
RNA = ("V", "M", "Whole")
SPLITS = ("main", "r1", "r2", "r3", "fp")
BOOT = 5000


def seats_by_fold(n):
    """Apportion the fixed number of assay slots by Hamilton's rule."""
    nt = n.sum(1, keepdims=True)
    target = (nt + 9) // 10
    num = n * target
    q = num // nt
    rem = num % nt
    order = np.argsort(-rem, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    q += rank < target - q.sum(1, keepdims=True)
    assert (q.sum(1, keepdims=True) == target).all() and (q <= n).all()
    return q


@njit
def rerank(w, y, orders, quotas):
    """On each bootstrap draw, reselect the candidates and refill the list."""
    it, n = w.shape
    h = np.zeros((it, 4, 4), dtype=np.int64)
    seen = np.zeros((it, 4), dtype=np.int64)
    cum = np.zeros(n, dtype=np.int64)
    eligible = np.zeros(n, dtype=np.int64)
    for i in range(it):
        k = quotas[i]
        t = positive = protected = 0
        for z in orders[0]:
            before = t
            t += w[i, z]
            cum[z] = t
            if y[z]:
                positive += max(0, min(k, t) - before)
                protected += max(0, min(k // 2, t) - before)
        for r in range(4):
            lock = k // 2 if r == 0 else 0
            end = min(t, (lock + k if r == 0 else 2 * k if r == 1 else 5 * k if r == 2 else t))
            seen[i, r] = end - lock
            h[i, r, 0] = positive
            for z in range(n):
                eligible[z] = max(0, min(end, cum[z]) - max(cum[z] - w[i, z], lock))
            for m in range(1, 4):
                hits = protected if lock > 0 else 0
                seats = k - lock
                for z in orders[m]:
                    used = min(eligible[z], seats)
                    hits += y[z] * used
                    seats -= used
                    if seats == 0:
                        break
                assert seats == 0
                h[i, r, m] = hits
    return h, seen


def naive(y, orders, weight, k, rule):
    """Independent expansion and list construction, also used for source records."""
    n = len(y)
    ranks = np.argsort(orders, axis=1)
    expanded = np.repeat(np.arange(n), weight)
    idx = expanded[np.argsort(ranks[0, expanded], kind="stable")]
    first = k // 2 if rule == "boundary" else 0
    limit = {"boundary": first + k, "double": 2 * k, "fivefold": 5 * k, "all": len(idx)}[rule]
    cand = idx[first:limit]
    hits = []
    for row in ranks:
        chosen = np.r_[idx[:first], cand[np.argsort(row[cand], kind="stable")[: k - first]]]
        assert len(chosen) == k
        hits.append(int(y[chosen].sum()))
    return hits, len(cand)


def one(key):
    split, c, e, ref = key
    repeat = split != "main"
    prefix = split if repeat else ""
    a, _ = read(prefix + c, e, "repeats" if repeat else stage_name)
    keys = [ref] + [ref + "+" + ("H" if c == cells[0] else "F") + m for m in RNA]
    values = a[keys].to_numpy()
    y = a.y.to_numpy(dtype=np.int64)
    tiebreak = np.array([hashlib.sha256(u.encode("ascii")).digest().hex() for u in a.parent_key])
    assert len(np.unique(tiebreak)) == len(a)
    if repeat:
        w = np.ones((1, len(a)), dtype=np.int16)
    else:
        take = union.get_indexer(a.split_group)
        assert take.min() >= 0
        w = draws[:, take]
    out = []
    for pooled in [False, True]:
        folds = np.zeros(len(a), dtype=int) if pooled else a.outer_fold.to_numpy(int)
        groups = [np.flatnonzero(folds == k) for k in np.unique(folds)]
        sizes = np.column_stack([w[:, ix].sum(1) for ix in groups])
        quotas = seats_by_fold(sizes)
        hits = np.zeros((len(w), 4, 4), dtype=np.int64)
        seen = np.zeros((len(w), 4), dtype=np.int64)
        ties = 0
        details = []
        for j, ix in enumerate(groups):
            order = np.vstack([np.lexsort((tiebreak[ix], -p)) for p in values[ix].T])
            vs = np.ascontiguousarray(w[:, ix])
            q = np.ascontiguousarray(quotas[:, j])
            h, b = rerank(vs, y[ix], order, q)
            ties += len(ix) - len(np.unique(values[ix, 0]))
            for i in sorted(set([0, min(len(w) - 1, 1), len(w) // 2, len(w) - 1])):
                for r, rule in enumerate(POLICIES):
                    check, m = naive(y[ix], order, vs[i], q[i], rule)
                    assert np.array_equal(h[i, r], check) and m == b[i, r], (
                        key,
                        pooled,
                        i,
                        j,
                        rule,
                        q[i],
                        h[i, r],
                        check,
                        m,
                        b[i, r],
                    )
            hits += h
            seen += b
            if not pooled and not repeat:
                ranks = np.argsort(order, axis=1) + 1
                z = (
                    a.iloc[ix][["parent_key", "split_group", "outer_fold", "y"]]
                    .reset_index(drop=True)
                    .copy()
                )
                z["assay_slots"] = int(q[0])
                for m, arm in enumerate(("reference",) + RNA):
                    z[arm + "_score"] = values[ix, m]
                    z[arm + "_rank"] = ranks[m]
                details.append(z)
        assayed = quotas.sum(1)
        assert np.array_equal(assayed, (w.sum(1) + 9) // 10)
        assert np.all(hits <= assayed[:, None, None]) and np.all(
            hits[:, :, 0] == hits[:, 0, 0, None]
        )
        assert np.all(seen[:, 3] == w.sum(1))
        p = 100 * hits / assayed[:, None, None]
        item = dict(
            split=split,
            context=c,
            endpoint=e,
            reference=ref,
            selection="pooled" if pooled else "within",
            n=len(a),
            positives=int(y.sum()),
            groups=a.split_group.nunique(),
            tested=assayed[0],
            initial_score_ties=ties,
        )
        out.append((item, p, hits[0], seen[0], pd.concat(details) if details else None))
    return out


def summary(data, p, k, r):
    def point(key, x):
        data[key] = x[0]
        if len(x) > 1:
            data[key + "_lo"], data[key + "_hi"] = np.quantile(x[1:], [0.025, 0.975])

    data.update(strategy=POLICIES[r], arm=RNA[k - 1], draws=len(p) - 1)
    point("precision_pct", p[:, r, k])
    point("reference_pct", p[:, r, 0])
    point("change_pp", p[:, r, k] - p[:, r, 0])
    point("vs_predicted_pp", p[:, r, k] - p[:, r, 1])
    point("vs_all_pp", p[:, r, k] - p[:, 3, k])
    return data


def main(stage, jobs):
    global union, draws, stage_name
    stage_name = stage
    ids = np.unique(np.concatenate([read(c, e, stage)[0].index for c in cells for e in eps]))
    union = pd.Index(np.sort(f.loc[ids, "split_group"].unique()))
    assert (len(ids), len(union)) == (1839, 1068)
    draws = np.ones((BOOT + 1, len(union)), dtype=np.int16)
    rng = np.random.default_rng(20261221)
    for i in range(1, BOOT + 1):
        draws[i] = np.bincount(rng.integers(0, len(union), size=len(union)), minlength=len(union))
    # Compile before forking. Independent checks use expanded copies of sampled compounds.
    rerank(
        np.ones((1, 2), np.int16),
        np.ones(2, np.int64),
        np.tile(np.arange(2), (4, 1)),
        np.ones(1, np.int64),
    )
    keys = [(s, c, e, r) for s in SPLITS for c in cells for e in eps for r in ("Q", "QS")]
    with mp.get_context("fork").Pool(jobs) as pool:
        results = pool.map(one, keys, chunksize=1)
    single = []
    combined = []
    details = []
    sets = {}
    for v in results:
        for item, p, h, b, info in v:
            key = (item["split"], item["selection"], item["reference"])
            sets.setdefault(key, []).append(p)
            if info is not None:
                details.append(
                    info.assign(
                        context=item["context"],
                        endpoint=item["endpoint"],
                        reference=item["reference"],
                    )
                )
            for r in range(4):
                for k in range(1, 4):
                    single.append(
                        summary(
                            dict(
                                **item,
                                candidates=b[r],
                                hits=h[r, k],
                                original_hits=h[r, 0],
                                net=h[r, k] - h[r, 0],
                            ),
                            p,
                            k,
                            r,
                        )
                    )
    for key, arr in sets.items():
        assert len(arr) == 12
        task = np.stack(arr)
        p = np.mean(task, axis=0)
        for r in range(4):
            for k in range(1, 4):
                change = task[:, 0, r, k] - task[:, 0, r, 0]
                info = dict(
                    split=key[0],
                    selection=key[1],
                    reference=key[2],
                    tasks=len(arr),
                    union_n=len(ids),
                    higher=int((change > 0).sum()),
                    tied=int((change == 0).sum()),
                    lower=int((change < 0).sum()),
                )
                combined.append(summary(info, p, k, r))
    pd.DataFrame(single).to_csv(ST / "triage_cases.tsv", sep="\t", index=False)
    pd.concat(details).to_csv(ST / "triage_decisions.tsv", sep="\t", index=False)
    df = pd.DataFrame(combined)
    df.to_csv(ST / "triage_macro.tsv", sep="\t", index=False)
    print(
        df.query('split=="main" and selection=="within"')
        .iloc[:, [2, 5, 6, 7, 8, 9, -9, -8, -7]]
        .round(2)
        .to_string(index=False)
    )
    print("Expanded-copy decisions, quotas and compounds checked.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all")
    parser.add_argument("-j", type=int, default=6)
    args = parser.parse_args()
    main(args.stage, args.j)
