"""Is there evidence for targeting measurements at the structural cutoff?
Hold the test budget, number of profiles, initial 2K pool, and number of proposed
replacements fixed. A comparison with the exact expectation over random shortlists
uses the same frozen predictions as Fig. 7. This is a retrospective sensitivity test.
"""

from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from numba import njit
from triage import seats_by_fold, BOOT, RNA

ST = Path(__file__).resolve().parents[1] / "stats"


def probabilities(k):
    """Index each matrix by counts ranked higher by the joint scorer in the two strata.
    Within the top K we re-evaluate s (ceil K/2). Outside it we re-evaluate t.
    A candidate inside the top K can retain a place without being re-evaluated.
    For selected candidates, subtract one from both population and sample size
    in their own stratum and sum over all ways in which fewer than s outrank them.
    """
    s = (k + 1) // 2
    t = k - s
    p = np.zeros((2, k + 1, k + 1), float)
    for group in [0, 1]:
        m, n = k - (group == 0), k - (group == 1)
        a, b = s - (group == 0), t - (group == 1)
        if min(a, b) < 0:
            continue
        x = (
            hypergeom.pmf(np.arange(s)[None, :], m, np.arange(m + 1)[:, None], a)
            if m
            else np.ones((1, 1))
        )
        y = (
            hypergeom.pmf(np.arange(s)[None, :], n, np.arange(n + 1)[:, None], b)
            if n
            else np.ones((1, 1))
        )
        cond = x @ np.cumsum(y, axis=1)[:, ::-1].T
        p[group, : m + 1, : n + 1] = cond * [s, t][group] / k + (t / k if group == 0 else 0)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 + 2e-13
    return p


def enumerate_small():
    # Independent check on sets of distinguishable candidates, including odd K.
    rng = np.random.default_rng(1086)
    for k in range(1, 8):
        s = (k + 1) // 2
        p = probabilities(k)
        for i in range(12):
            order = rng.permutation(k * 2)
            ranks = np.argsort(order)
            est = np.zeros(k * 2)
            h = l = 0
            for j in order:
                est[j] = p[int(j >= k), h, l]
                h += int(j < k)
                l += int(j >= k)
            observed = np.zeros(k * 2)
            count = 0
            top = set(range(k))
            for u in combinations(range(k), s):
                for v in combinations(range(k, 2 * k), k - s):
                    retained = list(top.difference(u))
                    chosen = sorted(u + v, key=lambda a: ranks[a])[:s]
                    observed[retained + chosen] += 1
                    count += 1
            assert abs(est.sum() - k) < 2e-12
            assert np.max(abs(observed / count - est)) < 2.0e-13, (k, order, observed / count, est)
    print(
        "Exact probabilities verified by exhaustive enumeration of all subsets for 84 rankings.",
        flush=True,
    )


@njit
def evaluate(w, quotas, truth, order, table):
    # Rows are sorted by structure. The scan for the comparator uses the
    # pre-sorted joint ranking. No labels are used in either selection rule.
    m, n = w.shape
    out = np.zeros((m, 3, 3), np.float64)
    cum = np.empty(n, np.int64)
    for b in range(m):
        k = quotas[b]
        if k == 0:
            continue
        lock = k // 2
        t = 0
        fixed = base = 0
        for i in range(n):
            v = w[b, i]
            if truth[i]:
                fixed += max(0, min(t + v, lock) - t)
                base += max(0, min(t + v, k) - t)
            t += v
            cum[i] = t
        assert t >= k * 2
        for j in range(3):
            h = l = 0
            seats = k - lock
            boundary = fixed
            matched = total = 0.0
            for q in order[j]:
                if not w[b, q]:
                    continue
                start = cum[q] - w[b, q]
                if start >= 2 * k:
                    continue
                seen = max(0, min(cum[q], k + lock) - max(start, lock))
                take = min(seats, seen)
                boundary += truth[q] * take
                seats -= take
                for r in range(start, min(cum[q], 2 * k)):
                    a = int(r >= k)
                    pr = table[k, a, h, l]
                    matched += truth[q] * pr
                    total += pr
                    h += 1 - a
                    l += a
            assert h == l == k and seats == 0 and abs(total - k) < 3.0e-8
            out[b, j, 0] = base
            out[b, j, 1] = boundary
            out[b, j, 2] = matched
    return out


def run(boots):
    dec = pd.read_table(ST / "triage_decisions.tsv", float_precision="round_trip").query(
        'reference=="QS"'
    )
    groups = pd.Index(sorted(dec.split_group.unique()))
    assert (len(dec), dec.parent_key.nunique(), len(groups)) == (11097, 1839, 1068)
    rng = np.random.default_rng(20261221)
    mult = np.ones((1 + boots, len(groups)), np.int16)
    for i in range(1, len(mult)):
        mult[i] = np.bincount(rng.integers(0, len(groups), size=len(groups)), minlength=len(groups))
    jobs = []
    for (cell, endpoint), a in dec.groupby(["context", "endpoint"]):
        fs = [f0.sort_values("reference_rank") for _, f0 in a.groupby("outer_fold")]
        ig = [groups.get_indexer(f0.split_group) for f0 in fs]
        assert min(q.min() for q in ig) >= 0
        quota = seats_by_fold(np.stack([mult[:, ij].sum(1) for ij in ig], axis=1))
        assert np.array_equal(quota[0], [v.assay_slots.iloc[0] for v in fs])
        jobs.append((cell, endpoint, fs, ig, quota))
    kmax = int(max(a[-1].max() for a in jobs))
    # Only probabilities from sizes that occur in the actual resampling are needed.
    table = np.zeros((kmax + 1, 2, kmax + 1, kmax + 1), np.float64)
    for k in range(1, kmax + 1):
        table[k, :, : k + 1, : k + 1] = probabilities(k)
    prev = (
        pd.read_table(ST / "triage_cases.tsv")
        .query('reference=="QS" and selection=="within" and split=="main" and strategy=="boundary"')
        .set_index(["context", "endpoint", "arm"])
    )

    def report(meta, scores):
        est = []
        for j, arm in enumerate(RNA):
            row = dict(**meta, arm=arm, draws=boots)
            ref, near, rnd = scores[:, j, :].T
            for tag, val in [
                ("ensemble", ref),
                ("near", near),
                ("random", rnd),
                ("near_gain", near - ref),
                ("random_gain", rnd - ref),
                ("placement", near - rnd),
            ]:
                row[tag] = val[0]
                row[tag + "_lo"], row[tag + "_hi"] = np.quantile(val[1:], [0.025, 0.975])
            est.append(row)
        return est

    averaged = []
    tasks = []
    for c, e, fs, idx, q in jobs:
        blocks = []
        for j, (s, ig) in enumerate(zip(fs, idx)):
            row = [s[m + "_rank"].to_numpy().argsort() for m in RNA]
            blocks.append(
                evaluate(
                    np.ascontiguousarray(mult[:, ig]),
                    q[:, j],
                    s.y.to_numpy(np.int64),
                    np.stack(row),
                    table,
                )
            )
        hits = sum(blocks)
        score = hits * 100 / q.sum(1)[:, None, None]
        averaged.append(score)
        result = report(
            dict(
                context=c, endpoint=e, n=sum(map(len, fs)), assays=q[0].sum(), profiles=q[0].sum()
            ),
            score,
        )
        for j, r in enumerate(result):
            key = (c, e, r["arm"])
            r["expected_random_hits"] = hits[0, j, 2]
            r["near_hits"] = int(hits[0, j, 1])
            r["original_hits"] = int(hits[0, j, 0])
            assert np.array_equal(
                hits[0, j, :2], prev.loc[key, ["original_hits", "hits"]].to_numpy(float)
            )
            if boots == BOOT:
                assert np.allclose(
                    [r["near_gain" + suffix] for suffix in ("", "_lo", "_hi")],
                    prev.loc[key, ["change_pp", "change_pp_lo", "change_pp_hi"]].to_numpy(float),
                    rtol=0,
                    atol=1.0e-12,
                )
        tasks.extend(result)
    macro = report(dict(tasks=12, union_n=1839), np.mean(averaged, axis=0))
    a = pd.DataFrame(tasks)
    b = pd.DataFrame(macro)
    print(
        b[["arm", "ensemble", "near", "random", "placement", "placement_lo", "placement_hi"]]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    if boots == BOOT:
        for name, frame in [("by_assay", a), ("macro", b)]:
            frame.to_csv(ST / ("allocation_" + name + ".tsv"), sep="\t", index=False)
        print(
            "All reference and near-cutoff yields and 36 paired intervals reproduced.", flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    opts = p.parse_args()
    enumerate_small()
    run(17 if opts.smoke else BOOT)
