"""Hit recovery over a range of screening capacities, using fixed out-of-fold scores."""

from estimate import *
from priority import take, allocate

arms = ["Q", "Q+OneV", "QS", "QS+OneV"]
fractions = np.arange(1, 31)


def counts(y, p, w):
    # Count fractional hits in each tied score block and evaluate all cutoffs using prefix sums.
    order = np.argsort(-p, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    blocks = np.add.reduceat(w[:, order], starts, axis=1, dtype="i4")
    events = np.add.reduceat(w[:, order] * y[order], starts, axis=1, dtype="i4")
    n = blocks.cumsum(1)
    h = events.cumsum(1)
    assert (h[:, -1] > 0).all()
    size = (n[:, [-1]] * fractions + 99) // 100
    pos = np.arange(len(n))[:, None] * (n.max() + 1)
    idx = np.searchsorted((n + pos).ravel(), size + pos, side="left") % blocks.shape[1]
    fetch = lambda a: np.take_along_axis(a, idx, axis=1)
    den = fetch(blocks)
    assert (den > 0).all()
    hit = fetch(h) - (fetch(n) - size) * fetch(events) / den
    return hit / h[:, [-1]]


def estimate(key):
    e, stage = key
    df, _ = read("screening", e, stage)
    y = df.y.values.astype(int)
    n = len(y)
    k = sum(y)
    group = pd.factorize(df.split_group, sort=True)[0]
    draws = resample(group)
    w = np.vstack([np.ones((1, len(df)), dtype=int), draws])
    obs = (
        pd.read_table(ST / "shortlists.tsv")
        .query('endpoint==@e and selection=="pooled"')
        .set_index("arm")
    )
    assert sum(y) >= 10 and (w @ y > 0).all()
    sizes = (n * fractions + 99) // 100
    fold = df.outer_fold.values
    chosen = np.stack([allocate(np.bincount(fold, minlength=6)[1:], s) for s in sizes])
    allcurves = {}
    within = {}
    for arm in arms:
        v = df[arm].to_numpy()
        z = np.vstack([counts(y, v, block) for block in np.array_split(w, 19)])
        for ix in [0, 27, len(w) - 1]:
            yy = np.repeat(y, w[ix])
            pp = np.repeat(v, w[ix])
            res = (
                np.array([take(pp, int((len(yy) * int(s) + 99) // 100)) @ yy for s in fractions])
                / yy.sum()
            )
            assert np.max(np.abs(res - z[ix])) < 1.0e-12
        allcurves[arm] = z
        local = np.zeros(len(sizes))
        for i in range(1, 6):
            mask = fold == i
            local += np.array([take(v[mask], m) @ y[mask] for m in chosen[:, i - 1]])
        within[arm] = local
    results = []
    for arm in arms:
        z = allcurves[arm]
        for ref in ["Q", "QS"] if arm == "QS+OneV" else ["Q"]:
            change = z - allcurves[ref]
            lo, hi = 100 * np.quantile(change[1:], [0.025, 0.975], axis=0)
            cl, ch = 100 * np.quantile(z[1:], [0.025, 0.975], axis=0)
            if arm in obs.index and ref == "Q":
                v = obs.loc[arm]
                assert (
                    abs(z[0, 9] - v.capture) < 1.0e-10
                    and abs(lo[9] - v.change_pp_lo) < 1.0e-10
                    and abs(hi[9] - v.change_pp_hi) < 1.0e-10
                )
            results.append(
                pd.DataFrame(
                    dict(
                        endpoint=e,
                        arm=arm,
                        reference=ref,
                        n=n,
                        positive=k,
                        groups=group.max() + 1,
                        tested_pct=fractions,
                        assayed=sizes,
                        found=z[0] * k,
                        net=change[0] * k,
                        recall_pct=100 * z[0],
                        recall_pct_lo=cl,
                        recall_pct_hi=ch,
                        change_pp=100 * change[0],
                        change_pp_lo=lo,
                        change_pp_hi=hi,
                        found_within=within[arm],
                        net_within=within[arm] - within[ref],
                        draws=len(w) - 1,
                    )
                )
            )
    print(e, n, k, "checks at 30 budgets passed", flush=True)
    return pd.concat(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    with mp.Pool(a.j) as r:
        results = r.map(estimate, [(e, a.stage) for e in eps[1:]])
    pd.concat(results).to_csv(ST / "screen_depth.tsv", sep="\t", index=False)
