"""Replication of the 12 tests. Independent positive-negative pair implementation of the swap null.
Check weighted ROC against explicit row resampling. Reuse source binary calls exactly.
"""

from estimate import *
from scipy.stats import rankdata


def mann(y, p):
    r = rankdata(p)
    n = int(y.sum())
    return float((np.sum(r[y == 1]) - n * (n + 1) / 2) / (n * (len(y) - n)))


def duels(a, b):
    return 2 * (a[:, None] > b[None, :]).astype(np.int16) + (a[:, None] == b[None, :])


def assess(c, e, stage):
    h = "H" if c == "HepaRG" else "F"
    data, _ = read(c, e, stage)
    p = data["Q"].values
    q = data["Q+" + h + "V"].values
    y = data.y.values
    ix = y == 1
    g = pd.factorize(data.split_group, sort=True)[0]
    a = duels(q[ix], q[~ix]) - duels(p[ix], p[~ix])
    b = duels(q[ix], p[~ix]) - duels(p[ix], q[~ix])
    z = np.zeros(int(g.max()) + 1, np.int64)
    np.add.at(z, g[ix], (a + b).sum(1))
    np.add.at(z, g[~ix], (a - b).sum(0))
    diff = mann(y, q) - mann(y, p)
    assert abs(diff - z.sum() / (4 * a.size)) < 1.0e-14
    rng = np.random.default_rng(8128)
    vals = 2 * rng.integers(2, size=(10000, len(z)), dtype="i1") - 1
    scores = vals @ z
    pval = (int((abs(scores) >= abs(z.sum())).sum()) + 1) / 10001
    for i in range(0, len(vals), 401):
        sign = vals[i, g] == 1
        v = mann(y, np.where(sign, q, p)) - mann(y, np.where(sign, p, q))
        assert abs(scores[i] / (4 * a.size) - v) < 1.0e-14
    draws = np.random.default_rng(8128).integers(len(z), size=(2000, len(z)))
    rows = [np.flatnonzero(g == i) for i in range(len(z))]

    # Explicitly repeat each sampled structural group, with duplicates.
    def boot(ii):
        ind = np.concatenate([rows[x] for x in ii])
        return mann(y[ind], q[ind]) - mann(y[ind], p[ind])

    values = np.array([boot(ii) for ii in draws if len(np.unique(y[np.isin(g, ii)])) == 2])
    lo, hi = np.quantile(values, [0.025, 0.975])
    return dict(
        context=c,
        endpoint=e,
        n=len(y),
        pos=int(y.sum()),
        groups=len(z),
        delta=diff,
        p=pval,
        lo=lo,
        hi=hi,
    )


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "core"
    jobs = [(c, e, stage) for c in cells for e in eps]
    with mp.get_context("fork").Pool(3) as pool:
        t = pd.DataFrame(pool.starmap(assess, jobs))
    t = t.sort_values("p", kind="stable").reset_index(drop=True)
    t["holm"] = np.maximum.accumulate((t.p * (12 - np.arange(12))).clip(upper=1.0).values)
    t = t.set_index(["context", "endpoint"])
    u = pd.read_table(ST / "primary.tsv").set_index(["context", "endpoint"]).loc[t.index]
    for r, s in [
        ("n", "n"),
        ("pos", "positive"),
        ("groups", "n_groups"),
        ("delta", "delta_auroc_qv_minus_q"),
        ("p", "p_permutation"),
        ("holm", "p_holm"),
        ("lo", "delta_auroc_qv_minus_q_lo"),
        ("hi", "delta_auroc_qv_minus_q_hi"),
    ]:
        err = abs(t[r] - u[s]).max()
        print(r, err)
        assert err < 1.0e-12
    t.to_csv(W / "validation" / ("replicated_primary_" + stage + ".tsv"), sep="\t")
    print("Verified", len(t), "primary tests")
