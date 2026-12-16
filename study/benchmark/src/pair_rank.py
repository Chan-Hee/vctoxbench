"""Reweight queries AND decoys in the connected-group bootstrap for pairwise retrieval.
For each fold, reduce its ordered-pair matrix by connected group before matrix multiplication.
"""

import numpy as np, pandas as pd


def draws(tags, n=2000, seed=8128):
    codes, labels = pd.factorize(tags, sort=True)
    assert codes.min() == 0
    ng = len(labels)
    rng = np.random.default_rng(seed)
    jj = rng.integers(ng, size=(n, ng))
    w = np.vstack([np.bincount(x, minlength=ng) for x in jj])
    return np.vstack([np.ones((1, ng), dtype="f8"), w])[:, codes]


def sub(sim, weights, tags):
    assert len(sim) == sim.shape[1] == len(tags) == weights.shape[1]
    u = np.argsort(tags, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(np.asarray(tags)[u])) + 1]
    col = weights[:, u[boundaries]].copy(order="C")
    n = weights.sum(1)
    denominator = n * n - np.sum(weights**2, axis=1)
    ok = denominator > 0
    numer = []

    def qr(matrix):
        v = matrix.copy()
        np.fill_diagonal(v, 0.0)
        x = np.add.reduceat(v[u][:, u], boundaries, axis=0)
        totals = np.add.reduceat(x, boundaries, axis=1)
        # The antisymmetric part has zero quadratic form under paired resampling.
        totals = (totals + totals.T) * 0.5
        return np.einsum("ij,ij->i", col @ totals, col)

    if np.isfinite(sim).all():
        for a in [sim, sim.T]:
            delta = np.diag(a)[:, None] - a
            rec = qr((delta > 1.0e-12).astype("f8") - 0.5 * (np.abs(delta) > 1.0e-12))
            numer.append(0.5 + np.divide(rec, denominator, out=np.zeros(len(n)), where=ok))
        diff = qr(np.diag(sim)[:, None] - sim)
        numer.append(np.divide(diff, denominator, out=np.zeros(len(n)), where=ok))
    else:
        # A zero response has no ranked variance, and no correlation-based retrieval statistic.
        assert not np.isfinite(sim).any()
        numer = [np.full_like(n, np.nan) for _ in range(3)]
    return np.column_stack(numer), n * ok


def evaluate(bags, tags):
    # bags = [(local row indices, square sim matrix)] with one entry per fold or independent repeat per fold.
    w = draws(tags)
    weighted = np.zeros((len(w), 3))
    count = np.zeros(len(w))
    for ii, sim in bags:
        z, n = sub(sim, w[:, ii], np.asarray(tags)[ii])
        weighted += z * n[:, None]
        count += n
    return np.divide(
        weighted, count[:, None], out=np.full_like(weighted, np.nan), where=count[:, None] > 0
    )


def check():
    tag = np.array([1, 1, 2, 1, 3, 4, 5, 5, 6])
    sim = np.random.default_rng(42).normal(size=(len(tag), len(tag)))
    sim[2, 3] = sim[2, 2]
    w = draws(tag, n=50)
    use = np.arange(len(tag))
    z, n = sub(sim, w, tag)
    for a, b in zip(w, z):
        vals = []
        for arr in [sim, sim.T]:
            vec = [
                ((0.5 if arr[i, i] == arr[i, j] else float(arr[i, i] > arr[i, j])), a[i] * a[j])
                for i in use
                for j in use
                if i != j
            ]
            vec = np.array(vec)
            vals.append(np.average(vec[:, 0], weights=vec[:, 1]))
        assert np.allclose(vals, b[:2])
    mu = np.tile(sim[0], (len(tag), 1))
    z, n = sub(mu, w, tag)
    assert np.max(abs(z[:, :2] - 0.5)) < 1e-12 and np.max(abs(z[:, 2])) < 1e-12
    print("ordered-pair bootstrap verified, including ties and invariant profiles")


if __name__ == "__main__":
    check()
